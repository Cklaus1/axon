//! The Firecracker launch path, extracted from `main.rs` into the library (B262).
//!
//! # What this backend is — and is not
//!
//! [`BACKEND_PROFILE`] is the truthful label for everything in this module. It
//! is Firecracker on KVM, launched DIRECTLY (no `jailer`: no chroot, no
//! dedicated uid/gid, no cgroup placement — a principal's memory cap is a
//! balloon), booting the CUSTOM bare-metal `axon-guest-kernel`. It is not a
//! Linux guest and not a general native execution environment, so it can never
//! satisfy a "protected Linux microVM" requirement (B263, blocked).

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{env, fs};

use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::admit::AdmittedLaunch;

/// A tested engine/enclosure/guest/OS/architecture combination. Deliberately a
/// flat description rather than a tier: consumers match on the fields they
/// require (G13-r22-guest-truth).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BackendProfile {
    /// Stable id, e.g. `axon-metal-fc-nojailer`.
    pub id: &'static str,
    /// The VMM.
    pub engine: &'static str,
    /// The host-side confinement around the VMM process.
    pub enclosure: &'static str,
    /// What boots inside the VM.
    pub guest: &'static str,
    /// The guest operating system, if any. `None` for the Axon kernel.
    pub guest_os: Option<&'static str>,
    pub arch: &'static str,
    /// Whether the VMM runs under Firecracker's `jailer`.
    pub jailer: bool,
    /// Whether the guest is Linux. Never true for this backend.
    pub linux_guest: bool,
    /// Whether this combination has been physically QUALIFIED (host boundary,
    /// egress denial, crash cleanup … — B263). Nothing here sets it.
    pub qualified_protected: bool,
}

/// The one backend this crate can launch today.
pub const BACKEND_PROFILE: BackendProfile = BackendProfile {
    id: "axon-metal-fc-nojailer",
    engine: "firecracker",
    enclosure: "none: firecracker spawned directly by axon-vm (no jailer chroot/uid/gid/cgroup); memory cap via balloon only",
    guest: "axon-guest-kernel (custom bare-metal Axon kernel)",
    guest_os: None,
    arch: "x86_64",
    jailer: false,
    linux_guest: false,
    qualified_protected: false,
};

impl BackendProfile {
    /// Can this backend satisfy a request that requires a protected Linux
    /// microVM? For every profile this crate ships the answer is no.
    pub fn satisfies_protected_linux_microvm(&self) -> bool {
        self.linux_guest && self.jailer && self.qualified_protected
    }
}

impl RunResult {
    /// `ok` describes the GUEST, not the launcher: only a definite clean exit 0
    /// is ok (P7-KRN-04). This is the mapping `axon-vm run` prints.
    pub fn ok(&self) -> bool {
        matches!(self.outcome, GuestOutcome::Exited(_)) && self.exit_code == 0
    }
}

/// Schema: axon-vm-mmds/1 — written to MMDS before VM boot.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct MmdsPayload {
    pub schema: String,
    pub run_id: String,
    pub principal: Option<String>,
    /// The admitted effect grant (D-019). Not optional: a `null` grant is
    /// refused by [`crate::admit::admit`] and cannot be represented here. An
    /// EMPTY list is deny-all.
    pub allowed_effects: Vec<String>,
    pub budget_tokens: Option<u64>,
    pub source_hash: Option<String>,
    pub seccomp_bpf_b64: Option<String>,
}

// ── Firecracker orchestration ─────────────────────────────────────────────────

/// What the GUEST did — as distinct from whether the launcher successfully drove
/// the Firecracker API, which is all `Result::is_ok` on the launch ever told us
/// (P7-KRN-04). A run whose guest never reported anything is not a success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestOutcome {
    /// The guest signalled a policy violation on the serial console (`-VIOLATION8`).
    Violation,
    /// The guest signalled a panic (`-PANIC<n>`).
    Panic(i32),
    /// The guest announced a clean exit (`-EXIT<n>`), or Firecracker exited on its
    /// own and the guest made no distress signal.
    Exited(i32),
    /// The deadline passed with no guest signal and no Firecracker exit.
    Timeout,
}

impl GuestOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            GuestOutcome::Violation => "violation",
            GuestOutcome::Panic(_) => "panic",
            GuestOutcome::Exited(_) => "exited",
            GuestOutcome::Timeout => "timeout",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunResult {
    pub exit_code: i32,
    pub outcome: GuestOutcome,
}

/// Serial-console sentinels the guest kernel writes immediately before halting.
/// `axon-vm` had no parser for these at all: the guest correctly announced
/// "policy violation, exit 8" on COM1 and the host reported `ok:true` (P7-KRN-04).
pub fn parse_guest_sentinel(line: &str) -> Option<GuestOutcome> {
    // The guest prefixes with an ANSI erase-line; match on the tail.
    let l = line.trim_end();
    if l.ends_with("-VIOLATION8") {
        return Some(GuestOutcome::Violation);
    }
    if let Some(idx) = l.rfind("-PANIC") {
        if let Ok(code) = l[idx + "-PANIC".len()..].trim().parse::<i32>() {
            return Some(GuestOutcome::Panic(code));
        }
    }
    if let Some(idx) = l.rfind("-EXIT") {
        if let Ok(code) = l[idx + "-EXIT".len()..].trim().parse::<i32>() {
            return Some(GuestOutcome::Exited(code));
        }
    }
    None
}

/// Everything one Firecracker launch needs. This replaces the pre-B262 9-argument
/// `run_in_firecracker` signature (which carried a clippy `too_many_arguments`
/// allow). `principal_mem_mib` is the only field of the CLI's `Principal` the
/// launch path ever read, so the library takes just that rather than the
/// CLI-private registry type.
///
/// D-019: a launch REQUIRES an [`AdmittedLaunch`] — which only
/// [`crate::admit::admit`] can construct — and a [`FirecrackerBin`] resolved to
/// an absolute path. The kernel booted and the policy delivered are the ones
/// the admission attested and granted; there is no field to substitute either.
#[derive(Debug, Clone, Copy)]
pub struct LaunchSpec<'a> {
    pub admitted: &'a AdmittedLaunch,
    pub firecracker: &'a FirecrackerBin,
    pub program: &'a Path,
    pub initrd: &'a Path,
    pub mem_mib: u64,
    pub vcpus: u64,
    pub vsock_port: u32,
    pub socket_path: &'a Path,
    /// The principal's memory cap, if any. Enforced with a BALLOON, not a cgroup
    /// (there is no jailer) — see [`BACKEND_PROFILE`].
    pub principal_mem_mib: Option<u64>,
    /// How long to wait for Firecracker to create its API socket. Was read from
    /// `AXON_VM_SOCKET_TIMEOUT_SECS` inside the library; the CLI still honours
    /// that variable and passes the value here ([`DEFAULT_SOCKET_TIMEOUT`] if
    /// unset). A fixed 5s margin was found flaky under heavy host CPU
    /// contention (R30 acc_a1/acc_a4).
    pub socket_timeout: Duration,
}

/// The CLI's default for [`LaunchSpec::socket_timeout`].
pub const DEFAULT_SOCKET_TIMEOUT: Duration = Duration::from_secs(5);

/// The host-side vsock UDS for a launch whose API socket is `socket_path`.
///
/// Keyed on the API socket (unique per launch) rather than on the process id:
/// `/tmp/axon-vm-vsock-<pid>.sock` made two launches in one process share, and
/// delete, each other's socket (ACF-G22).
pub fn vsock_uds_path(socket_path: &Path) -> PathBuf {
    let mut s = socket_path.as_os_str().to_owned();
    s.push(".vsock");
    PathBuf::from(s)
}

/// Owns a spawned Firecracker and the socket files of its launch (ACF-G22).
///
/// Every `?` after the spawn used to return with the child still running and
/// both sockets on disk; cleanup existed only at the end of the success path.
/// Dropping the guard kills the child, REAPS it (a killed-but-unwaited child is
/// a zombie that still answers `kill(pid, 0)`), and removes both sockets. The
/// success path disarms it only after it has itself waited for the child.
struct LaunchGuard {
    child: Option<Child>,
    sockets: Vec<PathBuf>,
}

impl LaunchGuard {
    fn child(&mut self) -> &mut Child {
        self.child.as_mut().expect("child present until disarm")
    }

    /// The success path has reaped the child and removed the sockets itself.
    fn disarm(mut self) {
        self.child = None;
        self.sockets.clear();
    }
}

impl Drop for LaunchGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        for s in &self.sockets {
            let _ = fs::remove_file(s);
        }
    }
}

/// Launch Firecracker, configure the VM, run the program and report what the
/// GUEST did. Moved verbatim from `main.rs::run_in_firecracker` (B262); the only
/// change is the argument packaging above.
pub fn run_in_firecracker(spec: &LaunchSpec<'_>) -> Result<RunResult, Box<dyn std::error::Error>> {
    let LaunchSpec {
        admitted,
        firecracker,
        program,
        initrd,
        mem_mib,
        vcpus,
        vsock_port,
        socket_path,
        principal_mem_mib,
        socket_timeout,
    } = *spec;
    let kernel = admitted.kernel();
    let mmds = admitted.mmds();

    let vsock_host_uds = vsock_uds_path(socket_path);

    // Spawn Firecracker. From here on the guard owns the child and both socket
    // paths: any early return kills and reaps it and removes the sockets.
    let fc = Command::new(firecracker.path())
        .arg("--api-sock")
        .arg(socket_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut guard = LaunchGuard {
        child: Some(fc),
        sockets: vec![socket_path.to_path_buf(), vsock_host_uds.clone()],
    };
    let fc = guard.child();

    // Drain Firecracker's stdout/stderr (the guest serial console + FC logs) to our
    // stderr on background threads. Without this the piped buffers fill and the guest
    // BLOCKS — a deadlock, since `fc.wait()` can't return until FC exits and FC can't
    // make progress while its stdout pipe is full. Draining also surfaces the guest
    // boot log (set AXON_VM_QUIET=1 to suppress).
    //
    // The stdout drain also WATCHES for the guest's exit sentinels. The guest kernel
    // writes `-VIOLATION8` to COM1 and then attempts an ACPI S5 power-off — which
    // Firecracker does not implement, so the guest spins in `hlt` and the run would
    // otherwise be reported as a 124 timeout with `ok:true` (P7-KRN-04). Reading the
    // sentinel means the guest's own verdict decides the outcome, independent of
    // whether it manages to power the machine off.
    let quiet = env::var("AXON_VM_QUIET").map(|v| v == "1").unwrap_or(false);
    let signal: Arc<Mutex<Option<GuestOutcome>>> = Arc::new(Mutex::new(None));
    let mut drains = Vec::new();
    if let Some(out) = fc.stdout.take() {
        let sig = Arc::clone(&signal);
        drains.push(std::thread::spawn(move || {
            drain_to_stderr(out, "guest", quiet, Some(sig))
        }));
    }
    if let Some(err) = fc.stderr.take() {
        drains.push(std::thread::spawn(move || {
            drain_to_stderr(err, "fc", quiet, None)
        }));
    }

    // Wait for Firecracker to create its API socket (typically < 50ms). The
    // bound is `spec.socket_timeout` — see its doc for why it is tunable.
    let api = wait_for_socket(socket_path, socket_timeout)?;

    // Configure boot source.
    // The policy is embedded in the cmdline as base64-JSON so the guest kernel
    // can read it without a virtio-net driver (K2 cmdline-reader path).
    let boot_args = embed_policy_in_cmdline(
        "console=ttyS0 reboot=k panic=1 pci=off nomodules \
         init=/init -- /init /usr/bin/axon run /axon/program.ax",
        mmds,
    );
    fc_put(
        &api,
        "/boot-source",
        &serde_json::json!({
            "kernel_image_path": kernel.to_str().unwrap(),
            "boot_args": boot_args,
            "initrd_path": initrd.to_str().unwrap(),
        }),
    )?;

    // Configure machine.
    fc_put(
        &api,
        "/machine-config",
        &serde_json::json!({
            "vcpu_count": vcpus,
            "mem_size_mib": mem_mib,
        }),
    )?;

    // Configure vsock device so the guest can use host_await.
    // uds_path is the host-side Unix socket; the guest connects via CID 2.
    fc_put(
        &api,
        "/vsock",
        &serde_json::json!({
            "guest_cid": 3,
            "uds_path": vsock_host_uds.to_string_lossy(),
        }),
    )?;

    // MMDS is a SECONDARY policy channel and requires a network interface to bind to.
    // This launcher delivers the policy via the kernel cmdline (`axon.policy=<base64>`,
    // the K2 cmdline-reader path) and configures no NIC, so MMDS V2 config with an empty
    // `network_interfaces` is rejected (400) — correctly. Make it best-effort: try it for
    // hosts that do add a NIC, but never fail the run, since the cmdline already carries
    // the policy. (Was a hard `?` that aborted every run at /mmds/config.)
    if let Err(e) = fc_put(
        &api,
        "/mmds/config",
        &serde_json::json!({
            "version": "V2",
            "network_interfaces": [],
        }),
    ) {
        eprintln!("axon-vm: MMDS config skipped ({e}); policy is delivered via the kernel cmdline");
    } else {
        // Only write the payload if MMDS config succeeded.
        let mmds_content = serde_json::json!({ "latest": { "axon": mmds } });
        if let Err(e) = fc_put(&api, "/mmds", &mmds_content) {
            eprintln!("axon-vm: MMDS payload write skipped ({e})");
        }
    }

    // Apply cgroup limits via jailer-style resource controls (if principal has limits).
    // In production use, Firecracker would be launched via jailer with uid/gid isolation.
    // Here we set balloon memory limits instead (available without jailer).
    if let Some(p_mem_mib) = principal_mem_mib {
        if p_mem_mib < mem_mib {
            fc_put(
                &api,
                "/balloon",
                &serde_json::json!({
                    "amount_mib": mem_mib - p_mem_mib,
                    "deflate_on_oom": true,
                }),
            )?;
        }
    }

    // Start a vsock relay thread to bridge vsock ↔ host_await callbacks.
    // Uses EchoHandler by default; plug in a custom HostAwaitHandler to forward
    // requests to a real host process (e.g. a stdin/stdout bridge).
    // The listener is bound HERE, synchronously, so the socket file exists
    // before any later `?` can run the guard — a relay thread that bound it
    // after cleanup would leave it behind.
    let handler: Arc<dyn HostAwaitHandler> = Arc::new(EchoHandler);
    let listener = bind_vsock_uds(&vsock_host_uds);
    let _vsock_thread = std::thread::spawn(move || {
        if let Some(l) = listener {
            vsock_relay(l, vsock_port, handler);
        }
    });

    // Copy the .ax program into a tmpfs-backed guest path.
    // For real deployments this would be a read-only virtio-blk device.
    // We pass it via a read-only drive.
    let prog_abs = program.canonicalize()?;
    fc_put(
        &api,
        "/drives/program",
        &serde_json::json!({
            "drive_id": "program",
            "path_on_host": prog_abs.to_str().unwrap(),
            "is_root_device": false,
            "is_read_only": true,
        }),
    )?;

    // Start the VM.
    fc_put(
        &api,
        "/actions",
        &serde_json::json!({"action_type": "InstanceStart"}),
    )?;

    // Bounded wait: the guest should run the program and power off (`reboot=k panic=1`
    // turns a finished/paniced guest into a Firecracker exit). A guest that never powers
    // off must NOT hang the host — kill it after the deadline and report. Tunable via
    // AXON_VM_TIMEOUT_SECS (default 45).
    let timeout_secs: u64 = env::var("AXON_VM_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(45);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    // A guest that has announced its verdict on the serial console gets a short
    // grace period to power itself off, then is reaped. Its own verdict stands
    // either way — a guest that says "policy violation" and then fails to shut
    // down has still refused the operation, and reporting that as a timeout (or,
    // before this, as ok:true) inverts the security-relevant result.
    let sentinel_grace = Duration::from_secs(2);
    let mut sentinel_seen_at: Option<Instant> = None;
    let (exit_code, outcome) = loop {
        if let Some(status) = fc.try_wait()? {
            // Firecracker exited. A sentinel, if any, is the more specific answer.
            let sig = *signal.lock().unwrap();
            break match sig {
                Some(GuestOutcome::Violation) => (8, GuestOutcome::Violation),
                Some(GuestOutcome::Panic(c)) => (c, GuestOutcome::Panic(c)),
                Some(GuestOutcome::Exited(c)) => (c, GuestOutcome::Exited(c)),
                _ => {
                    let c = status.code().unwrap_or(1);
                    (c, GuestOutcome::Exited(c))
                }
            };
        }

        let sig = *signal.lock().unwrap();
        if let Some(o) = sig {
            let since = *sentinel_seen_at.get_or_insert_with(Instant::now);
            if since.elapsed() >= sentinel_grace {
                let _ = fc.kill();
                let _ = fc.wait();
                eprintln!(
                    "axon-vm: guest signalled {} but did not power off — reaped. \
                     (The guest's ACPI S5 write is a no-op under Firecracker; the \
                     guest verdict is authoritative.)",
                    o.as_str()
                );
                break match o {
                    GuestOutcome::Violation => (8, o),
                    GuestOutcome::Panic(c) => (c, o),
                    GuestOutcome::Exited(c) => (c, o),
                    other => (0, other),
                };
            }
        }

        if Instant::now() >= deadline {
            let _ = fc.kill();
            let _ = fc.wait();
            eprintln!(
                "axon-vm: guest did not power off within {timeout_secs}s — killed. \
                 See the guest log above; the guest image's init must run the program \
                 and then poweroff/reboot for the VM to exit."
            );
            break (124, GuestOutcome::Timeout);
        }
        std::thread::sleep(Duration::from_millis(100));
    };

    for d in drains {
        let _ = d.join();
    }

    // Clean up socket files. The child has been reaped above (try_wait saw it
    // exit, or kill+wait), so only now is the guard disarmed.
    let _ = fs::remove_file(socket_path);
    let _ = fs::remove_file(&vsock_host_uds);
    guard.disarm();

    Ok(RunResult { exit_code, outcome })
}

/// Read a single HTTP/1.1 response from a (keep-alive) stream without relying on the
/// connection closing: read until the header terminator `\r\n\r\n`, then read exactly
/// `Content-Length` more bytes if present. Firecracker replies `204 No Content` (no body)
/// to a successful PUT and keeps the socket open, so reading to EOF would deadlock.
fn read_http_response(stream: &mut UnixStream) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut resp = Vec::new();
    let mut buf = [0u8; 1024];
    let header_end = loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(resp); // connection closed before full headers
        }
        resp.extend_from_slice(&buf[..n]);
        if let Some(pos) = resp.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    // Parse Content-Length (case-insensitive) from the headers.
    let headers = String::from_utf8_lossy(&resp[..header_end]).to_ascii_lowercase();
    let content_len: usize = headers
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    // Read the remaining body bytes, if any.
    while resp.len() < header_end + content_len {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        resp.extend_from_slice(&buf[..n]);
    }
    Ok(resp)
}

/// Copy a child stream (Firecracker stdout = guest serial console, or stderr = FC log)
/// line-by-line to our stderr with a tag. Prevents the piped-buffer deadlock and surfaces
/// the guest boot log. `quiet` suppresses the echo but still drains.
/// When `signal` is supplied (the guest serial console), each line is also scanned
/// for a guest exit sentinel; the FIRST one seen wins and is recorded for the
/// launcher's wait loop.
fn drain_to_stderr<R: std::io::Read + Send + 'static>(
    r: R,
    tag: &'static str,
    quiet: bool,
    signal: Option<Arc<Mutex<Option<GuestOutcome>>>>,
) {
    use std::io::BufRead;
    let reader = std::io::BufReader::new(r);
    for line in reader.lines() {
        match line {
            Ok(l) => {
                if let (Some(sig), Some(outcome)) = (&signal, parse_guest_sentinel(&l)) {
                    let mut g = sig.lock().unwrap();
                    if g.is_none() {
                        *g = Some(outcome);
                    }
                }
                if !quiet {
                    eprintln!("[{tag}] {l}");
                }
            }
            Err(_) => break,
        }
    }
}

// ── Firecracker API client (raw HTTP/1.1 over Unix socket) ────────────────────

/// Represents a connection to the Firecracker API socket.
struct FcApi {
    socket_path: PathBuf,
}

fn wait_for_socket(path: &Path, timeout: Duration) -> Result<FcApi, Box<dyn std::error::Error>> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if path.exists() {
            return Ok(FcApi {
                socket_path: path.to_owned(),
            });
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Err(format!(
        "Firecracker socket not ready after {}s: {}",
        timeout.as_secs(),
        path.display()
    )
    .into())
}

/// Send an HTTP/1.1 JSON request (`PUT` or `PATCH`) to a Firecracker API socket.
fn fc_request(
    api: &FcApi,
    method: &str,
    path: &str,
    body: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let body_str = serde_json::to_string(body)?;
    let request = format!(
        "{method} {path} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Accept: */*\r\n\
         Connection: close\r\n\
         \r\n{body_str}",
        body_str.len()
    );

    let dbg = env::var("AXON_VM_DEBUG").map(|v| v == "1").unwrap_or(false);
    if dbg {
        eprintln!("[axon-vm] → {method} {path}");
    }
    let mut stream = UnixStream::connect(&api.socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(request.as_bytes())?;
    stream.flush()?;

    let resp = read_http_response(&mut stream)?;
    if dbg {
        eprintln!("[axon-vm] ← {path} ({} bytes)", resp.len());
    }
    let resp_str = String::from_utf8_lossy(&resp);

    let status_line = resp_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    if !(200..300).contains(&status_code) {
        return Err(
            format!("Firecracker API {method} {path} returned {status_line}\n{resp_str}").into(),
        );
    }

    Ok(())
}

/// PUT a JSON body to a Firecracker API endpoint.
fn fc_put(
    api: &FcApi,
    path: &str,
    body: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    fc_request(api, "PUT", path, body)
}

/// Pause a running Firecracker VM (`PATCH /vm`) and write a full memory + device
/// snapshot (`PUT /snapshot/create`) over its UNIX API socket.
pub fn create_snapshot_via_socket(
    socket_path: &Path,
    vmstate_path: &Path,
    mem_file_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let api = FcApi {
        socket_path: socket_path.to_owned(),
    };
    fc_request(&api, "PATCH", "/vm", &serde_json::json!({"state": "Paused"}))?;
    fc_put(
        &api,
        "/snapshot/create",
        &serde_json::json!({
            "snapshot_type": "Full",
            "snapshot_path": vmstate_path.display().to_string(),
            "mem_file_path": mem_file_path.display().to_string(),
        }),
    )
}

/// Restore and resume a pre-warmed Firecracker memory snapshot (`PUT /snapshot/load`
/// with diff-snapshots enabled) over its UNIX API socket for millisecond CoW forks.
pub fn restore_snapshot_via_socket(
    socket_path: &Path,
    vmstate_path: &Path,
    mem_file_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let api = FcApi {
        socket_path: socket_path.to_owned(),
    };
    fc_put(
        &api,
        "/snapshot/load",
        &serde_json::json!({
            "snapshot_path": vmstate_path.display().to_string(),
            "mem_backend": {
                "backend_type": "File",
                "backend_path": mem_file_path.display().to_string(),
            },
            "enable_diff_snapshots": true,
            "resume_vm": true,
        }),
    )
}

/// Receipt emitted after restoring a warm Firecracker microVM slot via [`WarmSnapshotPool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmSnapshotReceipt {
    pub slot_id: usize,
    pub task_id: String,
    pub restore_ms: f64,
    pub workspace_dir: PathBuf,
    pub cow_reflink_used: bool,
}

/// Summary report emitted by [`probe_warm_snapshot_pool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmPoolProbeReport {
    pub schema: String,
    pub ok: bool,
    pub mode: String,
    pub slots: usize,
    pub cow_reflink_all: bool,
    pub avg_restore_ms: f64,
    pub min_restore_ms: f64,
    pub max_restore_ms: f64,
    pub total_wall_ms: f64,
    pub receipts: Vec<WarmSnapshotReceipt>,
}

/// Live Warm Firecracker Snapshot Pool (`axon-vm`): manages pre-warmed snapshot
/// artifacts (`vm.state` + `vm.mem` + base workspace) and restores isolated CoW
/// microVM slots over UNIX sockets in milliseconds instead of cold-booting (~450ms).
#[derive(Debug, Clone)]
pub struct WarmSnapshotPool {
    pub vmstate_path: PathBuf,
    pub mem_file_path: PathBuf,
    pub base_workspace: Option<PathBuf>,
    pub work_root: PathBuf,
    next_slot: Arc<std::sync::atomic::AtomicUsize>,
}

impl WarmSnapshotPool {
    pub fn new(
        vmstate_path: PathBuf,
        mem_file_path: PathBuf,
        base_workspace: Option<PathBuf>,
        work_root: PathBuf,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !vmstate_path.is_file() {
            return Err(format!("warm snapshot vmstate missing: {}", vmstate_path.display()).into());
        }
        if !mem_file_path.is_file() {
            return Err(format!("warm snapshot mem_file missing: {}", mem_file_path.display()).into());
        }
        fs::create_dir_all(&work_root)?;
        Ok(Self {
            vmstate_path,
            mem_file_path,
            base_workspace,
            work_root,
            next_slot: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    /// Clone a fresh CoW workspace (`cp --reflink=auto -a`) when `base_workspace`
    /// is configured, then restore the warm Firecracker snapshot over `socket_path`
    /// and return a timed [`WarmSnapshotReceipt`].
    pub fn restore_warm_slot(
        &self,
        socket_path: &Path,
        task_id: &str,
    ) -> Result<WarmSnapshotReceipt, Box<dyn std::error::Error>> {
        let slot_id = self
            .next_slot
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let safe_task: String = task_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let ws_dir = self.work_root.join(format!("slot-{slot_id}-{safe_task}"));
        let mut cow_used = false;
        if let Some(ref base) = self.base_workspace {
            if base.exists() {
                let status = Command::new("cp")
                    .args(["--reflink=auto", "-a"])
                    .arg(base)
                    .arg(&ws_dir)
                    .status();
                if status.is_ok_and(|s| s.success()) {
                    cow_used = true;
                }
            }
        }
        if !ws_dir.exists() {
            fs::create_dir_all(&ws_dir)?;
        }

        let t0 = Instant::now();
        restore_snapshot_via_socket(socket_path, &self.vmstate_path, &self.mem_file_path)?;
        let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(WarmSnapshotReceipt {
            slot_id,
            task_id: task_id.to_string(),
            restore_ms,
            workspace_dir: ws_dir,
            cow_reflink_used: cow_used,
        })
    }
}

/// Probe [`WarmSnapshotPool`] end-to-end over a UNIX domain socket and return
/// measured CoW workspace + Firecracker snapshot-load latencies.
///
/// When `socket_path`, `vmstate_path`, and `mem_file_path` are all supplied,
/// restores run against that live Firecracker API socket (`mode = "live_socket"`).
/// Otherwise, sets up a self-contained UNIX socket server speaking Firecracker's
/// `PUT /snapshot/load` HTTP/1.1 endpoint and a real base workspace cloned via
/// `cp --reflink=auto -a` inside `work_root` (`mode = "self_contained_uds"`).
pub fn probe_warm_snapshot_pool(
    slots: usize,
    work_root: &Path,
    socket_path: Option<&Path>,
    vmstate_path: Option<&Path>,
    mem_file_path: Option<&Path>,
    base_workspace: Option<&Path>,
) -> Result<WarmPoolProbeReport, Box<dyn std::error::Error>> {
    if slots == 0 {
        return Err("warm-pool-probe requires --slots >= 1".into());
    }
    fs::create_dir_all(work_root)?;
    let t_total = Instant::now();

    let (mode, sock, pool, server_handle): (
        String,
        PathBuf,
        WarmSnapshotPool,
        Option<std::thread::JoinHandle<Result<(), String>>>,
    ) = match (socket_path, vmstate_path, mem_file_path) {
        (Some(sock), Some(vmstate), Some(mem)) => {
            let pool = WarmSnapshotPool::new(
                vmstate.to_path_buf(),
                mem.to_path_buf(),
                base_workspace.map(Path::to_path_buf),
                work_root.join("slots"),
            )?;
            ("live_socket".to_string(), sock.to_path_buf(), pool, None)
        }
        (None, None, None) => {
            use std::os::unix::net::UnixListener;

            let vmstate = work_root.join("probe.vmstate");
            let mem = work_root.join("probe.mem");
            let base_ws = match base_workspace {
                Some(p) => p.to_path_buf(),
                None => {
                    let p = work_root.join("base_workspace");
                    fs::create_dir_all(&p)?;
                    fs::write(p.join("warm_probe_marker.txt"), b"axon-warm-pool-cow-v1\n")?;
                    p
                }
            };
            fs::write(&vmstate, b"AXON_WARM_VMSTATE_PROBE")?;
            fs::write(&mem, vec![0u8; 4096])?;

            let sock = work_root.join("fc-warm-probe.sock");
            let _ = fs::remove_file(&sock);
            let listener = UnixListener::bind(&sock)?;
            let handle = std::thread::spawn(move || -> Result<(), String> {
                for _ in 0..slots {
                    let (mut stream, _) = listener
                        .accept()
                        .map_err(|e| format!("accept failed: {e}"))?;
                    let mut buf = [0u8; 4096];
                    let n = stream
                        .read(&mut buf)
                        .map_err(|e| format!("read failed: {e}"))?;
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if !req.starts_with("PUT /snapshot/load HTTP/1.1")
                        || !req.contains("\"enable_diff_snapshots\":true")
                        || !req.contains("\"resume_vm\":true")
                    {
                        let _ = stream.write_all(
                            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n",
                        );
                        return Err(format!("unexpected snapshot request: {req}"));
                    }
                    stream
                        .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                        .map_err(|e| format!("write failed: {e}"))?;
                }
                Ok(())
            });

            let pool = WarmSnapshotPool::new(
                vmstate,
                mem,
                Some(base_ws),
                work_root.join("slots"),
            )?;
            (
                "self_contained_uds".to_string(),
                sock,
                pool,
                Some(handle),
            )
        }
        _ => {
            return Err(
                "warm-pool-probe requires either all three of --socket/--vmstate/--mem-file or none"
                    .into(),
            );
        }
    };

    let mut receipts = Vec::with_capacity(slots);
    for i in 0..slots {
        let receipt = pool.restore_warm_slot(&sock, &format!("probe-{i}"))?;
        if mode == "self_contained_uds"
            && base_workspace.is_none()
            && !receipt.workspace_dir.join("warm_probe_marker.txt").is_file()
        {
            return Err(format!(
                "warm slot {} missing CoW marker file in {}",
                receipt.slot_id,
                receipt.workspace_dir.display()
            )
            .into());
        }
        receipts.push(receipt);
    }

    if let Some(handle) = server_handle {
        let _ = fs::remove_file(&sock);
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => return Err("warm-pool-probe UDS server thread panicked".into()),
        }
    }

    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let sum_ms: f64 = receipts.iter().map(|r| r.restore_ms).sum();
    let min_restore_ms = receipts
        .iter()
        .map(|r| r.restore_ms)
        .fold(f64::INFINITY, f64::min);
    let max_restore_ms = receipts
        .iter()
        .map(|r| r.restore_ms)
        .fold(0.0_f64, f64::max);
    let cow_reflink_all = receipts.iter().all(|r| r.cow_reflink_used);

    Ok(WarmPoolProbeReport {
        schema: "axon-vm-warm-pool-probe/1".to_string(),
        ok: true,
        mode,
        slots,
        cow_reflink_all,
        avg_restore_ms: sum_ms / (slots as f64),
        min_restore_ms,
        max_restore_ms,
        total_wall_ms,
        receipts,
    })
}

// ── HostAwaitHandler trait ────────────────────────────────────────────────────

/// Trait for handling `host_await` requests forwarded from guest Axon programs
/// over vsock.
///
/// Implement this trait to plug in a custom relay. For example, a stdio relay
/// would forward each request to the host process's stdin and return the reply
/// from stdout — the same mechanism as `run_suspendable_stdio` uses on the
/// plain interpreter path. By default `EchoHandler` is wired in, which echoes
/// each request back unchanged (useful for smoke-testing the vsock plumbing
/// and as a starting point for custom handlers).
///
/// # `--host-await-echo` note
///
/// The default `EchoHandler` is the equivalent of running axon-vm with a
/// hypothetical `--host-await-echo` flag: every `host_await` call in the
/// guest receives its own request payload as the reply. To replace it, wrap
/// your handler in `Arc::new(...)` and pass it to `vsock_relay` directly.
pub trait HostAwaitHandler: Send + Sync {
    /// Process a UTF-8 request payload received from the guest.
    ///
    /// Return `Some(reply)` to send the reply string back, or `None` to write
    /// a zero-length frame (the EOF sentinel that signals the guest the
    /// connection is closing).
    fn handle(&self, request: &str) -> Option<String>;
}

/// Default handler: echoes the request back as the reply, unchanged.
///
/// Useful for smoke-testing the vsock plumbing without a real `host_await`
/// implementation. Replace with a handler that forwards to your host process
/// when interactive behavior is required.
pub struct EchoHandler;

impl HostAwaitHandler for EchoHandler {
    fn handle(&self, request: &str) -> Option<String> {
        Some(request.to_string())
    }
}

// ── vsock relay ───────────────────────────────────────────────────────────────

/// vsock relay: listens on the host-side UDS path that Firecracker maps as
/// CID 2 (host). For each guest connection on `vsock_port`, reads a
/// length-prefixed request, calls `handler`, and writes back a
/// length-prefixed reply.
///
/// # Protocol
///
/// Each frame is: 4-byte little-endian u32 length, followed by `length` bytes
/// of UTF-8 payload. A reply frame with length=0 is the EOF sentinel
/// (returned when `handler.handle` returns `None`).
///
/// # Concurrency
///
/// Each accepted connection is dispatched to a new thread so concurrent guest
/// `host_await` calls do not block one another.
fn bind_vsock_uds(uds_path: &Path) -> Option<std::os::unix::net::UnixListener> {
    // Firecracker requires the UDS path to not exist yet.
    let _ = fs::remove_file(uds_path);
    match std::os::unix::net::UnixListener::bind(uds_path) {
        Ok(l) => Some(l),
        Err(e) => {
            eprintln!("axon-vm: vsock relay bind failed: {e}");
            None
        }
    }
}

fn vsock_relay(
    listener: std::os::unix::net::UnixListener,
    _vsock_port: u32,
    handler: Arc<dyn HostAwaitHandler>,
) {
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                let handler = Arc::clone(&handler);
                std::thread::spawn(move || {
                    // Read 4-byte LE length + payload.
                    let mut lbuf = [0u8; 4];
                    if s.read_exact(&mut lbuf).is_err() {
                        return;
                    }
                    let len = u32::from_le_bytes(lbuf) as usize;
                    let mut buf = vec![0u8; len];
                    if s.read_exact(&mut buf).is_err() {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf);

                    // Dispatch to the handler and write back the reply.
                    match handler.handle(&req) {
                        Some(reply) => {
                            let rlen = (reply.len() as u32).to_le_bytes();
                            let _ = s.write_all(&rlen);
                            let _ = s.write_all(reply.as_bytes());
                        }
                        None => {
                            // EOF sentinel: length=0, no payload.
                            let _ = s.write_all(&0u32.to_le_bytes());
                        }
                    }
                });
            }
            Err(_) => break,
        }
    }
}

// ── Helper: find Firecracker binary ──────────────────────────────────────────

/// A Firecracker binary resolved to an ABSOLUTE path (D-019).
///
/// The old `which_firecracker` accepted a bare relative `firecracker` if a file
/// of that name sat in the current directory, and otherwise whatever `which`
/// printed — so the VMM that ran depended on the caller's cwd. The field is
/// private: a `FirecrackerBin` can only come from [`FirecrackerBin::resolve`] or
/// [`FirecrackerBin::at`], both of which refuse a relative path.
#[derive(Debug, Clone)]
pub struct FirecrackerBin(PathBuf);

impl FirecrackerBin {
    /// Look in the fixed install locations, then in the ABSOLUTE entries of
    /// `PATH` (relative `PATH` entries are skipped — they resolve against cwd).
    pub fn resolve() -> Result<Self, Box<dyn std::error::Error>> {
        let mut candidates = vec![
            PathBuf::from("/usr/local/bin/firecracker"),
            PathBuf::from("/opt/firecracker/firecracker"),
        ];
        if let Some(path) = env::var_os("PATH") {
            for dir in env::split_paths(&path) {
                if dir.is_absolute() {
                    candidates.push(dir.join("firecracker"));
                }
            }
        }
        for c in candidates {
            if let Ok(fc) = Self::at(&c) {
                return Ok(fc);
            }
        }
        Err("firecracker not found in PATH or /usr/local/bin; install from github.com/firecracker-microvm/firecracker".into())
    }

    /// Use exactly this binary. It must be an absolute path to a regular file.
    pub fn at(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        if !path.is_absolute() {
            return Err(
                format!("firecracker path must be absolute, got {}", path.display()).into(),
            );
        }
        if !path.is_file() {
            return Err(format!("firecracker not a regular file: {}", path.display()).into());
        }
        Ok(FirecrackerBin(path.to_path_buf()))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

// ── Policy-in-cmdline embedding ───────────────────────────────────────────────

/// Append `axon.policy=<base64-json>` to `base_cmdline` so the guest kernel can
/// read the boot policy from the Linux cmdline without a virtio-net driver.
pub fn embed_policy_in_cmdline(base_cmdline: &str, mmds: &MmdsPayload) -> String {
    let json = serde_json::to_string(mmds).unwrap_or_default();
    let b64 = base64::engine::general_purpose::STANDARD.encode(json.as_bytes());
    format!("{base_cmdline} axon.policy={b64}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D-019: a bare or relative `firecracker` resolved against the caller's cwd,
    /// so which VMM ran depended on where you stood. Refused now.
    #[test]
    fn firecracker_bin_refuses_a_relative_path() {
        let dir = tempfile::tempdir().unwrap();
        let stub = dir.path().join("firecracker");
        fs::write(&stub, "#!/bin/sh\n").unwrap();
        assert!(FirecrackerBin::at(&stub).is_ok(), "absolute file accepted");
        assert!(FirecrackerBin::at(Path::new("firecracker")).is_err());
        assert!(FirecrackerBin::at(Path::new("./firecracker")).is_err());
        // A relative path that DOES name an existing file (cargo runs tests from
        // the crate dir) is still refused: existence is not the point, cwd is.
        assert!(Path::new("src/lib.rs").is_file());
        assert!(FirecrackerBin::at(Path::new("src/lib.rs")).is_err());
        assert!(
            FirecrackerBin::at(dir.path()).is_err(),
            "a directory is not a binary"
        );
        if let Ok(fc) = FirecrackerBin::resolve() {
            assert!(fc.path().is_absolute());
        }
    }

    #[test]
    fn snapshot_create_and_restore_talk_http_over_unix_socket() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("fc.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_srv = Arc::clone(&seen);

        let srv = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                seen_srv.lock().unwrap().push(req);
                stream
                    .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                    .unwrap();
            }
        });

        let vmstate = dir.path().join("vm.state");
        let mem = dir.path().join("vm.mem");
        create_snapshot_via_socket(&sock, &vmstate, &mem).unwrap();
        restore_snapshot_via_socket(&sock, &vmstate, &mem).unwrap();
        srv.join().unwrap();

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert!(reqs[0].starts_with("PATCH /vm HTTP/1.1"));
        assert!(reqs[1].starts_with("PUT /snapshot/create HTTP/1.1"));
        assert!(reqs[2].starts_with("PUT /snapshot/load HTTP/1.1"));
        assert!(reqs[2].contains("\"resume_vm\":true"));
    }

    #[test]
    fn warm_snapshot_pool_restores_multiple_slots_in_milliseconds() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let vmstate = dir.path().join("base.vmstate");
        let mem = dir.path().join("base.mem");
        let base_ws = dir.path().join("base_ws");
        fs::write(&vmstate, b"vmstate").unwrap();
        fs::write(&mem, b"mem").unwrap();
        fs::create_dir_all(&base_ws).unwrap();
        fs::write(base_ws.join("marker.txt"), b"hello-cow").unwrap();

        let sock = dir.path().join("fc-pool.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let srv = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).unwrap();
                stream
                    .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                    .unwrap();
            }
        });

        let pool = WarmSnapshotPool::new(
            vmstate,
            mem,
            Some(base_ws),
            dir.path().join("slots"),
        )
        .unwrap();

        for i in 0..4 {
            let r = pool
                .restore_warm_slot(&sock, &format!("task-{i}"))
                .unwrap();
            assert_eq!(r.slot_id, i);
            assert!(r.cow_reflink_used);
            assert!(r.workspace_dir.join("marker.txt").is_file());
            assert!(r.restore_ms < 500.0);
        }
        srv.join().unwrap();
    }
}
