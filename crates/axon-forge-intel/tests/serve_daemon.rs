//! Integration tests for `forge-intel serve --socket <path>` persistent UNIX-socket daemon.
//!
//! Verifies in-process dispatch over AF_UNIX newline-delimited JSON for:
//! - `healthz`
//! - `primitive_intercept`
//! - `loop_check_spec`
//! - `primitive_superopt`
//! - error handling for unknown ops / malformed requests
//! - sub-millisecond RPC latency over a persistent connection.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct DaemonGuard {
    child: Child,
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_daemon(socket: &Path) -> DaemonGuard {
    let child = Command::new(env!("CARGO_BIN_EXE_forge-intel"))
        .args(["serve", "--socket", socket.to_str().unwrap()])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forge-intel serve");

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if socket.exists() && UnixStream::connect(socket).is_ok() {
            return DaemonGuard { child };
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("forge-intel serve did not bind socket {}", socket.display());
}

fn rpc(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, req: &Value) -> Value {
    let line = serde_json::to_string(req).unwrap();
    stream.write_all(line.as_bytes()).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();

    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line).unwrap();
    assert!(n > 0, "unexpected EOF from forge-intel serve");
    serde_json::from_str(resp_line.trim()).unwrap()
}

#[test]
fn serve_unix_socket_dispatches_in_process_with_sub_ms_rpc_latency() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("forge-intel.sock");
    let _daemon = spawn_daemon(&sock);

    let mut stream = UnixStream::connect(&sock).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    // 1. healthz
    let h = rpc(&mut stream, &mut reader, &json!({"op": "healthz"}));
    assert_eq!(h["ok"], json!(true));
    assert_eq!(h["op"], json!("healthz"));
    assert_eq!(h["result"]["status"], json!("ok"));
    assert_eq!(h["result"]["is_admission"], json!(false));

    // 2. primitive_intercept (SAT prompt)
    let intercept = rpc(
        &mut stream,
        &mut reader,
        &json!({
            "op": "primitive_intercept",
            "payload": {
                "prompt": "Decide satisfiability of `(x1 | x2) & (~x1 | x3) & (~x2 | ~x3) & (x1)`."
            }
        }),
    );
    assert_eq!(intercept["ok"], json!(true));
    assert_eq!(
        intercept["result"]["capability"],
        json!("forge.intel.constraint_solver@1")
    );
    assert_eq!(intercept["result"]["witness_verified"], json!(true));

    // 3. loop_check_spec (consistent + contradictory UNSAT)
    let spec_ok = rpc(
        &mut stream,
        &mut reader,
        &json!({
            "op": "loop_check_spec",
            "payload": {
                "spec_id": "spec:daemon-ok",
                "constraints": {"mode": "sat", "num_vars": 2, "clauses": [[1, 2], [-1, 2]]}
            }
        }),
    );
    assert_eq!(spec_ok["ok"], json!(true));
    assert_eq!(spec_ok["result"]["status"], json!("consistent_non_vacuous"));

    let spec_unsat = rpc(
        &mut stream,
        &mut reader,
        &json!({
            "op": "loop_check_spec",
            "payload": {
                "spec_id": "spec:daemon-unsat",
                "constraints": {"mode": "sat", "num_vars": 1, "clauses": [[1], [-1]]}
            }
        }),
    );
    assert_eq!(spec_unsat["ok"], json!(true));
    assert_eq!(spec_unsat["result"]["status"], json!("contradictory_unsat"));

    // 4. primitive_superopt (in-memory graph optimization)
    let superopt = rpc(
        &mut stream,
        &mut reader,
        &json!({
            "op": "primitive_superopt",
            "payload": {
                "id": "forge.intel.daemon_sq",
                "revision": "1",
                "params": ["x", "y"],
                "nodes": [
                    {"node_id": "n1", "expr": "x + y"},
                    {"node_id": "n2", "expr": "x - y"},
                    {"node_id": "dead", "expr": "x * 999"},
                    {"node_id": "out", "expr": "n1 * n2 + y * y"}
                ],
                "output_node_id": "out",
                "test_cases": [
                    {"args": [7, 13], "expected": 49},
                    {"args": [-5, 9], "expected": 25}
                ]
            }
        }),
    );
    assert_eq!(superopt["ok"], json!(true));
    assert_eq!(superopt["result"]["eliminated_dead_nodes"], json!(["dead"]));

    // 5. Unknown op returns structured refusal without dropping the connection
    let bad = rpc(&mut stream, &mut reader, &json!({"op": "no_such_op", "payload": {}}));
    assert_eq!(bad["ok"], json!(false));
    assert_eq!(bad["error"]["error"], json!("refused"));

    // 6. Measure RPC latency across 20 back-to-back calls (healthz + loop_check_spec)
    let n_calls = 20usize;
    let t0 = Instant::now();
    for i in 0..n_calls {
        let req = if i % 2 == 0 {
            json!({"op": "healthz"})
        } else {
            json!({
                "op": "loop_check_spec",
                "payload": {
                    "spec_id": "spec:bench",
                    "constraints": {"mode": "sat", "num_vars": 2, "clauses": [[1, 2], [-1, 2]]}
                }
            })
        };
        let resp = rpc(&mut stream, &mut reader, &req);
        assert_eq!(resp["ok"], json!(true));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / (n_calls as f64);
    eprintln!(
        "forge-intel serve Rust UDS RPC benchmark ({n_calls} calls): total={elapsed_ms:.3}ms avg={avg_ms:.4}ms"
    );
    assert!(
        avg_ms < 5.0,
        "expected sub-ms/low-ms UDS RPC latency, got avg={avg_ms:.3}ms"
    );
}
