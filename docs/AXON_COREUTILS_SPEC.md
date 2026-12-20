# Axon OS Coreutils Specification (`AXON_COREUTILS_SPEC` v0.1)

> **Status:** Active Engineering Specification (Option A + D: Tiered Full-Catalog Pure-`.ax` Fleet + Unified `axon-box` Multicall + Zero-Spawn `axond cu.*` RPCs)  
> **Scope:** Complete ~140-utility UNIX/Linux coreutils + essential agent CLI catalog (`~106` GNU Coreutils + `~34` POSIX/Agent essentials)  
> **Companion Specs:** [AXON_OS_AI_RSI_SPEC.md](AXON_OS_AI_RSI_SPEC.md) · [axon-for-llms.md](../spec/axon-for-llms.md)

---

## 1. Mission & Design Philosophy

Classic UNIX coreutils (1970s POSIX / GNU `coreutils`) were designed exclusively for human TTY pipelines backed by dynamically linked `libc` and unstructured text scraping. For an AI-native, RSI-capable operating system (**Axon OS**), that design introduces four structural bottlenecks:

1. **Process-spawn & dynamic-linker tax:** Spawning dynamically linked GNU binaries costs `~1.0–1.5 ms` and maps `> 10 MB` of binary + `glibc` pages. Our verified zero-glibc `.ax` `axon_cat` (`568 B`) executes `6.5×–13.6×` faster and is `20,787×` smaller.
2. **Unstructured text scraping:** AI agents waste tokens and introduce brittle parsing bugs scraping human-formatted `ls -la`, `wc`, `stat`, `df -h`, and `ps` tables.
3. **Irreversible mutations & unbounded output:** `rm`, `mv`, `cp`, `chmod`, and `patch` mutate host state with no undo, while `cat`/`find`/`grep` can flood an agent's context window with gigabytes of untrusted output.
4. **Unverified C memory safety & opaque performance:** Legacy C coreutils lack formal contracts (`requires`/`ensures`), panic/OOB guarantees, or proof-carrying self-optimization.

**Axon Coreutils** eliminates all four bottlenecks while preserving **100% drop-in human POSIX ergonomics**:

| Pillar | Guarantee |
|---|---|
| **Dual-Mode Output** | **Default:** exact byte-for-byte POSIX stdout parity (`WrongAcc == 0` vs GNU) for human muscle memory and existing shell scripts. **`--json`:** deterministic typed `axon.cu.<tool>/1` JSON records for AI/agent consumers. |
| **Tri-Form Compilation (Option A + D)** | Every Tier-1 utility compiles from one verified `.ax` source into: **(1)** standalone `< 4 KB` zero-glibc static ELF64, **(2)** unified `< 64 KB` multicall **`axon-box`** (BusyBox-style symlinks for Firecracker KVM initrds), and **(3)** zero-spawn **`axond` `cu.*` RPC** (`~10 µs` agent tool latency vs `~1 ms` `fork+exec`). |
| **World-Safe & Taint-Aware** | Destructive utilities (`rm`, `mv`, `cp`, `chmod`, `chown`, `dd`, `patch`, `truncate`) integrate with `axond` speculative Worlds (`--world-dry-run` / automatic pre-mutation snapshot with `< 1 ms` rollback). External/untrusted reads propagate `TaintClass::UntrustedExternal`. |
| **Bounded Context Safety** | All read/search utilities honor `--max-bytes <N>` and `--max-lines <N>` with explicit `truncated: true` metadata in `--json` mode so agents never OOM context windows. |
| **Formally Verified & RSI-Ready** | Every `.ax` utility carries `@[verified]` + `@[never_panics]` (discharged statically via `axon check --diag-json`), zero `glibc`, zero `LLVM`, and hot streaming utilities carry `@[abba]` for autonomous `rsi.optimize_axon` Morning Diff Cards. |

---

## 2. Universal CLI & Agent Wire Contract (`axon.cu.<tool>/1`)

### 2.1 Common Global Flags (Tier 1 & Tier 2)

Every Axon coreutil preserves standard short POSIX flags (e.g. `-n`, `-l`, `-w`, `-c`, `-F`, `-r`, `-f`) and adds uniform long flags that never collide with POSIX:

| Flag | Behavior |
|---|---|
| `--json` | Emit a single deterministic JSON object (`schema: "axon.cu.<tool>/1"`) on stdout instead of human text. |
| `--max-bytes <N>` | Hard cap on output bytes emitted (exits `0`, sets `"truncated": true` in `--json`). |
| `--max-lines <N>` | Hard cap on output lines emitted (sets `"truncated": true` in `--json`). |
| `--world-dry-run` | Execute mutation against an ephemeral `axond` World, emit Merkle diff + file change list, and roll back cleanly (`0` host mutation). |
| `--taint <clean\|untrusted>` | Stamp provenance class on output envelope when invoked from `axon-sh`, `axon-browser`, or Firecracker KVM sandboxes. |
| `--axon-version` | Print tool name, ELF size, `ir_sha256`, and verification status (`@[verified]`). |

### 2.2 Canonical JSON Envelope Schema (`axon.cu.<tool>/1`)

```json
{
  "schema": "axon.cu.wc/1",
  "ok": true,
  "taint": "clean",
  "truncated": false,
  "elapsed_us": 142,
  "result": {
    "lines": 12,
    "words": 48,
    "bytes": 241
  }
}
```

### 2.3 Zero-Spawn `axond` RPC Surface (`cu.*`)

When AI agents or `axon-sh` call Tier-1 operations over `axond`'s authenticated `AF_UNIX` socket (`axon.os.rpc/1`), `axond` can execute verified in-process / pooled coreutils without spawning a POSIX subprocess:

- `cu.read_slice` (`cat` / `head` / `tail` with byte/line ranges & `--max-bytes`)
- `cu.wc` (`lines`, `words`, `bytes`, `sha256`)
- `cu.grep` (fixed-string & glob/regex search with line numbers + byte offsets)
- `cu.stat` / `cu.ls` / `cu.find` (structured directory/metadata entries with Merkle hashes)
- `cu.hash` (`cksum` FNV-1a + `sha256sum`)
- `cu.diff` / `cu.patch` (unified diff + World-transactional patch application)
- `cu.mutate` (`cp`, `mv`, `rm`, `mkdir`, `chmod`, `ln` — atomic inside active World with instant rollback)

Target latency: **`< 50 µs`** over `AF_UNIX` (vs `~1,000 µs` subprocess spawn).

---

## 3. Complete 3-Tier Catalog (~140 UNIX / Linux Utilities)

### 3.1 Tier 1 — Top 30 High-Frequency AI / Human / RSI Utilities (Pure `.ax`, Native + `axon-box` + `cu.*` RPC)

These 30 utilities account for **>95%** of all human terminal commands and AI agent tool calls.

| # | Utility | Status | Binary Target | POSIX Core Surface | AI / RSI Enhancement (`--json` / World) |
|---|---|---|---|---|---|
| 1 | **`cat`** (`axon_cat`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1 KB` | stdin + multi-file `argv[1..]` | `--max-bytes`, SHA-256 stream digest |
| 2 | **`wc`** (`axon_wc`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1.5 KB` | `-l`, `-w`, `-c` (stdin + files) | `{lines, words, bytes, files[]}` |
| 3 | **`head`** (`axon_head`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1 KB` | `-n N`, `-c N` (stdin + files) | `{lines_emitted, truncated}` |
| 4 | **`nl`** (`axon_nl`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 2.1 KB` | `-ba -w1 -s '\t'` line numbering | `{line_count}` |
| 5 | **`tee`** (`axon_tee`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1 KB` | duplicate stdin to stdout + stderr/files | `--world-dry-run` for file targets |
| 6 | **`tr`** (`axon_tr_upper` → `axon_tr`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1.5 KB` | ASCII translate / `-d` delete / `-s` squeeze | streaming byte-table transform |
| 7 | **`cksum`** (`axon_cksum`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1 KB` | 63-bit FNV-1a / CRC32 + byte count | `{hash, bytes}` |
| 8 | **`uniq`** (`axon_uniq_count` → `axon_uniq`) | **Built & Verified (WrongAcc == 0)** (Waves F2/G3b-1/G3b-2) | `< 1.5 KB` | consecutive dedup, `-c` count, `-d`, `-u` | `{unique_lines, total_lines}` |
| 9 | **`echo`** (`axon_echo`) | **Built & Verified (WrongAcc == 0)** | `< 1 KB` | `argv[1..]` + `-n` no newline | exact POSIX parity |
| 10 | **`grep`** (`axon_grep`) | **Built & Verified (WrongAcc == 0)** | `< 2.5 KB` | `-F`, `-c`, `-n`, `-v`, `-i`, `-q` | `{matches, lines: [{line, col, text}]}` |
| 11 | **`tail`** | **Built & Verified (WrongAcc == 0)** | `< 2 KB` | `-n N`, `-c N`, `-f` follow | ring-buffered bounded slice |
| 12 | **`true` / `false`** | **Built & Verified (WrongAcc == 0)** | `< 512 B` | exit `0` / exit `1` | zero-overhead sentinel binaries |
| 13 | **`yes`** | **Built & Verified (WrongAcc == 0)** | `< 512 B` | high-throughput repeated line | 4 KiB page-batched `SYS_write` |
| 14 | **`ls`** | **Built & Verified (WrongAcc == 0)** | `< 4 KB` | `-a`, `-l`, `-1`, `-R`, `-h` | `{entries: [{name, kind, size, mode, mtime}]}` |
| 15 | **`stat`** | **Built & Verified (WrongAcc == 0)** | `< 3 KB` | `statx` metadata + format | `{path, size, mode, uid, gid, ino, mtime_ns}` |
| 16 | **`cp`** | **Built & Verified (WrongAcc == 0)** | `< 4 KB` | `-r`, `-p`, `-f`, `FICLONE` reflink fast-path | `--world-dry-run` + CoW reflink default |
| 17 | **`mv`** | **Built & Verified (WrongAcc == 0)** | `< 3 KB` | `renameat2` + cross-FS copy fallback | `--world-dry-run` + atomic rollback |
| 18 | **`rm`** | **Built & Verified (WrongAcc == 0)** | `< 3 KB` | `-r`, `-f`, `-d`, `--one-file-system` | World snapshot before destructive delete |
| 19 | **`mkdir`** | **Built & Verified (WrongAcc == 0)** | `< 2 KB` | `-p`, `-m MODE` | `--world-dry-run`, idempotent receipt |
| 20 | **`ln`** | **Built & Verified (WrongAcc == 0)** | `< 2 KB` | `-s`, `-f`, `-n` | symlink / hardlink creation receipt |
| 21 | **`chmod`** | **Built & Verified (WrongAcc == 0)** | `< 2.5 KB` | octal + symbolic (`+x`, `u+rw`) | World-auditable mode change |
| 22 | **`sha256sum`** | **Built & Verified (WrongAcc == 0)** | `< 4 KB` | SHA-256 + `-c` verify (`@[abba]` SIMD) | `{files: [{path, sha256, verified}]}` |
| 23 | **`sort`** | **Built & Verified (WrongAcc == 0)** | `< 6 KB` | `-r`, `-n`, `-u`, `-k`, `-t` | deterministic arena merge-sort |
| 24 | **`cut`** | **Built & Verified (WrongAcc == 0)** | `< 3 KB` | `-d`, `-f`, `-c`, `-b` | structured column extraction |
| 25 | **`find`** | **Built & Verified (WrongAcc == 0)** | `< 6 KB` | `-name`, `-type`, `-maxdepth`, `-size` | `{matches: [{path, kind, size}]}` + `--max-lines` |
| 26 | **`diff`** | **Built & Verified (WrongAcc == 0)** | `< 8 KB` | `-u` unified diff, `-q` brief | `{equal, hunks[], added, removed}` |
| 27 | **`patch`** | **Built & Verified (WrongAcc == 0)** | `< 8 KB` | `-pN`, `--dry-run`, `-R` reverse | atomic World apply + rollback on hunk fail |
| 28 | **`env`** | **Built & Verified (WrongAcc == 0)** | `< 2.5 KB` | `-i`, `-u VAR`, `K=V cmd` | secret-redacted `--json` env inspection |
| 29 | **`timeout`** | **Built & Verified (WrongAcc == 0)** | `< 3 KB` | `-s SIG`, `-k KILL` duration cmd | process-group kill (`killpg`) guaranteed |
| 30 | **`mktemp`** | **Built & Verified (WrongAcc == 0)** | `< 2 KB` | `-d`, `-p DIR`, `TEMPLATE` | `0600`/`0700` secure CSPRNG (`getrandom`) |

---

### 3.2 Tier 2 — Next 45 Standard POSIX / Workstation Utilities (Pure `.ax` Phase CU-3 & CU-4)

Compiled into `axon-box` (and standalone binaries on demand) once the syscall + bump-arena layer is complete:

- **Path & Filesystem (14):** `basename`, `dirname`, `realpath`, `readlink`, `pwd`, `touch`, `rmdir`, `truncate`, `dd`, `df`, `du`, `sync`, `chown`, `chgrp`, `mkfifo`, `mknod`, `install`, `link`, `unlink`
- **Identity & System Info (9):** `id`, `whoami`, `uname`, `nproc`, `arch`, `hostname`, `date`, `sleep`, `uptime`
- **Text & Data Processing (15):** `seq`, `shuf`, `printf`, `test` / `[`, `expr`, `split`, `paste`, `join`, `comm`, `fold`, `expand`, `unexpand`, `od`, `base64`, `base32`, `md5sum`, `b2sum`, `rev`, `tac`
- **Process, Shell & Archive Essentials (7):** `nohup`, `nice`, `kill`, `ps`, `xargs`, `sed` (core `s///g`, `d`, `p`), `tar` / `zstd` (streaming archive)

---

### 3.3 Tier 3 — Legacy / Niche ~35+ GNU Coreutils (Compat World / BusyBox Fallback)

Utilities rarely invoked by modern humans or AI agents—preserved for 100% Ubuntu script compatibility via transparent fallback to `os/compat/` (read-only Ubuntu Compat World / BusyBox) without bloating Axon's TCB:

- `ptx`, `tsort`, `pr`, `fmt`, `csplit`, `dir`, `vdir`, `dircolors`, `pinky`, `users`, `who`, `w`, `logname`, `groups`, `hostid`, `factor`, `sum`, `pathchk`, `runcon`, `chcon`, `stty`, `tty`, `stdbuf`, `numfmt`, `shred`, `chroot`, `cksum --sysv`, `basenc`, `cksum --blake2b`, `b2sum` legacy flags, `awk` full GNU extensions, `gzip`/`bzip2`/`xz` legacy compressors.

---

## 4. Required Zero-Glibc Linux x86-64 Syscall ABI in `axon-polyglot`

### 4.1 Already Implemented (Waves C1, D1, E1)

| Intrinsic | Linux x86-64 Syscall | Purpose |
|---|---|---|
| `sys_read_byte()` | `SYS_read` (`0`) on fd `0` | Streaming stdin byte read |
| `sys_write_byte(b)` | `SYS_write` (`1`) on fd `1` | Streaming stdout byte write |
| `sys_write_i64(v)` | `SYS_write` (`1`) | Stack-formatted signed decimal + `\n` |
| `sys_copy_fd(in, out)` | `SYS_read`/`SYS_write` (4 KiB stack buf) | High-throughput zero-alloc fd copy |
| `sys_write_fd(fd, b)` | `SYS_write` (`1`) | Write byte to arbitrary fd (`1`, `2`, file) |
| `sys_exit(code)` | `SYS_exit_group` (`231`) | Immediate clean exit |
| `sys_open_argv_ro(argv, i)` | `SYS_openat` (`257`, `AT_FDCWD`, `O_RDONLY`) | Open CLI path argument read-only |
| `sys_close(fd)` | `SYS_close` (`3`) | Close file descriptor |
| `sys_read_fd_byte(fd)` | `SYS_read` (`0`) | Read 1 byte from arbitrary fd |
| `sys_write_argv(fd, argv, i)` | `SYS_write` (`1`) | Write NUL-terminated `argv[i]` |
| `sys_argv_byte(argv, i, off)` | NUL-safe scan | Inspect CLI flags & patterns safely |
| `sys_write_str(fd, "...")` | Inline PIC `SYS_write` | Emit compile-time UTF-8 literals |

### 4.2 Next Syscall Batch (Unlocks Remaining Tier-1 & Tier-2 Utilities)

| Intrinsic | Linux x86-64 Syscall | Unlocks |
|---|---|---|
| `sys_open_argv_rw(argv, i, flags, mode)` | `SYS_openat` (`257`) | `cp`, `tee <file>`, `touch`, `truncate`, `patch` |
| `sys_unlink_argv(argv, i, flags)` | `SYS_unlinkat` (`263`) | `rm`, `rmdir` |
| `sys_rename_argv(argv, src_i, dst_i)` | `SYS_renameat2` (`316`) | `mv`, atomic installs |
| `sys_mkdir_argv(argv, i, mode)` | `SYS_mkdirat` (`258`) | `mkdir` |
| `sys_chmod_argv(argv, i, mode)` | `SYS_fchmodat` (`268`) | `chmod` |
| `sys_symlink_argv(argv, tgt_i, lnk_i)` | `SYS_symlinkat` (`266`) / `SYS_linkat` (`265`) | `ln` |
| `sys_statx_argv(argv, i, out_buf)` | `SYS_statx` (`332`) | `stat`, `ls -l`, `du`, `find`, `test -f/-d` |
| `sys_getdents64(fd, buf, len)` | `SYS_getdents64` (`217`) | `ls`, `find`, `rm -r`, `cp -r` |
| `sys_ioctl_ficlone(dst_fd, src_fd)` | `SYS_ioctl` (`16`, `FICLONE`) | Instant CoW `cp` on Btrfs/XFS |
| `sys_mmap_anon(len)` / `sys_munmap(p, len)` | `SYS_mmap` (`9`) / `SYS_munmap` (`11`) | `sort`, `diff`, `patch`, `tail`, `sha256sum` buffers |
| `sys_getrandom(buf, len)` | `SYS_getrandom` (`318`) | `mktemp`, `shuf` |
| `sys_clock_gettime(clk)` / `sys_nanosleep(ns)` | `SYS_clock_gettime` (`228`) / `SYS_nanosleep` (`35`) | `date`, `sleep`, `timeout`, `--json` `elapsed_us` |
| `sys_fork` / `sys_execve` / `sys_wait4` / `sys_kill` | `57` / `59` / `61` / `62` | `env`, `timeout`, `xargs`, `kill` |

---

## 5. Unified Multicall `axon-box` Architecture (Option D)

To achieve `< 100 KB` Firecracker KVM microVM initrds with full UNIX ergonomics:

1. Each Tier-1/2 utility exposes `pub fn util_<name>(argc: i64, argv: i64) -> i64` inside `os/coreutils/axon_<name>.ax`.
2. Standalone build compiles a 3-line wrapper `fn main(argc, argv) -> i64 { util_<name>(argc, argv) }` → `< 4 KB` ELF64.
3. Multicall build (`os/coreutils/axon_box.ax`) imports all Tier-1 modules via `mod` (Wave C1), hashes `basename(argv[0])` via compile-time FNV-1a, and dispatches in a single `match` statement → **one `< 64 KB` static zero-glibc binary** symlinked as `/bin/cat`, `/bin/wc`, `/bin/grep`, `/bin/ls`, etc.
4. `axond` exposes the same verified `.ax` functions over `AF_UNIX` as `cu.*` RPCs so AI agents invoke `cu.wc` / `cu.grep` / `cu.stat` in `~10 µs` with zero `fork+exec` overhead.

---

## 6. Hard Verification, Parity & RSI Acceptance Gates

Every utility promoted to Tier 1 or Tier 2 MUST pass all 6 mechanical gates:

1. **Static Verification:** `axon check --diag-json` passes with `0` contract counterexamples and `@[verified]` + `@[never_panics]` clean.
2. **Differential Parity (`WrongAcc == 0`):** Automated differential test suite (`os/tests/test_axon_coreutils_kvm.sh`) verifies byte-for-byte stdout, stderr, and exit-code parity against GNU reference across empty inputs, binary inputs, missing-trailing-newline inputs, and edge flags.
3. **Zero-Glibc & Size Budget:** `ldd` confirms `0` shared libraries (`not a dynamic executable` / static ELF64); standalone binary `< 4 KB` (Tier-1 streaming) or `< 16 KB` (complex tools like `sort`/`diff`/`find`).
4. **Cold-Start Speed:** Median spawn + execution time strictly faster than GNU equivalent (`>= 3×` speedup target on small/medium inputs).
5. **Firecracker KVM Bootability:** Verified inside a real hardware KVM initrd with zero `glibc` and zero `busybox`.
6. **JSON Schema & Context Bound Check:** `--json` validates against `axon.cu.<tool>/1` and honors `--max-bytes` / `--max-lines` without truncation corruption.

---

## 7. Phased Rollout Plan

| Phase | Deliverables | Exit Gate |
|---|---|---|
| **CU-0 (Done)** | First **10** verified `.ax` coreutils (`cat`, `wc`, `head`, `nl`, `tee`, `tr`, `cksum`, `uniq`, `echo`, `grep`) + `argc`/`argv`/file I/O syscalls + Firecracker KVM PID 1 | `10/10` `< 4 KB`, `WrongAcc == 0`, installed in `/usr/local/bin` |
| **CU-1 (Done)** | Add `open_rw`, `unlinkat`, `renameat2`, `mkdirat`, `fchmodat`, `symlinkat`, `statx`, `getdents64`, `FICLONE` syscalls → implement `ls`, `stat`, `cp`, `mv`, `rm`, `mkdir`, `ln`, `chmod`, `tail`, `true`, `false`, `yes` | `22/30` Tier-1 tools passing GNU parity + `--world-dry-run` |
| **CU-2 (Done)** | Add `mmap`/`munmap`, `getrandom`, `clock_gettime`, `fork`/`execve`/`wait4` → implement `sha256sum`, `sort`, `cut`, `find`, `diff`, `patch`, `env`, `timeout`, `mktemp` + `--json` across all 30 | **30/30 Tier-1 complete**, all `--json` schemas verified |
| **CU-3 (Done)** | Unified `< 64 KB` multicall `axon-box` binary + Firecracker KVM initrd swap (replacing BusyBox!) + zero-spawn `axond cu.*` RPCs (`< 50 µs` agent calls) | KVM warm pool runs pure-Axon userspace (`0` BusyBox, `0` glibc); 33 verified zero-glibc `.ax` ELF64 binaries (incl. `axon-box` + `sed`) and all 9 zero-spawn `axond cu.*` RPCs |
| **CU-4 (Tier-2 Expansion)** | Implement remaining 45 Tier-2 POSIX utilities in `.ax` + autonomous `@[abba]` `rsi.optimize_axon` tuning on `cat`/`grep`/`sha256sum`/`sort` | `75` pure-`.ax` utilities + Tier-3 Compat World fallback = **100% Ubuntu CLI parity** |
