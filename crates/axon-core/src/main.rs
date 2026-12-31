//! Axon language toolchain CLI.
//!
//! Subcommands:
//!   parse  — print AST as JSON
//!   check  — type-check and report errors
//!   build  — compile to a native binary
//!   run    — build + execute
//!   test   — run @[test]-tagged functions

#![recursion_limit = "2048"]

use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use axon_core::outcome;
use axon_core::parse_source;
use clap::{Parser, Subcommand};

/// A compiled Layer-3 RewriteSpec pass: AST → rewritten AST. Boxed so a spec
/// compiled from `--spec` outlives the match arm that built it (`axon improve
/// verify`). Aliased to keep the signature out of `clippy::type_complexity`.
type DslPass = Box<dyn Fn(&axon_core::ast::Program) -> axon_core::ast::Program>;

// ── CLI definition ────────────────────────────────────────────────────────────

/// Version string with build identity: `<semver> (<git-sha>)`, e.g.
/// `0.1.0 (02cd617)`. `AXON_GIT_SHA` is captured by build.rs (BUG_HUNT #30) and
/// is "unknown" when git isn't available at build time.
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("AXON_GIT_SHA"), ")");

#[derive(Parser)]
#[command(
    name = "axon",
    about = "The Axon language toolchain",
    version = VERSION,
    propagate_version = true,
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Parse a .ax file and print the AST as JSON.
    Parse {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,
    },

    /// Type-check a .ax file and report errors.
    ///
    /// Exit codes: 0 = no error (warnings and notes alone exit 0), 2 = at least one error.
    Check {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Emit errors as newline-delimited JSON to stderr (auto-detected when
        /// stderr is not a terminal).
        #[arg(long, help = "Emit errors as JSON")]
        json: bool,

        /// CI mode: every imported module MUST have a matching `axon.lock` entry.
        /// A missing entry is E1202 and a tampered hash is E1201 (both fatal).
        /// Without this flag (dev mode), a missing lock entry is only W1210.
        #[arg(long, help = "Require every import to match axon.lock (CI mode)")]
        locked: bool,

        /// Emit E1316 deprecation notices for `@[contained(...)]` annotations.
        /// Phase-4 `@[contained]` is superseded by the Phase-6 effect-row syntax
        /// `fn f() -> T | {IO, Net}`; this flag surfaces migration opportunities.
        #[arg(long, help = "Warn on deprecated @[contained] annotations (E1316)")]
        effects_strict: bool,

        /// R45 — hold `main` to a deny-all capability grant unless it declares
        /// one, so containment is a GRANT rather than an opt-in.
        ///
        /// Checks everything reachable from `main`, including imported helpers.
        /// LIMIT: functions dispatched by name at runtime (`sandbox_run`
        /// targets, and the `redteam_check` / `assert_deployable` deploy gates)
        /// are not statically reachable from `main` and are NOT covered unless
        /// they carry their own `@[contained]`. This is not total containment.
        #[arg(
            long,
            help = "Require an explicit @[contained] grant for I/O reachable from main (E1005). \
                    Does NOT cover functions dispatched by name at runtime."
        )]
        require_contained: bool,

        /// AX-36 — print each front-end phase's wall time and the total.
        ///
        /// One `time: <phase> <ms>` line per phase on stderr, after the
        /// diagnostics, in the order the phases ran (read, parse, imports,
        /// resolve, fill_captures, infer, checker, borrow, capabilities,
        /// effects, verify, lint, ...), then `time: total <ms>`. Phases do not
        /// nest, so they sum to the total less driver glue. With `--json` the
        /// same data is one `axon-time-passes/1` JSON object. Without the flag
        /// nothing is printed.
        #[arg(
            long,
            help = "Print per-phase timings to stderr (`time: <phase> <ms>`)"
        )]
        time_passes: bool,

        /// Emit the `axon.diag/1` static contract-discharge & FixHint JSON report.
        #[arg(long, help = "Emit the `axon.diag/1` contract-discharge JSON report")]
        diag_json: bool,
    },

    /// Write `axon.lock` pinning each `use`d module to its content hash (R6).
    ///
    /// Resolves the program's imports via AXON_PATH, hashes each module's raw
    /// bytes (`axh1:` SHA-256), and writes a deterministic `axon.lock` next to
    /// the source. Commit the lockfile so later builds can detect tampering.
    Lock {
        #[arg(help = "Path to .ax source file whose imports to lock")]
        file: PathBuf,
    },

    /// Recompute each module's hash and compare to `axon.lock` (R6 tamper check).
    ///
    /// Exits non-zero with E1201 if any module's bytes changed since the lock
    /// was written, or E1202 if an imported module has no lock entry.
    VerifyLock {
        #[arg(help = "Path to .ax source file whose lock to verify")]
        file: PathBuf,
    },

    /// Compile one or more .ax files to a native binary.
    ///
    /// A natively built binary never calls a model: under `AXON_AI_MOCK=1` it
    /// returns the deterministic stub; with an API key it refuses with exit 2
    /// (native builds write no `ai_call` audit record - run with `axon run`);
    /// with neither, it does what `axon run` does with no model: `ai_complete`
    /// returns the fn's `@[ai(policy(fallback: ..))]`, else E1300 (exit 5).
    Build {
        /// Path(s) to .ax source files. All files share a single global namespace.
        #[arg(help = "Path(s) to .ax source file(s)", num_args = 1..)]
        files: Vec<PathBuf>,

        /// Output binary path. Defaults to the stem of the first file
        /// (e.g. `main.ax` → `./main`).
        #[arg(long, short, help = "Output binary path")]
        out: Option<PathBuf>,

        /// Optimised release build: `--opt-level 3` unless `--opt-level` is
        /// given (default without either: O0 / debug).
        #[arg(long, help = "Optimized release build (= --opt-level 3)")]
        release: bool,

        /// Optimisation level: runs LLVM's `default<O1|O2|O3|Os|Oz>` IR
        /// pipeline (`0`: only `globaldce`, dropping unused builtin helpers)
        /// and sets the matching backend level; `s`/`z` also mark every
        /// function `optsize` / `optsize minsize`. Overrides `--release`.
        #[arg(
            long,
            value_name = "LEVEL",
            value_parser = ["0", "1", "2", "3", "s", "z"],
            help = "Optimization level: 0|1|2|3|s|z (overrides --release)"
        )]
        opt_level: Option<String>,

        /// Cross-compile for the given LLVM target triple
        /// (e.g. `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`).
        #[arg(long, help = "Target triple for cross-compilation")]
        target: Option<String>,

        /// Disable incremental compilation cache for this invocation.
        #[arg(long, help = "Bypass cache lookup and write")]
        no_cache: bool,

        /// Override the cache directory (default: ~/.cache/axon/).
        #[arg(long, help = "Cache directory path")]
        cache_dir: Option<PathBuf>,

        /// Freestanding / bare-metal build: skip axon-rt, link without libc,
        /// use the @[entry]-annotated fn as the ELF entry point, and default
        /// the target to `x86_64-unknown-none`.  Required for kernel images.
        #[arg(long, help = "Freestanding bare-metal build (R17)")]
        freestanding: bool,

        /// Linker script for freestanding builds (passed as -T to the linker).
        /// Defaults to none; the linker uses its built-in layout.
        /// Use `scripts/kernel.ld` for the Axon default x86_64 kernel layout.
        #[arg(long, help = "Linker script path (R17 Slice 1)")]
        linker_script: Option<PathBuf>,

        /// Emit just the program's object file (.o) without linking.
        /// Hosted builds write the object that would be linked against
        /// axon-rt; freestanding builds use it to link a boot stub alongside
        /// the kernel object. The output path is used as-is (e.g. --out kernel.o).
        #[arg(long, help = "Emit .o only, skip link step")]
        emit_obj: bool,

        /// Emit the LLVM IR as text and stop: to the --out path when it names a
        /// `.ll` file, otherwise to stdout. Used for golden-IR inspection of
        /// layout/atomic lowering (R17 Slice 2/3).
        #[arg(long, help = "Emit LLVM IR text and stop (R17 golden-IR tests)")]
        emit_llvm: bool,

        /// Build host preset. `mobile` (with an Android `--target`) emits a
        /// loadable shared lib into `out/android/jniLibs/<abi>/lib<name>.so`
        /// plus a generated Kotlin `Axon.kt` wrapper (R14). Default: native.
        #[arg(long, help = "Build host: mobile (Android jniLibs + Kotlin wrapper)")]
        host: Option<String>,

        /// Emit a `<binary>.axmeta` capability manifest alongside the binary.
        ///
        /// The manifest (schema `axon-manifest/1`) contains the union of all
        /// declared effect rows, per-function `@[contained]` specs, a derived
        /// risk level, and a conservative syscall hint list.  A microVM launcher
        /// (e.g. `axon-vm`) reads this sidecar to generate seccomp policies and
        /// cgroup budgets without re-parsing the source.
        #[arg(
            long,
            help = "Emit <binary>.axmeta capability manifest (axon-manifest/1)"
        )]
        emit_manifest: bool,

        /// AX-36 — print the wall time of every compiler phase and the total.
        ///
        /// One `time: <phase> <ms>` line per phase on stderr, in the order the
        /// phases ran: the front-end phases of `axon check --time-passes`, then
        /// the build stages — cache_key / cache_read, mono, ir_gen, ir_verify,
        /// target_init, ir_opt (the LLVM pass pipeline, above O0), backend
        /// (object emission), runtime (locating or building the runtime
        /// staticlib), link — then `time: total <ms>`. Without the flag
        /// nothing is printed.
        #[arg(
            long,
            help = "Print per-phase timings to stderr (`time: <phase> <ms>`)"
        )]
        time_passes: bool,

        /// Cargo package name when compiling a Rust Cargo workspace via `axon build <dir|Cargo.toml>`.
        #[arg(short = 'p', long = "package", value_name = "PKG")]
        package: Option<String>,

        /// Binary target name when compiling a Rust Cargo workspace with multiple binaries.
        #[arg(long = "bin-name", value_name = "BIN")]
        bin_name: Option<String>,

        /// Extra C include search directory (`-I <DIR>`) for C/polyglot builds.
        #[arg(short = 'I', long = "include", value_name = "DIR")]
        include_dirs: Vec<PathBuf>,

        /// Extra library to link (`-l <LIB>`) for C/polyglot builds.
        #[arg(short = 'l', long = "link-lib", value_name = "LIB")]
        link_libs: Vec<String>,

        /// Bypass LLVM, clang, lld, and glibc completely via Axon's zero-legacy x86_64+ELF64 compiler.
        #[arg(long, help = "Zero-legacy build (0 LLVM, 0 clang, 0 lld, 0 glibc)")]
        zero_legacy: bool,

        /// Wave C1 (Option A): Compile `.ax` directly to a zero-LLVM standalone ELF64 binary via `axon-metal build-bin`.
        #[arg(long, help = "Compile .ax directly to zero-LLVM standalone ELF64 binary")]
        native: bool,

        /// Print the i64 return value of the entry function to stdout (with `--native`).
        #[arg(long, help = "Print i64 return value of entry fn in --native builds")]
        print_i64: bool,
    },

    /// Zero-Legacy AI Compiler: compile .py / .ts / .c / .json directly to a static x86_64 ELF64
    /// binary with ZERO LLVM, ZERO clang, ZERO lld, and ZERO glibc.
    ZeroBuild {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "main")]
        entry: String,
        #[arg(long)]
        print_i64: bool,
    },

    /// Zero-Legacy Direct NVIDIA PTX 8.7 (`sm_120`) compiler (ZERO LLVM, ZERO `llc`).
    ZeroPtx {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long, default_value = "sm_120")]
        sm: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Zero-Legacy Bare-Metal AMD RDNA 3.5 (`gfx1151` / Evo Strix Halo) compiler (ZERO LLVM/ROCm/HIP/Vulkan).
    ZeroRdna35 {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        out_kfd_blob: Option<PathBuf>,
    },

    /// Pure-Rust mainline Linux `/dev/kfd` AMD GPU topology probe (ZERO ROCm/HIP/Vulkan).
    KfdProbe,

    /// Start the Axon language server (JSON-RPC 2.0 on stdin/stdout).
    ///
    /// Connects to a Language Server Protocol 3.17 client such as VS Code or
    /// Neovim. The server runs until the client closes the connection (stdin EOF).
    Lsp,

    /// Manage the incremental compilation cache.
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },

    /// Self-improving compiler: verify and graduate learned optimization passes (R10).
    ///
    /// A pass is a transform on the program; it may only run once it is in the
    /// graduated-pass manifest, and it enters the manifest only via `graduate`,
    /// which requires a green four-gate verification AND multi-sig of root
    /// Principals. The compiler proposes; humans dispose (I-12).
    Improve {
        #[command(subcommand)]
        action: ImproveAction,
    },

    /// AI primitives: inspect resolved `@[ai(policy)]` settings (R3).
    Ai {
        #[command(subcommand)]
        action: AiAction,
    },

    /// Statically prove each `@[verify]` bound via Z3 (R9). Requires the `smt`
    /// feature; without it NOTHING IS PROVED and it exits 2, because the exit
    /// code is the only machine-readable signal this verb emits and a 0 reads
    /// as "the bounds hold" to any `axon verify && axon deploy`.
    Verify {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,
    },

    /// Cross-platform targets: list buildable targets / build for one (R7).
    Target {
        #[command(subcommand)]
        action: TargetAction,
    },

    /// Compile a structured-prose goal file (`*.md`) to AST and run it.
    ///
    /// The Phase-10 two-track flow in one step: `goal.md` → (axon-surface) →
    /// `.ax` → type-check → interpret.
    Goal {
        #[arg(help = "Path to the goal .md file")]
        file: PathBuf,

        /// Print the generated `.ax` source instead of running it.
        #[arg(long, help = "Emit the compiled .ax to stdout and exit")]
        emit: bool,

        /// Run the goal N times with cross-run continuation (after run 1), so its
        /// search resumes from its best prior input each time and converges.
        #[arg(
            long,
            value_name = "N",
            help = "Iterate the goal up to N times, stopping early when converged",
            long_help = "Run the goal up to N times in one command. Run 1 establishes a \
                baseline (continuation off); runs 2..N set AXON_GOAL_CONTINUE=1 so each \
                resumes the optimizer from the best prior input (via the persisted \
                provenance log), letting the best score climb run-over-run. Stops EARLY \
                the first time the best score fails to improve over the previous run \
                (autonomous \"converged\", printed as `# converged after K runs`) — so N \
                is a ceiling, not a fixed count. This is the cross-run self-improvement \
                loop; it is unrelated to the 7-day cap on scheduled `/loop` cron jobs."
        )]
        iterate: Option<usize>,

        /// Operator ceiling file (`axon-ceiling/1`); same as `AXON_CEILING`.
        #[arg(long, value_name = "FILE", help = CEILING_HELP)]
        ceiling: Option<PathBuf>,
    },

    /// Type-check a .ax file and interpret it.
    Run {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// R45 — hold `main` to a deny-all capability grant unless it declares
        /// one, so containment is a GRANT rather than an opt-in.
        ///
        /// Checks everything reachable from `main`, including imported helpers.
        /// LIMIT: functions dispatched by name at runtime (`sandbox_run`
        /// targets, and the `redteam_check` / `assert_deployable` deploy gates)
        /// are not statically reachable from `main` and are NOT covered unless
        /// they carry their own `@[contained]`. This is not total containment.
        #[arg(
            long,
            help = "Require an explicit @[contained] grant for I/O reachable from main (E1005). \
                    Does NOT cover functions dispatched by name at runtime."
        )]
        require_contained: bool,

        /// Operator ceiling file (`axon-ceiling/1`): one JSON object bounding
        /// the run's effects, fs/net scope, AI tokens and recursion depth.
        /// Same as `AXON_CEILING=FILE`. A bad file is E1007 (exit 2) before
        /// any program code runs; its presence also turns `--require-contained`
        /// on.
        #[arg(long, value_name = "FILE", help = CEILING_HELP)]
        ceiling: Option<PathBuf>,

        /// Print `axon: run-id <id>` on stderr before the program starts. Off by
        /// default so the program owns its stderr; the id is always stamped to
        /// the provenance log's `run_start` record either way, and is also
        /// printed whenever `AXON_RECORD` is set (a journal needs its run-id).
        #[arg(
            long,
            short = 'v',
            help = "Print the run-id (the `axon trace --replay` handle) on stderr. \
                    Also printed under AXON_RECORD; always in the provenance log"
        )]
        verbose: bool,

        /// guest-fs GF-1: read the program from this already-open file
        /// descriptor (N >= 3, a regular file) instead of opening FILE. The fd
        /// is read to EOF and closed. FILE is never opened: it stays the entry
        /// directory (module search, `axon.lock`) and the label in diagnostics
        /// and provenance. For a supervisor (`axon-guest-init --source-fd`)
        /// that opens the program before it installs a filter withholding
        /// file syscalls.
        #[arg(
            long,
            value_name = "N",
            help = "Read the program from inherited fd N (>= 3); FILE is only the label and entry dir"
        )]
        source_fd: Option<i32>,

        /// Extra arguments. Not forwarded to the program yet: `axon run` warns and ignores them.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Format one or more .ax files to canonical Axon style.
    Fmt {
        /// Path(s) to .ax source file(s).
        #[arg(help = "Path(s) to .ax source file(s)", num_args = 1..)]
        files: Vec<PathBuf>,

        /// Check only — exit 1 if any file would be reformatted (file unchanged).
        #[arg(long, help = "Check formatting without modifying files")]
        check: bool,
    },

    /// Generate Markdown documentation from `///` doc comments.
    ///
    /// Reads one or more .ax files, extracts `///` doc comments attached to
    /// top-level functions, types, and enums, and writes a Markdown file.
    /// Exit codes: 0 = success, 2 = parse error.
    Doc {
        /// Path(s) to .ax source file(s).
        #[arg(help = "Path(s) to .ax source file(s)", num_args = 1..)]
        files: Vec<PathBuf>,

        /// Output path for the generated Markdown (default: stdout).
        #[arg(long, short, help = "Output Markdown file path")]
        out: Option<PathBuf>,
    },

    /// Run all @[test]-tagged functions in one or more .ax files.
    Test {
        /// Path(s) to .ax source files.
        #[arg(help = "Path(s) to .ax source file(s)", num_args = 1..)]
        files: Vec<PathBuf>,

        /// Only run tests whose names contain this string.
        #[arg(long, help = "Filter tests by name substring")]
        filter: Option<String>,

        /// Number of parallel workers (0 = auto-detect CPU count, default 1).
        #[arg(
            long,
            default_value = "1",
            help = "Parallel worker count (0 = num_cpus)"
        )]
        jobs: usize,

        /// Read a per-run secret (hex) as the FIRST line of stdin, before any
        /// program code runs, and mark each test whose PASS the interpreter
        /// decided itself — a plain body that returned normally (not via
        /// `exit(0)`), a `should_fail` body the program REJECTED (a panic,
        /// `Err`, or a refinement/verify/policy stop; never an `exit(n)`), or
        /// an `@[forall]` property every case of which completed — with
        /// `"completion": HMAC-SHA256(secret, "axon-test-completion/1\0" + name)`.
        /// A caller that must know the test really finished (Fabric) checks it.
        #[arg(
            long,
            help = "Read a completion secret from stdin; tag completed tests"
        )]
        completion_key_stdin: bool,

        /// With `--filter`, select only the test named EXACTLY that — not every
        /// name containing it. The protected guest runner uses it so a suite
        /// sibling (`t_ok_edge` for `t_ok`) never runs beside the registered
        /// acceptance test (PSV review wf_d725935a-7ed).
        #[arg(long, help = "--filter selects the exact test name, not a substring")]
        exact: bool,

        /// Seal every module under DIR (repeatable): code from it may use
        /// builtins and its own sealed names, never a name the rest of the
        /// program defines (E0004). Fabric seals the candidate under test so
        /// it cannot reach the operator's suite (Protected Check Isolation).
        #[arg(
            long = "seal",
            value_name = "DIR",
            help = "Seal modules under DIR (E0004)"
        )]
        seal: Vec<PathBuf>,

        /// Cargo package name when running `axon test` on a Rust Cargo workspace.
        #[arg(short = 'p', long = "package", value_name = "PKG")]
        package: Option<String>,

        /// Emit results as newline-delimited JSON (NDJSON).
        #[arg(long, help = "Machine-readable NDJSON output")]
        json: bool,

        /// Operator ceiling file (`axon-ceiling/1`); same as `AXON_CEILING`.
        #[arg(long, value_name = "FILE", help = CEILING_HELP)]
        ceiling: Option<PathBuf>,
    },

    /// Read a host journal (`AXON_RECORD`) as a human-reviewable transcript, or
    /// diff two of them.
    ///
    /// The journal itself is hex — the right format for a replaying engine and the
    /// wrong one for a person. This is the reviewer's view of it: what the run
    /// touched, in order, in plain language, with a summary that leads on the
    /// question a reviewer actually has ("did this change anything it should not
    /// have?").
    ///
    /// Values are REDACTED by default (sizes + content digests). A journal holds
    /// every file the run read and the value of every env var it looked up, so a
    /// transcript that leaked credentials by default is one people would learn not
    /// to share — which would defeat the point of having a shareable artifact.
    Replay {
        /// The journal to read (written by `AXON_RECORD=<path> axon run …`).
        #[arg(help = "Path to a host journal")]
        journal: PathBuf,

        /// A second journal — report the FIRST event at which the two runs differ.
        #[arg(
            long,
            value_name = "PATH",
            help = "Diff against a second journal: where did the two runs depart?"
        )]
        diff: Option<PathBuf>,

        /// Show payload values instead of sizes + digests. Off by default because
        /// a journal can contain secrets the run read.
        #[arg(long, help = "Show payload values (may include secrets the run read)")]
        show_values: bool,
    },

    /// Emit the complete machine-readable reference for this build: every CLI
    /// verb, every builtin with its signature, every attribute.
    ///
    /// GENERATED FROM THE CODE, not from prose. The tables it reads —
    /// `BUILTINS`, `DEFERRED_ATTRS`, clap's own subcommand list — are the same
    /// ones the compiler uses, so the reference cannot describe a language this
    /// binary does not implement.
    ///
    /// It exists because the prose documentation could and did: the binary had
    /// 24 verbs while `CLAUDE.md` named 13, and `claims_gate.sh` checks only
    /// that a NAMED verb exists, never that an existing verb is named. A doc
    /// that can omit silently is one an agent reads as complete.
    Reference {
        /// Emit JSON (schema `axon-reference/1`) instead of Markdown.
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    /// IG2 - print the language card a model reads before writing Axon:
    /// curated syntax, the program rules, and every builtin's signature from
    /// the same table `axon reference` prints (core groups add the first doc
    /// sentence). Deterministic: the same binary prints the same bytes.
    Card {
        /// Print only the lowercase hex sha256 of the card text.
        #[arg(long)]
        sha256: bool,
        /// Print only the card version (`CARD_VERSION`; one per card text,
        /// listed in `crates/axon-core/card-versions.txt`).
        #[arg(long, conflicts_with = "sha256")]
        card_version: bool,
    },

    /// LV-1 - print the xgrammar GBNF grammar of the card-taught subset
    /// (`crates/axon-core/grammar/axon.gbnf`, verbatim), the
    /// constrained-decoding grammar CERE serves next to the card.
    Grammar {
        /// Print only the lowercase hex sha256 of the grammar text.
        #[arg(long)]
        sha256: bool,
    },

    /// R44 — an accumulating typed session: bind a name in one cell, read it in
    /// the next.
    ///
    /// The point is not a REPL. Every cell re-type-checks the WHOLE accumulated
    /// program, so using a binding at the wrong type is a compile error before
    /// anything executes — the property a dynamically typed kernel structurally
    /// cannot offer.
    ///
    /// Cells are read from stdin, one per blank-line-terminated block (or one
    /// per line under `--protocol jsonl`). A cell that fails to check does not
    /// execute and does not accumulate.
    Session {
        /// Emit one JSON frame per cell instead of human output, for a host driver.
        #[arg(long, value_name = "FORMAT", help = "Output protocol: jsonl")]
        protocol: Option<String>,

        /// Print the accumulated program after each cell (debugging the session).
        #[arg(long, help = "Echo the composed program for each cell")]
        show_program: bool,

        /// R45 — hold every cell to a deny-all capability grant unless it
        /// declares one. R44 §4 S8: an ambient ceiling applies PER CELL, so a
        /// session cannot be used to launder an effect by splitting it up.
        ///
        /// Same limit as `check`/`run`: functions dispatched by name at runtime
        /// are not statically reachable from a cell's entry point.
        #[arg(
            long,
            help = "Require an explicit @[contained] grant for I/O in every cell (E1005). \
                    Does NOT cover functions dispatched by name at runtime."
        )]
        require_contained: bool,

        /// Write each cell as it runs, so a recorded session is self-contained.
        ///
        /// A host journal records what the session TOUCHED, not what it RAN — so
        /// `AXON_RECORD` alone leaves an auditor holding half the evidence and no
        /// way to know it. With the transcript, the pair replays:
        ///   axon session --transcript t.ax          # AXON_RECORD=j.journal
        ///   AXON_REPLAY=j.journal axon session < t.ax
        #[arg(long, value_name = "PATH", help = "Write each cell to PATH as it runs")]
        transcript: Option<PathBuf>,

        /// Operator ceiling file (`axon-ceiling/1`); same as `AXON_CEILING`.
        #[arg(long, value_name = "FILE", help = CEILING_HELP)]
        ceiling: Option<PathBuf>,
    },

    /// Summarize the provenance log: per-`@[adaptive]`-fn score trajectory.
    ///
    /// Reads `$XDG_CACHE_HOME/axon/provenance.jsonl` (written by `@[adaptive]`
    /// returns and `goal_run`) and reports, per function, how the score moved —
    /// the first-class form of what `examples/asi/run.sh trace` simulates.
    Trace {
        /// Only report on this function name.
        #[arg(long = "fn", value_name = "NAME", help = "Filter to one function")]
        func: Option<String>,

        /// Provenance log path (default: $XDG_CACHE_HOME/axon/provenance.jsonl).
        #[arg(long, value_name = "PATH", help = "Override the provenance log path")]
        path: Option<PathBuf>,

        /// Emit the per-fn summary as a JSON array (for programmatic consumers).
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,

        /// Summarize the AI-call audit trail (ai_complete calls: model, mode,
        /// cost) instead of the @[adaptive] score trajectory.
        #[arg(long, help = "Summarize the ai_complete audit trail (model/mode/cost)")]
        ai: bool,

        /// Replay the run with this run-id: re-execute the source file with the
        /// same RNG seed that was used in the original run (Phase 9 / F2).
        /// Every `axon run` stamps its run-id to the provenance log; it is
        /// printed on stderr only under `axon run --verbose` or `AXON_RECORD`.
        #[arg(
            long,
            value_name = "RUN_ID",
            help = "Replay a prior run by its run-id (printed by `axon run --verbose`; \
                    stamped as `run_start` in the provenance log)"
        )]
        replay: Option<String>,
    },

    /// Report the description-length (MDL) complexity of a .ax file.
    ///
    /// A deterministic, format-invariant measure over the typed AST — the bits
    /// it takes to describe the program — per function and whole-program, with a
    /// per-kind cost breakdown. The "measure of simplest program" a compression
    /// loop minimizes (the world-model / `goal { minimize complexity }` pattern).
    /// Exit 0 on success, 2 on a parse error.
    Complexity {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Emit the report as stable JSON (`axon-complexity/1`) for tools/agents.
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    /// List the modules a program's `use` declarations load (G1c).
    ///
    /// The closure the shared loader records — for each module, its name, the
    /// file the search CHOSE, its content hash (`axh1:`) and whether it lies in
    /// a sealed directory — and the `imports_digest` an approval binds
    /// (`axon ast approve`, `AXON_REQUIRE_IMPORTS_DIGEST`). The digest covers
    /// names and bytes, never paths. Exit 2 when an import does not load.
    Imports {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Emit the closure as stable JSON (`axon-imports/1`).
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    /// Report the capabilities and effects a program, or one fn, can exercise.
    ///
    /// Computed by the walker `@[contained]` uses: helpers, impl methods,
    /// builtins and fns used as values, fns dispatched by a literal name,
    /// module-level `let` initializers and imported modules are all followed,
    /// so a fence built from this cannot disagree with the language's own
    /// containment. `capabilities` are the `@[contained]` labels (`fs:read`,
    /// `fs:write`, `net`, `exec`, `env`, `dstore`, `native:M`); `effects` are
    /// the builtin effect rows, with `Exec` split from `IO`; `unknown` is
    /// true when the walk met something it cannot classify (deny by default).
    /// `-` reads the program from stdin. Exit 0 on success, 2 on a parse or
    /// type error or an unknown `--fn`.
    Caps {
        #[arg(help = "Path to .ax source file, or `-` for stdin")]
        file: PathBuf,

        /// Report only what this fn (free fn, or every impl method so named)
        /// reaches transitively.
        #[arg(long = "fn", value_name = "NAME", help = "Report one fn, transitively")]
        fn_name: Option<String>,

        /// Directory `use` search paths are resolved against (relative
        /// `AXON_PATH` entries); default the current directory.
        #[arg(long, value_name = "DIR", help = "Resolve imports relative to DIR")]
        base_dir: Option<PathBuf>,

        /// Emit the report as one `axon-caps/1` JSON line.
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    // ── Phase 10 CLI verbs ────────────────────────────────────────────────────
    /// Compile a structured-prose intent file (*.md) to a typed .ax skeleton.
    ///
    /// Phase-10 step 1 of the Hello-Goal flow: turns a goal description into
    /// auditable typed source that a human can review and approve before running.
    /// Exit 0 on success, 2 on error.
    Intent {
        #[command(subcommand)]
        action: IntentAction,
    },

    /// Review or approve a compiled .ax AST.
    ///
    /// Phase-10 steps 2–3 of the Hello-Goal flow: inspect the typed structure
    /// before running, then record explicit human sign-off.
    Ast {
        #[command(subcommand)]
        action: AstAction,
    },

    /// Run a .ax program through the full safety-gate pipeline, then deploy.
    ///
    /// Runs type-check → assert_deployable (if present) → interpreter.  With
    /// `--gate verify` any @[verify] failure (exit 3) blocks deployment.
    /// Emits a structured deploy report.
    ///
    /// Exit codes: 0 = deployed, 2 = type/parse errors, 3 = verify gate blocked,
    /// 1 = deploy gate (assert_deployable) blocked, 101 = runtime panic.
    Deploy {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Block deploy if any @[verify] bound would fail (treats exit 3 as fatal).
        #[arg(
            long,
            value_name = "GATE",
            help = "Safety gate to enforce (\"verify\" blocks on @[verify] failure)"
        )]
        gate: Option<String>,

        /// Declare or raise the risk level (low|medium|high|critical).
        /// Risk is derived from effect rows; this flag may only raise it, not lower it.
        /// Risk >= High triggers the full simulate→stress→redteam→verify→deploy pipeline.
        #[arg(
            long,
            value_name = "LEVEL",
            help = "Risk level override: low|medium|high|critical (derived from effect rows if omitted)"
        )]
        risk: Option<String>,

        /// Emit the deploy report as stable JSON (`axon-deploy/1`).
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,

        /// R33 §5.2: directory of pre-collected `.vote` files (from `axon-vm
        /// quorum propose`/`vote`, run beforehand by the operator). Activates
        /// the R33 quorum gate at Risk >= High; if omitted, the gate is open
        /// (skipped) — same "absent gate function passes" convention as
        /// simulate/stress/redteam_check/assert_deployable. This integration
        /// only READS already-collected votes; it does not itself propose,
        /// wait, or broadcast (see `axon-vm quorum propose`/`vote` for that).
        #[arg(long, value_name = "DIR")]
        quorum_dir: Option<PathBuf>,

        /// Required fleet size for the quorum check (defaults to the number
        /// of `.vote` files found in `--quorum-dir` if omitted).
        #[arg(long, value_name = "N")]
        quorum_n: Option<usize>,

        /// The proposal these votes authorize (AUDIT T49). Required with
        /// `--quorum-dir`: the gate used to count EVERY `.vote` in the
        /// directory regardless of which run it named, so approvals gathered
        /// for one action authorized another.
        #[arg(long, value_name = "RUN_ID")]
        quorum_run_id: Option<String>,

        /// Override path to the `axon-vm` binary (default: sibling of this
        /// executable). Only consulted when `--quorum-dir` is given.
        #[arg(long, value_name = "PATH")]
        axon_vm_bin: Option<PathBuf>,

        /// Read the pipeline gate functions (simulate / stress / redteam_check /
        /// assert_deployable) from this .ax file instead of from the artifact
        /// being deployed.
        ///
        /// A program cannot be its own red team. By default the gates live in
        /// the very file under review, so an author who writes no gates — or
        /// writes ones that pass — is reviewed by nobody. `--gates` lets the
        /// DEPLOYING operator supply them.
        #[arg(long, value_name = "PATH")]
        gates: Option<PathBuf>,

        /// Permit a Risk >= High deploy to proceed with pipeline gates missing.
        ///
        /// At Risk >= High a missing gate BLOCKS the deploy: an absent red team
        /// is not a passed red team. This flag restores the old open-gate
        /// behaviour for that tier, and prints a warning every time.
        #[arg(long)]
        allow_missing_gates: bool,
    },

    /// Run the red-team check on a .ax program.
    ///
    /// Executes the `redteam_check` function (if present) and reports any
    /// adversarial failures.  Exit 0 = safe (or no redteam fn), 1 = caught.
    Redteam {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Emit the redteam report as stable JSON (`axon-redteam/1`).
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    /// Compile a pure, bounded `.ax` function (with refinement `where` or `requires`
    /// bounds) directly into exact fixed-weight ReLU neural weights (`weights.safetensors`
    /// + canonical `manifest.json`).
    NeuralCompile {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Function name to compile (defaults to the first non-main function).
        #[arg(long = "fn", value_name = "NAME")]
        fn_name: Option<String>,

        /// Output directory for `weights.safetensors` and `manifest.json`.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,

        /// Bounded integer overflow policy: `clamp` (default) or `reject`.
        #[arg(long, default_value = "clamp")]
        overflow: String,

        /// Emit machine-readable JSON summary.
        #[arg(long)]
        json: bool,
    },
}

// ── Phase-10 subcommand action enums ─────────────────────────────────────────

#[derive(Subcommand)]
enum IntentAction {
    /// Compile a goal file (.md) into a typed .ax skeleton (Phase-10 step 1).
    ///
    /// Parses the prose sections, derives function signatures and a verify gate,
    /// lifts any author-supplied `axon` code blocks verbatim, and stubs the rest
    /// with `TODO:` placeholders.  With `--json` emits `axon-intent-compile/1`.
    Compile {
        #[arg(help = "Path to the goal .md file")]
        file: PathBuf,

        /// Output path for the .ax skeleton.  Defaults to `<stem>.ax`.
        #[arg(long, help = "Output .ax path")]
        out: Option<PathBuf>,

        /// Print the compilation report as JSON instead of writing the .ax file.
        #[arg(long, help = "Machine-readable JSON output (axon-intent-compile/1)")]
        json: bool,
    },
}

#[derive(Subcommand)]
enum AstAction {
    /// Type-check a .ax AST and list all top-level items (Phase-10 step 2).
    ///
    /// Outputs a structured review: function names, signatures, attributes,
    /// effect rows, and any @[verify] bounds.  Exits 2 if type errors are found.
    Review {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,

        /// Emit the review as stable JSON (`axon-ast-review/2`).
        #[arg(long, help = "Machine-readable JSON output")]
        json: bool,
    },

    /// Record human approval of a .ax AST (Phase-10 step 3).
    ///
    /// Writes `<file>.approved` containing the file hash and a timestamp.
    /// This is the mandatory human sign-off before `axon deploy`.
    Approve {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,
    },
}

// ── Cache subcommand actions ──────────────────────────────────────────────────

#[derive(Subcommand)]
enum CacheAction {
    /// Remove cache entries.
    ///
    /// Without `--older-than`, removes all entries.
    Clean {
        /// Only remove entries not modified in the last N days.
        #[arg(long, help = "Remove entries older than N days", value_name = "DAYS")]
        older_than: Option<u64>,

        /// Override the cache directory (default: ~/.cache/axon/).
        #[arg(long, help = "Cache directory path")]
        cache_dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ImproveAction {
    /// Propose candidate passes (the unprivileged discovery side).
    ///
    /// Discovery is an AI proposal step that writes candidates for `verify` to
    /// gate. It is intentionally unprivileged — a proposal grants nothing; only
    /// `graduate` grants execution. Not yet implemented (the verification core
    /// and graduation gate are; discovery is the next slice).
    Discover {
        #[arg(help = "Path to the corpus directory (default: examples/)")]
        corpus: Option<PathBuf>,

        /// Use AI-driven discovery: an AI selects which pre-verified templates
        /// apply (from the closed registry — it never authors code). Deterministic
        /// under AXON_AI_MOCK=1. Without this flag, runs the static detector.
        #[arg(
            long,
            help = "AI-driven discovery (selects templates from the closed registry; mockable)"
        )]
        ai: bool,
    },

    /// Run the full four-gate verification harness against the corpus.
    ///
    /// Verifies the identity pass (the one pass that always exists) over the
    /// example corpus and prints the per-gate record. Real candidate passes
    /// come from `discover`; this demonstrates the gate and validates the
    /// corpus runs clean. Exit 0 if all gates pass, non-zero otherwise.
    Verify {
        #[arg(help = "Path to the corpus directory (default: examples/)")]
        corpus: Option<PathBuf>,

        /// Also run the G4 wall-clock perf gate.
        #[arg(long, help = "Run the G4 performance timing gate")]
        perf: bool,

        /// The candidate pass to verify. `identity` (default) is the baseline;
        /// any name in the closed template registry (`fold-arith-identities`,
        /// `constant-fold`, …) is a discovered optimization.
        #[arg(
            long,
            value_name = "PASS",
            help = "Pass to verify: identity | <registry template, e.g. constant-fold>"
        )]
        pass: Option<String>,

        /// Verify a RewriteSpec DSL pass instead of a registry template: a path to
        /// a text file with one rule name per line (the "AI-authored passes as
        /// DATA" path — the AI emits the spec, never code). The spec is validated
        /// (E15xx, fail-closed) and compiled by the REVIEWED evaluator, then runs
        /// the same four gates. Mutually exclusive with `--pass`.
        #[arg(
            long,
            value_name = "FILE",
            conflicts_with = "pass",
            help = "Verify a RewriteSpec DSL pass from a file (one rule name per line)"
        )]
        spec: Option<PathBuf>,
    },

    /// Graduate a verified pass into the manifest (requires multi-sig).
    ///
    /// Refuses with E1404 unless ≥2 distinct root Principals sign via repeated
    /// `--sign`. The compiler cannot graduate its own passes (I-12).
    Graduate {
        #[arg(help = "Pass name to record in the manifest")]
        name: String,

        /// A root-Principal signature. Pass at least twice with distinct values.
        #[arg(
            long = "sign",
            value_name = "PRINCIPAL",
            help = "Root-Principal signature (≥2 distinct required)"
        )]
        signers: Vec<String>,

        /// Corpus the pass was verified against — pins its `axc1:` hash into the
        /// manifest entry. Optional; without it the corpus hash is recorded as
        /// unpinned (the multi-sig gate is independent of the corpus).
        #[arg(long, help = "Corpus dir to pin the verification corpus hash")]
        corpus: Option<PathBuf>,

        /// Manifest path (default: ./passes.manifest).
        #[arg(long, help = "passes.manifest path")]
        manifest: Option<PathBuf>,

        /// Discovery origin to record (audit): `static` (default), `mock`, or
        /// `ai:<model>`. Lets a reviewer see whether an AI proposed this pass.
        #[arg(
            long = "proposed-by",
            value_name = "ORIGIN",
            help = "Discovery origin for the audit trail (e.g. ai:claude-opus-4-8)"
        )]
        proposed_by: Option<String>,
    },

    /// List graduated passes and their verification provenance.
    List {
        /// Manifest path (default: ./passes.manifest).
        #[arg(long, help = "passes.manifest path")]
        manifest: Option<PathBuf>,
    },

    /// Remove a graduated pass from the manifest (reversibility, gate-3).
    Revert {
        #[arg(help = "Pass id (axp1:…) to remove")]
        id: String,

        /// Manifest path (default: ./passes.manifest).
        #[arg(long, help = "passes.manifest path")]
        manifest: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum AiAction {
    /// Print the resolved AI policy for every `@[ai(...)]` fn in a file (R3 §3.4).
    Policy {
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,
    },
}

#[derive(Subcommand)]
enum TargetAction {
    /// List buildable targets and their engine (R7 §3).
    List,
    /// Build for a cross-target (R7 §4.1). `--engine interp` runs via the
    /// interpreter (wasm-capable now); the AOT path on a wasm target is E0907.
    Build {
        /// Engine: `interp` for the tree-walking interpreter, else AOT codegen.
        #[arg(long, help = "Engine: interp or (default) codegen/AOT")]
        engine: Option<String>,
        /// Target triple / alias (e.g. wasm32, wasm32-wasi).
        #[arg(long, help = "Target triple or alias")]
        target: Option<String>,
        /// Host shim (R7c/R14): `browser` selects the BrowserHost (virtual
        /// fs/env/time over JS) for a `wasm32-unknown-unknown` build (R7c) — a
        /// browser build that statically reaches a browser-incompatible builtin
        /// (e.g. `exec`) is refused with E0911. `mobile` selects the iOS/Android
        /// static-lib + generated-wrapper packaging path (dispatched by the
        /// `--target` triple). Default is the native host.
        #[arg(long, help = "Host shim: browser, mobile, or (default) native")]
        host: Option<String>,
        #[arg(help = "Path to .ax source file")]
        file: PathBuf,
    },
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() {
    let cli = Cli::parse();
    // Run the command on a large stack. The recursive-descent parser and the
    // tree-walking interpreter both use heavy native stack, so deeply nested
    // input (e.g. agent-generated code) or recursion would overflow the small
    // default main-thread stack and abort the process. (The interpreter also
    // bounds recursion via RECURSION_LIMIT for runaway cases.)
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 1024)
        // ceilings ICE-2: one set of run meters per CLI invocation, shared by
        // every interpreter it builds (per-test, candidates, sessions).
        .spawn(move || {
            let meters = axon_core::interp::RunMeters::new();
            axon_core::interp::with_run_meters(&meters, || dispatch(cli.command))
        })
        .expect("spawn worker thread")
        .join()
        .expect("worker thread panicked");
}

/// `--ceiling` help text, shared by the four executing verbs.
const CEILING_HELP: &str = "Operator ceiling file (axon-ceiling/1; same as AXON_CEILING). \
                            Bad file: E1007, exit 2. Turns --require-contained on";

/// ceilings CE-2: install the operator ceiling before any program code runs.
///
/// `--ceiling FILE` is spelled into `AXON_CEILING` so the interpreter has one
/// source (`axon_core::ceiling::active`). The flag and a DIFFERENT
/// `AXON_CEILING` are refused (E1007): two ceilings with no rule for which
/// one bounds the run is not a ceiling. The file is read and validated here,
/// so a bad one stops the verb (E1007, exit 2) before it loads the program,
/// and its presence turns R45 on (NH-C2 A) whatever `--require-contained`
/// said.
fn apply_ceiling(flag: Option<PathBuf>, require_contained: bool) {
    if let Some(path) = flag {
        let mut spelled = path.clone().into_os_string();
        if let Some(env) = std::env::var_os("AXON_CEILING") {
            // ICE-3: one file spelled two ways (`./c.json`, `c.json`) is one
            // ceiling; two files that both resolve and differ are refused.
            // genviab-b3 B3-5 (O-CE-01): a spelling that does not resolve is
            // not a second ceiling but a missing one, so the loader names it
            // (`cannot read ...`, the same E1007 and record): the flag's when
            // it fails, else the variable's.
            let differ = match (std::fs::canonicalize(&path), std::fs::canonicalize(&env)) {
                (Ok(a), Ok(b)) => a != b,
                (Err(_), _) => false,
                (Ok(_), Err(_)) => {
                    spelled = env.clone();
                    false
                }
            };
            if differ {
                let line = format!(
                    "error[E1007]: --ceiling {} and AXON_CEILING={} name two different \
                     ceilings; refusing to run. Pass one.",
                    path.display(),
                    PathBuf::from(env).display()
                );
                eprintln!("{line}");
                outcome::exit_with_outcome(outcome::Kind::Compile, "ceilings", 2, &line);
            }
        }
        std::env::set_var("AXON_CEILING", &spelled);
    }
    let ceilinged = axon_core::ceiling::active().is_some();
    axon_core::capabilities::set_require_contained(require_contained || ceilinged);
}

/// G1d: the import-closure digest an executing verb must load, or refuse.
const REQUIRE_IMPORTS_DIGEST_ENV: &str = "AXON_REQUIRE_IMPORTS_DIGEST";

/// The value of [`REQUIRE_IMPORTS_DIGEST_ENV`] this process started with.
/// Held here, not in the environment: see [`take_required_imports_digest`].
static REQUIRED_IMPORTS_DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Read `AXON_REQUIRE_IMPORTS_DIGEST` once, before any verb runs, and remove
/// it from the environment.
///
/// Removed so it binds THIS process only: the approved program may itself
/// `exec` an `axon run` of a different program (the host passes the whole
/// environment to a child), which the digest does not describe. Held for the
/// whole process, not consumed by the first check, because `axon test` with
/// several files and `axon session` load more than once and every load is
/// checked ([`enforce_required_imports_digest`]).
///
/// Only the verbs that load the program's modules through the shared loader
/// before executing it can honour it — `run`, `test`, `goal`, `session`,
/// `deploy`. Every other verb refuses rather than ignore a control the caller
/// set (a native binary from `axon build` could never check its imports).
fn take_required_imports_digest(command: &Command) {
    let Some(raw) = std::env::var_os(REQUIRE_IMPORTS_DIGEST_ENV) else {
        return;
    };
    std::env::remove_var(REQUIRE_IMPORTS_DIGEST_ENV);
    let honoured = matches!(
        command,
        Command::Run { .. }
            | Command::Test { .. }
            | Command::Goal { .. }
            | Command::Session { .. }
            | Command::Deploy { .. }
    );
    if !honoured {
        eprintln!(
            "error: `{REQUIRE_IMPORTS_DIGEST_ENV}` is set, but this verb does not load and \
             check a program's imports before running it — only `axon run`, `test`, `goal`, \
             `session` and `deploy` honour it (a native binary cannot check its imports at \
             all). Refusing rather than ignore it; unset it for this command."
        );
        process::exit(2);
    }
    let Some(digest) = raw.to_str() else {
        eprintln!("error: `{REQUIRE_IMPORTS_DIGEST_ENV}` is not valid UTF-8");
        process::exit(2);
    };
    let _ = REQUIRED_IMPORTS_DIGEST.set(digest.to_string());
}

/// Why the modules just loaded are not the closure `AXON_REQUIRE_IMPORTS_DIGEST`
/// names, or `None` when the variable was not set or they are. The first line is
/// the reason; the rest names the required and loaded digests and the modules.
fn imports_digest_mismatch(closure: &axon_core::ImportClosure) -> Option<String> {
    let required = REQUIRED_IMPORTS_DIGEST.get()?;
    let loaded = match closure.digest() {
        Ok(d) => d,
        Err(e) => return Some(format!("{REQUIRE_IMPORTS_DIGEST_ENV}: {e}")),
    };
    if &loaded == required {
        return None;
    }
    let names: Vec<&str> = closure.modules.iter().map(|m| m.name.as_str()).collect();
    Some(format!(
        "{REQUIRE_IMPORTS_DIGEST_ENV}: the imports loaded are not the approved closure\n  \
         required: {required}\n  loaded:   {loaded} (modules: {})",
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    ))
}

/// Refuse (exit 8, before anything executes) when `AXON_REQUIRE_IMPORTS_DIGEST`
/// was set and the modules just loaded are not the closure it names. Called by
/// [`run_check_pipeline_located`] after every load. `axon session` checks
/// [`imports_digest_mismatch`] itself, so a refused cell gets its frame and the
/// session ends through its normal end path (AR5).
fn enforce_required_imports_digest(closure: &axon_core::ImportClosure) {
    if let Some(why) = imports_digest_mismatch(closure) {
        let head = match why.split_once('\n') {
            Some((head, rest)) => {
                eprintln!("error: {head}; refusing to run\n{rest}");
                format!("error: {head}; refusing to run")
            }
            None => {
                eprintln!("error: {why}; refusing to run");
                format!("error: {why}; refusing to run")
            }
        };
        outcome::exit_with_outcome(outcome::Kind::Compile, "imports-digest", 8, &head);
    }
}

/// GV-1: read `AXON_OUTCOME_FD` / `AXON_OUTCOME_NONCE_FD` once, before any
/// verb runs, remove both from the environment, and install the outcome
/// channel ([`axon_core::outcome`]).
///
/// Removed so the program cannot read them (`env_var` reads this process's
/// environment), exactly as [`take_required_imports_digest`] does. The
/// outcome fd is made close-on-exec so no process the program spawns
/// inherits it. Only `axon run` writes an outcome record; every other verb
/// refuses rather than ignore a channel its caller is waiting on.
///
/// genviab-b3 B3-3 (O-GV-06): the nonce is never in the environment. The
/// kernel keeps the block a process was started with at
/// `/proc/self/environ`, which `remove_var` does not touch and a grant whose
/// fs_read covers `/proc/` reads. It arrives on a pipe (`AXON_OUTCOME_NONCE_FD`),
/// read here and closed, so it lives only in this process's memory; the
/// process is then made non-dumpable, so a spawned process of the same uid
/// cannot open `/proc/<this>/{environ,fd,mem}` either. The retired
/// `AXON_OUTCOME_NONCE` is refused, so a stale supervisor cannot leave a
/// nonce in the environment block unnoticed.
fn take_outcome_channel(command: &Command) {
    let fd_raw = std::env::var_os(outcome::OUTCOME_FD_ENV);
    let nonce_fd_raw = std::env::var_os(outcome::OUTCOME_NONCE_FD_ENV);
    let retired = std::env::var_os(outcome::RETIRED_OUTCOME_NONCE_ENV).is_some();
    if fd_raw.is_none() && nonce_fd_raw.is_none() && !retired {
        return;
    }
    std::env::remove_var(outcome::OUTCOME_FD_ENV);
    std::env::remove_var(outcome::OUTCOME_NONCE_FD_ENV);
    std::env::remove_var(outcome::RETIRED_OUTCOME_NONCE_ENV);
    let refuse = |why: String| -> ! {
        eprintln!("error: {why}");
        process::exit(2)
    };
    if retired {
        refuse(format!(
            "{} is replaced by {}: the nonce travels on a pipe, never in the environment",
            outcome::RETIRED_OUTCOME_NONCE_ENV,
            outcome::OUTCOME_NONCE_FD_ENV
        ));
    }
    if !matches!(command, Command::Run { .. }) {
        refuse(format!(
            "`{}` / `{}` are set, but only `axon run` writes an outcome record. Refusing \
             rather than ignore them; unset them for this command.",
            outcome::OUTCOME_FD_ENV,
            outcome::OUTCOME_NONCE_FD_ENV
        ));
    }
    let (Some(fd_raw), Some(nonce_fd_raw)) = (fd_raw, nonce_fd_raw) else {
        refuse(format!(
            "`{}` and `{}` must be set together",
            outcome::OUTCOME_FD_ENV,
            outcome::OUTCOME_NONCE_FD_ENV
        ));
    };
    let fd_number = |raw: &std::ffi::OsStr, var: &str| -> i32 {
        match raw.to_str().and_then(|s| s.parse::<i32>().ok()) {
            Some(fd) if fd > 2 => fd,
            _ => refuse(format!("`{var}` must be a file descriptor number above 2")),
        }
    };
    let fd = fd_number(&fd_raw, outcome::OUTCOME_FD_ENV);
    let nonce_fd = fd_number(&nonce_fd_raw, outcome::OUTCOME_NONCE_FD_ENV);
    if nonce_fd == fd {
        refuse(format!(
            "`{}` and `{}` name the same fd ({fd})",
            outcome::OUTCOME_FD_ENV,
            outcome::OUTCOME_NONCE_FD_ENV
        ));
    }
    #[cfg(target_os = "linux")]
    {
        use std::io::Read;
        use std::os::fd::FromRawFd;
        // SAFETY: fcntl on an integer fd only queries or sets its flags.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags == -1 {
            refuse(format!(
                "`{}` names no open fd ({fd})",
                outcome::OUTCOME_FD_ENV
            ));
        }
        // SAFETY: as above.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } == -1 {
            refuse(format!(
                "cannot make `{}` ({fd}) close-on-exec",
                outcome::OUTCOME_FD_ENV
            ));
        }
        // SAFETY: as above.
        if unsafe { libc::fcntl(nonce_fd, libc::F_GETFD) } == -1 {
            refuse(format!(
                "`{}` names no open fd ({nonce_fd})",
                outcome::OUTCOME_NONCE_FD_ENV
            ));
        }
        // SAFETY: the fd is open (checked above) and named only by the
        // variable just removed; the `File` owns it from here and closes it
        // when dropped below, so `/proc/self/fd/<nonce_fd>` is gone before
        // the program runs.
        let nonce_file = unsafe { std::fs::File::from_raw_fd(nonce_fd) };
        // IRS-3: a supervisor writes the nonce and closes its end before
        // the spawn, so the read must reach EOF at once. Non-blocking: a
        // writer still open (or nothing written) is refused now, not waited
        // on forever.
        // SAFETY: fcntl on an fd the `File` owns only sets its status flags.
        let nonblocking = unsafe {
            let fl = libc::fcntl(nonce_fd, libc::F_GETFL);
            fl != -1 && libc::fcntl(nonce_fd, libc::F_SETFL, fl | libc::O_NONBLOCK) != -1
        };
        if !nonblocking {
            refuse(format!(
                "cannot make `{}` ({nonce_fd}) non-blocking",
                outcome::OUTCOME_NONCE_FD_ENV
            ));
        }
        let mut raw = Vec::with_capacity(outcome::OUTCOME_NONCE_READ_MAX);
        let read = nonce_file
            .take(outcome::OUTCOME_NONCE_READ_MAX as u64)
            .read_to_end(&mut raw);
        if matches!(&read, Err(e) if e.kind() == std::io::ErrorKind::WouldBlock) {
            refuse(format!(
                "`{}` ({nonce_fd}) did not reach end of file: the supervisor writes the \
                 nonce and closes its end before starting `axon run`",
                outcome::OUTCOME_NONCE_FD_ENV
            ));
        }
        let nonce = match (read, std::str::from_utf8(&raw)) {
            (Ok(_), Ok(s)) => Some(s.strip_suffix('\n').unwrap_or(s).to_string()),
            _ => None,
        };
        let nonce = match nonce {
            Some(n) if outcome::valid_nonce(&n) => n,
            _ => refuse(format!(
                "`{}` ({nonce_fd}) must carry 16 to 128 lowercase hex digits and a newline",
                outcome::OUTCOME_NONCE_FD_ENV
            )),
        };
        // PSV-3, as `--completion-key-stdin` does: the nonce is in this
        // process's memory only; a non-dumpable process's `/proc/<pid>/`
        // environ, fd/ and mem cannot be opened by another unprivileged
        // process, its own children included.
        // SAFETY: prctl(PR_SET_DUMPABLE, 0) takes no pointers.
        if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
            refuse("the outcome channel: could not make the process non-dumpable".into());
        }
        outcome::install(fd, nonce);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (fd, nonce_fd);
        refuse(format!(
            "`{}` is supported on Linux only",
            outcome::OUTCOME_FD_ENV
        ));
    }
}

fn dispatch(command: Command) {
    take_outcome_channel(&command);
    take_required_imports_digest(&command);
    // R28: if AXON_AUDIT_LEDGER is set, open (or create) the ledger before any
    // command executes, so capability-bearing actions are recorded. flush_ledger()
    // is called at process exit via std::process::exit — but since we use thread
    // join + normal return, we call it after the match block instead.
    if let Ok(ledger_path) = std::env::var("AXON_AUDIT_LEDGER") {
        axon_audit::set_ledger_path(std::path::Path::new(&ledger_path));
    }
    match command {
        Command::Parse { file } => cmd_parse(file),
        Command::Check {
            file,
            json,
            locked,
            effects_strict,
            require_contained,
            time_passes,
            diag_json,
        } => {
            axon_core::capabilities::set_require_contained(require_contained);
            if time_passes {
                axon_core::time_passes::enable();
            }
            cmd_check(file, json, locked, effects_strict, diag_json)
        }
        Command::Lock { file } => cmd_lock(file),
        Command::VerifyLock { file } => cmd_verify_lock(file),
        Command::Build {
            files,
            out,
            release,
            opt_level,
            target,
            no_cache,
            cache_dir,
            freestanding,
            linker_script,
            emit_obj,
            emit_llvm,
            host,
            emit_manifest,
            time_passes,
            package,
            bin_name,
            include_dirs,
            link_libs,
            zero_legacy,
            native,
            print_i64,
        } => {
            if native {
                let first = files.first().unwrap_or_else(|| {
                    eprintln!("error: `axon build --native` requires at least one `.ax` file");
                    process::exit(1);
                });
                let out_path = out.unwrap_or_else(|| {
                    first
                        .file_stem()
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("a.out"))
                });
                let metal_bin = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.join("axon-metal")))
                    .filter(|p| p.is_file())
                    .unwrap_or_else(|| PathBuf::from("axon-metal"));
                let mut cmd = std::process::Command::new(&metal_bin);
                cmd.arg("build-bin")
                    .arg(first)
                    .arg("-o")
                    .arg(&out_path)
                    .arg("--json");
                if print_i64 {
                    cmd.arg("--print-i64");
                }
                match cmd.status() {
                    Ok(st) => process::exit(st.code().unwrap_or(1)),
                    Err(e) => {
                        eprintln!(
                            "error: failed to invoke `{}` for `axon build --native`: {e}",
                            metal_bin.display()
                        );
                        process::exit(1);
                    }
                }
            }
            if zero_legacy {
                let mut zargs: Vec<String> = vec!["zero-build".into()];
                for f in &files {
                    zargs.push(f.display().to_string());
                }
                let out_path = out.unwrap_or_else(|| {
                    files
                        .first()
                        .and_then(|f| f.file_stem())
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("a.out"))
                });
                zargs.push("-o".into());
                zargs.push(out_path.display().to_string());
                zargs.push("--print-i64".into());
                delegate_polyglot_passthrough(&zargs);
                return;
            }
            if files.iter().any(|f| is_polyglot_target(f)) {
                let eff_opt = match opt_level.as_deref() {
                    Some("0") => 0u8,
                    Some("1") => 1u8,
                    Some("2") => 2u8,
                    Some(_) => 3u8,
                    None => 3u8,
                };
                delegate_polyglot_build(
                    &files,
                    out.as_deref(),
                    eff_opt,
                    cache_dir.as_deref(),
                    package.as_deref(),
                    bin_name.as_deref(),
                    &include_dirs,
                    &link_libs,
                );
                return;
            }
            if time_passes {
                axon_core::time_passes::enable();
            }
            cmd_build(
                files,
                out,
                release,
                opt_level,
                target,
                no_cache,
                cache_dir,
                freestanding,
                linker_script,
                emit_obj,
                emit_llvm,
                host,
                emit_manifest,
            )
        }
        Command::Goal {
            file,
            emit,
            iterate,
            ceiling,
        } => {
            apply_ceiling(ceiling, false);
            cmd_goal(file, emit, iterate)
        }
        Command::Run {
            file,
            require_contained,
            ceiling,
            verbose,
            source_fd,
            args,
        } => {
            apply_ceiling(ceiling, require_contained);
            cmd_run(file, args, verbose, source_fd)
        }
        Command::Fmt { files, check } => cmd_fmt(files, check),
        Command::Doc { files, out } => cmd_doc(files, out),
        Command::Lsp => cmd_lsp(),
        Command::ZeroBuild {
            inputs,
            output,
            entry,
            print_i64,
        } => {
            let mut zargs: Vec<String> = vec!["zero-build".into()];
            for f in &inputs {
                zargs.push(f.display().to_string());
            }
            zargs.push("-o".into());
            zargs.push(output.display().to_string());
            zargs.push("--entry".into());
            zargs.push(entry);
            if print_i64 {
                zargs.push("--print-i64".into());
            }
            delegate_polyglot_passthrough(&zargs);
        }
        Command::ZeroPtx { inputs, sm, output } => {
            let mut zargs: Vec<String> = vec!["zero-ptx".into()];
            for f in &inputs {
                zargs.push(f.display().to_string());
            }
            zargs.push("--sm".into());
            zargs.push(sm);
            if let Some(o) = output {
                zargs.push("-o".into());
                zargs.push(o.display().to_string());
            }
            delegate_polyglot_passthrough(&zargs);
        }
        Command::ZeroRdna35 {
            inputs,
            output,
            out_kfd_blob,
        } => {
            let mut zargs: Vec<String> = vec!["zero-rdna35".into()];
            for f in &inputs {
                zargs.push(f.display().to_string());
            }
            if let Some(o) = output {
                zargs.push("-o".into());
                zargs.push(o.display().to_string());
            }
            if let Some(b) = out_kfd_blob {
                zargs.push("--out-kfd-blob".into());
                zargs.push(b.display().to_string());
            }
            delegate_polyglot_passthrough(&zargs);
        }
        Command::KfdProbe => {
            delegate_polyglot_passthrough(&["kfd-probe".into()]);
        }
        Command::Cache { action } => cmd_cache(action),
        Command::Improve { action } => cmd_improve(action),
        Command::Ai { action } => cmd_ai(action),
        Command::Verify { file } => cmd_verify(file),
        Command::Target { action } => cmd_target(action),
        Command::Test {
            files,
            filter,
            jobs,
            json,
            completion_key_stdin,
            exact,
            seal,
            package,
            ceiling,
        } => {
            if !completion_key_stdin
                && seal.is_empty()
                && ceiling.is_none()
                && files.iter().any(|f| is_polyglot_target(f) || is_python_test_dir(f))
            {
                delegate_polyglot_test(&files, filter.as_deref(), package.as_deref(), exact);
                return;
            }
            apply_ceiling(ceiling, false);
            axon_core::resolver::set_sealed_module_dirs(&seal);
            cmd_test(files, filter, jobs, json, completion_key_stdin, exact)
        }
        Command::Replay {
            journal,
            diff,
            show_values,
        } => cmd_replay(journal, diff, show_values),
        Command::Reference { json } => cmd_reference(json),
        Command::Card {
            sha256,
            card_version,
        } => cmd_card(sha256, card_version),
        Command::Grammar { sha256 } => cmd_grammar(sha256),
        Command::Session {
            protocol,
            show_program,
            require_contained,
            transcript,
            ceiling,
        } => {
            apply_ceiling(ceiling, require_contained);
            cmd_session(protocol, show_program, transcript)
        }
        Command::Trace {
            func,
            path,
            json,
            ai,
            replay,
        } => {
            if let Some(run_id) = replay {
                cmd_trace_replay(run_id, path)
            } else if ai {
                cmd_trace_ai(func, path, json)
            } else {
                cmd_trace(func, path, json)
            }
        }
        Command::Complexity { file, json } => cmd_complexity(file, json),
        Command::Imports { file, json } => cmd_imports(file, json),
        Command::Caps {
            file,
            fn_name,
            base_dir,
            json,
        } => cmd_caps(file, fn_name, base_dir, json),
        Command::Intent { action } => cmd_intent(action),
        Command::Ast { action } => cmd_ast(action),
        Command::Deploy {
            file,
            gate,
            risk,
            json,
            quorum_dir,
            quorum_n,
            quorum_run_id,
            gates,
            allow_missing_gates,
            axon_vm_bin,
        } => cmd_deploy(
            file,
            gate,
            risk,
            json,
            quorum_dir,
            quorum_n,
            quorum_run_id,
            axon_vm_bin,
            gates,
            allow_missing_gates,
        ),
        Command::Redteam { file, json } => cmd_redteam(file, json),
        Command::NeuralCompile {
            file,
            fn_name,
            out,
            overflow,
            json,
        } => cmd_neural_compile(file, fn_name, out, overflow, json),
    }
}

// ── parse ─────────────────────────────────────────────────────────────────────

/// `axon parse` emits the AST as JSON, which needs serde — only available when
/// built with the `serde-json` feature.
#[cfg(not(feature = "serde-json"))]
fn cmd_parse(_file: PathBuf) {
    eprintln!("error: `axon parse` (JSON AST output) requires building axon with the `serde-json` feature.");
    process::exit(1);
}

#[cfg(feature = "serde-json")]
fn cmd_parse(file: PathBuf) {
    // Fix 5: validate .ax extension.
    validate_ax_extension(&file);

    let src = read_source(&file);
    match parse_source(&src) {
        // Fix 4: output JSON via the lib function (not serde_json directly in
        // the binary, which would overflow the trait-solver with inkwell).
        Ok(program) => match axon_core::program_to_json(&program) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("error serialising AST to JSON: {e}");
                process::exit(1);
            }
        },
        Err(e) => {
            eprintln!("error: {e}");
            // Exit 2 = compile error (parse error).
            process::exit(2);
        }
    }
}

// ── complexity ──────────────────────────────────────────────────────────────

/// `axon complexity <file> [--json]` — report the AST description-length (MDL)
/// metric per function and for the whole program. Syntactic only (no type-check),
/// so it works on in-progress code. Exit 2 on a parse error.
fn cmd_complexity(file: PathBuf, json: bool) {
    use axon_core::complexity::program_complexity;
    validate_ax_extension(&file);
    let src = read_source(&file);
    let program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    let pc = program_complexity(&program);
    let path = file.display().to_string();

    if json {
        // Hand-built stable JSON (`axon-complexity/1`) — no serde (never link
        // serde+codegen). A future goal/agent loop parses this.
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let mut out = String::new();
        out.push_str("{\"schema\":\"axon-complexity/1\",\"file\":\"");
        out.push_str(&esc(&path));
        out.push_str("\",\"total\":");
        out.push_str(&format!(
            "{{\"bits\":{},\"nodes\":{},\"depth\":{}}}",
            pc.total.bits, pc.total.nodes, pc.total.depth
        ));
        out.push_str(",\"functions\":[");
        for (i, (name, c)) in pc.functions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"name\":\"{}\",\"bits\":{},\"nodes\":{},\"depth\":{}}}",
                esc(name),
                c.bits,
                c.nodes,
                c.depth
            ));
        }
        out.push_str("],\"by_kind\":{");
        for (i, (kind, bits)) in pc.by_kind.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":{}", esc(kind), bits));
        }
        out.push_str("}}");
        println!("{out}");
        return;
    }

    // Human table.
    println!("{path}");
    println!(
        "  {:<28} {:>10} {:>8} {:>6}",
        "function", "bits", "nodes", "depth"
    );
    println!("  {:-<28} {:->10} {:->8} {:->6}", "", "", "", "");
    for (name, c) in &pc.functions {
        let shown = if name.chars().count() > 28 {
            format!("{}…", name.chars().take(27).collect::<String>())
        } else {
            name.clone()
        };
        println!(
            "  {:<28} {:>10} {:>8} {:>6}",
            shown, c.bits, c.nodes, c.depth
        );
    }
    println!("  {:-<28} {:->10} {:->8} {:->6}", "", "", "", "");
    println!(
        "  {:<28} {:>10} {:>8} {:>6}",
        "TOTAL", pc.total.bits, pc.total.nodes, pc.total.depth
    );
    if !pc.by_kind.is_empty() {
        let top: Vec<String> = pc
            .by_kind
            .iter()
            .take(3)
            .map(|(k, b)| format!("{k} {b}"))
            .collect();
        println!("  top cost by kind: {}", top.join(", "));
    }
}

// ── imports ─────────────────────────────────────────────────────────────────

/// `axon imports <file> [--json]` (G1c): the import closure the shared loader
/// records and its `imports_digest` (schema `axon-imports/1`). Before this,
/// nothing recorded which file a `use` resolved to.
fn cmd_imports(file: PathBuf, json: bool) {
    validate_ax_extension(&file);
    let src = read_source(&file);
    let (closure, digest) = import_closure_of(&src, &file);
    if json {
        println!(
            "{{\"schema\":\"axon-imports/1\",\"file\":{},\"imports_digest\":\"{digest}\",\"modules\":{}}}",
            json_str(&file.display().to_string()),
            closure_modules_json(&closure),
        );
        return;
    }
    println!("{}", file.display());
    println!("  imports_digest: {digest}");
    let mut mods: Vec<&axon_core::LoadedModule> = closure.modules.iter().collect();
    mods.sort_by(|a, b| a.name.cmp(&b.name));
    if mods.is_empty() {
        println!("  no imported modules");
    }
    for m in mods {
        println!(
            "  {}  {}  {}{}",
            m.name,
            axon_core::lockfile::module_hash(&m.bytes),
            m.path.display(),
            if m.sealed { "  [sealed]" } else { "" }
        );
    }
}

// ── caps ──────────────────────────────────────────────────────────────────────

/// `axon caps <file|-> [--fn NAME] [--base-dir DIR] [--json]` (R0a): what the
/// program, or one fn transitively, can exercise — schema `axon-caps/1`.
///
/// The program goes through the same load + check pipeline as `axon check`, so
/// imports are merged by the shared loader before the walk. A parse or type
/// error is exit 2 with the diagnostics; a `@[contained]` violation is NOT —
/// reporting the capability a fn reaches outside its grant is this verb's job,
/// and refusing to report it would hide exactly that.
fn cmd_caps(file: PathBuf, fn_name: Option<String>, base_dir: Option<PathBuf>, json: bool) {
    let stdin_mode = file.as_os_str() == "-";
    let src = if stdin_mode {
        let mut s = String::new();
        if let Err(e) = std::io::Read::read_to_string(&mut std::io::stdin(), &mut s) {
            eprintln!("error: cannot read the program from stdin: {e}");
            process::exit(2);
        }
        s
    } else {
        validate_ax_extension(&file);
        read_source(&file)
    };
    // Read before moving: the file path is the caller's, relative to the
    // directory it was invoked from; `use` resolution is relative to DIR.
    // DIR is also the entry directory searched last for modules (LF-4: the
    // file itself may be staged elsewhere, e.g. cortex's temp copy), taken
    // absolute before the move so a relative DIR still names it.
    let entry_dir: Option<PathBuf> = match &base_dir {
        Some(dir) => {
            let abs = std::path::absolute(dir).unwrap_or_else(|_| dir.clone());
            if let Err(e) = std::env::set_current_dir(dir) {
                eprintln!("error: --base-dir {}: {e}", dir.display());
                process::exit(2);
            }
            Some(abs)
        }
        None => axon_core::entry_dir_of(&file).map(Path::to_path_buf),
    };
    let use_json = json || !std::io::stderr().is_terminal();
    let mut program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            if use_json {
                eprintln!("{}", diag.json());
            } else {
                eprintln!("error: {}", diag.display());
            }
            process::exit(2);
        }
    };
    let (located, _ictx, _closure) =
        run_check_pipeline_located(&mut program, &src, &file, entry_dir.as_deref());
    let fatal: Vec<&axon_core::PipelineDiagnostic> = located
        .iter()
        .filter(|d| d.severity == "error" && !is_capability_code(&d.code))
        .collect();
    if !fatal.is_empty() {
        for d in fatal {
            if use_json {
                eprintln!("{}", d.json());
            } else {
                eprintln!("error: {}", d.display());
            }
        }
        process::exit(2);
    }
    let Some(reach) = axon_core::capabilities::reachable_capabilities(&program, fn_name.as_deref())
    else {
        eprintln!(
            "error: no fn named {}",
            fn_name.as_deref().unwrap_or_default()
        );
        process::exit(2);
    };
    let list = |set: &std::collections::BTreeSet<String>| -> String {
        set.iter()
            .map(|s| json_str(s))
            .collect::<Vec<_>>()
            .join(",")
    };
    if json {
        println!(
            "{{\"schema\":\"axon-caps/1\",\"file\":{},\"fn\":{},\"capabilities\":[{}],\"effects\":[{}],\"unknown\":{}}}",
            json_str(&file.display().to_string()),
            fn_name.as_deref().map_or_else(|| "null".to_string(), json_str),
            list(&reach.capabilities),
            list(&reach.effects),
            reach.unknown,
        );
        return;
    }
    let join = |set: &std::collections::BTreeSet<String>| -> String {
        if set.is_empty() {
            "(none)".to_string()
        } else {
            set.iter().cloned().collect::<Vec<_>>().join(", ")
        }
    };
    match &fn_name {
        Some(n) => println!("{} fn {n}", file.display()),
        None => println!("{}", file.display()),
    }
    println!("  capabilities: {}", join(&reach.capabilities));
    println!("  effects: {}", join(&reach.effects));
    if reach.unknown {
        println!("  unknown: the walk reached something it cannot classify (deny by default)");
    }
}

/// The `@[contained]` diagnostics (E1001-E1005): a property of the program's
/// own grants, not a reason its capabilities cannot be computed.
fn is_capability_code(code: &str) -> bool {
    matches!(code, "E1001" | "E1002" | "E1003" | "E1004" | "E1005")
}

// ── check ─────────────────────────────────────────────────────────────────────

#[cfg(feature = "smt")]
fn compute_discharged_for_check(
    program: &axon_core::ast::Program,
    emit_summary: bool,
) -> axon_core::verify::Discharged {
    let mut refinements: std::collections::HashMap<String, axon_core::ast::Expr> =
        std::collections::HashMap::new();
    for item in &program.items {
        if let axon_core::ast::Item::RefineDef(r) = item {
            refinements.insert(r.name.clone(), (*r.predicate).clone());
        }
    }
    if let Err((code, msg)) = axon_core::smt::check_mint_tcb_obligation() {
        let line = format!("{code}: {msg}");
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "tcb", 2, &line);
    }
    if let Err((code, msg)) = axon_core::smt::check_tcb_attestation() {
        let line = format!("{code}: {msg}");
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "tcb", 2, &line);
    }
    let d = axon_core::smt::discharge(program, &refinements);
    if emit_summary && d.total() > 0 {
        eprintln!(
            "axon: SMT discharged {} runtime obligation(s) statically (checks elided)",
            d.total()
        );
    }
    d
}

#[cfg(not(feature = "smt"))]
fn compute_discharged_for_check(
    _program: &axon_core::ast::Program,
    _emit_summary: bool,
) -> axon_core::verify::Discharged {
    axon_core::verify::Discharged::default()
}

fn cmd_check(file: PathBuf, json_flag: bool, locked: bool, effects_strict: bool, diag_json: bool) {
    use axon_core::time_passes;
    // AX-36: `--time-passes` reports after the diagnostics, on every exit path.
    // JSON only on an explicit `--json` — the pipe auto-detection below is for
    // diagnostics, and a harness reading `time:` lines must not see the format
    // change because it captured stderr.
    let exit = |code: i32| -> ! {
        time_passes::emit("check", json_flag);
        process::exit(code)
    };

    // Fix 5: validate .ax extension.
    validate_ax_extension(&file);

    let src = time_passes::time("read", || read_source(&file));

    // Parse first. R8: use the LOCATED parse so a parse error resolves to a
    // line:col (previously span-less). The byte offset → (line,col) via the
    // SourceMap, emitted as a structured PipelineDiagnostic JSON.
    let use_json_early = json_flag || !std::io::stderr().is_terminal();
    let parsed = time_passes::time("parse", || parse_source_located_cli(&src, &file));
    let mut program = match parsed {
        Ok(p) => p,
        Err(diag) => {
            // `--json` forces JSON even on a tty; otherwise this is exactly
            // `emit_pipeline_diag`'s rule, which `run` also uses.
            if use_json_early {
                eprintln!("{}", diag.json());
            } else {
                eprintln!("error: {}", diag.display());
            }
            exit(2);
        }
    };

    // Pipe detection: if stderr is not a terminal, switch to JSON automatically.
    let use_json = json_flag || !std::io::stderr().is_terminal();

    // R6 §4.4 import-edge capability check (E1203): before the pipeline merges
    // imports into one program, compare the (still-separate) imported modules
    // against the importer's @[contained] grant ceiling. A `@[contained]`
    // program that imports a module exercising a capability it doesn't grant is
    // rejected (the import-edge extension of I-11). Uncontained importers have
    // no ceiling, so this is a no-op for them (back-compat).
    // Transitive: the import-edge cap check + --locked verification cover the
    // whole `use` closure, so a deeply-nested import can't slip a capability or
    // a tampered byte past the gate (R6).
    let (import_cap_errors, lock_errors) = time_passes::time("imports", || {
        let search_dirs = axon_core::axon_search_dirs(
            std::env::current_exe().ok().as_deref(),
            axon_core::entry_dir_of(&file),
        );
        let (resolved_imports, _unresolved) =
            axon_core::resolve_use_files_transitive(&program, &search_dirs);
        let mut import_cap_errors: Vec<String> = Vec::new();
        for m in &resolved_imports {
            if let Ok(src) = std::str::from_utf8(&m.bytes) {
                if let Ok(imported) = parse_source(src) {
                    for e in axon_core::capabilities::check_import_capabilities(
                        &program, &m.name, &imported,
                    ) {
                        import_cap_errors.push(format!("[{}] {}", e.code, e.message));
                    }
                }
            }
        }

        // R6 §4.2 — `--locked`: every import must match `axon.lock`. In --locked
        // mode a missing entry (E1202) or a hash mismatch (E1201) is FATAL. In
        // dev mode a missing lock entry is only W1210 (a warning — bytes
        // unverified/unaudited), so existing programs without a lockfile keep
        // working until a user opts in.
        let lock_errors = check_locked_imports(&file, &resolved_imports, locked, use_json, false);
        (import_cap_errors, lock_errors)
    });

    // Type-check pipeline. R8 typed end-to-end: use the LOCATED form so the
    // JSON a tool/agent consumes carries file/line/col (resolved from each
    // typed diagnostic's byte-span against the source), not just code+message.
    let (located, _infer_ctx, _closure) =
        run_check_pipeline_located(&mut program, &src, &file, axon_core::entry_dir_of(&file));
    // M5: accepted-`mut` notes ride on the same channel and schema as every
    // other diagnostic, so a host parsing axon-diag/1 sees them without a
    // special case.
    let located: Vec<_> = time_passes::time("lint", || {
        located
            .into_iter()
            .chain(mut_notes(&src, &file))
            .chain(floor_division_warnings(&src, &file))
            .chain(empty_block_warnings(&src, &file))
            .collect()
    });
    // Import-cap (E1203) and lock (E1201/E1202/W1210) errors are file-level
    // strings with no span — they keep the string emit path.
    let mut string_errors = import_cap_errors;
    string_errors.extend(lock_errors);

    // Phase 6 §8 E1316: emit deprecation notices for @[contained] annotations
    // when --effects-strict is set. These are warnings only — they do not cause
    // a non-zero exit code unless paired with other errors. The notice points
    // users toward the Phase-6 `| {…}` effect-row syntax.
    if effects_strict {
        let strict = time_passes::time("effects", || {
            axon_core::effects::check_contained_strict(&program)
        });
        for warn in strict {
            if use_json {
                let d = axon_core::PipelineDiagnostic {
                    code: warn.code.to_string(),
                    message: warn.message.clone(),
                    file: file.display().to_string(),
                    line: 0,
                    col: 0,
                    severity: "warning".to_string(),
                    caret: String::new(),
                    expected: None,
                    found: None,
                    help: Some(
                        "replace `@[contained(...)]` with an effect-row clause `| {…}` on the fn signature".to_string(),
                    ),
                };
                eprintln!("{}", d.json());
            } else {
                eprintln!("warning: [{}] {}", warn.code, warn.message);
            }
        }
    }

    if located.is_empty() && string_errors.is_empty() {
        // Wave C1 (Option A): when `--diag-json` is set, discharge every
        // `requires`/`ensures` contract statically and print the `axon.diag/1`
        // report to stdout. Otherwise print nothing on success (Unix convention).
        let _discharged = compute_discharged_for_check(&program, diag_json);
        if diag_json {
            let report = axon_core::verify::discharge_requires_ensures(&program);
            println!("{}", report.to_diag_json());
        }
        exit(0);
    }

    time_passes::time("emit", || {
        for d in &located {
            if use_json {
                eprintln!("{}", d.json());
            } else {
                eprintln!("error: {}", d.display());
            }
        }
        for err in &string_errors {
            emit_error(err, use_json);
        }
    });
    let failed = !string_errors.is_empty() || located.iter().any(|d| d.severity == "error");
    // Fix 8: exit 2 for compile errors. A note or warning alone is not one (O-CS-04).
    exit(if failed { 2 } else { 0 });
}

// ── lock / verify-lock (R6) ─────────────────────────────────────────────────────

/// Path to the `axon.lock` that sits next to a source file.
fn lock_path_for(file: &Path) -> PathBuf {
    file.parent()
        .unwrap_or_else(|| Path::new("."))
        .join("axon.lock")
}

/// Resolve a program's direct `use`s to `(name, path, bytes)`, reporting parse
/// or unresolved-import failures with the right exit code. Shared by lock and
/// verify-lock.
fn resolve_modules_or_exit(file: &PathBuf) -> Vec<axon_core::ResolvedModule> {
    validate_ax_extension(file);
    let src = read_source(file);
    let program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            emit_error(&format!("{e}"), !std::io::stderr().is_terminal());
            process::exit(2);
        }
    };
    let search_dirs = axon_core::axon_search_dirs(
        std::env::current_exe().ok().as_deref(),
        axon_core::entry_dir_of(file),
    );
    // Transitive closure: lock/verify-lock must pin EVERY module that joins the
    // program (A uses B uses C → all three), not just the direct edge (R6).
    let (resolved, unresolved) = axon_core::resolve_use_files_transitive(&program, &search_dirs);
    if !unresolved.is_empty() {
        for name in &unresolved {
            emit_error(
                &format!(
                    "[{}] `{name}` could not be resolved from AXON_PATH — cannot lock an import whose file is missing",
                    axon_core::error::E0901
                ),
                !std::io::stderr().is_terminal(),
            );
        }
        process::exit(2);
    }
    resolved
}

/// `axon lock <file>` — hash each imported module and write `axon.lock`.
fn cmd_lock(file: PathBuf) {
    use axon_core::lockfile::{module_hash, write_lock, LockEntry};
    let resolved = resolve_modules_or_exit(&file);

    // R6 §4.3: audit each module's capability surface at acquisition time and
    // pin the verdict into the lockfile. The verdict is deterministic in the
    // bytes, so it is re-validated cheaply by hash on every build — no AI call
    // at compile time. A `denied` verdict (undeclared net) blocks the build
    // (E1204) unless re-locked with `--accept-flagged` once that lands.
    let entries: Vec<LockEntry> = resolved
        .iter()
        .map(|m| {
            let hash = module_hash(&m.bytes);
            let mut e = LockEntry::new(
                m.name.clone(),
                hash.clone(),
                format!("file:{}", m.path.display()),
            );
            // Audit the parsed module; an unparseable module gets no verdict
            // (its hash still pins the bytes; the parse error surfaces elsewhere).
            let verdict = std::str::from_utf8(&m.bytes)
                .ok()
                .and_then(|s| axon_core::parse_source(s).ok())
                .map(|p| axon_core::audit::audit_module(&p))
                .unwrap_or(axon_core::audit::Verdict::Clear);
            // Pin as `<verdict>:<hash-tail>` so a re-hash that changes the bytes
            // also invalidates the verdict (the verdict is about *these* bytes).
            e.audit = format!("{}:{}", verdict.as_str(), hash);
            e
        })
        .collect();

    // Surface non-clear verdicts to the user at lock time (informational —
    // `denied` becomes fatal only at build via E1204).
    for (m, e) in resolved.iter().zip(entries.iter()) {
        if !e.audit.starts_with("clear:") {
            let verdict = e.audit.split(':').next().unwrap_or("");
            eprintln!("axon: audit `{}` → {verdict}", m.name);
        }
    }

    let lock = lock_path_for(&file);
    let text = write_lock(&entries);
    if let Err(e) = std::fs::write(&lock, &text) {
        eprintln!("error writing {}: {e}", lock.display());
        process::exit(1);
    }
    println!(
        "axon: wrote {} ({} module{})",
        lock.display(),
        entries.len(),
        if entries.len() == 1 { "" } else { "s" }
    );
    process::exit(0);
}

/// `axon verify-lock <file>` — recompute hashes and compare to `axon.lock`.
/// E1201 on a content mismatch (tamper), E1202 on a missing entry, E1205 on a
/// malformed lockfile.
fn cmd_verify_lock(file: PathBuf) {
    use axon_core::lockfile::{module_hash, parse_lock};
    let resolved = resolve_modules_or_exit(&file);
    let lock = lock_path_for(&file);

    let text = match std::fs::read_to_string(&lock) {
        Ok(t) => t,
        Err(_) => {
            emit_error(
                &format!(
                    "[{}] no axon.lock next to {} — run `axon lock {}` first",
                    axon_core::error::E1202,
                    file.display(),
                    file.display()
                ),
                !std::io::stderr().is_terminal(),
            );
            process::exit(2);
        }
    };
    let parsed = match parse_lock(&text) {
        Ok(p) => p,
        Err((code, msg)) => {
            emit_error(&format!("[{code}] {msg}"), !std::io::stderr().is_terminal());
            process::exit(2);
        }
    };

    let mut failed = false;
    for m in &resolved {
        let found = module_hash(&m.bytes);
        match parsed.modules.iter().find(|e| e.name == m.name) {
            None => {
                emit_error(
                    &format!(
                        "[{}] `{}` is not in axon.lock — run `axon lock {}` (or restore the removed entry)",
                        axon_core::error::E1202,
                        m.name,
                        file.display()
                    ),
                    !std::io::stderr().is_terminal(),
                );
                failed = true;
            }
            Some(entry) if entry.hash != found => {
                emit_error(
                    &format!(
                        "[{}] content hash mismatch for `{}`: locked {}, found {} — the module's bytes changed since axon.lock was written; run `axon lock {}` to accept or restore the file",
                        axon_core::error::E1201,
                        m.name,
                        entry.hash,
                        found,
                        file.display()
                    ),
                    !std::io::stderr().is_terminal(),
                );
                failed = true;
            }
            Some(_) => {}
        }
    }
    if failed {
        process::exit(2);
    }
    println!(
        "axon: lock verified ({} module{})",
        resolved.len(),
        if resolved.len() == 1 { "" } else { "s" }
    );
    process::exit(0);
}

/// R6 §4.2 — verify a program's resolved imports against `axon.lock`.
///
/// In `--locked` (CI) mode every import is FATAL-checked: a module with no lock
/// entry → **E1202**, a module whose bytes don't match the locked hash →
/// **E1201**. Returns these as error strings that join the check's error list.
///
/// In dev mode (`locked == false`) a missing lock entry is a **W1210** warning
/// (printed immediately, non-fatal) so existing programs without a lockfile keep
/// working — the import bytes are simply flagged as unverified/unaudited. A
/// hash *mismatch* is still surfaced as W1210 in dev mode (the lockfile exists
/// and disagrees — worth warning), but only `--locked` makes it fatal.
fn check_locked_imports(
    file: &Path,
    resolved: &[axon_core::ResolvedModule],
    locked: bool,
    use_json: bool,
    // When true, report ONLY a hash mismatch (tamper) and stay silent about a
    // missing lock entry. `axon run` uses this: a program with imports and no
    // lockfile is the ordinary dev case and must not warn on every run, but a
    // lockfile that EXISTS and disagrees is never noise — the author opted into
    // verification and a mismatch is exactly what they asked to hear about.
    tamper_only: bool,
) -> Vec<String> {
    use axon_core::lockfile::{module_hash, parse_lock};
    if resolved.is_empty() {
        return Vec::new();
    }
    let lock_path = file
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("axon.lock");
    let parsed = match std::fs::read_to_string(&lock_path) {
        Ok(text) => match parse_lock(&text) {
            Ok(p) => Some(p),
            Err((code, msg)) => {
                // A malformed lockfile is fatal under --locked, a warning in dev.
                if locked {
                    return vec![format!("[{code}] {msg}")];
                }
                emit_error(
                    &format!(
                        "[{}] {msg} (lockfile ignored in dev mode)",
                        axon_core::error::W1210
                    ),
                    use_json,
                );
                None
            }
        },
        Err(_) => None, // no lockfile
    };

    let mut errors: Vec<String> = Vec::new();
    for m in resolved {
        let found = module_hash(&m.bytes);
        let entry = parsed
            .as_ref()
            .and_then(|p| p.modules.iter().find(|e| e.name == m.name));
        match entry {
            Some(e) if e.hash == found => {
                // R6 §4.3: hash matches; re-validate the pinned audit verdict by
                // hash (no AI call). A `denied:<hash>` verdict whose hash still
                // matches these bytes fails the build with E1204 — un-audited
                // exfiltration surface never executes. Always enforced (not just
                // under --locked): once a module is locked with a denied verdict,
                // running it is a hard error regardless of mode.
                let (verdict, vhash) = e.audit.split_once(':').unwrap_or(("", ""));
                if verdict == "denied" && vhash == found {
                    errors.push(format!(
                        "[{}] import `{}` was denied by capability audit: {} — see `axon audit {}` or re-lock with `--accept-flagged` after review",
                        axon_core::error::E1204,
                        m.name,
                        std::str::from_utf8(&m.bytes)
                            .ok()
                            .and_then(|s| axon_core::parse_source(s).ok())
                            .map(|p| axon_core::audit::verdict_reason(&p, axon_core::audit::Verdict::Denied))
                            .unwrap_or_else(|| "undeclared network surface".to_string()),
                        m.name,
                    ));
                }
            }
            Some(e) => {
                // Hash mismatch: tamper. Fatal under --locked (E1201), warn in dev.
                let msg = format!(
                    "content hash mismatch for `{}`: locked {}, found {} — run `axon lock {}` to accept or restore the file",
                    m.name, e.hash, found, file.display()
                );
                if locked {
                    errors.push(format!("[{}] {msg}", axon_core::error::E1201));
                } else {
                    emit_error(&format!("[{}] {msg}", axon_core::error::W1210), use_json);
                }
            }
            None if tamper_only => {}
            None => {
                // No lock entry. Fatal under --locked (E1202), warn in dev (W1210).
                if locked {
                    errors.push(format!(
                        "[{}] `{}` is not in axon.lock — run `axon add {} <path>` (or drop --locked for dev)",
                        axon_core::error::E1202, m.name, m.name
                    ));
                } else {
                    emit_error(
                        &format!(
                            "[{}] `{}` imported without a lock entry — bytes are unverified and unaudited; run `axon lock {}`",
                            axon_core::error::W1210, m.name, file.display()
                        ),
                        use_json,
                    );
                }
            }
        }
    }
    errors
}

/// Verify that imported modules still hash to what `axon.lock` pinned — for the
/// verbs that CONSUME a program rather than merely check one.
///
/// `axon check` did this and nothing else did, so the verification happened on
/// the verb that type-checks and NOT on the verbs that execute, test against,
/// compile into a shipping binary, or deploy. A module whose bytes changed after
/// `axon lock` therefore ran, passed its tests, and linked — silently.
///
/// Always TAMPER-ONLY: a missing lock entry says nothing here. A program with
/// imports and no lockfile is the ordinary dev state (11 of the shipped examples
/// import something), and warning on it would put W1210 on the common case until
/// people stopped reading it. A lockfile that EXISTS and disagrees is different
/// in kind: the author opted into verification, and a mismatch is precisely what
/// they asked to be told.
///
/// `fatal` splits authoring from shipping, the same way `AXON_STRICT` does a few
/// lines into `cmd_deploy`: `run`/`test`/`build` warn (W1210), `deploy` refuses
/// (E1201). Deploying bytes that disagree with the lockfile is the exact event a
/// lockfile exists to prevent, so that is the one place silence-or-warning is not
/// a defensible answer.
///
/// `fatal` governs the TAMPER verdict only. A `denied:` capability audit (E1204)
/// comes back in every mode, because a denied module is not a stale one — it is
/// one a review already rejected — and `check_locked_imports` says so in its own
/// comment: "once a module is locked with a denied verdict, running it is a hard
/// error regardless of mode". That was not true of `axon run`, the verb the
/// sentence names. Callers must therefore REPORT what comes back rather than
/// discard it; `report_lock_errors` is the shared way to do that.
fn verify_lock_tamper(
    file: &Path,
    program: &axon_core::ast::Program,
    fatal: bool,
    use_json: bool,
) -> Vec<String> {
    let search_dirs = axon_core::axon_search_dirs(
        std::env::current_exe().ok().as_deref(),
        axon_core::entry_dir_of(file),
    );
    let (resolved, _unresolved) = axon_core::resolve_use_files_transitive(program, &search_dirs);
    check_locked_imports(file, &resolved, fatal, use_json, true)
}

/// Print whatever `verify_lock_tamper` returned and refuse, or return if clean.
///
/// Anything in that vector is fatal by construction: in warn mode the advisory
/// diagnostics were already emitted as W1210 and are NOT in it, so a non-empty
/// result means a denied capability audit (E1204) or a malformed lockfile —
/// verdicts rather than staleness.
fn report_lock_errors(errors: &[String], use_json: bool) {
    if errors.is_empty() {
        return;
    }
    for e in errors {
        emit_error(e, use_json);
    }
    outcome::exit_with_outcome(outcome::Kind::Compile, "lock", 2, &errors[0]);
}

// ── improve (R10 self-improving compiler) ────────────────────────────────────────

/// Default manifest path: `./passes.manifest`.
fn manifest_path(explicit: Option<PathBuf>) -> PathBuf {
    explicit.unwrap_or_else(|| PathBuf::from("passes.manifest"))
}

/// Load a corpus of pure-compute programs from a directory of `.ax` files.
/// Members that fail to parse are skipped (a corpus is "programs that run",
/// not a parser test). Sorted by filename so the corpus hash is stable.
fn load_corpus(dir: &Path) -> Vec<(String, Vec<u8>, axon_core::ast::Program)> {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("ax"))
            .collect(),
        Err(e) => {
            eprintln!(
                "axon improve: cannot read corpus dir {}: {e}",
                dir.display()
            );
            process::exit(2);
        }
    };
    files.sort();
    let mut corpus = Vec::new();
    for f in files {
        let Ok(bytes) = std::fs::read(&f) else {
            continue;
        };
        let Ok(src) = std::str::from_utf8(&bytes) else {
            continue;
        };
        if let Ok(program) = parse_source(src) {
            // Only keep programs with a `main` (runnable by the G1 oracle).
            let has_main = program
                .items
                .iter()
                .any(|it| matches!(it, axon_core::ast::Item::FnDef(fd) if fd.name == "main"));
            // The G1 oracle proves a pass is behavior-preserving by comparing
            // program OUTPUT — which is only meaningful for DETERMINISTIC, pure-
            // compute programs. Exclude any member that does I/O (fs/net/exec: its
            // output depends on external mutable state — e.g. file_roundtrip.ax
            // read/writes a shared /tmp file that RACES under parallel verification,
            // making G1 falsely reject a valid pass) or uses a non-deterministic
            // builtin (clock/RNG/host input). This is the "pure-compute" contract
            // this fn's doc-comment already promises, now enforced.
            let pure = axon_core::capabilities::program_capabilities(&program).is_empty()
                && ![
                    "now_ms",
                    "now_ns",
                    "random_i64",
                    "random_f64",
                    "host_await",
                    "read_line",
                ]
                .iter()
                .any(|b| src.contains(b));
            if has_main && pure {
                let name = f
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("?")
                    .to_string();
                corpus.push((name, bytes, program));
            }
        }
    }
    corpus
}

/// R10 AI-driven discovery (the `--ai` path). Builds the AI proposer, runs
/// `discover_with_ai` (which validates every selection against the closed
/// registry — unknown name → E1407), and writes one proposal per accepted
/// template, stamped with its discovery origin (`proposed_by`) for the audit
/// trail. Deterministic under `AXON_AI_MOCK=1`.
fn cmd_improve_discover_ai(programs: &[axon_core::ast::Program], dir: &Path) {
    use axon_core::improve::{discover_with_ai, DiscoveryMode};

    // The proposer seam. The AI's output is validated identically against the
    // closed registry no matter its source, so a live (or compromised) model
    // gains nothing — it can only NAME a template; an unknown name is E1407, and
    // a known one still runs the full four-gate firewall before it can graduate.
    //
    //   - AXON_AI_MOCK   → deterministic stub (reproducible CI/tests).
    //   - live (asi-runtime + ANTHROPIC_API_KEY) → ask the model to pick from the
    //     menu via the ai_discovery_prompt; the model id is recorded for audit.
    type Proposer = Box<dyn Fn(&str) -> String>;
    let mock = axon_core::interp::ai_mock_enabled();
    let (mode, proposer): (DiscoveryMode, Proposer) = if mock {
        (
            DiscoveryMode::Mock,
            // Stub: offer the menu; the static cross-check in discover_with_ai
            // drops a template with no real sites, so this can't fabricate one.
            Box::new(|_prompt: &str| axon_core::improve_templates::template_names().join("\n")),
        )
    } else {
        // Live: route the menu+digest prompt to the model. Its raw reply is
        // parsed for candidate template names and validated against the registry.
        #[cfg(feature = "asi-runtime")]
        {
            // A template pick is a decision: the cheap tier's model (Haiku 5.5
            // unless overridden), resolved exactly as the `ai_extract_*` paths
            // resolve theirs. The id recorded in `proposed_by` is the one sent.
            let model = axon_ai::decision_model();
            (
                DiscoveryMode::Ai {
                    model: model.clone(),
                },
                Box::new(move |prompt: &str| {
                    match axon_ai::complete_with_model(prompt, &model) {
                        Ok(reply) => reply,
                        // A failed call proposes nothing (empty reply → no candidates).
                        Err(e) => {
                            eprintln!("axon improve discover --ai: model call failed: {e}");
                            String::new()
                        }
                    }
                }),
            )
        }
        #[cfg(not(feature = "asi-runtime"))]
        {
            eprintln!(
                "axon improve discover --ai: live AI discovery needs the `asi-runtime` \
                 feature + ANTHROPIC_API_KEY — or run with AXON_AI_MOCK=1 for the \
                 deterministic path"
            );
            process::exit(2);
        }
    };

    let proposals = match discover_with_ai(programs, proposer.as_ref(), mode) {
        Ok(p) => p,
        Err(e) => {
            // E1407: the (mock/live) AI named a template outside the registry.
            eprintln!("axon improve discover --ai: [{}] {}", e.code, e.message);
            process::exit(2);
        }
    };

    if proposals.is_empty() {
        println!(
            "axon improve discover --ai: no applicable templates in {} — nothing to propose",
            dir.display()
        );
        process::exit(0);
    }

    let pdir = PathBuf::from("proposals");
    if let Err(e) = std::fs::create_dir_all(&pdir) {
        eprintln!("axon improve discover --ai: cannot create proposals/: {e}");
        process::exit(1);
    }
    for prop in &proposals {
        // Deterministic filename (no timestamp — red-team advisory): one
        // proposal per template name, overwrite semantics like the static path.
        let ppath = pdir.join(format!("{}.proposal", prop.template));
        let body = format!(
            "# axon improve proposal (UNPRIVILEGED — grants nothing)\n\
             name = {}\n\
             description = {}\n\
             opportunities = {}\n\
             members_affected = {}\n\
             corpus = {}\n\
             proposed_by = {}:{}\n\
             reasoning = {}\n\
             # Next: `axon improve verify --pass {}` runs the four gates; only a\n\
             # multi-sig `axon improve graduate {} --proposed-by {}:{}` adds it.\n",
            prop.template,
            axon_core::improve_templates::get_template(&prop.template)
                .map(|t| t.description)
                .unwrap_or(""),
            prop.opportunities,
            prop.members_affected,
            dir.display(),
            prop.mode.mode_str(),
            prop.mode.model_str(),
            prop.reasoning,
            prop.template,
            prop.template,
            prop.mode.mode_str(),
            prop.mode.model_str(),
        );
        if let Err(e) = std::fs::write(&ppath, &body) {
            eprintln!(
                "axon improve discover --ai: cannot write {}: {e}",
                ppath.display()
            );
            process::exit(1);
        }
        println!(
            "axon improve discover --ai: proposed `{}` ({} site(s) across {} member(s)) [origin: {}:{}]",
            prop.template, prop.opportunities, prop.members_affected,
            prop.mode.mode_str(), prop.mode.model_str(),
        );
        println!(
            "  wrote {} — a proposal grants nothing; run `axon improve verify --pass {}` next",
            ppath.display(),
            prop.template
        );
    }
    process::exit(0);
}

fn cmd_improve(action: ImproveAction) {
    use axon_core::improve::{verify_pass_with, PerfStatus, VerifyOptions};
    use axon_core::manifest::{
        corpus_hash, graduate, parse_manifest, pass_hash, verify_hash, write_manifest, Manifest,
        PassEntry, PerfClaim,
    };

    match action {
        ImproveAction::Discover { corpus, ai } => {
            // Discovery is the UNPRIVILEGED proposal side (R10 §3/§4): scan the
            // corpus for a candidate optimization and WRITE a proposal. It grants
            // nothing — only `verify` (four gates) then a multi-sig `graduate`
            // can turn a proposal into a runnable pass. This slice detects the
            // canonical safe optimization (arithmetic-identity simplification).
            let dir = corpus.unwrap_or_else(|| PathBuf::from("examples"));
            let members = load_corpus(&dir);
            if members.is_empty() {
                eprintln!(
                    "axon improve discover: no runnable .ax programs in {}",
                    dir.display()
                );
                process::exit(2);
            }
            let programs: Vec<axon_core::ast::Program> =
                members.iter().map(|(_, _, p)| p.clone()).collect();

            if ai {
                cmd_improve_discover_ai(&programs, &dir);
                return;
            }

            match axon_core::improve::discover_arith_identities(&programs) {
                Some(prop) => {
                    // Write the proposal (pure data — NOT executable). The
                    // proposals/ dir is the unprivileged staging area `verify`
                    // reads; nothing here is added to the pass manifest.
                    let pdir = PathBuf::from("proposals");
                    if let Err(e) = std::fs::create_dir_all(&pdir) {
                        eprintln!("axon improve discover: cannot create proposals/: {e}");
                        process::exit(1);
                    }
                    let ppath = pdir.join(format!("{}.proposal", prop.name));
                    let body = format!(
                        "# axon improve proposal (UNPRIVILEGED — grants nothing)\n\
                         name = {}\n\
                         description = {}\n\
                         opportunities = {}\n\
                         members_affected = {}\n\
                         corpus = {}\n\
                         # Next: `axon improve verify` runs the four gates; only a\n\
                         # multi-sig `axon improve graduate` adds it to the manifest.\n",
                        prop.name,
                        prop.description,
                        prop.opportunities,
                        prop.members_affected,
                        dir.display(),
                    );
                    if let Err(e) = std::fs::write(&ppath, &body) {
                        eprintln!(
                            "axon improve discover: cannot write {}: {e}",
                            ppath.display()
                        );
                        process::exit(1);
                    }
                    println!(
                        "axon improve discover: proposed `{}` — {} ({} site(s) across {} member(s))",
                        prop.name, prop.description, prop.opportunities, prop.members_affected
                    );
                    println!(
                        "  wrote {} (a proposal grants nothing — run `axon improve verify` next)",
                        ppath.display()
                    );
                    process::exit(0);
                }
                None => {
                    println!(
                        "axon improve discover: no arithmetic-identity opportunities in {} — nothing to propose",
                        dir.display()
                    );
                    process::exit(0);
                }
            }
        }

        ImproveAction::Verify {
            corpus,
            perf,
            pass,
            spec,
        } => {
            // The RewriteSpec DSL path ("passes as DATA"): the proposer emits a
            // spec (one rule name per line); we VALIDATE it (E15xx, fail-closed:
            // unknown rule / empty / over-budget), COMPILE it with the reviewed
            // evaluator, and run the SAME four gates. The AI never authors Rust —
            // it composes the closed, reviewed rule vocabulary as data. Compiled
            // into an owned closure (so it outlives the match) when `--spec` is set.
            let dsl_pass: Option<DslPass> = if let Some(spec_path) = &spec {
                let text = match std::fs::read_to_string(spec_path) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!(
                            "axon improve verify: cannot read spec {}: {e}",
                            spec_path.display()
                        );
                        process::exit(2);
                    }
                };
                let rs = match axon_core::rewrite_dsl::RewriteSpec::parse(&text) {
                    Ok(rs) => rs,
                    Err(e) => {
                        eprintln!(
                            "axon improve verify: [{}] invalid RewriteSpec: {}",
                            e.code, e.message
                        );
                        process::exit(2);
                    }
                };
                if let Err(e) = rs.validate() {
                    eprintln!(
                        "axon improve verify: [{}] RewriteSpec rejected: {}",
                        e.code, e.message
                    );
                    process::exit(2);
                }
                let names: Vec<&str> = rs.rules.iter().map(|r| r.name()).collect();
                println!("axon improve verify — spec (DSL): [{}]", names.join(", "));
                Some(Box::new(axon_core::rewrite_dsl::compile(&rs)))
            } else {
                None
            };

            // Validate the pass name against the closed registry FIRST — before
            // any corpus I/O. `identity` (default) is the G1/G3 baseline; every
            // other name MUST resolve in `improve_templates::TEMPLATES` (the
            // single source of truth — red-team must-fix #1/#4: pass lookup is
            // by name in TEMPLATES, never dynamic/file-based). An unknown name →
            // E1407, fail-closed, so it never reaches the verifier with an
            // undefined pass (and the error is the same regardless of corpus).
            let pass_name = pass.unwrap_or_else(|| "identity".to_string());
            let identity: &axon_core::improve::Pass = &|p: &axon_core::ast::Program| p.clone();
            let template_pass: &axon_core::improve::Pass = if pass_name == "identity" {
                identity
            } else {
                match axon_core::improve_templates::get_pass_for_template(&pass_name) {
                    Some(p) => p,
                    None => {
                        eprintln!(
                            "axon improve verify: [{}] unknown pass `{pass_name}` — not in the \
                             template registry (known: identity, {:?})",
                            axon_core::error::E1407,
                            axon_core::improve_templates::template_names(),
                        );
                        process::exit(2);
                    }
                }
            };
            // The DSL spec (if any) takes precedence over the template pass.
            let the_pass: &axon_core::improve::Pass = if let Some(p) = &dsl_pass {
                p.as_ref()
            } else {
                template_pass
            };

            let dir = corpus.unwrap_or_else(|| PathBuf::from("examples"));
            let members = load_corpus(&dir);
            if members.is_empty() {
                eprintln!(
                    "axon improve verify: no runnable .ax programs in {}",
                    dir.display()
                );
                process::exit(2);
            }
            let programs: Vec<axon_core::ast::Program> =
                members.iter().map(|(_, _, p)| p.clone()).collect();
            if dsl_pass.is_none() {
                println!("axon improve verify — pass: {pass_name}");
            }
            let opts = VerifyOptions {
                measure_perf: perf,
                perf_trials: 5,
            };
            let rec = verify_pass_with(the_pass, &programs, &opts);

            let g = |r: &Result<(), axon_core::improve::VerifyError>| -> String {
                match r {
                    Ok(()) => "pass".to_string(),
                    Err(e) => format!("FAIL [{}] {}", e.code, e.message),
                }
            };
            println!(
                "axon improve verify — corpus: {} member(s) from {}",
                rec.members,
                dir.display()
            );
            println!("  G1 correctness : {}", g(&rec.g1_correctness));
            println!("  G2 safety      : {}", g(&rec.g2_safety));
            println!("  G3 regression  : {}", g(&rec.g3_regression));
            let perf_str = match &rec.g4_perf {
                PerfStatus::Unmeasured => "unmeasured (run with --perf to time)".to_string(),
                PerfStatus::Faster { improved, members } => {
                    format!("faster on {improved}/{members}")
                }
                PerfStatus::NotFaster {
                    regressed,
                    improved,
                } => {
                    format!("not faster (improved {improved}, regressed {regressed})")
                }
            };
            println!("  G4 perf        : {perf_str}");
            if rec.passed() {
                println!("axon improve verify: PASSED (correct + safe + non-regressing)");
                process::exit(0);
            } else {
                eprintln!(
                    "axon improve verify: REJECTED — {}",
                    rec.rejection().unwrap().message
                );
                process::exit(2);
            }
        }

        ImproveAction::Graduate {
            name,
            signers,
            corpus,
            manifest,
            proposed_by,
        } => {
            // BUG_HUNT / red-team must-fix #4: a graduated pass name MUST resolve
            // in the closed template registry (or be the `identity` baseline) —
            // a name absent from the registry is E1408 (manifest tampering /
            // version skew), refused before it can enter the manifest. Pass code
            // is ALWAYS looked up by name in TEMPLATES, never loaded dynamically.
            if name != "identity" && !axon_core::improve_templates::is_known_template(&name) {
                eprintln!(
                    "axon improve graduate: [{}] pass `{name}` is not in the template registry \
                     (known: {:?}) — refusing to graduate a name with no reviewed Rust pass \
                     (possible tampering or version skew)",
                    axon_core::error::E1408,
                    axon_core::improve_templates::template_names(),
                );
                process::exit(2);
            }
            // Build the content-addressed identifiers from the verified pass.
            // (In this slice the pass under graduation is the identity pass,
            // verified by `verify`; a real flow pins the discovered pass's
            // definition bytes.) corpus_hash pins the exact corpus it cleared
            // when `--corpus` is given; the multi-sig gate is independent of it.
            let id = pass_hash(name.as_bytes());
            let verified = verify_hash(format!("verify:{name}").as_bytes());
            let ch = match corpus {
                Some(dir) => {
                    let members = load_corpus(&dir);
                    let corpus_bytes: Vec<Vec<u8>> =
                        members.iter().map(|(_, b, _)| b.clone()).collect();
                    corpus_hash(&corpus_bytes)
                }
                None => corpus_hash(&[]),
            };

            // The multi-sig gate (E1404) — the I-12 firewall.
            let origin = proposed_by.unwrap_or_else(|| "static".to_string());
            let entry: PassEntry = match graduate(
                id,
                &name,
                verified,
                ch,
                &signers,
                PerfClaim::Unmeasured,
                origin,
            ) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("axon improve graduate: [{}] {}", e.code, e.message);
                    process::exit(2);
                }
            };

            let mpath = manifest_path(manifest);
            let mut m = match std::fs::read_to_string(&mpath) {
                Ok(t) => match parse_manifest(&t) {
                    Ok(m) => m,
                    Err((code, msg)) => {
                        eprintln!("axon improve graduate: [{code}] {msg}");
                        process::exit(2);
                    }
                },
                Err(_) => Manifest::new(),
            };
            let pass_id = entry.id.clone();
            m.insert(entry);
            if let Err(e) = std::fs::write(&mpath, write_manifest(&m)) {
                eprintln!(
                    "axon improve graduate: cannot write {}: {e}",
                    mpath.display()
                );
                process::exit(1);
            }
            println!(
                "axon improve graduate: `{name}` graduated as {pass_id}\n  signed by {} root Principals → {}",
                signers.len(),
                mpath.display()
            );
            process::exit(0);
        }

        ImproveAction::List { manifest } => {
            let mpath = manifest_path(manifest);
            let m = match std::fs::read_to_string(&mpath) {
                Ok(t) => match parse_manifest(&t) {
                    Ok(m) => m,
                    Err((code, msg)) => {
                        eprintln!("axon improve list: [{code}] {msg}");
                        process::exit(2);
                    }
                },
                Err(_) => {
                    println!(
                        "axon improve list: no manifest at {} (0 graduated passes)",
                        mpath.display()
                    );
                    process::exit(0);
                }
            };
            if m.passes.is_empty() {
                println!("axon improve list: 0 graduated passes");
            } else {
                println!("axon improve list: {} graduated pass(es)", m.passes.len());
                for p in &m.passes {
                    println!(
                        "  {} `{}` — perf:{} signed:[{}]\n    verified {} over corpus {}",
                        p.id,
                        p.name,
                        match p.perf_status {
                            PerfClaim::Unmeasured => "unmeasured",
                            PerfClaim::Faster => "faster",
                        },
                        p.graduated_by.join(", "),
                        p.verified,
                        p.corpus_hash,
                    );
                }
            }
            process::exit(0);
        }

        ImproveAction::Revert { id, manifest } => {
            let mpath = manifest_path(manifest);
            let mut m = match std::fs::read_to_string(&mpath) {
                Ok(t) => match parse_manifest(&t) {
                    Ok(m) => m,
                    Err((code, msg)) => {
                        eprintln!("axon improve revert: [{code}] {msg}");
                        process::exit(2);
                    }
                },
                Err(_) => {
                    eprintln!("axon improve revert: no manifest at {}", mpath.display());
                    process::exit(2);
                }
            };
            if m.revert(&id) {
                if let Err(e) = std::fs::write(&mpath, write_manifest(&m)) {
                    eprintln!("axon improve revert: cannot write {}: {e}", mpath.display());
                    process::exit(1);
                }
                println!("axon improve revert: removed {id} from {}", mpath.display());
                process::exit(0);
            } else {
                eprintln!("axon improve revert: no pass with id {id} in the manifest");
                process::exit(2);
            }
        }
    }
}

// ── ai (R3 policy inspection) ────────────────────────────────────────────────────

/// Read the value of a flat `key: value` arg from a fn's `@[ai(...)]` attribute
/// (the parser flattens the nested `policy(...)` group, so `tier`/`fallback`
/// arrive as `"tier: cheap"` / `"fallback: x"`). Mirrors the interpreter's
/// `current_ai_tier`/`current_ai_fallback` parsing so the CLI reports exactly
/// what a run would resolve.
fn ai_attr_value(fn_def: &axon_core::ast::FnDef, key: &str) -> Option<String> {
    let ai = fn_def.attrs.iter().find(|a| a.name == "ai")?;
    for arg in &ai.args {
        if let Some(rest) = arg.strip_prefix(&format!("{key}:")) {
            return Some(rest.trim().to_string());
        }
    }
    None
}

/// `axon ai policy <file>` — print the resolved policy per `@[ai]` fn as one
/// JSON line each: `{"fn","tier","fallback","model"}` (R3 §3.4). The tier +
/// model come from the SAME `ai_routing::Tier` table the interpreter uses, so
/// the CLI and the provenance never disagree. An unknown tier → E1302.
fn cmd_ai(action: AiAction) {
    use axon_core::ai_routing::Tier;
    let AiAction::Policy { file } = action;
    validate_ax_extension(&file);
    let src = read_source(&file);
    let program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            emit_error(&format!("{e}"), !std::io::stderr().is_terminal());
            process::exit(2);
        }
    };
    let mut reported = 0usize;
    let mut fns = 0usize;
    for item in &program.items {
        let axon_core::ast::Item::FnDef(f) = item else {
            continue;
        };
        fns += 1;
        if !f.attrs.iter().any(|a| a.name == "ai") {
            continue;
        }
        reported += 1;
        // Resolve the tier (default balanced); an unknown name is E1302.
        let tier = match ai_attr_value(f, "tier") {
            None => Tier::Balanced,
            Some(name) => match Tier::parse(&name) {
                Some(t) => t,
                None => {
                    emit_error(
                        &format!(
                            "[{}] unknown AI tier `{name}` on `{}` — configured tiers: {}",
                            axon_core::error::E1302,
                            f.name,
                            Tier::configured()
                        ),
                        !std::io::stderr().is_terminal(),
                    );
                    process::exit(2);
                }
            },
        };
        let (model, _ver) = tier.model();
        let fallback = ai_attr_value(f, "fallback").unwrap_or_default();
        // The BUDGET, from the same `budget_from_attrs` the interpreter's meter
        // and the native codegen refusal use -- so "is this fn metered?" has one
        // answer in the reporter too. It was omitted because R3's acceptance
        // list named `fn/tier/fallback/model` while the budget slice was still
        // pending (R3 s9, "budget slice -- Phase 7"); R3c's E1301 then landed
        // and this reporter was never revisited. The omission mattered: budget
        // is the field with enforcement teeth, so two fns that differ in whether
        // an ai_complete becomes FATAL printed IDENTICAL policy lines. An
        // inspector reaching for `axon ai policy` to answer "is this run capped?"
        // got a confident answer that could not express "no".
        //
        // Three distinct states, kept distinct:
        //   null      -- no `budget:` field; the fn is unmetered
        //   <number>  -- the ceiling; call n+1 is E1301
        //   "invalid" -- malformed: W1311 at runtime and the fn runs UNMETERED.
        // Rendering malformed as null would report it as a deliberate choice not
        // to meter, hiding the typo that silently disarmed the cap.
        let budget = match axon_core::ai_routing::budget_from_attrs(&f.attrs) {
            None => "null".to_string(),
            Some(Ok(n)) => n.to_string(),
            Some(Err(_)) => json_lit("invalid"),
        };
        println!(
            "{{\"fn\":{},\"tier\":{},\"fallback\":{},\"model\":{},\"budget\":{}}}",
            json_lit(&f.name),
            json_lit(tier.as_str()),
            json_lit(&fallback),
            json_lit(model),
            budget,
        );
    }
    // Silence is not an answer. A file with no `@[ai(policy)]` printed ZERO
    // BYTES and exited 0, which is indistinguishable from "the command did
    // nothing" or "I pointed it at the wrong file" — the same defect `axon
    // verify` had, where a program carrying MORE unproven obligations said LESS
    // than one carrying none.
    //
    // On stderr, deliberately: stdout is JSONL and a prose line in it would
    // break every consumer that parses this verb's output.
    if reported == 0 {
        eprintln!(
            "axon ai policy: no `@[ai(policy(...))]` on any of the {fns} function(s) in {} \
             — every AI call in this file is UNMETERED and untiered",
            file.display()
        );
    }
    process::exit(0);
}

/// Minimal JSON string literal for the CLI's hand-rolled output (no serde_json).
///
/// The `< 0x20` arm is not decoration. Without it a `\r` reached the output RAW
/// and the line was not valid JSON — reachable from ordinary source:
///
///   @[ai(policy(fallback: "a\rb"))]
///   axon ai policy -> {"fn":"q",...,"fallback":"a<0x0d>b",...}
///   python: Invalid control character at ... (char 38)
///
/// RFC 8259 forbids every character U+0000..U+001F raw in a string. Three of the
/// five hand-rolled escapers in this workspace already had this arm; this one and
/// `json_str` did not, which is what an inconsistently-copied helper looks like.
fn json_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ── verify (R9 SMT static proof) ─────────────────────────────────────────────────

/// `axon verify <file>` — statically prove each `@[verify]` bound via Z3.
/// With the `smt` feature: encodes each annotated fn and reports proven /
/// counterexample (E1102) / unsupported (W1103). Without it: a clear notice,
/// exit 0 (the binary still works everywhere; the proof is opt-in).
#[cfg(feature = "smt")]
fn cmd_verify(file: PathBuf) {
    use axon_core::smt::{prove_verify_bounds, ProofResult};
    validate_ax_extension(&file);
    let src = read_source(&file);
    let program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            emit_error(&format!("{e}"), !std::io::stderr().is_terminal());
            process::exit(2);
        }
    };
    let results = prove_verify_bounds(&program);
    // Phase 5 §4: collect refinement predicates so refinement-RETURN obligations
    // are proved too (not just @[verify]).
    let mut refinements: std::collections::HashMap<String, axon_core::ast::Expr> =
        std::collections::HashMap::new();
    for item in &program.items {
        if let axon_core::ast::Item::RefineDef(r) = item {
            refinements.insert(r.name.clone(), (*r.predicate).clone());
        }
    }
    if results.is_empty() && refinements.is_empty() {
        println!("axon verify: no @[verify] functions or refinement returns to prove");
        process::exit(0);
    }
    let mut any_violation = false;
    // Count what was actually DISCHARGED, so the exit can distinguish "proved
    // things" from "proved nothing and said so quietly".
    let mut proven = 0usize;
    let mut unproven = 0usize;
    for r in &results {
        match r {
            ProofResult::Proven { function } => {
                proven += 1;
                println!("  ✓ proven: `{function}` satisfies its @[verify] bound for all inputs");
            }
            ProofResult::Counterexample {
                function,
                inputs,
                predicate,
            } => {
                any_violation = true;
                let args: Vec<String> = inputs.iter().map(|(n, v)| format!("{n}={v}")).collect();
                emit_error(
                    &format!(
                        "[{}] @[verify] bound `{predicate}` is violated for `{function}` at {} (SMT counterexample)",
                        axon_core::error::E1102,
                        args.join(", ")
                    ),
                    !std::io::stderr().is_terminal(),
                );
            }
            ProofResult::Unsupported { function, reason } => {
                unproven += 1;
                eprintln!(
                    "  warning: [{}] @[verify] on `{function}` not statically provable — {reason}; runtime gate still applies",
                    axon_core::error::W1103
                );
            }
        }
    }

    // Phase 5 §4: also statically prove refinement-RETURN obligations — a fn
    // whose return type is a named refinement returns a value satisfying the
    // predicate for ALL inputs (the non-constant proof the checker defers).
    if !refinements.is_empty() {
        for r in axon_core::smt::prove_refinement_returns(&program, &refinements) {
            match r {
                ProofResult::Proven { function } => {
                    proven += 1;
                    println!("  ✓ proven: `{function}` returns a value satisfying its refinement for all inputs");
                }
                ProofResult::Counterexample {
                    function,
                    inputs,
                    predicate,
                } => {
                    any_violation = true;
                    let args: Vec<String> =
                        inputs.iter().map(|(n, v)| format!("{n}={v}")).collect();
                    emit_error(
                        &format!(
                            "[{}] `{function}`'s {predicate} is violated at {} (SMT counterexample)",
                            axon_core::error::E1102,
                            args.join(", ")
                        ),
                        !std::io::stderr().is_terminal(),
                    );
                }
                ProofResult::Unsupported { function, reason } => {
                    unproven += 1;
                    eprintln!(
                        "  warning: [{}] refinement return on `{function}` not statically provable — {reason}",
                        axon_core::error::W1103
                    );
                }
            }
        }

        // Phase 5 §1.5: refinement subtyping under argument forwarding — when a
        // fn forwards its own refinement-typed param as a refinement argument,
        // prove the caller's predicate implies the callee's (the variable-arg
        // obligation the constant checker defers).
        for r in axon_core::smt::prove_refinement_arg_forwarding(&program, &refinements) {
            match r {
                ProofResult::Proven { function } => {
                    proven += 1;
                    println!("  ✓ proven: `{function}` forwards an argument that satisfies the callee's refinement");
                }
                ProofResult::Counterexample {
                    function,
                    inputs,
                    predicate,
                } => {
                    any_violation = true;
                    let args: Vec<String> =
                        inputs.iter().map(|(n, v)| format!("{n}={v}")).collect();
                    emit_error(
                        &format!(
                            "[{}] at `{function}` the {predicate}, but the caller's refinement admits {} (SMT counterexample)",
                            axon_core::error::E1102,
                            args.join(", ")
                        ),
                        !std::io::stderr().is_terminal(),
                    );
                }
                // The two sibling loops above warn on Unsupported; this one
                // used to discard it. A `str`-refined value forwarded into a
                // slot demanding a STRICTLY stronger `str` refinement produced
                // an Unsupported here and nothing on screen -- the runtime gate
                // does still apply, which is why this is W1103 and not an
                // error, but silence reads as "checked and fine".
                ProofResult::Unsupported { function, reason } => {
                    unproven += 1;
                    eprintln!(
                        "  warning: [{}] refinement forwarding at `{function}` not statically provable — {reason}; runtime gate still applies",
                        axon_core::error::W1103
                    );
                }
            }
        }
    }

    // A proof tool must never exit 0 in silence. Before this, a file whose
    // every obligation fell outside the fragment printed NOTHING and exited 0,
    // while a file with no obligations at all printed an honest "nothing to
    // prove" -- the program carrying MORE unproven safety obligations said
    // LESS, and the two outcomes were indistinguishable on screen.
    if !any_violation && proven == 0 {
        println!(
            "axon verify: NOTHING WAS STATICALLY PROVEN — {unproven} obligation(s) fell outside \
             the provable fragment; each is enforced at RUNTIME instead (exit 6 on violation)"
        );
    } else if unproven > 0 {
        println!("axon verify: {proven} proven, {unproven} left to the runtime gate");
    }
    process::exit(if any_violation { 2 } else { 0 });
}

#[cfg(not(feature = "smt"))]
fn cmd_verify(file: PathBuf) {
    validate_ax_extension(&file);
    eprintln!(
        "axon verify: SMT static proof of @[verify] bounds requires the `smt` feature.\n  \
         Build with: cargo build -p axon-core --no-default-features --features smt --bin axon\n  \
         (The runtime @[verify] gate still applies when you `axon run` the program.)\n  \
         NOT VERIFIED: nothing was proved, so this exits 2 rather than 0."
    );
    // 2, not 0. The exit code is the only MACHINE-readable signal this verb
    // emits, and `axon verify f.ax && axon deploy f.ax` reads a 0 as "the
    // bounds hold". Measured on a program whose @[verify] bound is false for
    // every input: the default build exited 0 and the deploy proceeded.
    //
    // `smt` is opt-in, so this was the shipped behaviour of the default
    // binary rather than an edge case. Same collapse `cmd_redteam`'s
    // no-function branch was fixed for — "NOT RUN ... this is not a pass" —
    // one verb over.
    process::exit(2);
}

// ── target (R7 cross-platform) ───────────────────────────────────────────────────

/// The buildable targets and their engine (R7 §3). `native` runs through the
/// LLVM codegen backend; `wasm32` runs the interpreter compiled to wasm32.
const TARGETS: &[(&str, &str)] = &[("native", "codegen"), ("wasm32", "interp")];

/// R7c §6/§11 Slice 1 — the `--host browser` E0911 link gate. Parses the source,
/// collects the builtins it statically reaches (transitively, since every fn body
/// is walked), and refuses the build if any is browser-incompatible (`exec`, the
/// R17 bare-metal HAL) — the load-time mirror of codegen's E0910. A clean refusal,
/// never a bundle that traps in the tab (I-4). Exits 2 on a violation; returns on
/// a clean program.
fn gate_browser_incompatible_builtins(file: &Path) {
    let src = read_source(&file.to_path_buf());
    let program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            // A parse error is reported by the engine path that follows; here we
            // only gate. Return so the normal pipeline surfaces the parse error
            // with its full diagnostics rather than a partial one from this gate.
            let _ = e;
            return;
        }
    };
    let called = axon_core::effects::collect_called_builtin_names(&program);
    let bad: Vec<&String> = called
        .iter()
        .filter(|n| axon_core::builtins::is_browser_incompatible_builtin(n))
        .collect();
    if !bad.is_empty() {
        let to_stderr = !std::io::stderr().is_terminal();
        for n in &bad {
            emit_error(
                &format!(
                    "[{}] builtin `{n}` cannot run on the browser host (--host browser): a \
                     browser tab has no process model / raw hardware access — remove the call \
                     or build for a non-browser target",
                    axon_core::error::E0911,
                ),
                to_stderr,
            );
        }
        eprintln!(
            "axon: {} browser-incompatible builtin(s); browser build refused.",
            bad.len()
        );
        process::exit(2);
    }
}

/// `axon target list` / `axon target build` (R7 §3/§4.1).
fn cmd_target(action: TargetAction) {
    match action {
        TargetAction::List => {
            for (alias, engine) in TARGETS {
                println!("{alias} ({engine})");
            }
            process::exit(0);
        }
        TargetAction::Build {
            engine,
            target,
            host,
            file,
        } => {
            validate_ax_extension(&file);
            let triple = target.as_deref().unwrap_or("native");
            // R14: `--host mobile` routes to the iOS/Android static-lib + wrapper
            // packaging path. iOS is link-blocked on Linux (E1710) but emits its
            // object + a byte-stable wrapper; Android is Linux-buildable.
            if host.as_deref() == Some("mobile") {
                cmd_target_mobile(&file, triple);
                process::exit(0);
            }
            let interp = engine.as_deref() == Some("interp");
            // R7c §6/§11 Slice 1: `--host browser` selects the BrowserHost shim.
            // It is only meaningful for the wasi-free browser triple; a browser
            // host with any other triple is a usage error. Before doing anything
            // else, gate the program against the browser-incompatible builtin set
            // (E0911) — the load-time mirror of codegen's E0910 — so a browser
            // bundle that would trap in the tab is refused up front, not shipped.
            let browser_host = host.as_deref() == Some("browser");
            if let Some(h) = host.as_deref() {
                if h != "browser" && h != "native" {
                    emit_error(
                        &format!("unknown --host `{h}` (expected `browser` or `native`)"),
                        !std::io::stderr().is_terminal(),
                    );
                    process::exit(2);
                }
            }
            if browser_host {
                if !triple.contains("unknown-unknown") && triple != "wasm32" {
                    emit_error(
                        &format!(
                            "--host browser requires --target wasm32-unknown-unknown (a browser \
                             has no wasi); got target={triple}"
                        ),
                        !std::io::stderr().is_terminal(),
                    );
                    process::exit(2);
                }
                gate_browser_incompatible_builtins(&file);
            }
            if interp {
                // The interpreter engine runs any target (wasm included) by
                // construction (I-2). The actual wasm build is a cargo invocation;
                // this acknowledges the routing and points at it.
                if browser_host {
                    // R7c: the browser interp bundle is the axon-wasm cdylib
                    // (axon_alloc/axon_eval/axon_output_*) running under
                    // wasm32-unknown-unknown — the playground/REPL that eval's .ax
                    // in the tab. Pure-compute parity is gate-verified in real
                    // headless Chrome by scripts/browser_compute_parity.sh.
                    println!(
                        "axon target: engine=interp host=browser target={triple} — the \
                         BrowserHost interp bundle is the axon-wasm cdylib (build: cargo build \
                         -p axon-wasm --target wasm32-unknown-unknown --release; see \
                         scripts/browser_compute_parity.sh for headless-Chrome parity)"
                    );
                } else {
                    println!(
                        "axon target: engine=interp target={triple} — run via the interpreter \
                         (build: cargo build -p axon-core --no-default-features --bin axon-run \
                         --target wasm32-wasip1; see scripts/wasm_parity.sh)"
                    );
                }
                process::exit(0);
            }
            if triple.contains("wasm") {
                // R7 Slice B (AOT wasm, object half): emit a real wasm object via
                // the inkwell wasm32 backend. The runnable-.wasm link needs a wasm
                // sysroot + wasm-ld (deferred). When codegen is unavailable this
                // falls back to the E0907 honest block.
                build_wasm_object_cli(&file, triple);
                process::exit(0);
            }
            println!(
                "axon target: engine=codegen target={triple} — use `axon build {}` for the \
                 native AOT binary",
                file.display()
            );
            process::exit(0);
        }
    }
}

// ── R14: `--host mobile` static-lib + wrapper packaging ──────────────────────

/// `which`-crate-free PATH lookup: is `cmd` an executable on `$PATH`? Used by the
/// mobile toolchain probe so it works in the no-codegen build too (the `which`
/// crate is codegen-only and does not compile for wasm32).
fn cmd_on_path(cmd: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| {
        let candidate = dir.join(cmd);
        candidate.is_file()
            || std::fs::metadata(&candidate)
                .map(|m| m.is_file())
                .unwrap_or(false)
    })
}

/// `axon target build --target <mobile-triple> --host mobile <file>` (R14 §3/§4).
///
/// Pipeline (honest about the macOS-host wall, spec §12 Q4):
///   1. Recognise the triple (else a clean "unknown mobile triple" error).
///   2. Type-check the source (same gate as `axon build`).
///   3. Generate the byte-stable per-app wrapper (Swift for iOS, Kotlin for
///      Android) into `out/<os>/Axon{.swift,.kt}` — pure logic, host-agnostic.
///   4. Probe the link toolchain. On Linux, iOS ALWAYS fails this (xcrun is
///      macOS-only) → **E1710, a clean refusal** (I-9), NOT a fake success. The
///      wrapper + the type-check still succeeded, so the user gets the
///      Linux-reachable artifacts and a precise "needs a macOS host" message.
///   5. (codegen feature) emit the LLVM object for the triple — LLVM cross-emits
///      AArch64 Mach-O *objects* even on Linux; only the *link* needs Apple's ld.
///
/// The real iOS `.a`/`.xcframework` link + simulator run are done by the macOS
/// CI job (`.github/workflows/ios.yml`), never here.
fn cmd_target_mobile(file: &Path, triple: &str) {
    refuse_if_ambient_ceiling("axon target build (mobile)");
    use axon_core::error::{E1710, E1711};
    use axon_core::mobile;

    let target = match mobile::mobile_target(triple) {
        Some(t) => t,
        None => {
            emit_error(
                &format!(
                    "[{E1710}] '{triple}' is not a recognised mobile target triple (known: {})",
                    mobile::MOBILE_TARGETS
                        .iter()
                        .map(|t| t.triple)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                !std::io::stderr().is_terminal(),
            );
            process::exit(2);
        }
    };

    // Type-check the source (same gate as native build) before packaging.
    let mut program = match parse_source(&read_source(&file.to_path_buf())) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    let (errors, _infer) = check_program_located(&mut program, file);
    if !errors.is_empty() {
        for d in &errors {
            emit_pipeline_diag(d);
        }
        process::exit(2);
    }

    // App name from the file stem; generate the byte-stable wrapper shim.
    let app = file
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "app".to_string());
    let entries = mobile::Entries::default();
    let (os_dir, wrapper_name, wrapper) = match target.os {
        mobile::MobileOs::Ios => ("ios", "Axon.swift", mobile::gen_swift_shim(&app, &entries)),
        mobile::MobileOs::Android => (
            "android",
            "Axon.kt",
            mobile::gen_kotlin_shim(&app, &entries),
        ),
    };
    let out_dir = std::path::PathBuf::from("out").join(os_dir);
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("error: could not create {}: {e}", out_dir.display());
        process::exit(2);
    }
    let wrapper_path = out_dir.join(wrapper_name);
    if let Err(e) = std::fs::write(&wrapper_path, &wrapper) {
        eprintln!("error: could not write {}: {e}", wrapper_path.display());
        process::exit(2);
    }
    println!(
        "axon mobile: wrote {} ({} lines) for {triple}",
        wrapper_path.display(),
        mobile::shim_line_count(&wrapper)
    );

    // Probe the link toolchain. This is where Linux iOS builds STOP — a clean
    // E1710, not a fake pass. The PATH scan is `which`-crate-free so it works in
    // BOTH the codegen and no-codegen builds (the `which` crate is codegen-only
    // and does not compile for wasm32).
    let path_lookup = |c: &str| cmd_on_path(c);
    let env_lookup = |c: &str| std::env::var_os(c).is_some();
    if let Err(body) = mobile::probe_toolchain(triple, path_lookup, env_lookup) {
        emit_error(
            &format!("[{E1710}] {body}"),
            !std::io::stderr().is_terminal(),
        );
        if target.os == mobile::MobileOs::Ios {
            eprintln!(
                "  note: the iOS object can be emitted here, but the .a/.xcframework \
                 link requires a macOS build host (Apple ld + iOS SDK).\n  \
                 The macOS CI workflow (.github/workflows/ios.yml) performs the \
                 real iOS link + simulator parity run."
            );
        }
        process::exit(2);
    }

    // Toolchain present (a real macOS/NDK host). Emit the object for the triple.
    // (E1711 stands in for the cross-built-rt gate; on a configured host the
    // object emits and the platform toolchain links it.)
    #[cfg(feature = "codegen")]
    {
        match mobile_emit_object(file, &mut program, triple) {
            Ok(obj) => println!("axon mobile: emitted object {obj} for {triple}"),
            Err(e) => {
                emit_error(&format!("[{E1711}] {e}"), !std::io::stderr().is_terminal());
                process::exit(2);
            }
        }
    }
    #[cfg(not(feature = "codegen"))]
    {
        let _ = E1711;
        println!(
            "axon mobile: wrapper generated; object emission needs the codegen backend \
             (build axon with the default `codegen` feature)"
        );
    }
}

/// Emit the LLVM object for a mobile triple (codegen path). LLVM cross-emits the
/// AArch64/x86_64 object even on Linux; the link is the platform toolchain's job.
#[cfg(feature = "codegen")]
fn mobile_emit_object(
    file: &Path,
    program: &mut axon_core::ast::Program,
    triple: &str,
) -> Result<String, String> {
    let instantiations = {
        // Re-run inference to get instantiations for monomorphisation.
        let (_e, mut infer) = check_program_located(program, file);
        infer.drain_instantiations()
    };
    let mono = axon_core::mono::monomorphise(program, instantiations);
    let concrete = axon_core::ast::Program {
        items: mono
            .other_items
            .into_iter()
            .chain(mono.fns.into_iter().map(axon_core::ast::Item::FnDef))
            .collect(),
    };
    let ctx = inkwell::context::Context::create();
    let module_name = file.file_stem().unwrap_or_default().to_string_lossy();
    let mut cg = axon_core::codegen::Codegen::new(&ctx, &module_name);
    cg.declare_functions(&concrete);
    cg.emit_program(&concrete);
    if !cg.codegen_errors().is_empty() {
        // Print each one. The native and wasm paths below both do; this path
        // reported only a COUNT, so the user learned that N things were wrong
        // and nothing about what. That was survivable while every codegen-error
        // site also printed to stderr itself, and stopped being survivable when
        // the E0701 site was corrected to record without printing (the pipeline
        // is what prints). Same class as the swallowed `axon build` diagnostics.
        for e in cg.codegen_errors() {
            eprintln!("{e}");
        }
        return Err(format!(
            "{} codegen error(s) emitting mobile object",
            cg.codegen_errors().len()
        ));
    }
    let out_dir = std::path::PathBuf::from("out").join(if triple.contains("apple") {
        "ios"
    } else {
        "android"
    });
    let _ = std::fs::create_dir_all(&out_dir);
    let app = file.file_stem().unwrap_or_default().to_string_lossy();
    let obj = out_dir.join(format!("lib{app}.o"));
    let obj_str = obj.to_string_lossy().to_string();
    cg.compile_to_object_for_triple(&obj_str, axon_core::codegen::OptLevel::O0, triple)?;
    Ok(obj_str)
}

// ── R7 Slice B: AOT wasm object emission ─────────────────────────────────────

/// `axon target build --engine codegen --target wasm32 <file>` — without
/// codegen, the honest E0907 block (R7 §6).
#[cfg(not(feature = "codegen"))]
fn build_wasm_object_cli(file: &Path, triple: &str) {
    refuse_if_ambient_ceiling("axon target build (wasm)");
    emit_error(
        &format!(
            "[{}] AOT wasm build needs the native codegen backend (this axon was built \
             without it) — use `axon target build --engine interp --target {triple} {}` \
             to run via the interpreter",
            axon_core::error::E0907,
            file.display()
        ),
        !std::io::stderr().is_terminal(),
    );
    process::exit(2);
}

/// `axon target build --engine codegen --target wasm32 <file>` — emit a real
/// WebAssembly object via the inkwell wasm32 backend (R7 §3.2 Slice B, object
/// half). Parses → checks → monomorphizes → emits a `.wasm` object next to the
/// source, then verifies the wasm magic. The runnable-`.wasm` link (wasm
/// sysroot + wasm-ld) is the documented remaining gap.
#[cfg(feature = "codegen")]
fn build_wasm_object_cli(file: &Path, triple: &str) {
    refuse_if_ambient_ceiling("axon target build (wasm)");
    validate_ax_extension(file);
    // Normalise the alias `wasm32` to a concrete LLVM triple.
    let llvm_triple = if triple == "wasm32" {
        "wasm32-unknown-unknown"
    } else {
        triple
    };

    let src = read_source(&file.to_path_buf());
    let mut program = match parse_source(&src) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    // Type-check before codegen (same gate as native build).
    let (errors, mut infer_ctx) = check_program_located(&mut program, file);
    if !errors.is_empty() {
        for d in &errors {
            emit_pipeline_diag(d);
        }
        process::exit(2);
    }

    // Monomorphize, then emit the wasm object.
    let instantiations = infer_ctx.drain_instantiations();
    let mono = axon_core::mono::monomorphise(&program, instantiations);
    let concrete = axon_core::ast::Program {
        items: mono
            .other_items
            .into_iter()
            .chain(mono.fns.into_iter().map(axon_core::ast::Item::FnDef))
            .collect(),
    };

    let ctx = inkwell::context::Context::create();
    let module_name = file.file_stem().unwrap_or_default().to_string_lossy();
    let mut cg = axon_core::codegen::Codegen::new(&ctx, &module_name);
    // R7: wasm32 is ILP32 — malloc/free/realloc take an i32 size. Tell codegen
    // before emission so the runtime decls + call sites use the right width
    // (otherwise array allocation traps: `type mismatch: expected i32, found i64`).
    cg.set_target_is_wasm(llvm_triple.starts_with("wasm32"));
    cg.set_target_is_wasi(llvm_triple.contains("wasi"));
    cg.declare_functions(&concrete);
    cg.emit_program(&concrete);

    // Abort if emission recorded hard errors (e.g. a builtin with no native
    // lowering — E0910). Better an honest failure than a wrong wasm object.
    if !cg.codegen_errors().is_empty() {
        for e in cg.codegen_errors() {
            eprintln!("{e}");
        }
        eprintln!(
            "error: {} codegen error(s); wasm build aborted",
            cg.codegen_errors().len()
        );
        process::exit(2);
    }

    let out = file.with_extension("wasm");
    let out_str = out.to_string_lossy().to_string();
    match cg.compile_to_wasm_object(&out_str, axon_core::codegen::OptLevel::O0, llvm_triple) {
        Ok(()) => {
            // Verify the emitted file is genuine wasm (magic `\0asm`).
            let magic_ok = std::fs::read(&out)
                .map(|b| b.len() >= 4 && &b[0..4] == b"\0asm")
                .unwrap_or(false);
            if !magic_ok {
                eprintln!(
                    "error: emitted {} is not a valid wasm object (bad magic)",
                    out.display()
                );
                process::exit(2);
            }
            // R7: try to LINK the object into a runnable `.wasm`. After
            // dead-function pruning, a pure-integer program has no `__axon_*`
            // imports, so it links cleanly against the wasi libc in reactor mode
            // (`--no-entry --export=main`) and runs under `wasmtime --invoke main`.
            // Programs that use str/array still pull i64-ABI helpers that clash
            // with wasm32's i32 libc — those report the link error honestly (the
            // i64→i32 ABI retarget is the remaining gap).
            match try_link_wasm(&out, llvm_triple) {
                Some(linked) => {
                    let imports = std::fs::read(&linked)
                        .ok()
                        .and_then(|b| wasm_imports(&b))
                        .unwrap_or_else(|| vec![("?".into(), "?".into())]);
                    let foreign: Vec<String> = imports
                        .iter()
                        .filter(|(m, _)| m != "wasi_snapshot_preview1")
                        .map(|(m, f)| format!("{m}.{f}"))
                        .collect();
                    if foreign.is_empty() {
                        eprintln!(
                            "wasm: {} (target {llvm_triple}) — IR→wasm emitted, linked, RUNNABLE.\n  \
                             run:  wasmtime --invoke main {}",
                            linked.display(),
                            linked.display()
                        );
                    } else if foreign == ["env.axon_host_write"] {
                        eprintln!(
                            "wasm: {} (target {llvm_triple}) — IR→wasm emitted, linked; needs host \
                             import env.axon_host_write, not runnable standalone.\n  \
                             host: node scripts/wasm_browser_host.js {}   (axon repo; or examples/browser/index.html)",
                            linked.display(),
                            linked.display()
                        );
                    } else {
                        eprintln!(
                            "wasm: {} (target {llvm_triple}) — IR→wasm emitted, linked; needs host \
                             imports {}, not runnable standalone.",
                            linked.display(),
                            foreign.join(", ")
                        );
                    }
                }
                None => eprintln!(
                    "wasm object: {} (target {llvm_triple}) — IR→wasm emitted + magic-verified. \
                     Link to a runnable .wasm needs `rust-lld` + a wasi libc (pure-int programs \
                     link cleanly; str/array programs await the i64→i32 ABI retarget, R7 §12).",
                    out.display()
                ),
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    }
}

/// The `(module, field)` pairs of a wasm module's import section, or `None`
/// when the bytes are not a well-formed module. A linked module is RUNNABLE
/// under `wasmtime --invoke main` only when every import is WASI.
#[cfg(feature = "codegen")]
fn wasm_imports(b: &[u8]) -> Option<Vec<(String, String)>> {
    fn leb(b: &[u8], i: &mut usize) -> Option<u64> {
        let (mut v, mut s) = (0u64, 0u32);
        loop {
            let x = *b.get(*i)?;
            *i += 1;
            v |= u64::from(x & 0x7f) << s;
            if x & 0x80 == 0 {
                return Some(v);
            }
            s += 7;
            if s > 63 {
                return None;
            }
        }
    }
    fn name(b: &[u8], i: &mut usize) -> Option<String> {
        let n = leb(b, i)? as usize;
        let s = b.get(*i..i.checked_add(n)?)?;
        *i += n;
        Some(String::from_utf8_lossy(s).into_owned())
    }
    fn limits(b: &[u8], i: &mut usize) -> Option<()> {
        let flag = *b.get(*i)?;
        *i += 1;
        leb(b, i)?;
        if flag & 1 == 1 {
            leb(b, i)?;
        }
        Some(())
    }
    if b.get(0..8)? != b"\0asm\x01\0\0\0" {
        return None;
    }
    let mut i = 8;
    let mut out = Vec::new();
    while i < b.len() {
        let id = b[i];
        i += 1;
        let len = leb(b, &mut i)? as usize;
        let end = i.checked_add(len)?;
        if end > b.len() {
            return None;
        }
        if id == 2 {
            let mut j = i;
            for _ in 0..leb(b, &mut j)? {
                let m = name(b, &mut j)?;
                let f = name(b, &mut j)?;
                let kind = *b.get(j)?;
                j += 1;
                match kind {
                    0 => {
                        leb(b, &mut j)?;
                    }
                    1 => {
                        j += 1;
                        limits(b, &mut j)?;
                    }
                    2 => limits(b, &mut j)?,
                    3 => j += 2,
                    _ => return None,
                }
                out.push((m, f));
            }
        }
        i = end;
    }
    Some(out)
}

/// Locate the wasm32 build of `libaxon_rt.a`, the runtime carrying the
/// scalar-ABI bridge for str/array externs. Checks `$AXON_WASM_RT` first (an
/// explicit override), then the conventional cargo target layout. `Err` names
/// the places searched, for the caller's `wasm runtime not found` line; the
/// caller then links libc-only.
#[cfg(feature = "codegen")]
fn find_wasm_axon_rt(target_subdir: &str) -> Result<PathBuf, String> {
    let mut searched = Vec::new();
    // AXON_WASM_RT overrides only for the (default) wasip1 path — a browser link
    // needs the unknown-unknown build specifically, so don't let a wasip1 override
    // leak into it.
    if target_subdir == "wasm32-wasip1" {
        if let Ok(p) = std::env::var("AXON_WASM_RT") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Ok(pb);
            }
            searched.push(format!("AXON_WASM_RT={}", pb.display()));
        }
    }
    // The running compiler's own target dir first (`<dir>/<subdir>/<profile>`),
    // the dir the native link uses too: a compiler built with an outside
    // CARGO_TARGET_DIR has no `target/` above any cwd.
    if let Some(dir) = axon_core::codegen::compiler_target_dir() {
        for profile in ["debug", "release"] {
            let cand = dir.join(target_subdir).join(profile).join("libaxon_rt.a");
            if cand.exists() {
                return Ok(cand);
            }
        }
        searched.push(format!(
            "{}/{{debug,release}}",
            dir.join(target_subdir).display()
        ));
    }
    // Then walk up from CWD looking for target/<subdir>/{debug,release}/libaxon_rt.a.
    let Ok(mut dir) = std::env::current_dir() else {
        searched.push("no current directory to walk up from".to_string());
        return Err(searched.join(", "));
    };
    searched.push(format!(
        "{}/target/{target_subdir}/{{debug,release}} and its ancestors' target/",
        dir.display()
    ));
    loop {
        for profile in ["debug", "release"] {
            let cand = dir
                .join("target")
                .join(target_subdir)
                .join(profile)
                .join("libaxon_rt.a");
            if cand.exists() {
                return Ok(cand);
            }
        }
        if !dir.pop() {
            return Err(searched.join(", "));
        }
    }
}

/// R7: link a wasm object into a runnable `.wasm` via `rust-lld -flavor wasm`
/// against the wasi libc, in reactor mode (`--no-entry --export=main`). Returns
/// the linked path on success, or `None` when the toolchain is absent OR the
/// link fails (e.g. an str/array program whose i64-ABI helpers clash with
/// wasm32's i32 libc — the remaining ABI gap). Best-effort: a failed link is
/// not an error, just "object-only". Every `None` first prints one stderr line
/// saying why: `wasm link unavailable: <rust-lld|wasi libc|rustup toolchains>
/// not found (searched …)` when the toolchain is absent (the one line the
/// harnesses read as a skip, `wasm_link_unavailable` in
/// scripts/lib/harness_skip.sh), `wasm link failed…` when it is present. A
/// runtime miss prints `wasm runtime not found: …` and the link goes on.
#[cfg(feature = "codegen")]
fn try_link_wasm(obj: &Path, triple: &str) -> Option<PathBuf> {
    use std::process::Command;
    // wasm32-unknown-unknown is the BROWSER target (R7c): the result must be
    // wasi-FREE (a browser has no wasi). We link the unknown-unknown axon-rt and
    // NO wasi libc. wasm32-wasip1 is the headless/server target: wasi libc +
    // wasip1 axon-rt, runnable under wasmtime.
    let is_browser = triple.contains("unknown-unknown");
    // Locate rust-lld + the wasi libc under the active rustup toolchain.
    let Ok(home) = std::env::var("HOME") else {
        eprintln!("wasm link unavailable: rustup toolchains not found (searched $HOME/.rustup/toolchains; HOME is unset)");
        return None;
    };
    let toolchains = PathBuf::from(&home).join(".rustup/toolchains");
    if !toolchains.is_dir() {
        eprintln!(
            "wasm link unavailable: rustup toolchains not found (searched {})",
            toolchains.display()
        );
        return None;
    }
    let find = |needle: &str, host_seg: bool| -> Option<PathBuf> {
        // Shallow scan: look for the first matching path under any toolchain.
        for entry in std::fs::read_dir(&toolchains).ok()?.flatten() {
            let base = entry.path();
            let cand = if host_seg {
                // rust-lld lives under lib/rustlib/<host>/bin/
                base.join("lib/rustlib")
            } else {
                base.join("lib/rustlib/wasm32-wasip1/lib/self-contained")
                    .join(needle)
            };
            if host_seg {
                // walk the host dir for rust-lld
                if let Ok(rd) = std::fs::read_dir(&cand) {
                    for h in rd.flatten() {
                        let lld = h.path().join("bin/rust-lld");
                        if lld.exists() {
                            return Some(lld);
                        }
                    }
                }
            } else if cand.exists() {
                return Some(cand);
            }
        }
        None
    };
    let Some(rust_lld) = find("", true) else {
        eprintln!(
            "wasm link unavailable: rust-lld not found (searched {}/*/lib/rustlib/*/bin/rust-lld)",
            toolchains.display()
        );
        return None;
    };

    // Locate the wasm build of axon-rt (the `__axon_*` runtime, carrying the
    // scalar-ABI bridge under `#[cfg(target_arch="wasm32")]`). The BROWSER target
    // uses the unknown-unknown build (no wasi); the headless target uses wasip1.
    // A program referencing a runtime symbol whose rt isn't built surfaces an
    // unresolved-symbol failure and falls back to object-only (None), honestly.
    let (rt_subdir, link_wasi_libc) = if is_browser {
        ("wasm32-unknown-unknown", false)
    } else {
        ("wasm32-wasip1", true)
    };
    let rt_lib = match find_wasm_axon_rt(rt_subdir) {
        Ok(rt) => Some(rt),
        Err(searched) => {
            eprintln!("wasm runtime not found: libaxon_rt.a for {rt_subdir} (searched {searched})");
            None
        }
    };

    let linked = obj.with_extension("linked.wasm");
    let mut cmd = Command::new(&rust_lld);
    cmd.args(["-flavor", "wasm", "--no-entry", "--export=main"]);
    if is_browser {
        // The JS/wasm-bindgen glue supplies host imports (`axon_host_write` for
        // println). Allow EXACTLY those to stay undefined → wasm imports. Anything
        // else undefined (e.g. snprintf/malloc for number formatting, not yet
        // shimmed for the browser) stays a hard error → honest object-only.
        // Write the allow-list to a temp path (not next to the object) so the
        // source tree isn't littered. Content is constant, so concurrent builds
        // writing it are harmless.
        let allow = std::env::temp_dir().join("axon-browser-allow-undef.txt");
        if std::fs::write(&allow, "axon_host_write\n").is_ok() {
            cmd.arg(format!("--allow-undefined-file={}", allow.display()));
        }
    }
    if link_wasi_libc {
        // Headless wasip1: the wasi libc provides malloc/memcpy + fd_write etc.
        let Some(libc) = find("libc.a", false) else {
            eprintln!(
                "wasm link unavailable: wasi libc not found (searched {}/*/lib/rustlib/wasm32-wasip1/lib/self-contained/libc.a)",
                toolchains.display()
            );
            return None;
        };
        cmd.arg(libc);
    }
    if let Some(rt) = &rt_lib {
        cmd.arg(rt);
    }
    let status = match cmd.arg(obj).arg("-o").arg(&linked).output() {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "wasm link failed: could not run {}: {e}",
                rust_lld.display()
            );
            return None;
        }
    };
    // rust-lld can succeed-with-warnings; treat a produced + non-empty file as
    // the success signal, but reject if there were signature mismatches (the
    // wasm would trap), so we only claim "runnable" when it genuinely is.
    let stderr = String::from_utf8_lossy(&status.stderr);
    if !status.status.success() || stderr.contains("function signature mismatch") {
        // REPORT WHAT THE LINKER SAID. The caller's fallback message names one
        // specific cause ("str/array programs await the i64->i32 ABI
        // retarget"), which it asserts for EVERY failure — so an unrelated
        // failure, such as a genuinely undefined symbol, was reported as a
        // known ABI limitation and looked expected. A diagnosis the tool did
        // not make is worse than no diagnosis: it stops the reader looking.
        eprintln!(
            "wasm link failed ({}):\n{}",
            status.status,
            stderr.trim_end()
        );
        let _ = std::fs::remove_file(&linked);
        return None;
    }
    if linked.exists()
        && std::fs::metadata(&linked)
            .map(|m| m.len() > 0)
            .unwrap_or(false)
    {
        Some(linked)
    } else {
        eprintln!(
            "wasm link failed: rust-lld exited 0 but wrote no {} (or an empty one)",
            linked.display()
        );
        None
    }
}

// ── build ─────────────────────────────────────────────────────────────────────

/// Refuse to emit a native/wasm artifact while an ambient ceiling is active.
///
/// CALLED FROM EVERY CODEGEN ENTRY POINT, not just `axon build`. The first
/// version lived inline in `cmd_build`, and
/// `axon target build --engine codegen --target wasm32` walked straight past it
/// and emitted an artifact under an active ceiling with NO refusal (verified,
/// exit 0) — fixing the instance and missing the class. `context` names the
/// verb, so the diagnostic says which entry point refused.
///
/// This keys on the BUILD-time environment, and that used to be the whole
/// story — a guest image built where no ceiling was set, then run by
/// `axon-guest-init` which sets the ceiling at boot and execs the payload, was
/// NOT covered by anything. That was D-002's residual and it is now closed at
/// the other end: `axon-rt`'s `__axon_rt_refuse_interp_only_env` refuses both
/// ceilings at RUN time, so a binary built before the policy existed exits 2
/// rather than silently dropping it. This check remains worth keeping because
/// it fails EARLIER and more cheaply — at build time, with the source in
/// hand — instead of at the end of a deployment.
fn refuse_if_ambient_ceiling(context: &str) {
    // The path/host scope is the same kind of control as the effect ceiling
    // and is read by the interpreter only too (`ambient_sandbox`), so a binary
    // built under it would drop it the same way.
    for var in [
        "AXON_ALLOWED_EFFECTS",
        "AXON_ALLOWED_FS_READ",
        "AXON_ALLOWED_FS_WRITE",
        "AXON_ALLOWED_NET",
        "AXON_BUDGET_TOKENS",
        // ceilings CE-2: the operator ceiling file bounds the same controls.
        "AXON_CEILING",
        // ceilings CE-5: step and wall-clock ceilings, interpreter-counted.
        "AXON_MAX_STEPS",
        "AXON_WALL_MS",
    ] {
        // `var_os`: a set variable whose value is not UTF-8 is still set, and
        // `env::var` would have read it as absent.
        if let Some(val) = std::env::var_os(var) {
            let val = val.to_string_lossy();
            eprintln!(
                "error[E0910]: `{var}` is set ({}), but a natively built binary \
                 cannot enforce it — the ceiling is honoured by the interpreter \
                 only.\n  \
                 Refusing to emit a binary that would silently drop the policy \
                 (`{context}`).\n  \
                 Either run under the interpreter (`axon run`), which enforces \
                 it, or unset `{var}` for the build if the ceiling was meant for \
                 a different process.",
                if val.is_empty() {
                    "empty — deny all"
                } else {
                    &val
                }
            );
            process::exit(2);
        }
    }
}

/// Native AOT build via the LLVM/inkwell backend. Only available when axon is
/// built with the `codegen` feature. (`axon run`/`check`/`test` work without it
/// via the interpreter.)
#[cfg(not(feature = "codegen"))]
#[allow(clippy::too_many_arguments)]
fn cmd_build(
    _files: Vec<PathBuf>,
    _out: Option<PathBuf>,
    _release: bool,
    _opt_level: Option<String>,
    _target: Option<String>,
    _no_cache: bool,
    _cache_dir: Option<PathBuf>,
    _freestanding: bool,
    _linker_script: Option<PathBuf>,
    _emit_obj: bool,
    _emit_llvm: bool,
    _host: Option<String>,
    _emit_manifest: bool,
) {
    eprintln!(
        "error: `axon build` (native codegen) requires building axon with the `codegen` feature."
    );
    eprintln!(
        "note: `cargo build -p axon-core` produces a codegen-capable axon in ~3s \
         (see BUILD_RESOLVED.md). Do NOT combine `codegen` with `serde-json`."
    );
    eprintln!(
        "hint: use `axon run <file.ax>` — it executes via the interpreter, no codegen needed."
    );
    process::exit(1);
}

#[cfg(feature = "codegen")]
#[allow(clippy::too_many_arguments)]
fn cmd_build(
    files: Vec<PathBuf>,
    out: Option<PathBuf>,
    release: bool,
    opt_level: Option<String>,
    target: Option<String>,
    no_cache: bool,
    cache_dir: Option<PathBuf>,
    freestanding: bool,
    linker_script: Option<PathBuf>,
    emit_obj: bool,
    emit_llvm: bool,
    host: Option<String>,
    emit_manifest: bool,
) {
    if files.is_empty() {
        eprintln!("error: no source files specified");
        process::exit(1);
    }
    for f in &files {
        validate_ax_extension(f);
    }
    // AX-17/AX-72: `--opt-level` wins; otherwise `--release` = O3, debug = O0.
    let opt = match opt_level.as_deref() {
        Some(level) => axon_core::codegen::OptLevel::parse(level).unwrap_or_else(|e| {
            eprintln!("error: --opt-level: {e}");
            process::exit(1);
        }),
        None => axon_core::codegen::OptLevel::from_release(release),
    };

    // NATIVE EFFECT-CEILING PARITY: refuse to emit an artifact that would
    // silently drop an active ambient ceiling.
    //
    // `AXON_ALLOWED_EFFECTS` and `AXON_BUDGET_TOKENS` are enforced by the
    // interpreter's F5 hook and read NOWHERE in `codegen/`. Measured, on the
    // same three-line program under the same ceiling:
    //
    //     AXON_ALLOWED_EFFECTS=Pure axon run  c.ax  -> sandbox violation, exit 8
    //     AXON_ALLOWED_EFFECTS=Pure axon build c.ax -> binary emitted, exit 0
    //     AXON_ALLOWED_EFFECTS=Pure ./cbin          -> "IO HAPPENED",   exit 0
    //
    // The safety boundary must be equivalent across engines: for a program P
    // and ceiling C, interp(P,C) permits effect E iff native(P,C) permits E.
    // Byte-identical behaviour is not required; an equivalent boundary is.
    //
    // Refusal, not runtime enforcement, is the fix that fits this compiler.
    // E0910 already means "the interpreter supports this and codegen cannot
    // faithfully express it", and is dense in `codegen/`. The dangerous state
    // is an artifact that IMPLIES Axon policy semantics while dropping them —
    // and it is reachable in production: `axon-guest-init` refuses to boot
    // without an MMDS policy, exports both ceilings into the guest, and a
    // natively built payload ignores them. A policy attested as applied, then
    // unenforced.
    //
    // Note the direction: the INTERPRETER is the stricter engine here, so
    // "build native for speed" silently removes a control.
    refuse_if_ambient_ceiling("axon build");

    // R14: `--host mobile` requires an Android `--target` on this (Linux) host.
    let mobile = matches!(host.as_deref(), Some("mobile"));
    if mobile {
        match target.as_deref() {
            Some(t) if t.contains("-android") => {}
            Some(t) if t.contains("-apple-ios") => {
                eprintln!(
                    "error[E1710]: --host mobile target '{t}' (iOS) requires a macOS build host \
                     (Xcode/iOS SDK); not buildable on this Linux host (R14 §4 / Q4)"
                );
                process::exit(1);
            }
            _ => {
                eprintln!(
                    "error: --host mobile requires an Android --target \
                     (e.g. --target aarch64-linux-android or x86_64-linux-android)"
                );
                process::exit(1);
            }
        }
    } else if let Some(h) = host.as_deref() {
        eprintln!("error: unknown --host '{h}' (expected: mobile)");
        process::exit(1);
    }

    let first = &files[0];

    // R23 eBPF: `--target bpf` defaults the output to `<stem>.bpf.o` (not the
    // bare-stem hosted-binary default).
    let is_bpf_target = matches!(target.as_deref(), Some("bpf" | "bpfel" | "bpfeb"));
    // The base app name (used for libNAME.so + the Kotlin wrapper).
    let app_name = first
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let output = out.unwrap_or_else(|| {
        if is_bpf_target {
            PathBuf::from(format!("./{app_name}.bpf.o"))
        } else if mobile {
            // out/android/jniLibs/<abi>/lib<name>.so
            let abi = target
                .as_deref()
                .and_then(axon_core::mobile::android_jni_abi)
                .unwrap_or("arm64-v8a");
            PathBuf::from(format!("out/android/jniLibs/{abi}/lib{app_name}.so"))
        } else {
            PathBuf::from(format!("./{app_name}"))
        }
    });
    if mobile {
        if let Some(parent) = output.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    if files.len() == 1 {
        eprintln!("Compiling {}...", first.display());
    } else {
        eprintln!("Compiling {} files...", files.len());
    }
    let start = Instant::now();

    // Parse all files (in parallel when multiple).
    let parsed = axon_core::time_passes::time("parse", || axon_core::parse_source_files(&files));
    let file_programs = match parsed {
        Ok(ps) => ps,
        Err(errs) => {
            for e in &errs {
                eprintln!("error: {e}");
            }
            axon_core::time_passes::emit("build", false);
            process::exit(2);
        }
    };

    // Merge into a single program, detect duplicate top-level names.
    let (mut program, merge_errors) =
        axon_core::time_passes::time("merge", || axon_core::merge_programs(file_programs));
    if !merge_errors.is_empty() {
        for e in &merge_errors {
            eprintln!("error[{}]: {}", e.code, e.message);
        }
        axon_core::time_passes::emit("build", false);
        process::exit(2);
    }

    // Of every verb, this is the one that emits an artifact which outlives the
    // command — so a module that no longer matches the lockfile gets said out
    // loud before it is compiled in (warning; see `verify_lock_tamper`).
    axon_core::time_passes::time("imports", || {
        let lock_json = !std::io::stderr().is_terminal();
        let lock_errors = verify_lock_tamper(first, &program, false, lock_json);
        report_lock_errors(&lock_errors, lock_json);
    });

    // R23 eBPF: `--target bpf` (or `bpfel`/`bpfeb`) takes a dedicated, focused
    // path — the hosted IR pipeline (provenance hooks, main wrapper, host
    // runtime) doesn't apply to a kernel BPF program.
    if is_bpf_target {
        match cmd_build_bpf(&mut program, first, &output) {
            Ok(section) => {
                let elapsed = start.elapsed().as_millis();
                eprintln!(
                    "BPF object: {} (section `{section}`) ({elapsed}ms)",
                    output.display()
                );
                axon_core::time_passes::emit("build", false);
                return;
            }
            Err(e) => {
                eprintln!("{e}");
                axon_core::time_passes::emit("build", false);
                process::exit(1);
            }
        }
    }

    // Freestanding: resolve entry fn from @[entry]-annotated fn, force target.
    let (freestanding_entry, effective_target) = if freestanding {
        let entry = find_entry_fn(&program);
        if entry.is_none() {
            eprintln!("error[E1702]: --freestanding build has no @[entry]-annotated function");
            process::exit(1);
        }
        let t = target
            .map(|t| resolve_target_alias(&t))
            .unwrap_or_else(|| "x86_64-unknown-none".to_string());
        (entry, Some(t))
    } else {
        (None, target.map(|t| resolve_target_alias(&t)))
    };

    let opts = BuildOptions {
        opt,
        target_triple: effective_target,
        no_cache,
        cache_dir,
        freestanding,
        entry_fn: freestanding_entry,
        linker_script: linker_script.map(|p| p.to_string_lossy().into_owned()),
        emit_obj,
        emit_llvm,
        shared: mobile,
    };

    // Warn if cross-compiling without cross.toml configuration. Android
    // auto-resolves the NDK linker (link.rs::android_linker), so no cross.toml
    // is required there — skip the warning to avoid a spurious E0905.
    if let Some(ref triple) = opts.target_triple {
        let is_android = triple.contains("-android");
        let host = inkwell::targets::TargetMachine::get_default_triple()
            .as_str()
            .to_string_lossy()
            .to_string();
        if !is_android && !host.starts_with(&triple[..triple.find('-').unwrap_or(triple.len())]) {
            // Cross-compiling: check for cross.toml
            let home = std::env::var_os("HOME").unwrap_or_default();
            let cross_toml = std::path::PathBuf::from(home)
                .join(".config")
                .join("axon")
                .join("cross.toml");
            if !cross_toml.exists() {
                eprintln!(
                    "warning[E0905]: cross-compiling to '{}' but ~/.config/axon/cross.toml \
                     is absent — using host linker (may fail)\n  \
                     hint: create [target.{}] in ~/.config/axon/cross.toml with a 'linker' key",
                    triple, triple
                );
            }
        }
    }

    let artifact = BuildArtifact::of(&opts, &output);
    match run_build_pipeline(&mut program, first, &files, &output, &opts) {
        Ok(()) => {
            let elapsed = start.elapsed().as_millis();
            // AX-39: name what was actually written. `--emit-llvm` used to
            // report `Binary: ./main` for IR that went to stdout, with no
            // `./main` anywhere.
            let written = if artifact == BuildArtifact::LlvmIrStdout {
                "<stdout>".to_string()
            } else {
                output.display().to_string()
            };
            eprintln!("{}: {written} ({elapsed}ms)", artifact.label());
            // R14: --host mobile also emits the deterministic Kotlin wrapper next
            // to the jniLibs/ tree (out/android/Axon.kt).
            if mobile {
                let entries = axon_core::mobile::MobileEntries::from_program(&program);
                let kt = axon_core::mobile::generate_kotlin_wrapper(&app_name, &entries);
                // out/android/Axon.kt — two levels up from jniLibs/<abi>/lib*.so.
                let android_root = output
                    .parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.parent())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("out/android"));
                let wrapper_path = android_root.join("Axon.kt");
                match std::fs::write(&wrapper_path, kt) {
                    Ok(()) => eprintln!("Wrapper: {}", wrapper_path.display()),
                    Err(e) => eprintln!("warning: could not write wrapper: {e}"),
                }
            }
            if emit_manifest {
                // AUDIT T48 (R36 §2 site 2). This was `output.with_extension`,
                // i.e. next to the emitted BINARY — which defaults to the current
                // directory. But the consumer, `axon-vm`, reads
                // `program.with_extension("axmeta")` — next to the SOURCE. So the
                // two halves never met unless the user happened to `-o` into the
                // source directory, and the manifest (the policy source of record)
                // was simply absent for every ordinary build.
                //
                // It went unnoticed because a missing manifest used to mean
                // `effect_union: None` → `allowed_effects: null` → the guest
                // kernel's `EffectSet(0xFF)`: full authority. The disconnected
                // path failed OPEN, so nothing ever complained. `axon_kernel_gate`
                // even has a `[[ -f "$META" ]]` check against the source-adjacent
                // path that has been silently false — printing neither ok nor
                // fail — this whole time.
                //
                // The manifest describes the PROGRAM, so it belongs beside the
                // program, which is also the path the consumer already uses.
                let manifest_path = first.with_extension("axmeta");
                let json = axon_core::time_passes::time("manifest", || {
                    build_axmeta_manifest(&program, first, &output)
                });
                match std::fs::write(&manifest_path, json) {
                    Ok(()) => eprintln!("Manifest: {}", manifest_path.display()),
                    Err(e) => eprintln!("warning: could not write manifest: {e}"),
                }
            }
            axon_core::time_passes::emit("build", false);
        }
        Err(e) => {
            eprintln!("error: {e}");
            axon_core::time_passes::emit("build", false);
            process::exit(1);
        }
    }
}

/// R23 eBPF: type-check the program (so E2300/E2302/E1208/E1704 fire) then emit
/// a `.bpf.o` via the focused BPF backend. Returns the ELF section name on
/// success. Honest failure: an unsupported construct surfaces as E2301.
#[cfg(feature = "codegen")]
fn cmd_build_bpf(
    program: &mut axon_core::ast::Program,
    source_path: &Path,
    output: &Path,
) -> Result<String, String> {
    // Full check pipeline first — this runs the BPF-specific gates (the helper
    // allowlist E2300, the kind check E2302) AND the auto-implied @[total]
    // (E1208) / @[no_alloc] (E1704) gates, so an unbounded loop / heap touch /
    // un-granted helper is refused BEFORE codegen.
    let (errors, _infer) = check_program_located(program, source_path);
    if !errors.is_empty() {
        for d in &errors {
            emit_pipeline_diag(d);
        }
        return Err(format!("{} error(s); BPF build aborted", errors.len()));
    }
    // Require a @[bpf]-annotated fn.
    let has_bpf = program.items.iter().any(|it| {
        matches!(it, axon_core::ast::Item::FnDef(f) if f.attrs.iter().any(|a| a.name == "bpf"))
    });
    if !has_bpf {
        return Err(
            "error: `--target bpf` requires a `@[bpf(kind: …)]`-annotated function".to_string(),
        );
    }
    // The focused BPF backend lowers and emits in one step.
    axon_core::time_passes::time("bpf_codegen", || {
        axon_core::codegen::bpf::emit_bpf_object(program, &output.to_string_lossy())
    })
}

#[cfg(feature = "codegen")]
struct BuildOptions {
    /// AX-17: optimisation level (`--opt-level`, or `--release` → O3).
    opt: axon_core::codegen::OptLevel,
    target_triple: Option<String>,
    no_cache: bool,
    cache_dir: Option<PathBuf>,
    freestanding: bool,
    entry_fn: Option<String>,
    linker_script: Option<String>,
    emit_obj: bool,
    emit_llvm: bool,
    /// R14: link a shared library (`.so`) instead of an executable
    /// (`--host mobile` → Android jniLibs).
    shared: bool,
}

/// What `axon build` writes, named on the success line (AX-39). Only a linked
/// executable is a `Binary`.
#[cfg(feature = "codegen")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildArtifact {
    /// A linked executable (hosted or freestanding).
    Binary,
    /// A linked shared library (`--host mobile`).
    SharedLib,
    /// A relocatable object, not linked (`--emit-obj`).
    Object,
    /// LLVM IR text written to the `--out` file (`--emit-llvm -o f.ll`).
    LlvmIrFile,
    /// LLVM IR text written to stdout (`--emit-llvm` without a `.ll` out).
    LlvmIrStdout,
}

#[cfg(feature = "codegen")]
impl BuildArtifact {
    fn of(opts: &BuildOptions, output: &Path) -> Self {
        if opts.emit_llvm {
            if emit_llvm_writes_file(output) {
                Self::LlvmIrFile
            } else {
                Self::LlvmIrStdout
            }
        } else if opts.emit_obj {
            Self::Object
        } else if opts.shared {
            Self::SharedLib
        } else {
            Self::Binary
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Binary => "Binary",
            Self::SharedLib => "Shared library",
            Self::Object => "Object",
            Self::LlvmIrFile | Self::LlvmIrStdout => "LLVM IR",
        }
    }
}

/// `--emit-llvm` writes the IR to `--out` only when it names a `.ll` file;
/// any other out path, including the default `./<stem>`, means stdout.
#[cfg(feature = "codegen")]
fn emit_llvm_writes_file(output: &Path) -> bool {
    output.to_string_lossy().ends_with(".ll")
}

/// R25: expand friendly `--target` aliases to full LLVM triples.
///
/// `zephyr` / `arm-zephyr` → `thumbv7m-none-eabi` (ARM Cortex-M3, the
/// `qemu_cortex_m3` board's ISA). Used with `--freestanding --emit-obj` so the
/// emitted object links into a Zephyr application via the arm-zephyr-eabi
/// toolchain. Any other value is passed through unchanged (a raw LLVM triple).
#[cfg(feature = "codegen")]
fn resolve_target_alias(target: &str) -> String {
    match target {
        "zephyr" | "arm-zephyr" | "cortex-m" | "cortex-m3" => "thumbv7m-none-eabi".to_string(),
        other => other.to_string(),
    }
}

/// Scan `program` for a function annotated `@[entry]` and return its name.
#[cfg(feature = "codegen")]
fn find_entry_fn(program: &axon_core::ast::Program) -> Option<String> {
    for item in &program.items {
        if let axon_core::ast::Item::FnDef(f) = item {
            if f.attrs.iter().any(|a| a.name == "entry") {
                return Some(f.name.clone());
            }
        }
    }
    None
}

// ── goal ──────────────────────────────────────────────────────────────────────

/// `axon goal <file.md>` — the Phase-10 two-track flow in one command:
/// compile structured prose → `.ax` (via `axon-surface`) → type-check → run.
fn cmd_goal(file: PathBuf, emit_only: bool, iterate: Option<usize>) {
    // R23: the mint-TCB certificate gate, on every verb that EXECUTES.
    //
    // It ran on `run` and the native build path and nowhere else, so under
    // `AXON_REQUIRE_CERTS=1` — a fail-closed operator policy — `test`, `deploy`,
    // `goal` and `session` all executed program code without it. `deploy` is the
    // pointed one: it is strictly more consequential than `run`, and an operator
    // who turns the policy on to stop an unverified mint TCB from running would
    // have had it enforced on the rehearsal and skipped on the ship.
    //
    // No-op unless the policy is set, so this costs nothing by default.
    axon_core::cert_gate::enforce_or_exit();

    // Stamp provenance with the goal file's identity so `trace` keeps this
    // run's metrics distinct from other programs' (BUG_HUNT #4).
    axon_core::interp::set_provenance_source(file.display().to_string());
    let md = read_source(&file);

    // Prose → typed-AST `.ax` source via the surface compiler.
    let goal = match axon_surface::parser::GoalFile::parse(&md) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: goal file invalid: {e}");
            process::exit(2);
        }
    };
    let ax_src = match axon_surface::compile::emit(&goal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: goal compilation failed: {e}");
            process::exit(2);
        }
    };

    if emit_only {
        print!("{ax_src}");
        return;
    }

    // Parse the generated `.ax`.
    let mut program = match parse_source(&ax_src) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: generated .ax failed to parse: {e}");
            eprintln!("hint: re-run with --emit to inspect the generated source");
            process::exit(1);
        }
    };

    // Type-check before running.
    let (errors, _infer_ctx) = check_program_located(&mut program, &file);
    if !errors.is_empty() {
        for d in &errors {
            emit_pipeline_diag(d);
        }
        process::exit(2);
    }

    // Interpret. With --iterate N, run the goal N times: run 1 establishes a
    // baseline (continuation off), then runs 2..N resume from the best prior
    // input via the persisted provenance log (AXON_GOAL_CONTINUE) — so the
    // best score climbs run-over-run and converges. Autonomous iterate-to-
    // converge, driven by one command (builds on cross-run self-improvement).
    // Record or replay the environment (AXON_RECORD / AXON_REPLAY), same as
    // `axon run`.
    //
    // This is the path where reproducibility matters MOST and was missing: the
    // optimizer's whole output is score deltas, and a score delta is meaningless
    // if the environment moved underneath it. A goal that reads a data file, calls
    // a model, or shells out was previously un-rerunnable, so "variant 7 scored
    // 96" could not be checked — only believed.
    //
    // ONE journal spans the whole session, including every `--iterate` pass. That
    // is deliberate: the iterate loop's later passes depend on the earlier ones
    // (via AXON_GOAL_CONTINUE), so a per-pass journal would record fragments that
    // cannot be replayed independently anyway.
    //
    // HONEST LIMIT, stated because a half-replayable optimizer would be worse than
    // an unreplayable one: the provenance log is NOT in the journal (it is the
    // recorder — journaling it would make recording recursive). So a replayed goal
    // reproduces the program's host interactions exactly, while its cross-run
    // continuation state still comes from the live log. To make a goal replay
    // hermetic, point `XDG_CACHE_HOME` at a fresh directory so the log starts empty
    // — the same way the recording run saw it.
    let replay_mode = match axon_core::replay::install_from_env() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    // Shared by both the single-run and iterate paths: a divergence must decide the
    // exit code regardless of what the goal program did with the error.
    let finish_replay = |code: i32| -> i32 {
        if let Some(d) = axon_core::replay::finish() {
            if !d.already_reported {
                eprintln!("axon: replay divergence: {}", d.report);
            }
            return axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE;
        }
        if replay_mode == axon_core::replay::Mode::Recording {
            eprintln!(
                "axon: recorded host journal to {}",
                std::env::var(axon_core::replay::RECORD_ENV_VAR).unwrap_or_default()
            );
        }
        code
    };

    let Some(n) = iterate else {
        let code = axon_core::interp::run_program(&program);
        process::exit(finish_replay(code));
    };
    let n = n.max(1);
    let start_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    eprintln!("# iterate: up to {n} runs (continuation after run 1; stops when converged)");
    let mut code = 0;
    let mut prev_best: Option<f64> = None;
    for k in 1..=n {
        if k == 1 {
            std::env::remove_var("AXON_GOAL_CONTINUE");
        } else {
            std::env::set_var("AXON_GOAL_CONTINUE", "1");
        }
        eprintln!("── run {k}/{n} ──");
        code = axon_core::interp::run_program(&program);

        // Stop early once the best score stops improving (the search has
        // converged) — autonomous "knows when it's done", not a blind budget.
        let best = axon_core::interp::best_recorded_score(start_ts);
        if let (Some(b), Some(p)) = (best, prev_best) {
            if b <= p {
                eprintln!("# converged after {k} runs (best score {b} did not improve)");
                break;
            }
        }
        prev_best = best;
    }

    // Report the solution found: the best score this session and the input that
    // achieved it (the actual result of an optimization, otherwise only visible
    // via `axon trace`). Scoped to entries written during this iterate run.
    if let Some(recs) = axon_core::interp::read_provenance(None) {
        if let Some(best) = recs.iter().filter(|r| r.ts_ms >= start_ts).max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let at = best
                .input
                .map(|i| format!(" at input {i}"))
                .unwrap_or_default();
            eprintln!("# best: score {}{at}", best.score);
        }
    }
    // A diverged replay of an OPTIMIZER run is worth flagging even louder than a
    // plain one: the "# best: score …" line above is the whole point of the
    // command, and if the environment moved during a replay that number describes
    // a search that did not happen.
    process::exit(finish_replay(code));
}

// ── trace ─────────────────────────────────────────────────────────────────────

/// Classify a score trajectory as `"improving"`, `"regressing"`, or `"flat"`.
///
/// BUG_HUNT #18: comparing only first-vs-last mislabels a noisy run that peaks
/// then collapses (e.g. `[10, 50, 30, 5, 12]` — last 12 > first 10 reads
/// "improving" even though the search ended near its worst). Instead we fit a
/// least-squares line through the whole series and label by the sign of its
/// slope, so the trend reflects the trajectory, not its endpoints.
///
/// The slope's magnitude is normalized against the score spread so the
/// improving/regressing verdict is scale-invariant; a slope under 1e-9 of the
/// spread (or a zero spread) is `"flat"`.
fn trend_label(scores: &[f64]) -> &'static str {
    let n = scores.len();
    if n < 2 {
        return "flat";
    }
    // Least-squares slope of score against its index 0..n.
    let n_f = n as f64;
    let mean_x = (n_f - 1.0) / 2.0;
    let mean_y = scores.iter().sum::<f64>() / n_f;
    let mut num = 0.0; // Σ (x-mean_x)(y-mean_y)
    let mut den = 0.0; // Σ (x-mean_x)²
    for (i, &y) in scores.iter().enumerate() {
        let dx = i as f64 - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    if den == 0.0 {
        return "flat";
    }
    let slope = num / den;
    // Scale-invariant dead-zone: ignore slopes negligible vs the score spread.
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &y in scores {
        lo = lo.min(y);
        hi = hi.max(y);
    }
    let spread = hi - lo;
    if spread == 0.0 || slope.abs() < spread * 1e-9 {
        return "flat";
    }
    if slope > 0.0 {
        "improving"
    } else {
        "regressing"
    }
}

/// Per-fn score-trajectory summary computed from the provenance log.
struct TraceStat {
    func: String,
    src: String,
    evals: usize,
    min: f64,
    max: f64,
    best_input: Option<i64>,
    first: f64,
    last: f64,
    trend: &'static str,
}

fn cmd_trace(func: Option<String>, path: Option<PathBuf>, json: bool) {
    use std::collections::HashMap;
    let Some(recs) = axon_core::interp::read_provenance(path.as_deref()) else {
        eprintln!("no provenance log found (run a goal first — see examples/goals/).");
        process::exit(1);
    };

    // Group by (fn, src), preserving first-seen order. Keying on the source
    // program means two different programs that both define `metric` show as
    // separate rows instead of blending into one misleading KPI (BUG_HUNT #4).
    // The log is append-only, so each group's records stay chronological.
    let mut order: Vec<(String, String)> = Vec::new();
    let mut groups: HashMap<(String, String), Vec<&axon_core::interp::ProvRecord>> = HashMap::new();
    let mut total = 0usize;
    for r in &recs {
        if func.as_ref().is_some_and(|f| f != &r.func) {
            continue;
        }
        let key = (r.func.clone(), r.src.clone());
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(r);
        total += 1;
    }

    let stats: Vec<TraceStat> = order
        .iter()
        .map(|key| {
            let g = &groups[key];
            let best = g
                .iter()
                .copied()
                .fold(g[0], |a, r| if r.score > a.score { r } else { a });
            TraceStat {
                func: key.0.clone(),
                src: key.1.clone(),
                evals: g.len(),
                min: g.iter().map(|r| r.score).fold(f64::INFINITY, f64::min),
                max: best.score,
                best_input: best.input,
                first: g.first().unwrap().score,
                last: g.last().unwrap().score,
                // Trend reflects the whole trajectory (least-squares slope), not
                // just first-vs-last, so a peaked-then-collapsed run isn't
                // mislabeled "improving" (BUG_HUNT #18).
                trend: {
                    let series: Vec<f64> = g.iter().map(|r| r.score).collect();
                    trend_label(&series)
                },
            }
        })
        .collect();

    if json {
        let body: Vec<String> = stats
            .iter()
            .map(|s| {
                let bi = s.best_input.map(|i| i.to_string()).unwrap_or_else(|| "null".into());
                format!(
                    "{{\"fn\":\"{}\",\"src\":\"{}\",\"evals\":{},\"min\":{},\"max\":{},\"best_input\":{bi},\"first\":{},\"last\":{},\"trend\":\"{}\"}}",
                    s.func, s.src, s.evals, s.min, s.max, s.first, s.last, s.trend,
                )
            })
            .collect();
        println!("[{}]", body.join(","));
        return;
    }

    if total == 0 {
        println!("# provenance: 0 matching records");
        return;
    }
    println!(
        "# provenance: {total} record(s) across {} (fn, source) group(s)",
        order.len()
    );
    for s in &stats {
        let at = s
            .best_input
            .map(|i| format!(" at input {i}"))
            .unwrap_or_default();
        let from = if s.src.is_empty() {
            String::new()
        } else {
            format!(" ({})", s.src)
        };
        println!(
            "  {}{from}: {} eval(s)  range [{}, {}{at}]  first {} → last {}  [{}]",
            s.func, s.evals, s.min, s.max, s.first, s.last, s.trend,
        );
    }
}

/// Per-(fn, src, principal) summary of the AI-call audit trail (`axon trace --ai`).
///
/// The principal is part of the GROUP KEY, not a field overwritten as records
/// stream by. It used to be the latter — "the principal that made the most
/// recent call in this group" — and because a `root` principal renders as no
/// annotation at all, a run where `untrusted_agent` called first and `root`
/// called last reported NO principal whatsoever. The log held the right answer;
/// the summary blended two authorities into one row and then printed the one
/// that says nothing. An audit trail whose whole purpose is attribution must not
/// merge records across the thing it attributes.
struct AiTraceStat {
    func: String,
    src: String,
    calls: usize,
    cost_usd: f64,
    /// Every DISTINCT tier/model seen in this group, not the last one written.
    /// A fn that routes to both `cheap` and `strong` reported only `strong`
    /// before — the same silent collapse, on the routing axis.
    tiers: std::collections::BTreeSet<String>,
    models: std::collections::BTreeSet<String>,
    goal: String,
    principal: String,
    live: usize,
    mock: usize,
    replay: usize,
    fallback: usize,
}

/// `axon trace --ai`: summarize the `ai_complete` audit trail from the provenance
/// log — who called which routed model, in what mode (live/mock/replay/fallback),
/// and the metered cost. The viewing half of the auditability story (the recording
/// half is the provenance log + AXON_AI_REPLAY).
fn cmd_trace_ai(func: Option<String>, path: Option<PathBuf>, json: bool) {
    use std::collections::HashMap;
    let Some(recs) = axon_core::interp::read_ai_calls(path.as_deref()) else {
        eprintln!("no provenance log found (run a program that calls ai_complete first).");
        process::exit(1);
    };
    // Key includes the principal: see AiTraceStat's doc comment for why merging
    // across it silently erased a non-root caller.
    let mut order: Vec<(String, String, String)> = Vec::new();
    let mut groups: HashMap<(String, String, String), AiTraceStat> = HashMap::new();
    let mut total = 0usize;
    let mut total_cost = 0.0f64;
    let (mut t_live, mut t_mock, mut t_replay, mut t_fallback) = (0usize, 0usize, 0usize, 0usize);
    for r in &recs {
        if func.as_ref().is_some_and(|f| f != &r.func) {
            continue;
        }
        // An absent principal field reads as "root" — the same default the
        // recorder stamps — so an old log and a new one group identically.
        let principal = if r.principal.is_empty() {
            "root".to_string()
        } else {
            r.principal.clone()
        };
        let key = (r.func.clone(), r.src.clone(), principal.clone());
        if !groups.contains_key(&key) {
            order.push(key.clone());
            groups.insert(
                key.clone(),
                AiTraceStat {
                    func: r.func.clone(),
                    src: r.src.clone(),
                    calls: 0,
                    cost_usd: 0.0,
                    tiers: std::collections::BTreeSet::new(),
                    models: std::collections::BTreeSet::new(),
                    goal: r.goal.clone(),
                    principal,
                    live: 0,
                    mock: 0,
                    replay: 0,
                    fallback: 0,
                },
            );
        }
        let g = groups.get_mut(&key).unwrap();
        g.calls += 1;
        g.cost_usd += r.cost_usd;
        // Collect, don't overwrite. Every distinct routing this group used has
        // to survive into the report; picking one and dropping the rest is how
        // a `strong`-tier call hid inside a row of `cheap` ones.
        if !r.tier.is_empty() {
            g.tiers.insert(r.tier.clone());
        }
        if !r.model.is_empty() {
            g.models.insert(r.model.clone());
        }
        if !r.goal.is_empty() {
            g.goal = r.goal.clone();
        }
        match r.mode.as_str() {
            "live" => {
                g.live += 1;
                t_live += 1;
            }
            "mock" => {
                g.mock += 1;
                t_mock += 1;
            }
            "replay" => {
                g.replay += 1;
                t_replay += 1;
            }
            "fallback" => {
                g.fallback += 1;
                t_fallback += 1;
            }
            _ => {}
        }
        total += 1;
        total_cost += r.cost_usd;
    }

    if json {
        let body: Vec<String> = order
            .iter()
            .map(|k| {
                let s = &groups[k];
                // `tier`/`model` stay single-valued for the common case and
                // become `a+b` when a group genuinely mixed routings — a
                // consumer that used to read an arbitrary one of them now sees
                // that there was more than one.
                format!(
                    "{{\"fn\":\"{}\",\"src\":\"{}\",\"calls\":{},\"cost_usd\":{},\"tier\":\"{}\",\"model\":\"{}\",\"goal\":\"{}\",\"principal\":\"{}\",\"live\":{},\"mock\":{},\"replay\":{},\"fallback\":{}}}",
                    s.func, s.src, s.calls, s.cost_usd,
                    s.tiers.iter().cloned().collect::<Vec<_>>().join("+"),
                    s.models.iter().cloned().collect::<Vec<_>>().join("+"),
                    s.goal, s.principal, s.live, s.mock, s.replay, s.fallback,
                )
            })
            .collect();
        println!(
            "{{\"schema\":\"axon-ai-audit/2\",\"calls\":{total},\"cost_usd\":{total_cost},\"modes\":{{\"live\":{t_live},\"mock\":{t_mock},\"replay\":{t_replay},\"fallback\":{t_fallback}}},\"by_fn\":[{}]}}",
            body.join(","),
        );
        return;
    }

    if total == 0 {
        println!("# ai-audit: 0 ai_complete call(s) logged");
        return;
    }
    println!(
        "# ai-audit: {total} ai_complete call(s), ${total_cost:.6} total  (live {t_live}  mock {t_mock}  replay {t_replay}  fallback {t_fallback})",
    );
    // Lead with the non-root principals. A per-row `principal:` annotation is
    // easy to scroll past in a log with thousands of rows, and a reader asking
    // "did anything run as something other than root?" deserves that answer at
    // the top rather than by scanning. Nothing is printed when everything ran
    // as root, so the line's presence is itself the signal.
    let non_root: std::collections::BTreeSet<&str> = order
        .iter()
        .map(|(_, _, p)| p.as_str())
        .filter(|p| *p != "root")
        .collect();
    if !non_root.is_empty() {
        println!(
            "#   non-root principals: {}",
            non_root.into_iter().collect::<Vec<_>>().join(", ")
        );
    }
    for k in &order {
        let s = &groups[k];
        let from = if s.src.is_empty() {
            String::new()
        } else {
            format!(" ({})", s.src)
        };
        let goal = if s.goal.is_empty() {
            String::new()
        } else {
            format!("  → goal `{}`", s.goal)
        };
        let principal = if s.principal == "root" {
            String::new()
        } else {
            format!("  principal:{}", s.principal)
        };
        println!(
            "  {}{from}: {} call(s)  ${:.6}  [{} {}]  live:{} mock:{} replay:{} fallback:{}{goal}{principal}",
            s.func,
            s.calls,
            s.cost_usd,
            s.tiers.iter().cloned().collect::<Vec<_>>().join("+"),
            s.models.iter().cloned().collect::<Vec<_>>().join("+"),
            s.live,
            s.mock,
            s.replay,
            s.fallback,
        );
    }
}

/// Whether the file at a `run_start` record's path still holds the bytes that
/// produced the run. `NoDigest` is a distinct outcome from `Verified` on
/// purpose: records written before digests were stamped can only be reported as
/// unverifiable, never as checked-and-clean.
enum ReplaySource {
    Verified,
    Changed { recorded: String, actual: String },
    Unreadable,
    NoDigest,
}

fn replay_source_status(rec: &axon_core::interp::RunStartRecord) -> ReplaySource {
    let Some(recorded) = rec.src_hash.clone() else {
        return ReplaySource::NoDigest;
    };
    let Ok(bytes) = std::fs::read(&rec.src) else {
        return ReplaySource::Unreadable;
    };
    let actual = axon_core::lockfile::module_hash(&bytes);
    if actual == recorded {
        ReplaySource::Verified
    } else {
        ReplaySource::Changed { recorded, actual }
    }
}

/// `axon trace --replay <run-id>` — Phase 9 / F2 CLI wrapper.
///
/// Looks up the `run_start` record for `run_id` in the provenance log, sets
/// `AXON_SEED` to the stored seed, and re-executes the original source file.
/// Combined with `AXON_AI_REPLAY=<cache>` the user gets a byte-identical replay
/// of any prior run (the AI-call cache was produced automatically by that run).
fn cmd_trace_replay(run_id: String, path: Option<PathBuf>) {
    use axon_core::interp::find_run_start;
    let rec = match find_run_start(&run_id, path.as_deref()) {
        Some(r) => r,
        None => {
            eprintln!("error: run-id '{run_id}' not found in provenance log");
            eprintln!(
                "hint: every `axon run` stamps a `run_start` record (run_id, seed, src) \
                 to the provenance log; `axon run --verbose` also prints the run-id"
            );
            process::exit(1);
        }
    };
    // The seed and the clock are pinned below, but neither says anything about
    // the SOURCE — `rec.src` is a path, and a path re-read at replay time is
    // whatever is there now. Verify the bytes against the digest stamped when
    // the run happened, so a "replay" cannot silently execute different code
    // under the original run's identity. Three outcomes, and the third must not
    // be collapsed into the first: verified, changed (refuse), or unverifiable
    // (say so).
    match replay_source_status(&rec) {
        ReplaySource::Verified => {}
        ReplaySource::Changed { recorded, actual } => {
            eprintln!("error: replay REFUSED for run-id {rid}", rid = rec.run_id);
            eprintln!("  source changed since the run: {src}", src = rec.src);
            eprintln!("  recorded digest: {recorded}");
            eprintln!("  current  digest: {actual}");
            eprintln!(
                "hint: replaying it would execute different code under this run's \
                 id, seed and clock. Restore the original source, or `axon run` \
                 the current file to get a new run-id."
            );
            process::exit(axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE);
        }
        ReplaySource::Unreadable => {
            eprintln!("error: replay REFUSED for run-id {rid}", rid = rec.run_id);
            eprintln!("  source is gone or unreadable: {src}", src = rec.src);
            process::exit(axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE);
        }
        ReplaySource::NoDigest => {
            eprintln!(
                "axon: warning: run-id {rid} carries no source digest, so the \
                 source CANNOT be verified — this replay may not be running the \
                 code that produced the original run.",
                rid = rec.run_id
            );
        }
    }
    eprintln!(
        "axon: replaying run-id {rid} (seed={seed}, clock={ts}, src={src})",
        rid = rec.run_id,
        seed = rec.seed,
        ts = rec.ts_ms,
        src = rec.src,
    );
    // Fix the seed so the re-run is deterministic.
    std::env::set_var("AXON_SEED", rec.seed.to_string());
    // ...and fix the CLOCK, which used to be the hole in "deterministic for every
    // run": a program calling `now_ms()` reproduced nothing, because the seed says
    // nothing about time. The `run_start` record already carries the original
    // run's wall-clock `ts_ms`, so the replay is anchored to the moment being
    // reproduced rather than to the moment of replay. No record-format change was
    // needed — the anchor was already being written.
    //
    // An explicit AXON_CLOCK wins, so a user can re-anchor a replay deliberately.
    if std::env::var(axon_core::clock::ENV_VAR).is_err() {
        axon_core::clock::set(rec.ts_ms as i64, 1);
    }
    let source_path = PathBuf::from(&rec.src);
    // The replay is itself a run (it gets a fresh run-id in the log); the banner
    // above already names what is being reproduced, so no extra stderr line.
    cmd_run(source_path, vec![], false, None);
}

// ── Phase 9: run-id + seed helpers ───────────────────────────────────────────

/// Generate a short, unique run-ID for one `axon run` / `axon goal` invocation.
/// Format: `<ts_hex_10>-<pid_mix_8>` — sortable, no external crates, no collisions
/// within any realistic invocation rate.
fn generate_run_id() -> String {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let pid = std::process::id() as u64;
    let mix = (ts ^ pid.wrapping_mul(0x9e3779b97f4a7c15)) & 0xFFFF_FFFF;
    format!("{ts:010x}-{mix:08x}")
}

/// Return the effective RNG seed that will be used by the interpreter: the
/// `AXON_SEED` env var (parsed as u64, `| 1` for the non-zero sentinel) when
/// set, or a time-based entropy value.  Mirrors the logic in `interp::rng_seed`
/// so main.rs and the interpreter always agree on which seed was used.
fn effective_seed() -> u64 {
    if let Ok(s) = std::env::var("AXON_SEED") {
        if let Ok(n) = s.trim().parse::<u64>() {
            return n | 1;
        }
    }
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    ts | 1
}

// ── run ───────────────────────────────────────────────────────────────────────

/// `axon replay <journal> [--diff other] [--show-values]`
///
/// Reading and diffing only — this never executes anything. Serving a program FROM
/// a journal is `AXON_REPLAY=<path> axon run …`; keeping the two apart means an
/// operator inspecting an agent's behaviour cannot accidentally re-run it.
fn cmd_replay(journal: PathBuf, diff: Option<PathBuf>, show_values: bool) {
    let opts = axon_core::replay::RenderOpts { show_values };
    let a = match axon_core::replay::read_journal(&journal) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    match diff {
        None => {
            print!("{}", axon_core::replay::render_transcript(&a, &opts));
        }
        Some(other) => {
            let b = match axon_core::replay::read_journal(&other) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(2);
                }
            };
            let d = axon_core::replay::diff_journals(&a, &b);
            print!("{}", d.render(&opts));
            // Exit 11 when they differ — the same code a diverging replay uses, so
            // a script can branch on "these two runs are not the same run" without
            // parsing prose, and it means the same thing in both places.
            if d.first_difference.is_some() {
                process::exit(axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE);
            }
        }
    }
}

/// R44 §4 S11 — the 1-based line range of `main`'s body in the program currently
/// being checked, or `None` outside a session.
///
/// W0006 ("unused variable") is wrong for every binding in this range, for two
/// different reasons that happen to have the same fix:
///
/// A PRELUDE binding the current cell does not read is not unused, it is session
/// state carried forward — and warning per binding per cell produces a storm that
/// grows with session length, on the stderr the model reads. A binding the
/// CURRENT cell just made is also session state: the whole point of a session is
/// that it is available to the next cell, so "its value is never read" is a claim
/// about one cell that the session falsifies.
///
/// The range covers `main`'s body only. A `let` inside a function a cell
/// declares still gets the lint, because that binding really is local. Scoping
/// by line range rather than by name is deliberate: the session composed the
/// program and knows which lines it wrote, whereas matching a name out of a
/// diagnostic's prose would break the moment that prose changed.
static SESSION_PRELUDE_LINES: std::sync::Mutex<Option<(usize, usize)>> =
    std::sync::Mutex::new(None);

/// True while the trailing-expression PROBE is running. The probe only needs a
/// yes/no answer, so its diagnostics are never the user's — they are about a
/// program the session rewrote on their behalf, in a temp file they never named.
/// Letting them through produced warnings citing `axon_session_probe_*.ax`.
static SESSION_QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn set_session_quiet(on: bool) -> bool {
    SESSION_QUIET.swap(on, std::sync::atomic::Ordering::Relaxed)
}

fn session_quiet() -> bool {
    SESSION_QUIET.load(std::sync::atomic::Ordering::Relaxed)
}

fn set_session_prelude_lines(r: Option<(usize, usize)>) {
    if let Ok(mut g) = SESSION_PRELUDE_LINES.lock() {
        *g = r;
    }
}

/// True when this diagnostic is an unused-binding warning about a line the
/// session itself wrote.
fn suppressed_as_session_prelude(code: &str, line: u32) -> bool {
    if session_quiet() {
        return true;
    }
    if code != "W0006" {
        return false;
    }
    match SESSION_PRELUDE_LINES.lock() {
        Ok(g) => matches!(*g, Some((lo, hi)) if line as usize >= lo && line as usize <= hi),
        Err(_) => false,
    }
}

/// R44 — the accumulating typed session.
///
/// State is TEXT, deliberately. Module items (`mod`/`use`/`fn`/`type`/`impl`)
/// accumulate as source; bindings are materialised back as source literals after
/// each cell. Two properties fall out of that choice and both are load-bearing:
///
/// **Types are pinned.** A binding arrives in the next cell as the literal it
/// evaluated to, so redefining the function that produced it cannot silently
/// re-type it. A design that kept live values would re-infer `let x = make()`
/// against the NEW `make` while the heap still held the old value — a wrong
/// answer with a compile-time blessing on top (R44 §4.2).
///
/// **The re-check is idempotent.** Each cell is parsed fresh, so
/// `load_use_decls` — which PREPENDS imported items into the program and tracks
/// "already loaded" per call — runs exactly once per cell. Re-checking one
/// long-lived program would duplicate every import and E0002 on cell 2
/// (R44 §4.3).
/// One accumulated module-scope item: its declared name and its source text.
///
/// Named, because a session must be able to REPLACE `fn f` when a later cell
/// redefines it. Appending would give the program two `fn f` definitions and
/// E0002, which is a true statement about the composed text and a useless one
/// about what the user did (R44 §4 S5).
struct SessionItem {
    /// The declared name — `f` for `fn f(..)`, `Point` for `type Point = ..`.
    /// `use`/`mod` lines key on their own text, since they declare no new name.
    name: String,
    text: String,
    /// The cell that most recently defined it, for the E2400 message.
    cell: usize,
}

struct Session {
    /// Module-scope items, accumulated in cell order, one entry per name.
    items: Vec<SessionItem>,
    /// Bindings from prior cells, as `let name = <literal>` lines.
    prelude: String,
    /// Names the previous cell could NOT persist, with the reason (R44 §4 S10).
    skipped: Vec<String>,
    cell_no: usize,
    /// A cell's import closure was not the `AXON_REQUIRE_IMPORTS_DIGEST` one
    /// (E2404): the session reads no further input and ends with exit 8 (AR5).
    imports_refused: bool,
}

impl Session {
    fn new() -> Self {
        Session {
            items: Vec::new(),
            prelude: String::new(),
            skipped: Vec::new(),
            cell_no: 0,
            imports_refused: false,
        }
    }

    /// Split a cell into (module items, statements).
    ///
    /// Module items must sit at module scope; statements must sit inside `main`,
    /// because a module-level `let` registers as a function name and assigning to
    /// it is refused (`E0001`) — which would make `rows = rows + [x]`, the single
    /// most common statement a model writes, permanently illegal (R44 §1.2).
    fn split_cell(src: &str) -> (Vec<(String, String)>, String) {
        let mut items: Vec<(String, String)> = Vec::new();
        let mut cur = String::new();
        let mut stmts = String::new();
        let mut depth = 0i32;
        let mut in_item = false;
        for line in src.lines() {
            let t = line.trim_start();
            if depth == 0 && !in_item {
                in_item = t.starts_with("fn ")
                    || t.starts_with("type ")
                    || t.starts_with("mod ")
                    || t.starts_with("use ")
                    || t.starts_with("impl ")
                    || t.starts_with("trait ")
                    || t.starts_with("handler ")
                    || t.starts_with("@[");
            }
            if in_item {
                cur.push_str(line);
                cur.push('\n');
            } else {
                stmts.push_str(line);
                stmts.push('\n');
            }
            depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
            if depth <= 0 {
                depth = 0;
                // A single-line item (`mod x`, `use x.{y}`, a one-line fn) ends
                // here; a braced one ends when its braces close.
                if in_item && !cur.is_empty() {
                    items.push((Self::item_name(&cur), std::mem::take(&mut cur)));
                }
                in_item = false;
            }
        }
        if !cur.is_empty() {
            items.push((Self::item_name(&cur), cur));
        }
        (items, stmts)
    }

    /// The name an item declares, used as its replacement key.
    ///
    /// Attributes are skipped, so `@[test]\nfn t() {}` keys on `t` — otherwise a
    /// cell re-running an annotated function would stack duplicates. `use` and
    /// `mod` declare no new name, so they key on their own trimmed text: that
    /// still de-duplicates a repeated `mod helper` (which would E0002) without
    /// pretending they are redefinable.
    fn item_name(text: &str) -> String {
        for line in text.lines() {
            let t = line.trim_start();
            for kw in ["fn ", "type ", "impl ", "trait ", "handler "] {
                if let Some(rest) = t.strip_prefix(kw) {
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() {
                        return name;
                    }
                }
            }
            if t.starts_with("use ") || t.starts_with("mod ") {
                return t.trim_end().to_string();
            }
        }
        // Unrecognised shape: key on the whole text so it is never mistaken for
        // a redefinition of something else. Worst case it accumulates twice and
        // the checker says so, which is better than silently replacing an item
        // this parser did not understand.
        text.trim().to_string()
    }

    /// The full program this cell runs as: accumulated items, then a `main`
    /// holding the prelude followed by the cell's own statements.
    ///
    /// Also returns the 1-based line range the prelude occupies, so W0006 can be
    /// suppressed over exactly those lines (R44 §4 S11). A prelude binding the
    /// current cell happens not to read is not an unused variable — it is
    /// session state — and warning per binding per cell produces a storm that
    /// grows with session length, on the stderr the model reads.
    fn compose(&self, cell_items: &[(String, String)], cell_stmts: &str) -> Composed {
        let mut out = String::new();
        let mut spans: Vec<ItemSpan> = Vec::new();

        // The accumulated items, with any this cell redefines swapped in place.
        // In place, not appended: keeping source order stable means the E2400
        // message can say "defined earlier" and be telling the truth.
        let mut emitted: Vec<&str> = Vec::new();
        for it in &self.items {
            let replacement = cell_items.iter().find(|(n, _)| *n == it.name);
            let (text, cell) = match replacement {
                Some((_, t)) => (t.as_str(), self.cell_no),
                None => (it.text.as_str(), it.cell),
            };
            let start = out.lines().count() + 1;
            out.push_str(text);
            spans.push(ItemSpan {
                name: it.name.clone(),
                start,
                end: out.lines().count(),
                cell,
                redefined_now: replacement.is_some(),
            });
            emitted.push(&it.name);
        }
        // Items this cell introduces that are genuinely new.
        for (name, text) in cell_items {
            if emitted.contains(&name.as_str()) {
                continue;
            }
            let start = out.lines().count() + 1;
            out.push_str(text);
            spans.push(ItemSpan {
                name: name.clone(),
                start,
                end: out.lines().count(),
                cell: self.cell_no,
                redefined_now: true,
            });
        }

        out.push_str("fn main() {\n");
        let body_start = out.lines().count() + 1;
        let mut n = 0usize;
        for line in self.prelude.lines() {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
            n += 1;
        }
        for line in cell_stmts.lines() {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
            n += 1;
        }
        out.push_str("}\n");
        let body = if n == 0 {
            (0, 0)
        } else {
            (body_start, body_start + n - 1)
        };
        Composed {
            src: out,
            body,
            spans,
        }
    }
}

/// Where one accumulated item landed in the composed program.
struct ItemSpan {
    name: String,
    start: usize,
    end: usize,
    /// The cell that defined the text currently occupying this span.
    cell: usize,
    /// True when THIS cell supplied that text — so an error inside it is an
    /// ordinary error about what the user just wrote, not an E2400 about
    /// something they broke at a distance.
    redefined_now: bool,
}

struct Composed {
    src: String,
    /// 1-based line range of `main`'s body (R44 §4 S11).
    body: (usize, usize),
    spans: Vec<ItemSpan>,
}

/// One cell's outcome, for both the human and the jsonl renderers.
struct CellResult {
    ok: bool,
    stdout: String,
    diagnostics: Vec<String>,
    /// Why the cell aborted at RUNTIME, kept apart from `diagnostics` because
    /// the two surfaces need opposite things from it.
    ///
    /// The interpreter prints `axon: panic: …` to stderr itself, so the human
    /// view must NOT repeat it — but a `--protocol jsonl` host cannot see
    /// stderr, and without this its frame said `{"ok":false,"diagnostics":[]}`:
    /// failed, no reason. Folding it into `diagnostics` fixes the host and
    /// double-prints for the human; a separate field serves both.
    abort: Option<String>,
    /// Bindings that could not cross the boundary, NAMED rather than dropped.
    skipped: Vec<String>,
    /// The value of the cell's trailing expression, rendered (R44 §4 S6).
    /// `None` when the cell had no trailing expression, or it evaluated to unit
    /// — a cell ending in `println(..)` has already said what it had to say.
    value: Option<String>,
}

/// Read the `cell` string out of one JSON input frame (R44 Slice 5).
///
/// `--protocol jsonl` used to take a raw line and turn every `\n` in it into a
/// real newline. That corrupts any cell containing a `\n` escape in a string
/// literal — `println("a\nb")` became two lines, the second of which the
/// composer then indented into the middle of the program. It is a common enough
/// shape that the protocol was unusable for the hosts it exists to serve.
///
/// So the frame is JSON, and JSON's own escaping carries the cell intact. A
/// malformed frame is reported (E2403) rather than guessed at: a driver that
/// sent something unparseable needs to hear so, not watch a mangled cell run.
fn parse_cell_frame(line: &str) -> Result<String, String> {
    let t = line.trim();
    if !t.starts_with('{') {
        return Err(
            "expected a JSON object per line, e.g. {\"cell\": \"let x = 1\"} — a raw line \
             cannot carry a multi-line cell unambiguously"
                .to_string(),
        );
    }
    let key = "\"cell\"";
    let kpos = t
        .find(key)
        .ok_or_else(|| "frame has no `cell` field".to_string())?;
    let after = t[kpos + key.len()..].trim_start();
    let after = after
        .strip_prefix(':')
        .ok_or_else(|| "`cell` is not followed by `:`".to_string())?
        .trim_start();
    let body = after
        .strip_prefix('"')
        .ok_or_else(|| "`cell` value is not a string".to_string())?;

    let mut out = String::new();
    let mut chars = body.chars();
    loop {
        match chars.next() {
            None => return Err("unterminated string in `cell`".to_string()),
            Some('"') => break,
            Some('\\') => match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('b') => out.push('\u{8}'),
                Some('f') => out.push('\u{c}'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('u') => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if hex.len() != 4 {
                        return Err("truncated \\u escape in `cell`".to_string());
                    }
                    let cp = u32::from_str_radix(&hex, 16)
                        .map_err(|_| format!("invalid \\u escape `{hex}` in `cell`"))?;
                    // Lone surrogates have no scalar value. Refusing beats
                    // substituting U+FFFD, which would silently alter the cell.
                    match char::from_u32(cp) {
                        Some(c) => out.push(c),
                        None => {
                            return Err(format!(
                                "\\u{hex} is not a Unicode scalar value (lone surrogate?)"
                            ))
                        }
                    }
                }
                Some(other) => return Err(format!("unknown escape `\\{other}` in `cell`")),
                None => return Err("frame ends inside an escape".to_string()),
            },
            Some(c) => out.push(c),
        }
    }
    Ok(out)
}

/// `axon card [--sha256 | --card-version]` (IG2, RC-2): the card on stdout,
/// its sha256 - the value a transcript records to pin which card a model saw -
/// or its version number.
fn cmd_card(sha256: bool, card_version: bool) {
    if card_version {
        println!("{}", axon_core::card::CARD_VERSION);
        return;
    }
    let card = axon_core::card::card();
    if sha256 {
        use sha2::Digest;
        let d = sha2::Sha256::digest(card.as_bytes());
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        println!("{hex}");
    } else {
        print!("{card}");
    }
}

/// `axon grammar [--sha256]` (LV-1): the grammar on stdout (refused when it is
/// over `MAX_GRAMMAR_BYTES`), or its sha256.
fn cmd_grammar(sha256: bool) {
    let g = axon_core::grammar::GRAMMAR;
    if let Err(e) = axon_core::grammar::check_grammar_size(g) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
    if sha256 {
        use sha2::Digest;
        let d = sha2::Sha256::digest(g.as_bytes());
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        println!("{hex}");
    } else {
        print!("{g}");
    }
}

/// `axon reference` — the complete surface of THIS build, generated from the
/// tables the compiler itself uses.
///
/// Every section is derived, never transcribed. `CLAUDE.md` is a curated
/// selection and says so; this is the exhaustive counterpart, and the two answer
/// different questions. A reader who needs to know "does this build support X"
/// asks here.
fn cmd_reference(json: bool) {
    use clap::CommandFactory;
    let cmd = Cli::command();
    let mut verbs: Vec<(String, String)> = cmd
        .get_subcommands()
        .map(|c| {
            let about = c
                .get_about()
                .map(|a| a.to_string())
                .unwrap_or_default()
                // The first line only: a verb table wants one line per verb, and
                // the long help is available from `axon <verb> --help`.
                .lines()
                .next()
                .unwrap_or_default()
                .to_string();
            (c.get_name().to_string(), about)
        })
        .collect();
    verbs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut builtins: Vec<&axon_core::builtins::BuiltinFn> =
        axon_core::builtins::BUILTINS.iter().collect();
    builtins.sort_by(|a, b| a.name.cmp(b.name));

    let attrs = axon_core::builtins::DEFERRED_ATTRS;
    let codes = axon_core::error::ALL_CODES;
    let envs = axon_core::env_registry::ALL_ENV_VARS;

    if json {
        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\t', "\\t")
        };
        let vs: Vec<String> = verbs
            .iter()
            .map(|(n, a)| format!("{{\"name\":\"{}\",\"about\":\"{}\"}}", esc(n), esc(a)))
            .collect();
        let bs: Vec<String> = builtins
            .iter()
            .map(|b| {
                let ps: Vec<String> = b
                    .params
                    .iter()
                    .map(|(n, t)| format!("{{\"name\":\"{}\",\"type\":\"{}\"}}", esc(n), esc(t)))
                    .collect();
                format!(
                    "{{\"name\":\"{}\",\"params\":[{}],\"ret\":\"{}\",\"doc\":\"{}\"}}",
                    esc(b.name),
                    ps.join(","),
                    esc(b.ret),
                    esc(b.doc)
                )
            })
            .collect();
        let as_: Vec<String> = attrs.iter().map(|a| format!("\"{}\"", esc(a))).collect();
        let cs: Vec<String> = codes
            .iter()
            .map(|(c, d)| {
                format!(
                    "{{\"code\":\"{}\",\"description\":\"{}\",\"reserved\":{}}}",
                    esc(c),
                    esc(d),
                    d.contains("RESERVED")
                )
            })
            .collect();
        let es: Vec<String> = envs
            .iter()
            .map(|(n, d)| format!("{{\"name\":\"{}\",\"description\":\"{}\"}}", esc(n), esc(d)))
            .collect();
        println!(
            "{{\"schema\":\"axon-reference/1\",\"version\":\"{}\",\"verbs\":[{}],\"builtins\":[{}],\"attributes\":[{}],\"diagnostics\":[{}],\"env_vars\":[{}]}}",
            esc(env!("CARGO_PKG_VERSION")),
            vs.join(","),
            bs.join(","),
            as_.join(","),
            cs.join(","),
            es.join(","),
        );
        return;
    }

    println!("<!-- GENERATED by `axon reference`. Do not edit by hand.");
    println!("     Regenerate with: axon reference > AXON_REFERENCE.md");
    println!("     Gated by scripts/reference_gate.sh, which fails if this file");
    println!("     drifts from the binary in EITHER direction. -->");
    println!();
    println!("# Axon Reference");
    println!();
    let live = codes
        .iter()
        .filter(|(_, d)| !d.contains("RESERVED"))
        .count();
    println!(
        "The complete surface of this build — {} CLI verbs, {} builtins, {} attributes, \
         {} diagnostic codes ({} live, {} reserved), {} environment variables.",
        verbs.len(),
        builtins.len(),
        attrs.len(),
        codes.len(),
        live,
        codes.len() - live,
        envs.len(),
    );
    println!();
    println!(
        "Generated from the compiler's own tables (`BUILTINS`, `DEFERRED_ATTRS`, the clap \
         subcommand list), so it cannot describe a language this binary does not implement. \
         `CLAUDE.md` is a curated selection and says so; this is the exhaustive counterpart."
    );
    println!();

    println!("## CLI verbs ({})", verbs.len());
    println!();
    println!("| Verb | Purpose |");
    println!("|---|---|");
    for (n, a) in &verbs {
        println!("| `axon {n}` | {a} |");
    }
    println!();
    println!("Run `axon <verb> --help` for flags and long-form help.");
    println!();

    println!("## Attributes ({})", attrs.len());
    println!();
    for a in attrs {
        println!("- `@[{a}]`");
    }
    println!();

    println!("## Environment variables ({})", envs.len());
    println!();
    println!(
        "Every `AXON_*` variable the SHIPPED code reads — gated in both directions, so a \
         variable that quietly does nothing cannot appear here, and one that changes \
         behaviour cannot be left out."
    );
    println!();
    println!("| Variable | Effect |");
    println!("|---|---|");
    for (n, d) in envs {
        let doc = d.replace('|', "\\|");
        println!("| `{n}` | {doc} |");
    }
    println!();

    println!(
        "## Diagnostic codes ({}, of which {} live)",
        codes.len(),
        live
    );
    println!();
    println!(
        "A code marked **reserved** is declared but emitted nowhere in this build. Listing \
         those as if they were live would be the same defect this reference exists to fix."
    );
    println!();
    println!("| Code | Meaning |");
    println!("|---|---|");
    for (c, d) in codes {
        let doc = d.replace('|', "\\|");
        println!("| `{c}` | {doc} |");
    }
    println!();

    println!("## Builtins ({})", builtins.len());
    println!();
    println!("| Signature | Purpose |");
    println!("|---|---|");
    for b in &builtins {
        // Pipes would break the table; the full text is in `--json`.
        let doc = b.doc.replace('|', "\\|").replace('\n', " ");
        println!("| `{}` | {} |", b.signature(), doc);
    }
}

fn cmd_session(protocol: Option<String>, show_program: bool, transcript: Option<PathBuf>) {
    // R23: the mint-TCB certificate gate, on every verb that EXECUTES.
    //
    // It ran on `run` and the native build path and nowhere else, so under
    // `AXON_REQUIRE_CERTS=1` — a fail-closed operator policy — `test`, `deploy`,
    // `goal` and `session` all executed program code without it. `deploy` is the
    // pointed one: it is strictly more consequential than `run`, and an operator
    // who turns the policy on to stop an unverified mint TCB from running would
    // have had it enforced on the rehearsal and skipped on the ship.
    //
    // No-op unless the policy is set, so this costs nothing by default.
    axon_core::cert_gate::enforce_or_exit();

    // The transcript must say HOW it was recorded, not just what was typed.
    //
    // A session recorded under `--require-contained` has cells that were refused
    // at check time and therefore performed no I/O. Replay the same transcript
    // WITHOUT the flag and those cells run, reach the world, and diverge from the
    // journal — exit 11. The divergence machinery catches it, which is the system
    // working, but "the (journal, transcript) pair is self-contained" was only
    // true if the flags came with it. Now they do.
    if let Some(t) = &transcript {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(t)
        {
            use std::io::Write;
            let flags = if axon_core::capabilities::require_contained_enabled() {
                " --require-contained"
            } else {
                ""
            };
            let _ = writeln!(
                f,
                "// axon-session transcript — cells in order, each followed by its outcome.\n\
                 // recorded with:  axon session{flags}\n\
                 // to replay:      AXON_REPLAY=<journal> axon session{flags} < this-file\n\
                 // Replaying with DIFFERENT flags is a different session: a cell refused\n\
                 // here may run there, reach the world, and diverge from the journal (exit 11).\n"
            );
        }
    }
    use std::io::BufRead;
    let jsonl = protocol.as_deref() == Some("jsonl");
    if let Some(p) = protocol.as_deref() {
        if p != "jsonl" {
            eprintln!("error: unknown --protocol `{p}` (supported: jsonl)");
            process::exit(2);
        }
    }

    // R44 §5 A1 — a session is ONE run, not one per cell. The run-id is stamped
    // once here and every record inside carries its cell index, so the audit
    // trail can say WHICH cell did a thing. Stamping per cell instead would give
    // a session of 40 cells 40 unrelated run-ids and no way to tell they were
    // the same sitting.
    let run_id = generate_run_id();
    let seed = effective_seed();
    if std::env::var("AXON_SEED").is_err() {
        std::env::set_var("AXON_SEED", seed.to_string());
    }
    axon_core::interp::append_run_start_jsonl(&run_id, seed, "<session>");
    eprintln!("axon: session run-id {run_id}");

    // R44 §5 A2 — ONE journal for the whole session, installed once here rather
    // than per cell. Before this, `AXON_RECORD=… axon session` wrote no journal
    // at all and said nothing about it: the user asked to record and got silence,
    // which reads as "recorded" until someone looks for the file.
    let replay_mode = match axon_core::replay::install_from_env() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    let mut sess = Session::new();
    let stdin = std::io::stdin();
    let mut buf = String::new();

    if !jsonl {
        println!("axon session — the accumulated program is re-type-checked every cell.");
        println!("Blank line runs the cell; Ctrl-D exits.");
    }

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if jsonl {
            if line.trim().is_empty() {
                continue;
            }
            let cell = match parse_cell_frame(&line) {
                Ok(c) => c,
                Err(why) => {
                    sess.cell_no += 1;
                    let r = CellResult {
                        ok: false,
                        abort: None,
                        stdout: String::new(),
                        diagnostics: vec![format!("[{}] {why}", axon_core::error::E2403)],
                        skipped: Vec::new(),
                        value: None,
                    };
                    println!("{}", render_cell_jsonl(&sess, &r));
                    continue;
                }
            };
            if cell.trim().is_empty() {
                continue;
            }
            let r = run_cell(&mut sess, &cell, show_program, transcript.as_ref());
            println!("{}", render_cell_jsonl(&sess, &r));
            if sess.imports_refused {
                break;
            }
            continue;
        }
        if line.trim().is_empty() {
            if buf.trim().is_empty() {
                continue;
            }
            let r = run_cell(&mut sess, &buf, show_program, transcript.as_ref());
            render_cell_human(&r);
            buf.clear();
            if sess.imports_refused {
                break;
            }
            continue;
        }
        buf.push_str(&line);
        buf.push('\n');
    }
    // A trailing cell with no blank line after it still runs — losing the last
    // cell because the input ended without a newline would be a silent drop.
    if !jsonl && !buf.trim().is_empty() {
        let r = run_cell(&mut sess, &buf, show_program, transcript.as_ref());
        render_cell_human(&r);
    }

    // R44 §5 A4 — the ledger flushes ONCE, at session end, covering every cell.
    // A session must not be a way to make capability use less legible than a
    // single run is.
    if let Err(e) = axon_audit::flush_ledger() {
        eprintln!("error: audit ledger integrity check failed: {e}");
    }
    // A replay that diverged is not the session it claims to be, and saying so
    // must not depend on the program's cooperation — same guard `axon run` uses,
    // decided from state no cell can reach.
    if let Some(d) = axon_core::replay::finish() {
        if !d.already_reported {
            eprintln!("axon: replay divergence: {}", d.report);
        }
        process::exit(axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE);
    }
    if replay_mode == axon_core::replay::Mode::Recording {
        eprintln!(
            "axon: recorded host journal to {}",
            std::env::var(axon_core::replay::RECORD_ENV_VAR).unwrap_or_default()
        );
    }
    // AR5: the first cell whose import closure is not the required one ends the
    // session, exit 8 — after its frame, the ledger's end check and the replay
    // check above, so nothing a refusal skips is left unsaid.
    if sess.imports_refused {
        process::exit(8);
    }
}

/// Check, then run, then accumulate — in that order, and only advancing on success.
/// Does this composed program type-check? Used only to decide whether the
/// trailing-expression rewrite is safe, so its diagnostics are discarded — the
/// real check runs afterwards on whichever form was chosen and reports properly.
fn session_probe_checks(src: &str, cell_no: usize) -> bool {
    let path = std::env::temp_dir().join(format!(
        "axon_session_probe_{}_{}.ax",
        std::process::id(),
        cell_no
    ));
    if std::fs::write(&path, src).is_err() {
        return false;
    }
    let prev = set_session_quiet(true);
    let ok = match parse_source_located_cli(src, &path) {
        // A closure that is not the required one fails the probe (AR5): the real
        // check then refuses the cell with E2404, and this file is still removed.
        Ok(mut program) => {
            let (errors, _, closure) =
                check_pipeline_located_unenforced(&mut program, src, &path, None);
            errors.is_empty() && imports_digest_mismatch(&closure).is_none()
        }
        Err(_) => false,
    };
    set_session_quiet(prev);
    let _ = std::fs::remove_file(&path);
    ok
}

/// The reserved binding a trailing expression's value is captured through.
///
/// Chosen to be un-writable by accident and un-shadowable in practice; it is
/// stripped from the prelude and from the shape inventory before either is
/// shown, so it never looks like a binding the user made.
const CELL_VALUE: &str = "__axon_cell_value";

/// Rewrite a cell's last line as `let __axon_cell_value = <expr>` when it looks
/// like a trailing expression (R44 §4 S6).
///
/// Conservative by design. A missed trailing expression just means no value is
/// displayed — the behaviour before this existed — whereas wrapping something
/// that is not an expression turns a working cell into a failing one. The caller
/// additionally RETRIES unwrapped if the wrapped form does not check, so this
/// heuristic cannot cost the user a cell either way.
fn wrap_trailing_expr(stmts: &str) -> Option<String> {
    let lines: Vec<&str> = stmts.lines().collect();
    let last_idx = lines.iter().rposition(|l| !l.trim().is_empty())?;
    let last = lines[last_idx].trim();
    if last.is_empty() {
        return None;
    }
    // Statement keywords, and anything opening or closing a block: a cell
    // ending in `}` is a multi-line construct, not an expression to display.
    for kw in [
        "let ", "return", "while ", "for ", "fn ", "type ", "mod ", "use ", "impl ", "trait ",
        "handler ", "@[",
    ] {
        if last.starts_with(kw) {
            return None;
        }
    }
    if last.ends_with('{') || last.ends_with('}') || last.ends_with(',') {
        return None;
    }
    // A bare assignment (`rows = rows + [1]`) is a statement. Comparisons are
    // not — `==`/`!=`/`<=`/`>=` all contain `=` and must not be mistaken for one.
    if let Some(eq) = last.find('=') {
        let before = last.as_bytes().get(eq.wrapping_sub(1)).copied();
        let after = last.as_bytes().get(eq + 1).copied();
        let is_comparison = matches!(before, Some(b'!') | Some(b'<') | Some(b'>') | Some(b'='))
            || after == Some(b'=');
        if !is_comparison {
            return None;
        }
    }
    // Only when the braces balance on that line — otherwise it is a fragment of
    // something larger and binding it would be a parse error.
    if last.matches('{').count() != last.matches('}').count()
        || last.matches('(').count() != last.matches(')').count()
    {
        return None;
    }
    let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    out[last_idx] = format!("let {CELL_VALUE} = {last}");
    Some(out.join("\n") + "\n")
}

fn run_cell(
    sess: &mut Session,
    cell: &str,
    show_program: bool,
    transcript: Option<&PathBuf>,
) -> CellResult {
    sess.cell_no += 1;
    // Written BEFORE the cell runs, and whether or not it succeeds: a transcript
    // that silently omitted the cell that failed would replay a different session
    // from the one recorded, and the journal would diverge with no clue why.
    //
    // The OUTCOME is appended afterwards (see `mark_transcript` below), so a
    // process that dies mid-cell leaves the cell body with no marker — which is
    // itself the honest record: that cell did not complete.
    if let Some(t) = transcript {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(t)
        {
            use std::io::Write;
            let _ = write!(f, "{cell}");
        }
    }
    axon_core::interp::set_session_cell(sess.cell_no);
    let (cell_items, original_stmts) = Session::split_cell(cell);

    // A cell that declares `fn main` collides with the one the session composes
    // around it, and the raw diagnostic is "the name `main` is defined more than
    // once in this module" — blaming a duplicate the author never wrote and
    // cannot see, since the other `main` is generated. This is not an exotic
    // case: a model writing Axon knows programs have a `main` and will reach for
    // it, and the session's whole audience is model-written code.
    //
    // Refused rather than silently unwrapped: treating `fn main() { .. }` as
    // sugar for its body would be convenient right up to the cell that also
    // declares items or expects arguments, and a session that quietly rewrites
    // what you typed is worse than one that explains itself.
    // The reserved capture namespace. A cell binding `__axon_cell_value` had its
    // value silently absorbed by the trailing-expression machinery and then
    // vanish from the prelude — displayed once, gone next cell, no note. Nobody
    // types this by accident, but a silent vanish is the one shape this session
    // is not allowed to have.
    if let Some(bad) = original_stmts
        .lines()
        .filter_map(|l| l.trim().strip_prefix("let "))
        .map(|r| {
            r.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .next()
                .unwrap_or("")
        })
        .find(|n| n.starts_with("__axon_"))
    {
        mark_transcript(
            transcript,
            sess.cell_no,
            "REFUSED: bound a reserved `__axon_` name",
        );
        return CellResult {
            ok: false,
            abort: None,
            stdout: String::new(),
            diagnostics: vec![format!(
                "[{}] `{bad}` is in the `__axon_` namespace the session reserves for itself \
                 (it is how a cell's trailing-expression value is captured). Binding it would \
                 make the value disappear between cells with no diagnostic. Rename it.",
                axon_core::error::E2402
            )],
            skipped: Vec::new(),
            value: None,
        };
    }

    if let Some((name, _)) = cell_items.iter().find(|(n, _)| n == "main") {
        let _ = name;
        mark_transcript(
            transcript,
            sess.cell_no,
            "REFUSED: cell declared its own `fn main`",
        );
        return CellResult {
            ok: false,
            abort: None,
            stdout: String::new(),
            diagnostics: vec![format!(
                "[{}] a session cell must not declare `fn main` — the session composes one \
                 around your statements, so writing your own collides with it. Drop the \
                 wrapper and write the statements directly: a cell's top level IS the body \
                 of `main`, and bindings there persist into the next cell.",
                axon_core::error::E2402
            )],
            skipped: Vec::new(),
            value: None,
        };
    }

    // Try the trailing-expression form first; fall back to the literal cell if
    // it does not check, so the heuristic can never cost a working cell.
    let mut cell_stmts = original_stmts.clone();
    let mut wrapped = false;
    if let Some(w) = wrap_trailing_expr(&original_stmts) {
        let probe = sess.compose(&cell_items, &w);
        if session_probe_checks(&probe.src, sess.cell_no) {
            cell_stmts = w;
            wrapped = true;
        }
    }
    let _ = wrapped;
    let composed = sess.compose(&cell_items, &cell_stmts);
    let src = composed.src.clone();
    set_session_prelude_lines(Some(composed.body));
    if show_program {
        eprintln!("--- cell {} ---\n{src}", sess.cell_no);
    }

    let path = std::env::temp_dir().join(format!(
        "axon_session_{}_{}.ax",
        std::process::id(),
        sess.cell_no
    ));
    if std::fs::write(&path, &src).is_err() {
        return CellResult {
            ok: false,
            abort: None,
            stdout: String::new(),
            diagnostics: vec!["could not write the composed cell to a temp file".into()],
            skipped: Vec::new(),
            value: None,
        };
    }

    let mut program = match parse_source_located_cli(&src, &path) {
        Ok(p) => p,
        Err(diag) => {
            let _ = std::fs::remove_file(&path);
            set_session_prelude_lines(None);
            mark_transcript(
                transcript,
                sess.cell_no,
                "REFUSED at parse — did not execute, did not accumulate",
            );
            return CellResult {
                ok: false,
                stdout: String::new(),
                // Same as `attribute_errors`: carry the hint. This is the path
                // that matters most — the parse tier is where 100% of measured
                // model failures land, and every foreign-keyword hint
                // (`mut`, `:=`, `f"…"`, three-clause `for`) lives there.
                diagnostics: vec![match &diag.help {
                    Some(h) => format!("[{}] {} — help: {}", diag.code, diag.message, h),
                    None => format!("[{}] {}", diag.code, diag.message),
                }],
                abort: None,
                skipped: Vec::new(),
                value: None,
            };
        }
    };
    let (errors, _, closure) = check_pipeline_located_unenforced(&mut program, &src, &path, None);
    // AR5: a closure that is not the `AXON_REQUIRE_IMPORTS_DIGEST` one refuses
    // the cell before it executes or accumulates, and ends the session (exit 8
    // at its end path) — the same contract `run` keeps, with a frame.
    if let Some(why) = imports_digest_mismatch(&closure) {
        let _ = std::fs::remove_file(&path);
        set_session_prelude_lines(None);
        sess.imports_refused = true;
        mark_transcript(
            transcript,
            sess.cell_no,
            "REFUSED (imports digest) — did not execute, did not accumulate",
        );
        return CellResult {
            ok: false,
            abort: None,
            stdout: String::new(),
            diagnostics: vec![format!(
                "[{}] {why}\n  the session ends here (exit 8): a session's import closure must \
                 equal the approved one, so `use` the approved modules in the first cell",
                axon_core::error::E2404
            )],
            skipped: Vec::new(),
            value: None,
        };
    }
    if !errors.is_empty() {
        let _ = std::fs::remove_file(&path);
        set_session_prelude_lines(None);
        // The cell did not execute and does not accumulate: session state is
        // byte-identical to before it (R44 §4 S4).
        mark_transcript(
            transcript,
            sess.cell_no,
            "REFUSED at check — did not execute, did not accumulate",
        );
        return CellResult {
            ok: false,
            abort: None,
            stdout: String::new(),
            diagnostics: attribute_errors(sess, &composed, &cell_items, &errors),
            skipped: Vec::new(),
            value: None,
        };
    }

    let prev = axon_core::interp::set_session_capture(true);
    let (code, out) = axon_core::interp::run_program_capturing(&program);
    axon_core::interp::set_session_capture(prev);
    set_session_prelude_lines(None);
    axon_core::interp::set_session_cell(0);
    let _ = std::fs::remove_file(&path);

    let captured = axon_core::interp::take_session_result();
    let ok = code == 0 && captured.is_some();
    // Why the cell aborted, for a caller that cannot see stderr. Taken
    // unconditionally so a reason left by an earlier cell can never be
    // attributed to this one.
    let abort_reason = axon_core::interp::take_last_abort();
    let mut skipped = Vec::new();
    let mut value: Option<String> = None;
    if let Some((bindings, _shapes)) = captured {
        // Pull the trailing expression's value out, and keep the reserved name
        // out of the prelude — it is this cell's answer, not a binding the user
        // made, and carrying it forward would make it visible to later cells.
        let mut kept = String::new();
        for l in bindings.lines() {
            if let Some(lit) = l.strip_prefix(&format!("let {CELL_VALUE} = ")) {
                value = Some(lit.to_string());
            } else if l.starts_with(&format!("// SKIPPED {CELL_VALUE}:")) {
                // Unit, or anything with no literal form. A cell whose trailing
                // expression was `println(..)` has already printed; showing
                // "unit has no binding form" would be noise about an internal
                // detail the user never wrote.
            } else {
                kept.push_str(l);
                kept.push('\n');
            }
        }
        let bindings = kept;
        // A binding that could not be persisted is NAMED, never silently
        // dropped: a name the model can see but not reuse is the case it most
        // needs told about (R44 §4 S10).
        for l in bindings.lines() {
            if let Some(rest) = l.strip_prefix("// SKIPPED ") {
                skipped.push(rest.to_string());
            }
        }
        if ok {
            // Replace in place, then append what is genuinely new. Order is the
            // order compose() emitted, so "defined earlier" stays true.
            for (name, text) in &cell_items {
                match sess.items.iter_mut().find(|i| i.name == *name) {
                    Some(existing) => {
                        existing.text = text.clone();
                        existing.cell = sess.cell_no;
                    }
                    None => sess.items.push(SessionItem {
                        name: name.clone(),
                        text: text.clone(),
                        cell: sess.cell_no,
                    }),
                }
            }
            sess.prelude = bindings;
            sess.skipped = skipped.clone();
        }
    }
    // A cell that failed at RUNTIME is the one an auditor most needs flagged: it
    // may already have written files or sent requests before it died, and §4.4
    // is explicit that rollback does not undo those.
    mark_transcript(
        transcript,
        sess.cell_no,
        if ok {
            "ok"
        } else {
            "FAILED at runtime — bindings discarded, but any effects it already had were NOT undone"
        },
    );
    CellResult {
        ok,
        stdout: out,
        // A cell that aborted says WHY. This was `Vec::new()` unconditionally,
        // so a runtime panic reached a jsonl host as
        // `{"ok":false,"diagnostics":[]}` — failed, no reason — while the human
        // view printed the panic straight from the interpreter. The host driver
        // is the consumer that cannot see stderr, and it is the RLM surface.
        diagnostics: Vec::new(),
        abort: if ok { None } else { abort_reason },
        skipped,
        value,
    }
}

/// Turn check errors into messages, promoting to **E2400** any error that lands
/// in an item an EARLIER cell wrote.
///
/// R44 §4.1 — the product. `fn f` redefined in cell 3 with a different return
/// type does not break cell 3; it breaks `g`, written in cell 2, which calls it.
/// The raw diagnostic points at `g` and says "type mismatch", which is true and
/// leaves the reader to work out that a redefinition three cells later is why.
/// Naming the redefinition, the broken item, and the cell it came from is the
/// whole difference between this and a dynamic kernel that accepts the cell and
/// fails later somewhere else.
fn attribute_errors(
    sess: &Session,
    composed: &Composed,
    cell_items: &[(String, String)],
    errors: &[axon_core::PipelineDiagnostic],
) -> Vec<String> {
    let redefined: Vec<&str> = cell_items
        .iter()
        .filter(|(n, _)| sess.items.iter().any(|i| i.name == *n))
        .map(|(n, _)| n.as_str())
        .collect();

    let mut out = Vec::new();
    let mut blamed: Vec<&str> = Vec::new();
    for e in errors {
        let line = e.line as usize;
        let owner = composed
            .spans
            .iter()
            .find(|sp| line >= sp.start && line <= sp.end);
        match owner {
            // An error inside an item an earlier cell wrote, in a cell that
            // redefined something: the redefinition is the cause.
            Some(sp) if !sp.redefined_now && !redefined.is_empty() => {
                if !blamed.contains(&sp.name.as_str()) {
                    blamed.push(&sp.name);
                    let culprits = redefined.join("`, `");
                    out.push(format!(
                        "[{}] redefining `{culprits}` breaks `{}`, defined earlier in this \
                         session (cell {}) — {}",
                        axon_core::error::E2400,
                        sp.name,
                        sp.cell,
                        e.message,
                    ));
                }
            }
            // An error with no resolvable span (line 0) once the cause has
            // already been named is a knock-on of that same break — the checker
            // reports the mismatch twice more, once unlocated. Repeating it adds
            // noise without adding information, and the E2400 above already says
            // what happened. Errors that DO resolve to a span are still shown:
            // a genuinely unrelated mistake in the same cell must not be hidden
            // just because a redefinition also went wrong.
            None if !blamed.is_empty() && line == 0 => {}
            // The repair hint travels with the message.
            //
            // A session cell is the surface a model iterates on, and this
            // flattening dropped `help` — so the one consumer that most needs
            // "write `let x = …`" got the code and the complaint and nothing to
            // act on, on BOTH the human view and the `axon-session/1` frames a
            // host driver reads. The hint is appended to the same string rather
            // than added as a field, so the published schema is unchanged.
            _ => out.push(match &e.help {
                Some(h) => format!("[{}] {} — help: {}", e.code, e.message, h),
                None => format!("[{}] {}", e.code, e.message),
            }),
        }
    }
    if !blamed.is_empty() {
        out.push(format!(
            "note: the session is unchanged — `{}` still has its previous definition",
            redefined.join("`, `"),
        ));
    }
    out
}

/// Append a cell's outcome to the transcript, then the blank line that separates
/// cells.
///
/// R44 §12 Q2. Without this every cell reads identically, so an auditor cannot
/// tell that a refused cell contributed nothing — the same absent-vs-passed
/// collapse the rest of this cycle was spent closing, in the artifact whose whole
/// job is to say what happened.
///
/// The marker is an Axon comment, so feeding the transcript back still replays:
/// it joins the preceding cell and the lexer ignores it.
fn mark_transcript(transcript: Option<&PathBuf>, cell_no: usize, outcome: &str) {
    let Some(t) = transcript else { return };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(t)
    {
        use std::io::Write;
        let _ = writeln!(f, "// axon-session: cell {cell_no} {outcome}\n");
    }
}

fn render_cell_human(r: &CellResult) {
    print!("{}", r.stdout);
    if let Some(v) = &r.value {
        println!("{v}");
    }
    for d in &r.diagnostics {
        eprintln!("  {d}");
    }
    for s in &r.skipped {
        eprintln!("  note: did not persist — {s}");
    }
    // The abort REASON is not printed here: the interpreter already wrote
    // `axon: panic: …` to stderr, and repeating it puts the same sentence on
    // screen twice. What the reader still needs is what the rollback covers.
    if !r.ok && r.diagnostics.is_empty() {
        // R44 §4.4 — say what rollback actually covers. This used to read
        // "session is unchanged", which is true for a cell refused at CHECK time
        // and false for one that failed at RUNTIME: by then it may have written
        // files, sent HTTP, spent budget, mutated a dict a previous cell still
        // holds, or tripped the corrigibility latch, which is one-way by design
        // and must survive a rollback. Claiming transactionality the session
        // cannot deliver is worse than not claiming it.
        eprintln!(
            "  (cell failed at runtime — its bindings were discarded, but anything it \
             already did to the outside world was not undone)"
        );
    }
}

fn render_cell_jsonl(sess: &Session, r: &CellResult) -> String {
    // Escape EVERY character JSON forbids raw in a string, not the three that
    // happened to come up. The previous version handled `\`, `"` and newline —
    // so a cell printing a TAB emitted a raw 0x09 inside the string and the
    // frame was not valid JSON. `json.loads` rejects it outright:
    //
    //   {"stdout":"a<TAB>b\n"}  ->  Invalid control character at ... (char 57)
    //
    // A program printing a tab is completely ordinary — table output, TSV,
    // indentation — so the protocol broke for the host drivers it exists to
    // serve, silently, on output the program was right to produce. RFC 8259
    // requires escaping U+0000 through U+001F; everything above that is legal
    // raw, which keeps `日本語` and `★` intact rather than \u-mangling them.
    let esc = |s: &str| {
        let mut out = String::with_capacity(s.len() + 8);
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    };
    // The abort reason joins `diagnostics` HERE and only here. A jsonl host
    // cannot see the `axon: panic: …` the interpreter writes to stderr, so
    // without this the frame is `{"ok":false,"diagnostics":[]}` — the cell
    // failed and the reason is unreachable. The human renderer deliberately
    // does the opposite and leaves it out, because there it would be the second
    // copy on screen.
    let diags: Vec<String> = r
        .diagnostics
        .iter()
        .chain(r.abort.iter())
        .map(|d| format!("\"{}\"", esc(d)))
        .collect();
    let skips: Vec<String> = r
        .skipped
        .iter()
        .map(|d| format!("\"{}\"", esc(d)))
        .collect();
    let value = match &r.value {
        Some(v) => format!("\"{}\"", esc(v)),
        None => "null".to_string(),
    };
    format!(
        "{{\"schema\":\"axon-session/1\",\"cell\":{},\"ok\":{},\"stdout\":\"{}\",\"value\":{},\"diagnostics\":[{}],\"not_persisted\":[{}]}}",
        sess.cell_no,
        r.ok,
        esc(&r.stdout),
        value,
        diags.join(","),
        skips.join(","),
    )
}

fn cmd_run(file: PathBuf, args: Vec<String>, verbose: bool, source_fd: Option<i32>) {
    if source_fd.is_none() && is_polyglot_target(&file) {
        delegate_polyglot_run(&file, &args);
        return;
    }
    // Fix 5: validate .ax extension.
    validate_ax_extension(&file);

    // guest-fs GF-1: with `--source-fd` the program's bytes come from the
    // inherited fd and FILE is never opened, so a run under a filter that
    // withholds file syscalls issues no open of its own source.
    let fd_src = source_fd.map(read_source_fd);

    // Phase 9: stamp a run-start event (run-id + effective seed) so this run can
    // be replayed deterministically via `axon trace --replay <run-id>`.
    let run_id = generate_run_id();
    let seed = effective_seed();
    // If AXON_SEED was not already set, fix it to the seed we're about to stamp
    // so the interpreter and the provenance record are guaranteed to agree.
    if std::env::var("AXON_SEED").is_err() {
        std::env::set_var("AXON_SEED", seed.to_string());
    }
    match &fd_src {
        Some(src) => axon_core::interp::append_run_start_jsonl_bytes(
            &run_id,
            seed,
            &file.display().to_string(),
            Some(src.as_bytes()),
        ),
        None => {
            axon_core::interp::append_run_start_jsonl(&run_id, seed, &file.display().to_string())
        }
    }
    // AX-33: the program owns its stderr. The run-id used to be printed here
    // unconditionally, so no stderr protocol could hold under `axon run` and a
    // native build of the same program (which prints nothing) behaved
    // differently. It is always in the provenance log (`run_start` above, which
    // `axon trace --replay` reads); on stderr only when asked for (`--verbose`)
    // or when recording, where a journal is useless without the id that pairs
    // it with its provenance record.
    let recording = std::env::var(axon_core::replay::RECORD_ENV_VAR).is_ok_and(|p| !p.is_empty());
    if verbose || recording {
        eprintln!("axon: run-id {run_id}");
    }

    // Stamp provenance with this program's identity so `trace` keeps its
    // metrics distinct from other programs that share a function name
    // (BUG_HUNT #4).
    axon_core::interp::set_provenance_source(file.display().to_string());

    let src = fd_src.unwrap_or_else(|| read_source(&file));
    // AXON_FOR_RLM §2. This used the unlocated `parse_source` and printed bare
    // prose — no schema, no code, no line, no help — while `check` on the same
    // file emitted a located, structured diagnostic. The parse tier is where
    // 100% of a model's measured failures land, so the run-and-see loop every
    // other RLM engine uses was the one loop getting nothing back.
    let mut program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            emit_pipeline_diag(&diag);
            // Fix 8: exit 2 for compile errors.
            outcome::exit_with_outcome(
                outcome::Kind::Compile,
                "parse",
                2,
                &diag_outcome_reason(std::slice::from_ref(&*diag)),
            );
        }
    };

    // Type-check before running, so type errors are reported up front rather
    // than surfacing as interpreter runtime panics.
    //
    // AXON_FOR_RLM §2. This called `run_check_pipeline`, whose whole body is
    // `format!("[{code}] {message}")` over the typed diagnostics — because it
    // passes `""` as the source, so no span can resolve. `emit_error` then
    // re-derived JSON from that string by regex, recovering only what happened
    // to be inside `message`. `help`, `file`, `line`, `col`, `expected` and
    // `found` were all dropped, so a model in a run-and-see loop was told
    // neither what was wrong nor where. The located variant differs only in
    // being handed `src`.
    // guest-fs GF-1: FILE names the entry directory in fd mode too, so module
    // search (and the lock check below) see what a path run sees.
    let entry_dir = axon_core::entry_dir_of(&file);
    let (errors, _infer_ctx, _closure) =
        run_check_pipeline_located(&mut program, &src, &file, entry_dir);
    // M5: notes are emitted even when the program is otherwise clean — `run`
    // must not be the quiet path again (that was §2's whole defect).
    for note in floor_division_warnings(&src, &file) {
        emit_pipeline_diag(&note);
    }
    for note in empty_block_warnings(&src, &file) {
        emit_pipeline_diag(&note);
    }
    for note in mut_notes(&src, &file) {
        emit_pipeline_diag(&note);
    }
    if !errors.is_empty() {
        for err in &errors {
            emit_pipeline_diag(err);
        }
        outcome::exit_with_outcome(
            outcome::Kind::Compile,
            "check",
            2,
            &diag_outcome_reason(&errors),
        );
    }

    if !args.is_empty() {
        eprintln!("warning: `axon run` does not yet forward arguments to the program");
    }

    // R6 supply chain: `axon run` performed NO lockfile verification at all —
    // not even the warning `axon check` emits. So a module whose bytes changed
    // since `axon lock` EXECUTED silently, on the verb whose whole job is
    // execution, while the verb that merely type-checks reported it. The gap sat
    // exactly where it mattered most.
    //
    // Tamper-only: a program with imports and no lockfile stays silent (that is
    // the ordinary dev case and `check` already covers it), but a lockfile that
    // exists and disagrees is surfaced. This WARNS rather than halting — dev mode
    // is deliberately permissive per R6 §4.2, and `axon check --locked` remains
    // the fail-closed gate — but silence was not a defensible third option.
    let lock_json = !std::io::stderr().is_terminal();
    let lock_errors = verify_lock_tamper(&file, &program, false, lock_json);
    report_lock_errors(&lock_errors, lock_json);

    // R23: gate the kernel mint obligations on a SOLVER-FREE certificate check
    // before running anything — in EVERY build (Z3 not required). Off by default
    // (no output, byte-unchanged); under AXON_REQUIRE_CERTS it fails closed.
    axon_core::cert_gate::enforce_or_exit();

    // Record or replay every host interaction (AXON_RECORD / AXON_REPLAY).
    // Installed here — after the checks, immediately before execution — so the
    // journal contains the PROGRAM's host calls and none of the compiler's.
    // A bad journal fails the run now rather than halfway through.
    let replay_mode = match axon_core::replay::install_from_env() {
        Ok(m) => m,
        Err(e) => {
            let line = format!("error: {e}");
            eprintln!("{line}");
            outcome::exit_with_outcome(outcome::Kind::Compile, "replay-install", 2, &line);
        }
    };

    // Phase 5 §4: when built with the `smt` feature, statically discharge the
    // refinement-return / scalar-`@[verify]` obligations Z3 can prove ∀-inputs,
    // and run with those checks elided. Without the feature this is an empty set
    // (no behaviour change) — the runtime gate enforces everything as before.
    // R15: a program that suspends via `host_await` runs under the stdin/stdout
    // host driver, so `axon run` of an interactive program (a prompt loop) reads
    // user input. (The `contains` check is a cheap gate; a non-host_await program
    // mentioning the name in a comment would just take the equivalent worker-thread
    // path — same result.) Otherwise the normal, deep-stack run path.
    // Gap 6: inside an axon-vm microVM, AXON_VM_VSOCK_PORT is set by the launcher.
    // Route host_await through the vsock substrate instead of stdin/stdout.
    // K4: AXON_HOST_SOCKET (guest-kernel hypercall bridge) takes priority over vsock.
    let vsock_port: Option<u32> = std::env::var("AXON_VM_VSOCK_PORT")
        .ok()
        .and_then(|v| v.parse().ok());

    let code = if src.contains("host_await") {
        // Substrate priority: AXON_HOST_SOCKET (hypercall) > AXON_VM_VSOCK_PORT (vsock) > stdio.
        #[cfg(unix)]
        if std::env::var("AXON_HOST_SOCKET").is_ok() {
            axon_core::interp::run_suspendable_hypercall(&program)
        } else {
            #[cfg(target_os = "linux")]
            if let Some(port) = vsock_port {
                axon_core::interp::run_suspendable_vsock(&program, port)
            } else {
                axon_core::interp::run_suspendable_stdio(&program)
            }
            #[cfg(not(target_os = "linux"))]
            axon_core::interp::run_suspendable_stdio(&program)
        }
        #[cfg(not(unix))]
        axon_core::interp::run_suspendable_stdio(&program)
    } else {
        let discharged = compute_discharged(&program);
        axon_core::interp::run_program_with_discharged(&program, discharged)
    };
    // R28: flush the capability audit ledger before exiting.
    //
    // O-RLM-05: the flush now also confirms the file still holds every entry
    // this process appended, and the result is no longer discarded. A ledger
    // that lost records during the run is an integrity event — the audit exists
    // so capability use is detectable, and silence there means the erasure
    // worked. Reported loudly on stderr; whether it should also change the exit
    // code is a policy call (every code 0–8 is already assigned) and is logged
    // rather than decided here.
    if let Err(e) = axon_audit::flush_ledger() {
        eprintln!("error: audit ledger integrity check failed: {e}");
    }

    // A replay that diverged is not the run it claims to be, and saying so must
    // not depend on the program's cooperation: the program may have caught the
    // error from the host and exited 0. So the code is decided from state the
    // program cannot reach. This is the "partial replay is worse than none"
    // guard — an auditor must never be handed a transcript of a run that did
    // not happen, with a clean exit to vouch for it.
    if let Some(d) = axon_core::replay::finish() {
        let line = format!("axon: replay divergence: {}", d.report);
        if !d.already_reported {
            eprintln!("{line}");
        }
        outcome::exit_with_outcome(
            outcome::Kind::Fault,
            "replay-divergence",
            axon_core::replay::REPLAY_DIVERGENCE_EXIT_CODE,
            &line,
        );
    }
    if replay_mode == axon_core::replay::Mode::Recording {
        eprintln!(
            "axon: recorded host journal to {}",
            std::env::var(axon_core::replay::RECORD_ENV_VAR).unwrap_or_default()
        );
    }
    // GV-1: the record states what the interpreter's run entry recorded; a
    // run that recorded nothing (a Rust panic) writes none.
    outcome::exit_with_run_outcome(code);
}

/// The `reason` of a compile outcome record: the first diagnostic of the
/// refusing list, as `<code> at line <l>:<c>: <msg>`. That list holds errors
/// only (warnings are printed as they arise and never refuse a run), so its
/// first entry is the first error.
fn diag_outcome_reason(diags: &[axon_core::PipelineDiagnostic]) -> String {
    diags
        .first()
        .map(|d| format!("{} at line {}:{}: {}", d.code, d.line, d.col, d.message))
        .unwrap_or_default()
}

/// Phase 5 §4: assemble the refinement predicate map and ask the SMT backend to
/// discharge every obligation it can prove for all inputs. Behind `#[cfg(smt)]`;
/// the non-smt build returns an empty set so the default pipeline is unchanged.
#[cfg(feature = "smt")]
fn compute_discharged(program: &axon_core::ast::Program) -> axon_core::verify::Discharged {
    let mut refinements: std::collections::HashMap<String, axon_core::ast::Expr> =
        std::collections::HashMap::new();
    for item in &program.items {
        if let axon_core::ast::Item::RefineDef(r) = item {
            refinements.insert(r.name.clone(), (*r.predicate).clone());
        }
    }
    // R20: the kernel mint obligation is a TCB lemma — fail closed (E1610) if it
    // is not discharged, before running any program. For the in-tree minter this
    // always passes; it bites only if the minter (and its proof model) is weakened.
    if let Err((code, msg)) = axon_core::smt::check_mint_tcb_obligation() {
        let line = format!("{code}: {msg}");
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "tcb", 2, &line);
    }
    // R20 Slice 3: boot-time TCB attestation — the proven obligation set + its
    // verdict must match the pinned manifest, else fail closed (E1611, I-12).
    if let Err((code, msg)) = axon_core::smt::check_tcb_attestation() {
        let line = format!("{code}: {msg}");
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "tcb", 2, &line);
    }
    // R23 cert gate now runs in EVERY build (see `cert_gate::enforce_or_exit`
    // in the run/build paths), not just under `smt` — so it is not repeated here.
    let d = axon_core::smt::discharge(program, &refinements);
    if d.total() > 0 {
        eprintln!(
            "axon: SMT discharged {} runtime obligation(s) statically (checks elided)",
            d.total()
        );
    }
    if d.mint_proven() {
        eprintln!("axon: SMT proved the kernel mint attenuation + budget-carve obligation (R20)");
    }
    d
}

#[cfg(not(feature = "smt"))]
fn compute_discharged(_program: &axon_core::ast::Program) -> axon_core::verify::Discharged {
    axon_core::verify::Discharged::default()
}

// ── fmt ───────────────────────────────────────────────────────────────────────

/// Exit codes for `axon fmt`:
///   0 — success (file formatted in-place, or --check and already correct)
///   1 — --check: at least one file would be reformatted
///   2 — parse error in input file (file not touched)
/// Does `src` contain a `//` line comment or `/* */` block comment outside of a
/// string literal? The AST-based formatter discards comments (the lexer skips
/// `//…`), so formatting a file with comments would SILENTLY DELETE them. We
/// detect that up front and refuse, rather than destroy documentation. A simple
/// scanner that tracks whether we're inside a `"…"` string (honoring `\` escapes)
/// — good enough to avoid false positives on `"http://…"` and the like.
/// Does the source contain a float literal written in scientific notation?
///
/// Used only to WARN that `axon fmt` will renormalise it — the notation is not
/// in the AST, so the formatter cannot round-trip it. Deliberately syntactic and
/// deliberately narrow: a digit, then `e`/`E`, then an optional sign and digits.
/// Matching more would warn about identifiers and hex, and a warning that cries
/// wolf is one people learn to skip.
fn source_has_scientific_float(src: &str) -> bool {
    let b = src.as_bytes();
    for i in 1..b.len() {
        if (b[i] == b'e' || b[i] == b'E') && b[i - 1].is_ascii_digit() {
            let mut j = i + 1;
            if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                j += 1;
            }
            if j < b.len() && b[j].is_ascii_digit() {
                return true;
            }
        }
    }
    false
}

fn source_has_comments(src: &str) -> bool {
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            // A string literal is skipped whole, read as the lexer reads it
            // (a string inside its slot included, CS4-2).
            i = axon_core::token::string_literal_end(src, i);
        } else if c == b'/' && i + 1 < b.len() && (b[i + 1] == b'/' || b[i + 1] == b'*') {
            return true;
        } else {
            i += 1;
        }
    }
    false
}

fn cmd_fmt(files: Vec<PathBuf>, check: bool) {
    if files.is_empty() {
        eprintln!("error: no source files specified");
        process::exit(1);
    }
    for f in &files {
        validate_ax_extension(f);
    }

    let mut any_would_change = false;
    let mut any_error = false;

    // Process EVERY file independently — a parse error or comment-refusal on one
    // must not silently skip the files after it (the classic "stopped halfway,
    // user thinks it's done" trap). Errors are collected and reported per file;
    // the command exits non-zero at the end if any occurred.
    for file in &files {
        let src = read_source(file);
        let program = match parse_source(&src) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {}: {e}", file.display());
                any_error = true;
                continue;
            }
        };

        // The formatter is a pure AST pretty-printer — comments aren't in the
        // AST, so reformatting would erase them. Refuse rather than silently
        // delete documentation. (Comment-preserving formatting is future work;
        // see spec/compiler-phase4.md.)
        if source_has_comments(&src) {
            eprintln!(
                "error: {}: refusing to format — the file contains comments, which the \
                 AST-based formatter would delete. (Comment-preserving formatting is not yet \
                 implemented; the file is unchanged.)",
                file.display()
            );
            any_error = true;
            continue;
        }

        let formatted = axon_core::format_program(&program);

        // A float literal's NOTATION is not in the AST either.
        //
        // `Literal::Float` holds a parsed `f64`, so `1.5e2` comes back out as
        // `150.0` and `1.0e-3` as `0.001`. The value is identical and the
        // program behaves the same, but the author's chosen notation is gone —
        // and `examples/floats.ax` exists specifically to demonstrate scientific
        // notation, so formatting it deletes the thing it is there to show.
        //
        // This is the same structural limit as comments (an AST pretty-printer
        // cannot reproduce what the AST does not carry) and it gets a weaker
        // response, because the two damages are not comparable: a deleted
        // comment loses information a reader needs, while a renormalised literal
        // loses only the spelling. So the file is still formatted — and the
        // change is NAMED, rather than arriving silently in a diff.
        if source_has_scientific_float(&src) && !source_has_scientific_float(&formatted) {
            eprintln!(
                "warning: {}: scientific-notation float literals were rewritten in decimal \
                 form (`1.5e2` becomes `150.0`). The value is unchanged; the notation is not \
                 recoverable from the AST.",
                file.display()
            );
        }

        if check {
            if formatted != src {
                eprintln!("{}: would reformat", file.display());
                any_would_change = true;
            }
        } else if formatted != src {
            if let Err(e) = std::fs::write(file, &formatted) {
                eprintln!("error writing {}: {e}", file.display());
                any_error = true;
                continue;
            }
            eprintln!("formatted: {}", file.display());
        }
    }

    // A refusal/parse/write error is the strongest signal (exit 2); otherwise
    // `--check` reports drift with exit 1.
    if any_error {
        process::exit(2);
    }

    if check && any_would_change {
        process::exit(1);
    }
}

// ── lsp ───────────────────────────────────────────────────────────────────────

/// The language server depends on serde (JSON-RPC) — only available with the
/// `serde-json` feature.
#[cfg(not(feature = "serde-json"))]
fn cmd_lsp() {
    eprintln!("error: `axon lsp` requires building axon with the `serde-json` feature.");
    process::exit(1);
}

#[cfg(feature = "serde-json")]
fn cmd_lsp() {
    axon_core::lsp::run_lsp();
}

// ── cache ─────────────────────────────────────────────────────────────────────

fn cmd_cache(action: CacheAction) {
    match action {
        CacheAction::Clean {
            older_than,
            cache_dir,
        } => {
            let dir = cache_dir.unwrap_or_else(axon_core::default_cache_dir);
            let older_than_secs = older_than.map(|days| days * 86400);
            let (removed, errors) = axon_core::clean_cache(&dir, older_than_secs);
            eprintln!(
                "removed {removed} cache entr{}",
                if removed == 1 { "y" } else { "ies" }
            );
            if errors > 0 {
                eprintln!(
                    "warning: {errors} entr{} could not be removed",
                    if errors == 1 { "y" } else { "ies" }
                );
                process::exit(1);
            }
        }
    }
}

// ── doc ───────────────────────────────────────────────────────────────────────

/// Exit codes for `axon doc`:
///   0 — success
///   2 — parse error in one of the input files
fn cmd_doc(files: Vec<PathBuf>, out: Option<PathBuf>) {
    if files.is_empty() {
        eprintln!("error: no source files specified");
        process::exit(1);
    }
    for f in &files {
        validate_ax_extension(f);
    }

    // When documenting multiple files, merge into one program first so the
    // output reflects the combined public API.
    let file_programs = match axon_core::parse_source_files(&files) {
        Ok(ps) => ps,
        Err(errs) => {
            for e in &errs {
                eprintln!("error: {e}");
            }
            process::exit(2);
        }
    };

    // For single-file docs, use the filename as the H1 title.
    // For multi-file docs, use the first filename.
    let title = files[0]
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    if file_programs.len() == 1 {
        let (filename, program) = &file_programs[0];
        // Re-read the source for `///` comment extraction.
        let src = read_source(&files[0]);
        let markdown = axon_core::generate_docs(program, &src, filename);
        emit_doc_output(markdown, out.as_deref());
    } else {
        // Multi-file: document EACH file with its OWN source so the `///` doc
        // comments are extracted (they're read by per-item byte-offset, which
        // is only valid against that file's source). Merging into one program
        // and passing an empty source dropped every doc comment — and with no
        // docs, "*No documented items.*". Concatenate the per-file sections
        // under one H1 instead. (`generate_docs` emits its own H1 per call; we
        // demote those to H2 file headers under a single project H1.)
        let _ = &title; // single-file title is unused on this path
        let mut combined = format!("# API documentation ({} files)\n", files.len());
        for ((filename, program), path) in file_programs.iter().zip(&files) {
            let src = read_source(path);
            let per_file = axon_core::generate_docs(program, &src, filename);
            // Drop the per-file H1 line (`# <filename>`); the project H1 is above.
            // Keep the body, under an H2 file heading.
            let body = per_file
                .split_once('\n')
                .map(|(_, rest)| rest)
                .unwrap_or("")
                .trim();
            combined.push_str(&format!("\n## {filename}\n\n{body}\n"));
        }
        emit_doc_output(combined, out.as_deref());
    }
}

fn emit_doc_output(markdown: String, out: Option<&std::path::Path>) {
    match out {
        Some(path) => {
            std::fs::write(path, &markdown).unwrap_or_else(|e| {
                eprintln!("error writing {}: {e}", path.display());
                process::exit(1);
            });
            eprintln!("docs written to {}", path.display());
        }
        None => print!("{markdown}"),
    }
}

// ── test ──────────────────────────────────────────────────────────────────────

/// Outcome of running one `@[test]` function via the interpreter.
struct TestOutcome {
    name: String,
    passed: bool,
    duration_ms: u64,
    error: Option<String>,
    /// The interpreter decided this pass itself: a plain body returned
    /// normally (see `interp::TestEnd`), a `should_fail` body was rejected
    /// by the program (`interp::TestFailure::rejected`), or every case of a
    /// property completed. No `exit(n)` ever sets it, so it is what a
    /// completion token attests.
    decided: bool,
}

/// HMAC-SHA256 (RFC 2104) over `msg`, hex.
fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let (mut ipad, mut opad) = ([0x36u8; 64], [0x5cu8; 64]);
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let inner = Sha256::new()
        .chain_update(ipad)
        .chain_update(msg)
        .finalize();
    let outer = Sha256::new()
        .chain_update(opad)
        .chain_update(inner)
        .finalize();
    outer.iter().map(|b| format!("{b:02x}")).collect()
}

/// Read the completion key: ONE hex line from fd 0, read raw (a byte at a time,
/// so no buffered stdin keeps a copy), decoded, and the line scrubbed.
fn read_completion_key() -> Vec<u8> {
    use std::io::Read;
    let fail = |m: &str| -> ! {
        eprintln!("axon test: --completion-key-stdin: {m}");
        std::process::exit(2)
    };
    // Raw fd 0 on unix. Elsewhere (the wasm32 build of this binary, which has
    // no processes and so no guest runner) plain stdin.
    #[cfg(unix)]
    // SAFETY: fd 0 is borrowed for the read only; ManuallyDrop never closes it.
    let mut fd0 = std::mem::ManuallyDrop::new(unsafe {
        <std::fs::File as std::os::unix::io::FromRawFd>::from_raw_fd(0)
    });
    #[cfg(not(unix))]
    let mut fd0 = std::io::stdin();
    let mut line = Vec::with_capacity(160);
    let mut b = [0u8; 1];
    loop {
        match fd0.read(&mut b) {
            Ok(1) if b[0] != b'\n' && line.len() < 1024 => line.push(b[0]),
            Ok(_) => break,
            Err(_) => fail("could not read the key from stdin"),
        }
    }
    let t: &[u8] = line.trim_ascii();
    let ok = t.len() >= 32 && t.len().is_multiple_of(2) && t.iter().all(|c| c.is_ascii_hexdigit());
    let key = ok.then(|| {
        t.chunks(2)
            .map(|h| u8::from_str_radix(std::str::from_utf8(h).unwrap_or("00"), 16).unwrap_or(0))
            .collect::<Vec<u8>>()
    });
    line.fill(0);
    b.fill(0);
    key.unwrap_or_else(|| fail("the key must be at least 16 bytes of hex"))
}

/// The completion token for test `name` under `key` — Fabric computes the same.
fn completion_token(key: &[u8], name: &str) -> String {
    let mut msg = b"axon-test-completion/1\0".to_vec();
    msg.extend_from_slice(name.as_bytes());
    hmac_sha256_hex(key, &msg)
}

/// The keyed token for a failure THIS interpreter decided, in its own domain
/// (`axon_psv::outcome_token`): without it a printed "failed" line is not a
/// verdict, so candidate output cannot write a failure over a genuine pass.
fn failure_token(key: &[u8], name: &str) -> String {
    let mut msg = b"axon-test-failed/1\0".to_vec();
    msg.extend_from_slice(name.as_bytes());
    hmac_sha256_hex(key, &msg)
}

fn cmd_test(
    files: Vec<PathBuf>,
    filter: Option<String>,
    jobs: usize,
    json: bool,
    completion_key_stdin: bool,
    exact: bool,
) {
    // Read the completion secret FIRST — before any program code runs — so
    // nothing the program does can read stdin for it.
    let completion_key: Option<Vec<u8>> = if completion_key_stdin {
        let key = read_completion_key();
        // K now lives in this address space, which will also run candidate
        // code. Nothing unprivileged may read it (review wf_ecfcd666-6c9,
        // PSV-3: a spawned helper read K from /proc/<pid>/mem in the guest):
        // the process is NON-DUMPABLE, so no unprivileged process, its own
        // children included, can open its memory; and it can spawn NOTHING, as
        // `Exec` leaves the effect ceiling whatever the caller granted.
        #[cfg(target_os = "linux")]
        // SAFETY: prctl(PR_SET_DUMPABLE, 0) takes no pointers.
        if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
            eprintln!("axon test: --completion-key-stdin: could not make the process non-dumpable");
            std::process::exit(2);
        }
        let ceiling: Vec<String> = match std::env::var("AXON_ALLOWED_EFFECTS") {
            Ok(raw) => raw
                .split(',')
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty() && e != "Exec")
                .collect(),
            // SET but not UTF-8: it names no effect, so it grants none. This
            // arm used to be `Err(_)` and handed it every grantable effect
            // but `Exec`; the rewrite below then made that widening valid
            // UTF-8 for the interpreter. Rewritten empty, it denies all.
            Err(std::env::VarError::NotUnicode(_)) => {
                eprintln!("warning: AXON_ALLOWED_EFFECTS is not UTF-8 — it denies every effect");
                Vec::new()
            }
            Err(std::env::VarError::NotPresent) => axon_core::builtins::GRANTABLE_EFFECTS
                .iter()
                .filter(|e| **e != "Exec")
                .map(|e| e.to_string())
                .collect(),
        };
        std::env::set_var("AXON_ALLOWED_EFFECTS", ceiling.join(","));
        Some(key)
    } else {
        None
    };
    // R23: the mint-TCB certificate gate, on every verb that EXECUTES.
    //
    // It ran on `run` and the native build path and nowhere else, so under
    // `AXON_REQUIRE_CERTS=1` — a fail-closed operator policy — `test`, `deploy`,
    // `goal` and `session` all executed program code without it. `deploy` is the
    // pointed one: it is strictly more consequential than `run`, and an operator
    // who turns the policy on to stop an unverified mint TCB from running would
    // have had it enforced on the rehearsal and skipped on the ship.
    //
    // No-op unless the policy is set, so this costs nothing by default.
    axon_core::cert_gate::enforce_or_exit();

    if files.is_empty() {
        eprintln!("error: no source files specified");
        process::exit(1);
    }
    for f in &files {
        validate_ax_extension(f);
    }

    // Parse and merge all source files.
    let file_programs = match axon_core::parse_source_files(&files) {
        Ok(ps) => ps,
        Err(errs) => {
            for e in &errs {
                eprintln!("error: {e}");
            }
            process::exit(2);
        }
    };
    let (mut program, merge_errors) = axon_core::merge_programs(file_programs);
    if !merge_errors.is_empty() {
        for e in &merge_errors {
            eprintln!("error[{}]: {}", e.code, e.message);
        }
        process::exit(2);
    }

    // A test run that passes against bytes nobody locked is a green light for the
    // wrong artifact, so the lock check happens here too (warning; see
    // `verify_lock_tamper`).
    let lock_json = !std::io::stderr().is_terminal();
    let lock_errors = verify_lock_tamper(&files[0], &program, false, lock_json);
    report_lock_errors(&lock_errors, lock_json);

    // Abort on type errors before running any tests.
    let primary_file = &files[0];
    let (type_errors, _infer_ctx) = check_program_located(&mut program, primary_file);
    if !type_errors.is_empty() {
        for d in &type_errors {
            emit_pipeline_diag(d);
        }
        eprintln!("error: {} type error(s); tests aborted", type_errors.len());
        process::exit(2);
    }

    // R51 §6: a sealed run this build cannot protect, or one that asks for
    // the VM (`AXON_ENGINE=vm`), is refused here, before any result line, so
    // stdout never carries a summary. `Interp::build` refuses it too; that is
    // the guarantee, this is the clean exit.
    if let Err(refused) =
        axon_core::interp::sealed_run_refusal(!axon_core::resolver::sealed_module_dirs().is_empty())
    {
        eprintln!("error: {refused}");
        process::exit(2);
    }

    // Collect test function metadata: (name, should_fail, forall_cases).
    // A `@[test] @[forall(n=N)]` fn with typed params is a PROPERTY test (R8):
    // its params are randomized over N cases (default 100) and a failure is
    // shrunk to a minimal counterexample. A plain `@[test]` fn must be 0-arg.
    // A test is the OPERATOR's to define. Under `--seal`, a `@[test]` in a
    // sealed module (the candidate under test) is not collected: candidate
    // bytes never add a check to the rubric, nor sink one (PSV review
    // wf_d725935a-7ed, B1). The same provenance rule the resolver applies.
    let sealed = axon_core::resolver::sealed_module_dirs();
    let test_meta: Vec<(String, bool, Option<u32>)> = program
        .items
        .iter()
        .filter_map(|item| {
            if let axon_core::ast::Item::FnDef(f) = item {
                let test_attr = f.attrs.iter().find(|a| a.name == "test")?;
                if !sealed.is_empty() && axon_core::resolver::span_in_sealed(f.span, &sealed) {
                    return None;
                }
                let forall_attr = f.attrs.iter().find(|a| a.name == "forall");
                let forall_cases = forall_attr.map(|a| {
                    // `@[forall(n: 250)]` → 250; bare `@[forall]` → default 100.
                    // Attr args are rendered "key: value" by the parser.
                    a.args.iter()
                        .find_map(|arg| {
                            arg.split_once(':')
                                .filter(|(k, _)| k.trim() == "n")
                                .and_then(|(_, v)| v.trim().parse::<u32>().ok())
                        })
                        .unwrap_or(100)
                });
                if forall_cases.is_none() && !f.params.is_empty() {
                    eprintln!("error: test function '{}' must take zero parameters (or add @[forall] to property-test its params)", f.name);
                    return None;
                }
                if forall_cases.is_some() && f.params.is_empty() {
                    eprintln!("error: @[forall] test '{}' has no parameters to randomize", f.name);
                    return None;
                }
                let should_fail = test_attr.args.iter().any(|a| a == "should_fail");
                if let Some(ref pat) = filter {
                    let selected = if exact {
                        f.name == *pat
                    } else {
                        f.name.contains(pat.as_str())
                    };
                    if !selected {
                        return None;
                    }
                }
                return Some((f.name.clone(), should_fail, forall_cases));
            }
            None
        })
        .collect();

    let n = test_meta.len();
    let _ = jobs; // tests run in-process via the interpreter; --jobs is currently a no-op

    if !json {
        println!("running {n} test{}", if n == 1 { "" } else { "s" });
    }

    // Run each @[test] in-process via the interpreter (no per-test compile).
    // A test passes if its body completes, or ends early without a failure
    // value (`exit(0)`, a plain `return`); a test that returns `Err` or ends
    // at a `?` fails. A should_fail test passes iff it fails.
    let all_results: Vec<TestOutcome> = test_meta
        .iter()
        .map(|(name, should_fail, forall_cases)| {
            let start = Instant::now();
            let mut decided = false;
            let (passed, error) = if let Some(cases) = forall_cases {
                // Property test (R8): randomize params, shrink on failure.
                use axon_core::interp::PropertyOutcome;
                match axon_core::interp::run_property_test(&program, name, *cases) {
                    PropertyOutcome::Passed { cases, .. } if *should_fail => (
                        false,
                        Some(format!("should_fail forall '{name}' held over {cases} cases")),
                    ),
                    // A case that stops early (`exit`, a refinement stop) fails
                    // the property (R51 §3), and so does one that ends on
                    // `Err`/`None`; `completed` says no case passed through an
                    // early `return`.
                    PropertyOutcome::Passed { completed, .. } => {
                        decided = completed;
                        (true, None)
                    }
                    // Attested only when the reported case was REJECTED by the
                    // program, not stopped by an `exit`.
                    PropertyOutcome::Failed { rejected, .. } if *should_fail => {
                        decided = rejected;
                        (true, None)
                    }
                    PropertyOutcome::Failed { counterexample, message, seed, .. } => (
                        false,
                        Some(format!(
                            "property failed at [{counterexample}]: {message} (reproduce: AXON_SEED={seed})"
                        )),
                    ),
                    PropertyOutcome::Unsupported(m) => (false, Some(m)),
                }
            } else {
                // Plain zero-arg @[test].
                use axon_core::interp::TestEnd;
                match axon_core::interp::run_test_fn_outcome(&program, name) {
                    Ok(end) => match (end.failure_exit(), *should_fail) {
                        // An `Err` return or a `?` exit is a failure (R51 §3).
                        (Some(_), true) => {
                            decided = true;
                            (true, None)
                        }
                        (Some(why), false) => (false, Some(why.to_string())),
                        (None, true) => (
                            false,
                            Some(format!("should_fail test '{name}' completed without panicking")),
                        ),
                        (None, false) => {
                            decided = end == TestEnd::Completed;
                            (true, None)
                        }
                    },
                    // Attested only when the program REJECTED the run (a panic,
                    // a refinement or verify stop, ...), not when an `exit(n)`
                    // or an escaped control transfer stopped it.
                    Err(e) if *should_fail => {
                        decided = e.rejected;
                        (true, None)
                    }
                    Err(e) => (false, Some(e.message)),
                }
            };
            let duration_ms = start.elapsed().as_millis() as u64;
            TestOutcome { name: name.clone(), passed, duration_ms, error, decided }
        })
        .collect();

    let mut passed = 0u32;
    let mut failed = 0u32;
    let mut total_ms: u64 = 0;

    for r in &all_results {
        let should_fail = test_meta
            .iter()
            .find(|(name, _, _)| name == &r.name)
            .map(|(_, sf, _)| *sf)
            .unwrap_or(false);

        total_ms += r.duration_ms;
        if r.passed {
            passed += 1;
        } else {
            failed += 1;
        }

        if json {
            if r.passed {
                match completion_key.as_deref().filter(|_| r.decided) {
                    Some(k) => println!(
                        "{{\"name\":{:?},\"status\":\"ok\",\"duration_ms\":{},\"completion\":\"{}\"}}",
                        r.name,
                        r.duration_ms,
                        completion_token(k, &r.name)
                    ),
                    None => println!(
                        "{{\"name\":{:?},\"status\":\"ok\",\"duration_ms\":{}}}",
                        r.name, r.duration_ms
                    ),
                }
            } else {
                let msg = r.error.as_deref().unwrap_or("non-zero exit");
                // Every control character is escaped too: a raw newline in a
                // message (which can carry candidate text) split the line and
                // dropped the named test's result (PCI 15).
                let escaped: String = msg
                    .chars()
                    .map(|c| match c {
                        '\\' => "\\\\".to_string(),
                        '"' => "\\\"".to_string(),
                        c if (c as u32) < 0x20 => format!("\\u{:04x}", c as u32),
                        c => c.to_string(),
                    })
                    .collect();
                match completion_key.as_deref() {
                    Some(k) => println!(
                        "{{\"name\":{:?},\"status\":\"failed\",\"duration_ms\":{},\"message\":\"{}\",\"completion\":\"{}\"}}",
                        r.name,
                        r.duration_ms,
                        escaped,
                        failure_token(k, &r.name)
                    ),
                    None => println!(
                        "{{\"name\":{:?},\"status\":\"failed\",\"duration_ms\":{},\"message\":\"{}\"}}",
                        r.name, r.duration_ms, escaped
                    ),
                }
            }
        } else if r.passed {
            println!("test {} ... ok ({:.1}ms)", r.name, r.duration_ms as f64);
        } else {
            let err = r.error.as_deref().unwrap_or("non-zero exit");
            if should_fail {
                println!("test {} [should_fail] ... FAILED\n  {err}", r.name);
            } else {
                println!("test {} ... FAILED\n  {err}", r.name);
            }
        }
    }

    if json {
        println!(
            "{{\"type\":\"summary\",\"total\":{n},\"passed\":{passed},\"failed\":{failed},\"skipped\":0,\"duration_ms\":{total_ms}}}"
        );
    } else {
        let outcome = if failed == 0 { "ok" } else { "FAILED" };
        println!("\ntest result: {outcome}. {passed} passed, {failed} failed ({total_ms}ms total)");
    }

    process::exit(if failed == 0 { 0 } else { 3 });
}

// ── Pipeline ──────────────────────────────────────────────────────────────────

/// R8 typed end-to-end: run the pipeline and return **located** diagnostics
/// (`code`/`message`/`file`/`line`/`col`), resolving each typed error's
/// byte-offset span against `src` via [`axon_core::span::SourceMap`]. This is
/// the only form. A flattened `[CODE] message` string view existed alongside it
/// until 2026-08-06 and was what made ten CLI verbs report diagnostics with no
/// location and no help: it passed `""` as the source, so no span could resolve.
/// Two functions differing only in how much they discard is how that happened,
/// so there is now one. `flat_diag` renders the flattened form at the two call
/// sites that publish it inside a JSON schema.
///
// NOTE: this must stay in sync with `lib::check_pipeline` re: the safety passes
// it runs (resolve → infer → check → borrow → capabilities → verify). The two
// drifted before, silently dropping the @[contained] (E1001) and @[verify]
// (E1101) checks from the CLI; the `*_rejected_by_check` tests in
// `tests/cli_run.rs` guard each class against recurrence.
fn run_check_pipeline_located(
    program: &mut axon_core::ast::Program,
    src: &str,
    source_path: &Path,
    entry_dir: Option<&Path>,
) -> (
    Vec<axon_core::PipelineDiagnostic>,
    axon_core::infer::InferCtx,
    axon_core::ImportClosure,
) {
    let checked = check_pipeline_located_unenforced(program, src, source_path, entry_dir);
    enforce_required_imports_digest(&checked.2);
    checked
}

/// [`run_check_pipeline_located`] without the `AXON_REQUIRE_IMPORTS_DIGEST`
/// exit: the caller MUST check [`imports_digest_mismatch`] on the returned
/// closure before anything executes (only `axon session` does, AR5).
/// `entry_dir` is the directory searched last for modules (LF-4; `None` for
/// a program staged in-process, like `axon session`'s cells).
fn check_pipeline_located_unenforced(
    program: &mut axon_core::ast::Program,
    src: &str,
    source_path: &Path,
    entry_dir: Option<&Path>,
) -> (
    Vec<axon_core::PipelineDiagnostic>,
    axon_core::infer::InferCtx,
    axon_core::ImportClosure,
) {
    let mut closure = axon_core::ImportClosure::default();
    let sealed = axon_core::resolver::sealed_module_dirs();
    if sealed.is_empty() {
        let mut dropped = Vec::new();
        let (diags, ictx) = run_check_pipeline_inner(
            program,
            src,
            source_path,
            entry_dir,
            true,
            SealView::Whole,
            None,
            &mut dropped,
            &mut closure,
        );
        return (diags, ictx, closure);
    }
    // `axon test --seal`: the candidate's items are judged by a check that
    // never saw the operator's (C9 round 13, amendment 114). Run on the merged
    // program, an operator name in a candidate position said so (`cannot use
    // `X`, which the operator's code defines`) where a name nothing defines said
    // "cannot find name"/"unknown type"/"no type or module", one text per
    // position, and a struct literal or an enum pattern of the operator's was
    // refused where the missing one was accepted. Nothing can be made to differ
    // between the two cases that is not there to look at: every diagnostic in a
    // sealed file comes from a pipeline over the SEALED items alone, where an
    // operator name IS a name nothing defines.
    //
    // The candidate's `use` declarations carry no span, so the merged check cannot
    // tell them from the operator's: they are set aside for the merged check (and
    // put back after it) and judged by the sealed-only one, where a module the
    // operator declares is a module nothing declares.
    let entry_uses: std::collections::HashSet<(Vec<String>, Vec<String>)> = program
        .items
        .iter()
        .filter_map(|it| match it {
            axon_core::ast::Item::UseDecl(u) => Some((u.path.clone(), u.items.clone())),
            _ => None,
        })
        .collect();
    let mut decls = sealed_module_decls(&sealed);
    decls.uses.retain(|u| !entry_uses.contains(u));
    let mut dropped_merged = Vec::new();
    let (merged, ictx) = run_check_pipeline_inner(
        program,
        src,
        source_path,
        entry_dir,
        true,
        SealView::OperatorsOnly,
        Some(&decls.uses),
        &mut dropped_merged,
        &mut closure,
    );
    let mut iso = axon_core::ast::Program {
        items: program
            .items
            .iter()
            .filter(|it| axon_core::resolver::item_in_sealed(it, &sealed, &decls))
            .cloned()
            .collect(),
    };
    let mut none = Vec::new();
    let (mut iso_diags, _) = run_check_pipeline_inner(
        &mut iso,
        src,
        source_path,
        entry_dir,
        false,
        SealView::SealedOnly,
        None,
        &mut none,
        &mut axon_core::ImportClosure::default(),
    );
    let mut diags = merged;
    if !iso_diags.iter().any(|d| d.severity == "error") {
        // The sealed-only check found no ERROR (its warnings are printed as they
        // arise and are not in this list): anything the merged check said about a
        // sealed file is the backstop (E0004), kept so it still refuses.
        diags.extend(dropped_merged.into_iter().filter(|d| d.severity == "error"));
    } else {
        diags.append(&mut iso_diags);
    }
    axon_core::collapse_refined_type_errors(&mut diags);
    axon_core::collapse_unresolved_duplicates(&mut diags);
    (diags, ictx, closure)
}

/// The one module load every verb shares (G1a): the `use` search over
/// [`axon_core::axon_search_dirs`], returning what it merged.
fn load_program_modules(
    program: &mut axon_core::ast::Program,
    entry_dir: Option<&Path>,
) -> (Vec<axon_core::MergeError>, axon_core::ImportClosure) {
    let search_dirs =
        axon_core::axon_search_dirs(std::env::current_exe().ok().as_deref(), entry_dir);
    axon_core::load_use_decls_recorded(program, &search_dirs)
}

/// Which diagnostics a run of the pipeline keeps (see
/// [`run_check_pipeline_located`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SealView {
    /// No sealing: every diagnostic.
    Whole,
    /// The merged program: diagnostics about files outside the sealed set only.
    OperatorsOnly,
    /// The sealed-only program: diagnostics about the sealed files only.
    SealedOnly,
}

/// The `mod` and `use` declarations the sealed files make (they carry no span,
/// so which of the program's declarations are the candidate's is read off the
/// files themselves).
fn sealed_module_decls(sealed: &[PathBuf]) -> axon_core::resolver::SealedDecls {
    let mut d = axon_core::resolver::SealedDecls::default();
    fn walk(dir: &Path, d: &mut axon_core::resolver::SealedDecls, depth: u8) {
        if depth > 8 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if let Some(stem) = p.file_stem().and_then(|x| x.to_str()) {
                if p.is_dir() || p.extension().is_some_and(|x| x == "ax") {
                    d.stems.insert(stem.to_string());
                }
            }
            if p.is_dir() {
                walk(&p, d, depth + 1);
            } else if p.extension().is_some_and(|x| x == "ax") {
                if let Ok(src) = std::fs::read_to_string(&p) {
                    if let Ok(prog) = parse_source(&src) {
                        for it in prog.items {
                            match it {
                                axon_core::ast::Item::ModDecl(m) => {
                                    d.mods.insert(m.name);
                                }
                                axon_core::ast::Item::UseDecl(u) => {
                                    d.uses.insert((u.path, u.items));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    for dir in sealed {
        walk(dir, &mut d, 0);
    }
    d
}

#[allow(clippy::too_many_arguments)]
fn run_check_pipeline_inner(
    program: &mut axon_core::ast::Program,
    src: &str,
    source_path: &Path,
    entry_dir: Option<&Path>,
    load_modules: bool,
    view: SealView,
    hide_uses: Option<&std::collections::HashSet<(Vec<String>, Vec<String>)>>,
    dropped: &mut Vec<axon_core::PipelineDiagnostic>,
    closure: &mut axon_core::ImportClosure,
) -> (
    Vec<axon_core::PipelineDiagnostic>,
    axon_core::infer::InferCtx,
) {
    use axon_core::PipelineDiagnostic;
    // AX-36: consecutive laps, so the phases below tile this function.
    let mut laps = axon_core::time_passes::Laps::start();
    let sealed_dirs = axon_core::resolver::sealed_module_dirs();
    // Whether a diagnostic about `file` belongs to the other half of the split.
    let masked = |file: &str, line: u32| -> bool {
        if view == SealView::Whole {
            return false;
        }
        let p = PathBuf::from(file);
        let p = p.canonicalize().unwrap_or(p);
        let in_sealed = sealed_dirs.iter().any(|d| p.starts_with(d));
        // A diagnostic with no line (no span: a `use` declaration) is attributed to
        // the entry file; in the sealed-only program it can only be the sealed
        // items', so it is kept there.
        let sealed_side = in_sealed || (view == SealView::SealedOnly && line == 0);
        (view == SealView::OperatorsOnly) == sealed_side
    };
    let file = source_path.display().to_string();
    let source_map = axon_core::span::SourceMap::new(src.to_string());
    laps.lap("source_map");
    let mut diags: Vec<PipelineDiagnostic> = Vec::new();

    // Resolve a span → (line, col, FILE). Dummy spans yield 0 and the entry
    // file's name.
    //
    // The file is returned, not assumed. This function used to stamp one
    // constant `file` on every diagnostic and resolve every offset against one
    // `SourceMap` — the entry file's — while `load_use_decls` had just
    // prepended imported modules' items carrying offsets into THEIR files. A
    // span now names its own file, and the renderer asks it.
    //
    // An UNKNOWN source (a synthesized span, or one from a parse path that
    // does not intern) still resolves against the entry file, which is the
    // pre-existing behaviour and correct for the entry program itself.
    let loc = |span: &axon_core::span::Span| -> (u32, u32, String) {
        if span.is_dummy() {
            return (0, 0, file.clone());
        }
        if let Some(map) = axon_core::span::source_map_of(span.source) {
            let path = axon_core::span::source_path_of(span.source).unwrap_or_else(|| file.clone());
            let (l, c) = map.line_col(span.start);
            return (l as u32, c as u32, path);
        }
        let (l, c) = source_map.line_col(span.start);
        (l as u32, c as u32, file.clone())
    };
    let push = |diags: &mut Vec<PipelineDiagnostic>,
                dfile: String,
                code: String,
                message: String,
                severity: &str,
                line: u32,
                col: u32| {
        // AXON_FOR_RLM §2b. Several checkers (capabilities/E1001 most visibly)
        // write their fix hint into the message as a `help:` line. This closure
        // used to hard-code `help: None`, so that hint reached the wire buried
        // inside `message` and a consumer reading the `help` key saw nothing —
        // on precisely the diagnostic a containment host must show its caller.
        // `diag_schema::split_help` is the existing implementation of that
        // convention (the string path has always applied it); using it here
        // makes the typed and string representations agree instead of
        // introducing a second splitter that could drift from it.
        let (message, help) = axon_core::diag_schema::split_help(&message);
        diags.push(PipelineDiagnostic {
            code,
            message,
            file: dfile,
            line,
            col,
            severity: severity.to_string(),
            caret: String::new(),
            expected: None,
            found: None,
            help: (!help.is_empty()).then_some(help),
        });
    };
    // R8 axon-diag/2: like `push` but carrying the structured type-mismatch +
    // fix fields (the infer/check errors that have them), so the JSON exposes
    // `expected`/`found`/`help` as discrete keys, not folded into `message`.
    let push_typed = |diags: &mut Vec<PipelineDiagnostic>,
                      dfile: String,
                      code: String,
                      message: String,
                      line: u32,
                      col: u32,
                      expected: Option<String>,
                      found: Option<String>,
                      help: Option<String>| {
        diags.push(PipelineDiagnostic {
            code,
            message,
            file: dfile,
            line,
            col,
            severity: "error".to_string(),
            caret: String::new(),
            expected,
            found,
            help,
        });
    };

    // The original string body, retained verbatim but rewritten to push located
    // diagnostics instead of formatted strings. (Below this point `file` is the
    // same display string the old code computed.)
    let _ = &file;

    // Step 0: load modules referenced by `use` declarations (AXON_PATH search).
    // CS3-7: a `use` that fails (not found, circular) carries its span; other
    // MergeErrors are file-level, so their line/col stay 0.
    let load_errors = if load_modules {
        let (errors, loaded) = load_program_modules(program, entry_dir);
        *closure = loaded;
        errors
    } else {
        Vec::new()
    };
    let n_load = load_errors.len();
    for e in load_errors {
        // A spanless MergeError is about the ENTRY file's `use` lines, so the
        // entry file is its label. A spanned one names the `use` line: in the
        // entry file, or in the imported module holding it (its span carries
        // that module's source id, and `e.file` its path).
        let (line, col, dfile) = match &e.span {
            Some(sp) => {
                let (l, c, f) = loc(sp);
                (l, c, if e.file.is_empty() { f } else { e.file.clone() })
            }
            None => (0, 0, file.clone()),
        };
        push(
            &mut diags,
            dfile,
            e.code.to_string(),
            e.message.clone(),
            "error",
            line,
            col,
        );
    }
    laps.lap("modules");

    // The `use` declarations set aside for this run (see the wrapper), put back at the end.
    let mut hidden: Vec<(usize, axon_core::ast::Item)> = Vec::new();
    if let Some(set) = hide_uses {
        let mut kept = Vec::with_capacity(program.items.len());
        for (i, it) in std::mem::take(&mut program.items).into_iter().enumerate() {
            match &it {
                axon_core::ast::Item::UseDecl(u)
                    if set.contains(&(u.path.clone(), u.items.clone())) =>
                {
                    hidden.push((i, it));
                }
                _ => kept.push(it),
            }
        }
        program.items = kept;
    }

    // Step 1: name resolution
    let resolve_result = axon_core::resolver::resolve_program(program, &file);
    for diag in &resolve_result.errors {
        let (line, col, dfile) = loc(&diag.span);
        // The resolver computes a "did you mean `x`?" suggestion (Levenshtein ≤ 3)
        // and stores it in `diag.fix`. Render it through the structured `help`
        // field instead of dropping it — historically `push` discarded `fix`, so
        // infer.rs re-emitted an E0101 "cannot find value … did you mean" purely
        // to resurface the lost hint, double-reporting every undefined name.
        push_typed(
            &mut diags,
            dfile,
            diag.code.to_string(),
            diag.message.clone(),
            line,
            col,
            None,
            None,
            diag.fix.clone(),
        );
    }
    for warn in &resolve_result.warnings {
        // STRUCTURED, LOCATED, and carrying `help` — not the bare prose this used
        // to print.
        //
        // AXON_FOR_RLM §2 is about `run` being the quiet path; the same defect
        // lived in the WARNING path of every command. A resolver warning has a
        // span and (now) a `fix`, and both were dropped on the floor here, so the
        // most-hit diagnostic in the RLM benchmark — `let x = x + 1`, which cost
        // 3 of 8 tasks — reached the model as "variable `x` shadows a previous
        // binding" with no file, no line, and no suggestion. There was nothing in
        // it to repair toward.
        //
        // Warnings are emitted here rather than pushed into `diags`: that list is
        // the ERROR list — a non-empty one exits 2 and every entry prints with an
        // `error:` prefix — so putting a warning in it would fail the build on a
        // shadowed name and mislabel it as an error.
        let (line, col, dfile) = loc(&warn.span);
        let d = PipelineDiagnostic {
            code: warn.code.to_string(),
            message: warn.message.clone(),
            file: dfile,
            line,
            col,
            severity: "warning".to_string(),
            caret: String::new(),
            expected: None,
            found: None,
            help: warn.fix.clone(),
        };
        if suppressed_as_session_prelude(&d.code, d.line) {
            continue;
        }
        if masked(&d.file, d.line) {
            continue;
        }
        if !std::io::stderr().is_terminal() {
            eprintln!("{}", d.json());
        } else {
            eprintln!("warning: {}", d.display());
        }
    }
    laps.lap("resolve");

    // Step 1b: fill lambda capture lists (post-resolution pass)
    axon_core::resolver::fill_captures(program);
    laps.lap("fill_captures");

    // Step 2: type inference
    let mut infer_ctx = axon_core::infer::InferCtx::new(&file);
    let _subst = infer_ctx.infer_program(program);
    for err in &infer_ctx.errors {
        let mut msg = err.message.clone();
        if let Some(exp) = &err.expected {
            msg.push_str(&format!(" (expected {exp})"));
        }
        if let Some(fnd) = &err.found {
            msg.push_str(&format!(", found {fnd}"));
        }
        let (line, col, dfile) = loc(&err.span);
        // R8: also expose expected/found as discrete fields. `InferError` now
        // also carries a `help` for the shapes it can name — it previously had
        // none, so every E0102 raised by inference reached the reader without
        // advice, and this call site hard-coded that by passing `None`.
        push_typed(
            &mut diags,
            dfile,
            err.code.to_string(),
            msg,
            line,
            col,
            err.expected.clone(),
            err.found.clone(),
            err.help.clone(),
        );
    }
    laps.lap("infer");

    // Step 3: type checking (uses infer results)
    let fn_sigs: std::collections::HashMap<String, axon_core::checker::FnSig> = infer_ctx
        .fn_sigs
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                axon_core::checker::FnSig {
                    params: v.params.clone(),
                    ret: v.ret.clone(),
                },
            )
        })
        .collect();
    let mut check_ctx =
        axon_core::checker::CheckCtx::new(&file, fn_sigs, infer_ctx.struct_fields.clone())
            .with_user_fn_sigs(&infer_ctx.user_fn_sigs)
            .with_method_receiver_type_params(&infer_ctx.method_receiver_type_params);
    let check_errors = check_ctx.check_program(program, std::collections::HashMap::new());
    for err in &check_errors {
        let mut msg = err.message.clone();
        if let Some(exp) = &err.expected {
            msg.push_str(&format!(" (expected {exp})"));
        }
        if let Some(fnd) = &err.found {
            msg.push_str(&format!(", found {fnd}"));
        }
        // A check-phase WARNING (e.g. W0701 uncertainty-discarded, W0004
        // unreachable-arm) must NOT join the error set — that would fail `check`
        // with exit 2. Print it like the resolver warnings above and move on;
        // only genuine errors accumulate in `diags` (which drives the exit code).
        if matches!(err.severity, axon_core::checker::Severity::Warning) {
            // STRUCTURED, LOCATED, and carrying `help` — this used to print bare
            // prose and drop both the span and the fix.
            //
            // That is the same defect AXON_FOR_RLM §2 fixed for errors and this
            // session fixed for resolver warnings, surviving in a third place. It
            // became load-bearing the moment E0302 was demoted to a warning by
            // default: the help text naming `let _ = call()` — the whole reason a
            // strict-by-default policy could be relaxed safely — was being thrown
            // away exactly on the path that is now the default. Caught by
            // `e0302_warns_by_default_errors_under_strict_and_names_the_discard`.
            let (wline, wcol, wdfile) = if !err.span.is_dummy() {
                loc(&err.span)
            } else {
                (err.line, err.col, file.clone())
            };
            let wd = PipelineDiagnostic {
                code: err.code.to_string(),
                message: msg.clone(),
                file: wdfile,
                line: wline,
                col: wcol,
                severity: "warning".to_string(),
                caret: String::new(),
                expected: err.expected.clone(),
                found: err.found.clone(),
                help: err.fix.clone(),
            };
            if masked(&wd.file, wd.line) {
                continue;
            }
            if !std::io::stderr().is_terminal() {
                eprintln!("{}", wd.json());
            } else {
                eprintln!("warning: {}", wd.display());
            }
            continue;
        }
        // CheckError tracks both a byte-span and legacy line/col; prefer the
        // span (real offset), fall back to the explicit line/col when no span.
        let (line, col, dfile) = if !err.span.is_dummy() {
            loc(&err.span)
        } else {
            (err.line, err.col, file.clone())
        };
        // R8: expose expected/found/fix(help) as discrete structured fields.
        push_typed(
            &mut diags,
            dfile,
            err.code.to_string(),
            msg,
            line,
            col,
            err.expected.clone(),
            err.found.clone(),
            err.fix.clone(),
        );
    }
    laps.lap("checker");

    // Step 4: borrow checking — enforce move semantics within function bodies.
    for item in &program.items {
        match item {
            axon_core::ast::Item::FnDef(fndef) => {
                let param_types: std::collections::HashMap<String, axon_core::types::Type> =
                    if let Some(sig) = infer_ctx.user_fn_sigs.get(&fndef.name) {
                        fndef
                            .params
                            .iter()
                            .zip(sig.params.iter())
                            .map(|(p, t)| (p.name.clone(), t.clone()))
                            .collect()
                    } else {
                        std::collections::HashMap::new()
                    };
                for err in axon_core::borrow::check_fn(fndef, param_types) {
                    let (line, col, dfile) = loc(&err.span());
                    let code = match &err {
                        axon_core::borrow::BorrowError::UseAfterMove { .. } => {
                            axon_core::error::E0601
                        }
                        axon_core::borrow::BorrowError::MoveBorrowed { .. } => {
                            axon_core::error::E0602
                        }
                        axon_core::borrow::BorrowError::BorrowConflict { .. } => {
                            axon_core::error::E0603
                        }
                    };
                    push(
                        &mut diags,
                        dfile,
                        code.to_string(),
                        err.to_string(),
                        "error",
                        line,
                        col,
                    );
                }
            }
            axon_core::ast::Item::ImplBlock(blk) => {
                let type_name = match &blk.for_type {
                    axon_core::ast::AxonType::Named(n) => n.clone(),
                    axon_core::ast::AxonType::Generic { base, .. } => base.clone(),
                    _ => "Unknown".into(),
                };
                for method in &blk.methods {
                    let key = format!("{type_name}__{}", method.name);
                    let param_types: std::collections::HashMap<String, axon_core::types::Type> =
                        if let Some(sig) = infer_ctx.fn_sigs.get(&key) {
                            method
                                .params
                                .iter()
                                .zip(sig.params.iter())
                                .map(|(p, t)| (p.name.clone(), t.clone()))
                                .collect()
                        } else {
                            std::collections::HashMap::new()
                        };
                    for err in axon_core::borrow::check_fn(method, param_types) {
                        let (line, col, dfile) = loc(&err.span());
                        let code = match &err {
                            axon_core::borrow::BorrowError::UseAfterMove { .. } => {
                                axon_core::error::E0601
                            }
                            axon_core::borrow::BorrowError::MoveBorrowed { .. } => {
                                axon_core::error::E0602
                            }
                            axon_core::borrow::BorrowError::BorrowConflict { .. } => {
                                axon_core::error::E0603
                            }
                        };
                        push(
                            &mut diags,
                            dfile,
                            code.to_string(),
                            err.to_string(),
                            "error",
                            line,
                            col,
                        );
                    }
                }
            }
            _ => {}
        }
    }
    laps.lap("borrow");

    // Step 5: capability checking — enforce `@[contained(...)]` I/O sandboxing
    // (E1001). Previously only run by the library check path, so the CLI did not
    // reject containment violations; wire it in so `axon check`/`run` enforce it.
    for err in axon_core::capabilities::check_capabilities(program) {
        let (line, col, dfile) = loc(&err.span);
        push(
            &mut diags,
            dfile,
            err.code.to_string(),
            err.message.clone(),
            "error",
            line,
            col,
        );
    }
    laps.lap("capabilities");

    // Step 5b: Phase 6 effect-row subsumption (E1310) — a call performs an
    // effect outside the enclosing fn's declared row. `main` without a clause is
    // the top-level escape hatch, so existing programs are unaffected.
    for err in axon_core::effects::check_effects(program) {
        let (line, col, dfile) = loc(&err.span);
        push(
            &mut diags,
            dfile,
            err.code.to_string(),
            err.message.clone(),
            "error",
            line,
            col,
        );
    }
    laps.lap("effects");

    // Step 6: static `@[verify(...)]` checking — E1101 when a verify postcondition
    // is provably unsatisfiable by the function's computed confidence bound.
    // (Same CLI-pipeline gap as the capability check; non-`confidence` predicates
    // are skipped, so runtime-gated verifies are unaffected.)
    for err in axon_core::verify::check_verify(program) {
        let (line, col, dfile) = loc(&err.span);
        push(
            &mut diags,
            dfile,
            err.code.to_string(),
            err.message.clone(),
            "error",
            line,
            col,
        );
    }
    laps.lap("verify");

    for (i, it) in hidden {
        program.items.insert(i, it);
    }

    // The split of a `--seal` check: keep this run's half, hand back the rest.
    if view != SealView::Whole {
        // In the MERGED half a diagnostic with no line (no span) cannot be told
        // from the sealed items' by the file it names: the entry file is the
        // label every spanless diagnostic gets. A merged diagnostic that cannot
        // be attributed to the operator's files is therefore handed to the
        // BACKSTOP list with the sealed-side ones -- it is shown only when the
        // sealed-only half found no error (so it still refuses), never beside
        // that half's own text. The only spanless diagnostics that are the
        // operator's for certain are the module-load ones (`n_load`), which are
        // about the entry file's own `use` lines.
        let (kept, rest) = axon_core::seal_split::split_for_view(
            std::mem::take(&mut diags),
            n_load,
            view == SealView::OperatorsOnly,
            &masked,
        );
        diags = kept;
        *dropped = rest;
    }

    // Collapse byte-identical diagnostics. Some checks fire per-operand: `"a" +
    // "b"` runs check_numeric_operand on BOTH operands, each producing an E0102
    // with the same code/message/line/col — the user sees the SAME line twice
    // with no way to tell them apart. A diagnostic identical in every rendered
    // field to one already emitted is pure noise, so drop it (order-preserving).
    // Genuinely distinct cases survive: `"a" + true` keeps its two lines (the
    // `str` and `bool` messages differ), as does any pair with distinct spans.
    {
        let mut seen = std::collections::HashSet::new();
        diags.retain(|d| {
            seen.insert((
                d.severity.clone(),
                d.code.clone(),
                d.message.clone(),
                d.file.clone(),
                d.line,
                d.col,
            ))
        });
    }

    // Collapse the E0102/E0306 pair a wrong argument produces. Infer reports the
    // failed unification and the checker reports the same argument, at the SAME
    // span with the SAME expected/found — one fact, reported twice. E0306 is
    // strictly richer: it carries the repair `help` that E0102 has none of.
    //
    // Order is why this matters rather than being cosmetic. E0102 is emitted
    // FIRST, and a consumer that reads one error per failure (the RLM harness
    // does, deliberately, so that a warning cannot be misreported as the cause)
    // sees only the bare one. Measured on sweep 8: all six arm-B errors reached
    // the model as E0102 with an empty `help`, while the E0306 holding the hint
    // was emitted right behind them and discarded. The model had nothing to
    // repair toward — the same defect, in a new place, as the dropped resolver
    // `fix` that made every undefined name double-report.
    //
    // Shared with `check_pipeline` rather than reimplemented. The library and
    // the CLI must agree diagnostic-for-diagnostic, and `parse_help_probe`
    // asserts that in BOTH directions — it is what caught this collapse when it
    // lived only here. See `collapse_refined_type_errors` for why the rule is
    // keyed on the span alone.
    axon_core::collapse_refined_type_errors(&mut diags);
    axon_core::collapse_unresolved_duplicates(&mut diags);
    laps.lap("collapse");

    (diags, infer_ctx)
}

/// Compile the program to a native binary at `output`. Native AOT path —
/// only compiled with the `codegen` feature.
#[cfg(feature = "codegen")]
fn run_build_pipeline(
    program: &mut axon_core::ast::Program,
    source_path: &Path,
    all_source_paths: &[PathBuf],
    output: &Path,
    opts: &BuildOptions,
) -> Result<(), String> {
    // Check first, fail fast on errors. This runs on a cache hit too: it is
    // what prints the program's warnings (W-codes, I-notes) on every build,
    // and it costs ~1% of a cold release build (big-compile: 62 ms of
    // 8.1 s), so skipping it would buy little and silence diagnostics.
    let (errors, mut infer_ctx) = check_program_located(program, source_path);
    if !errors.is_empty() {
        // Print each diagnostic, not just the count — otherwise `axon build` on a
        // program with a type/name error showed only "N error(s); build aborted",
        // forcing the user to re-run `axon check` to see WHAT was wrong.
        for d in &errors {
            emit_pipeline_diag(d);
        }
        return Err(format!("{} error(s); build aborted", errors.len()));
    }
    // R23: solver-free mint cert gate before emitting a native binary, too.
    // Before the cache lookup, so a cache hit is gated like a fresh build.
    axon_core::time_passes::time("cert_gate", axon_core::cert_gate::enforce_or_exit);

    // Only a hosted executable build reads or writes the cache: the entry is
    // that build's program object, linked on a hit. `--emit-obj` writes an
    // object WITHOUT the AI-wrapper pruning a binary gets, `--emit-llvm`
    // writes IR, and freestanding / shared (`--host mobile`) builds emit
    // differently prepared objects and link differently.
    let cacheable = !opts.freestanding && !opts.shared && !opts.emit_obj && !opts.emit_llvm;

    // The cache key MUST identify the compiler BUILD, not its version: two
    // builds at the same `0.1.0 (<git-sha>)` emit different IR whenever the
    // tree is dirty, and keying on the version (plus, later, the executable's
    // path/size/mtime) let a rebuilt compiler serve the previous compiler's
    // bitcode (#36, AUDIT T38, AX-15). The identity is the version plus a
    // digest of the compiler executable's bytes (`compiler_digest`), which
    // also covers the statically linked LLVM that optimises and emits the
    // cached object. If the executable cannot be read no key can tell this
    // compiler apart from another, so the cache is not used at all rather
    // than guessed at.
    // AX-36: the compiler digest and the source/import hashing are `cache_key`.
    let mut laps = axon_core::time_passes::Laps::start();
    let cache_dir = opts
        .cache_dir
        .clone()
        .unwrap_or_else(axon_core::default_cache_dir);
    let compiler_identity = if opts.no_cache || !cacheable {
        None
    } else if let Some(digest) = axon_core::compiler_digest(&cache_dir) {
        Some(format!("{VERSION}+{digest}"))
    } else {
        eprintln!(
            "warning: the compiler executable could not be read to identify this \
             build; compiling without the build cache"
        );
        None
    };
    let target_triple = opts.target_triple.as_deref();

    // ── Cache lookup ──────────────────────────────────────────────────────
    let cache = compiler_identity.map(|compiler_version| {
        // Hash EVERY CLI input file (path + bytes), sorted by path so the key
        // does not depend on argument order. Hashing only `files[0]` served a
        // stale binary after editing a secondary CLI file.
        let mut hasher_input = Vec::new();
        hash_cli_sources(&mut hasher_input, source_path, all_source_paths);

        // …and the IMPORTED MODULES, which this comment already claimed to do.
        //
        // Only the entry file was hashed, so editing a module and rebuilding
        // served a binary built from the OLD module — silently, with no
        // recompile. Measured:
        //
        //   dep.ax = "DEP_V1"  build  -> DEP_V1
        //   dep.ax = "DEP_V2"  build  -> DEP_V1      <- stale, and wrong
        //                      --no-cache -> DEP_V2
        //                      axon run   -> DEP_V2
        //
        // So the native binary disagreed with the interpreter (I-2) and with the
        // source on disk, and the only signal was the answer being wrong. The
        // failure gets worse with time: the staler the cache entry, the further
        // the binary is from the code the author is reading.
        //
        // Sorted by module name so the key does not depend on resolution order,
        // which would make it unstable across runs for no reason.
        {
            let search_dirs = axon_core::axon_search_dirs(
                std::env::current_exe().ok().as_deref(),
                axon_core::entry_dir_of(source_path),
            );
            let (mut resolved, _unresolved) =
                axon_core::resolve_use_files_transitive(program, &search_dirs);
            resolved.sort_by(|a, b| a.name.cmp(&b.name));
            for m in &resolved {
                hasher_input.extend_from_slice(m.name.as_bytes());
                hasher_input.extend_from_slice(&m.bytes);
            }
        }
        // AX-34: the entry is the program OBJECT after the IR pipeline and the
        // backend, so the key carries everything else that object depends on.
        // The target triple — the HOST triple for a native build, since a
        // cache directory can be shared between machines (a network home).
        // The backend is otherwise fixed (`generic` CPU, no extra features).
        hasher_input.extend_from_slice(b"\0target=");
        match target_triple {
            Some(triple) => hasher_input.extend_from_slice(triple.as_bytes()),
            None => hasher_input.extend_from_slice(
                inkwell::targets::TargetMachine::get_default_triple()
                    .as_str()
                    .to_bytes(),
            ),
        }
        // AX-17: the opt level selects the pass pipeline, the backend level and
        // the runtime staticlib profile, so builds at different levels are
        // separate entries.
        hasher_input.extend_from_slice(b"\0opt-level=");
        hasher_input.extend_from_slice(opts.opt.as_str().as_bytes());
        // AX-214: env-driven backend tuning (target CPU / features, ThinLTO, PGO)
        // changes the emitted object bytes, so it MUST participate in the cache key.
        append_build_tuning_salt(&mut hasher_input);
        // The artifact: a hosted executable's object (see `cacheable`). Keyed
        // so that caching another kind later cannot collide with it.
        hasher_input.extend_from_slice(b"\0artifact=hosted-exe-object");
        // Which runtime the object links (AI or not) is a function of the
        // program, so it is stored in the entry, not keyed.

        let key = axon_core::cache_key(&hasher_input, &compiler_version);
        let cache_path = axon_core::cache_path(&key, &cache_dir);
        laps.lap("cache_key");
        (cache_path, compiler_version)
    });

    if let Some((cache_path, compiler_version)) = &cache {
        let lookup = axon_core::time_passes::time("cache_read", || {
            axon_core::read_axc(cache_path, compiler_version)
        });
        match lookup {
            axon_core::CacheLookup::Hit {
                object,
                links_ai_runtime,
            } => {
                // Cache hit: the object is final and checksum-verified, so only
                // the link runs. A link failure here is the one a fresh build
                // of the same object would hit, so it is reported as is.
                let obj = axon_core::codegen::HostedObject {
                    bytes: object,
                    links_ai_runtime,
                };
                return axon_core::codegen::link_hosted_object(
                    &obj,
                    &output.to_string_lossy(),
                    opts.opt,
                    target_triple,
                );
            }
            axon_core::CacheLookup::Miss => {}
            axon_core::CacheLookup::Unusable(why) => {
                // A truncated, damaged or old-format `.axc` (an interrupted
                // build is enough to leave one) is rebuilt and overwritten,
                // never linked and never fatal.
                eprintln!(
                    "warning[E0906]: ignoring an unusable cache entry and recompiling ({}): {why}",
                    cache_path.display()
                );
            }
        }
    }

    // Cache miss (or --no-cache, or not a cacheable build): full compilation;
    // a hosted executable build then writes its object to the cache.
    build_ir_and_link(
        program,
        source_path,
        output,
        opts.opt,
        target_triple,
        opts.freestanding,
        opts.entry_fn.as_deref(),
        opts.linker_script.as_deref(),
        opts.emit_obj,
        opts.emit_llvm,
        opts.shared,
        &mut infer_ctx,
        cache
            .as_ref()
            .map(|(path, compiler_version)| (path.as_path(), compiler_version.as_str())),
    )
}

#[cfg(feature = "codegen")]
/// Fold every CLI input file (sorted by path; path + bytes) into a cache-key
/// buffer. `entry` is hashed too so a single-file build is unchanged in shape.
fn hash_cli_sources(buf: &mut Vec<u8>, entry: &Path, all: &[PathBuf]) {
    buf.extend_from_slice(entry.to_string_lossy().as_bytes());
    if let Ok(bytes) = std::fs::read(entry) {
        buf.extend_from_slice(&bytes);
    }
    let mut sorted: Vec<&PathBuf> = all.iter().filter(|p| p.as_path() != entry).collect();
    sorted.sort();
    sorted.dedup();
    for p in sorted {
        buf.extend_from_slice(b"\0cli-file=");
        buf.extend_from_slice(p.to_string_lossy().as_bytes());
        buf.push(0);
        if let Ok(bytes) = std::fs::read(p) {
            buf.extend_from_slice(&bytes);
        }
    }
}

// ── #303: parallel, incrementally cached per-CGU codegen ─────────────────────

/// Programs with fewer emitted functions than this keep the single-module path.
#[cfg(feature = "codegen")]
const CGU_MIN_FNS: usize = 24;
/// Target number of functions per codegen unit.
#[cfg(feature = "codegen")]
const CGU_TARGET_FNS: usize = 10;

/// One codegen unit: the emitted function names it owns and its cache key.
#[cfg(feature = "codegen")]
struct CguUnit {
    owned_fns: std::collections::HashSet<String>,
    emit_globals: bool,
    key: String,
}

#[cfg(feature = "codegen")]
struct CguPlan {
    /// Hash of everything a CGU's object depends on besides its own bodies.
    #[allow(dead_code)]
    interface_hash: String,
    /// Number of emitted functions (top-level + impl methods).
    n_fns: usize,
    /// CGU 0 first (it owns `main` and emits the globals).
    cgus: Vec<CguUnit>,
}

/// Append AX-214 backend-tuning env knobs (`AXON_TARGET_CPU`, `AXON_LTO`, `AXON_PGO_GEN`,
/// `AXON_PGO_USE` + profile metadata) to a cache-key buffer so switching between `generic`
/// and `native` (AVX2/AVX-512), ThinLTO, or PGO never serves a stale object file.
#[cfg(feature = "codegen")]
fn append_build_tuning_salt(buf: &mut Vec<u8>) {
    let env_nonempty = |k: &str| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if let Some(cpu) = env_nonempty("AXON_TARGET_CPU") {
        buf.extend_from_slice(b"\0target-cpu=");
        if cpu == "native" {
            buf.extend_from_slice(
                inkwell::targets::TargetMachine::get_host_cpu_name()
                    .to_str()
                    .unwrap_or("native")
                    .as_bytes(),
            );
            buf.extend_from_slice(b"\0target-features=");
            buf.extend_from_slice(
                inkwell::targets::TargetMachine::get_host_cpu_features()
                    .to_str()
                    .unwrap_or("")
                    .as_bytes(),
            );
        } else {
            buf.extend_from_slice(cpu.as_bytes());
        }
    }
    if let Some(lto) = env_nonempty("AXON_LTO") {
        buf.extend_from_slice(b"\0lto=");
        buf.extend_from_slice(lto.to_ascii_lowercase().as_bytes());
    }
    if let Some(pgo_gen) = env_nonempty("AXON_PGO_GEN") {
        buf.extend_from_slice(b"\0pgo-gen=");
        buf.extend_from_slice(pgo_gen.as_bytes());
    }
    if let Some(pgo_use) = env_nonempty("AXON_PGO_USE") {
        buf.extend_from_slice(b"\0pgo-use=");
        buf.extend_from_slice(pgo_use.as_bytes());
        if let Ok(md) = std::fs::metadata(&pgo_use) {
            buf.extend_from_slice(&md.len().to_le_bytes());
            if let Ok(mt) = md.modified() {
                if let Ok(d) = mt.duration_since(std::time::UNIX_EPOCH) {
                    buf.extend_from_slice(&d.as_nanos().to_le_bytes());
                }
            }
        }
    }
}

/// Drop `Span { .. }` payloads from a `Debug` rendering so that moving code
/// around in the file (which shifts every later byte offset) does not
/// invalidate the keys of functions that did not change.
#[cfg(feature = "codegen")]
fn strip_spans(dbg: &str) -> String {
    let mut out = String::with_capacity(dbg.len());
    let mut rest = dbg;
    while let Some(i) = rest.find("Span { ") {
        out.push_str(&rest[..i]);
        match rest[i..].find(" }") {
            Some(j) => {
                out.push_str("Span");
                rest = &rest[i + j + 2..];
            }
            None => {
                rest = &rest[i..];
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(feature = "codegen")]
fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Function signature (NO body) as a span-free string.
#[cfg(feature = "codegen")]
fn fn_signature(f: &axon_core::ast::FnDef) -> String {
    strip_spans(&format!(
        "{}|{}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
        f.public,
        f.name,
        f.generic_params,
        f.generic_bounds,
        f.params.iter().map(|p| (&p.name, &p.ty)).collect::<Vec<_>>(),
        f.return_type,
        f.attrs,
        f.effect_row,
    ))
}

/// Emitted (LLVM) name of every function codegen emits, with its definition.
#[cfg(feature = "codegen")]
fn cgu_emitted_fns(program: &axon_core::ast::Program) -> Vec<(String, &axon_core::ast::FnDef)> {
    use axon_core::ast::{AxonType, Item};
    let mut v = Vec::new();
    for item in &program.items {
        match item {
            Item::FnDef(f) => {
                // Mirrors `Codegen::user_fn_llvm_name` (CS-4).
                let name = if axon_core::builtins::is_builtin(&f.name) {
                    format!("__axon_user_{}", f.name)
                } else {
                    f.name.clone()
                };
                v.push((name, f));
            }
            Item::ImplBlock(blk) => {
                // Mirrors `ast_type_simple_name`.
                let ty = match &blk.for_type {
                    AxonType::Named(n) => n.clone(),
                    AxonType::Generic { base, .. } => base.clone(),
                    _ => "Unknown".to_string(),
                };
                for m in &blk.methods {
                    v.push((format!("{ty}__{}", m.name), m));
                }
            }
            _ => {}
        }
    }
    v
}

/// Partition the emitted functions into stable CGUs and compute every key.
///
/// A function's CGU is a hash of its emitted name, so editing or adding a
/// function does not move the others (until the CGU count itself changes);
/// `main` is always in CGU 0, which also emits the globals.
#[cfg(feature = "codegen")]
fn plan_cgus(
    program: &axon_core::ast::Program,
    compiler_identity: &str,
    target_triple: &str,
    opt: axon_core::codegen::OptLevel,
    discharged: &axon_core::verify::Discharged,
) -> CguPlan {
    use axon_core::ast::Item;
    use sha2::{Digest, Sha256};

    let fns = cgu_emitted_fns(program);
    let n_fns = fns.len();

    // Interface: identity + target + opt + every non-fn declaration + every
    // function signature. No function bodies.
    let mut h = Sha256::new();
    h.update(compiler_identity.as_bytes());
    h.update(b"\0target=");
    h.update(target_triple.as_bytes());
    h.update(b"\0opt=");
    h.update(opt.as_str().as_bytes());
    let mut tuning_salt = Vec::new();
    append_build_tuning_salt(&mut tuning_salt);
    h.update(&tuning_salt);
    for item in &program.items {
        match item {
            Item::FnDef(f) => {
                h.update(b"\0fn=");
                h.update(fn_signature(f).as_bytes());
            }
            Item::ImplBlock(blk) => {
                h.update(b"\0impl=");
                h.update(
                    strip_spans(&format!(
                        "{}|{:?}|{:?}",
                        blk.trait_name, blk.for_type, blk.generic_params
                    ))
                    .as_bytes(),
                );
                for m in &blk.methods {
                    h.update(b"\0method=");
                    h.update(fn_signature(m).as_bytes());
                }
            }
            other => {
                h.update(b"\0decl=");
                h.update(strip_spans(&format!("{other:?}")).as_bytes());
            }
        }
    }
    let interface_hash = format!("{:x}", h.finalize());

    let n_cgu = n_fns.div_ceil(CGU_TARGET_FNS).max(1);
    let mut buckets: Vec<Vec<&(String, &axon_core::ast::FnDef)>> = vec![Vec::new(); n_cgu];
    for entry in &fns {
        let i = if entry.0 == "main" {
            0
        } else {
            (fnv1a64(&entry.0) % n_cgu as u64) as usize
        };
        buckets[i].push(entry);
    }

    let mut cgus = Vec::new();
    for (i, mut bucket) in buckets.into_iter().enumerate() {
        if i != 0 && bucket.is_empty() {
            continue;
        }
        bucket.sort_by(|a, b| a.0.cmp(&b.0));
        let mut k = Sha256::new();
        k.update(interface_hash.as_bytes());
        k.update(if i == 0 { b"\0g=1" } else { b"\0g=0" });
        for (name, f) in &bucket {
            k.update(b"\0fn=");
            k.update(name.as_bytes());
            k.update(b"\0def=");
            k.update(strip_spans(&format!("{f:?}")).as_bytes());
            k.update([
                u8::from(discharged.verify_proven(&f.name)),
                u8::from(discharged.refine_return_proven(&f.name)),
            ]);
        }
        cgus.push(CguUnit {
            owned_fns: bucket.iter().map(|(n, _)| n.clone()).collect(),
            emit_globals: i == 0,
            key: format!("{:x}", k.finalize()),
        });
    }
    CguPlan {
        interface_hash,
        n_fns,
        cgus,
    }
}

/// Compile one CGU to an object with its own LLVM context. Errors are the
/// codegen/backend messages (one entry each).
#[cfg(feature = "codegen")]
#[allow(clippy::too_many_arguments)]
fn compile_cgu_unit(
    program: &axon_core::ast::Program,
    unit: &CguUnit,
    module_name: &str,
    source_path: &Path,
    opt: axon_core::codegen::OptLevel,
    target_triple: Option<&str>,
    discharged: &axon_core::verify::Discharged,
) -> Result<axon_core::codegen::HostedObject, Vec<String>> {
    let ctx = inkwell::context::Context::create();
    let mut cg = axon_core::codegen::Codegen::new(&ctx, module_name);
    cg.set_source_path(source_path.display().to_string());
    cg.set_freestanding(false);
    cg.set_target_triple(target_triple.unwrap_or_default());
    cg.set_opt_level(opt);
    cg.set_accumulate(opt.optimizes_for_speed());
    cg.set_discharged(discharged.clone());
    cg.declare_functions(program);
    cg.emit_program_subset(program, &unit.owned_fns, unit.emit_globals);
    if !cg.codegen_errors().is_empty() {
        return Err(cg.codegen_errors().to_vec());
    }
    cg.compile_to_cgu_object(opt, target_triple, &unit.owned_fns)
        .map_err(|e| vec![e])
}

/// Compile the cache-miss CGUs of `plan` in parallel, reuse the hits, persist
/// the new objects, and link everything.
#[cfg(feature = "codegen")]
#[allow(clippy::too_many_arguments)]
fn build_cgus_and_link(
    program: &axon_core::ast::Program,
    plan: &CguPlan,
    module_name: &str,
    source_path: &Path,
    output: &Path,
    opt: axon_core::codegen::OptLevel,
    target_triple: Option<&str>,
    discharged: &axon_core::verify::Discharged,
    cache_write: Option<(&Path, &str)>,
) -> Result<(), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    let cache = cache_write.and_then(|(entry, ident)| {
        entry.parent().map(|d| (d.join("cgu"), ident.to_string()))
    });
    let cgu_path = |key: &str| {
        cache
            .as_ref()
            .map(|(dir, _)| axon_core::cache_path(key, dir))
    };

    let mut objs: Vec<Option<axon_core::codegen::HostedObject>> = vec![None; plan.cgus.len()];
    let mut misses: Vec<usize> = Vec::new();
    for (i, unit) in plan.cgus.iter().enumerate() {
        if let (Some(path), Some((_, ident))) = (cgu_path(&unit.key), cache.as_ref()) {
            if let axon_core::CacheLookup::Hit {
                object,
                links_ai_runtime,
            } = axon_core::read_axc(&path, ident)
            {
                objs[i] = Some(axon_core::codegen::HostedObject {
                    bytes: object,
                    links_ai_runtime,
                });
                continue;
            }
        }
        misses.push(i);
    }

    if !misses.is_empty() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(misses.len());
        let next = AtomicUsize::new(0);
        type Slot = Option<Result<axon_core::codegen::HostedObject, Vec<String>>>;
        let results: Mutex<Vec<Slot>> = Mutex::new((0..plan.cgus.len()).map(|_| None).collect());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let (misses, next, results) = (&misses, &next, &results);
                let spawned = std::thread::Builder::new()
                    .stack_size(256 * 1024 * 1024)
                    .spawn_scoped(scope, move || loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = misses.get(n) else { break };
                        let r = compile_cgu_unit(
                            program,
                            &plan.cgus[i],
                            module_name,
                            source_path,
                            opt,
                            target_triple,
                            discharged,
                        );
                        results.lock().unwrap()[i] = Some(r);
                    });
                if let Err(e) = spawned {
                    results.lock().unwrap()[misses[0]] = Some(Err(vec![format!(
                        "could not start a codegen thread: {e}"
                    )]));
                }
            }
        });

        let mut errors: Vec<String> = Vec::new();
        for (i, slot) in results.into_inner().unwrap().into_iter().enumerate() {
            match slot {
                Some(Ok(obj)) => {
                    if let (Some(path), Some((_, ident))) = (cgu_path(&plan.cgus[i].key), &cache) {
                        let _ = axon_core::write_axc(&path, &obj.bytes, obj.links_ai_runtime, ident);
                    }
                    objs[i] = Some(obj);
                }
                Some(Err(es)) => {
                    // Program-wide diagnostics repeat in every CGU: dedupe.
                    for e in es {
                        if !errors.contains(&e) {
                            errors.push(e);
                        }
                    }
                }
                None => {}
            }
        }
        if !errors.is_empty() {
            for e in &errors {
                eprintln!("{e}");
            }
            return Err(format!("{} codegen error(s); build aborted", errors.len()));
        }
        // #309: keep the CGU cache under budget (oldest first).
        if let Some((dir, _)) = &cache {
            let _ = axon_core::evict_to_budget(dir, axon_core::DEFAULT_CACHE_BUDGET_BYTES);
        }
    }

    let objs: Vec<axon_core::codegen::HostedObject> = objs
        .into_iter()
        .collect::<Option<_>>()
        .ok_or_else(|| "internal error: a codegen unit produced no object".to_string())?;
    axon_core::codegen::link_hosted_objects(&objs, &output.to_string_lossy(), opt, target_triple)
}

/// Emit LLVM IR, compile it, write a hosted executable's object to the cache
/// (`cache_write`), then link.
#[cfg(feature = "codegen")]
#[allow(clippy::too_many_arguments)]
fn build_ir_and_link(
    program: &mut axon_core::ast::Program,
    source_path: &std::path::Path,
    output: &std::path::Path,
    opt: axon_core::codegen::OptLevel,
    target_triple: Option<&str>,
    freestanding: bool,
    entry_fn: Option<&str>,
    linker_script: Option<&str>,
    emit_obj: bool,
    emit_llvm: bool,
    shared: bool,
    infer_ctx: &mut axon_core::infer::InferCtx,
    cache_write: Option<(&std::path::Path, &str)>, // (entry path, compiler identity)
) -> Result<(), String> {
    // AX-36: consecutive laps up to the end of IR generation; the stages after
    // that time themselves (in `codegen/`), so they are not lapped here.
    let mut laps = axon_core::time_passes::Laps::start();
    // Collect generic instantiations recorded during inference.
    let instantiations = infer_ctx.drain_instantiations();

    // Monomorphize: expand generic functions into concrete instances.
    let mono = axon_core::mono::monomorphise(program, instantiations);
    let concrete_program = axon_core::ast::Program {
        items: mono
            .other_items
            .into_iter()
            .chain(mono.fns.into_iter().map(axon_core::ast::Item::FnDef))
            .collect(),
    };
    laps.lap("mono");

    let ctx = inkwell::context::Context::create();
    let module_name = source_path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let mut cg = axon_core::codegen::Codegen::new(&ctx, &module_name);
    // R4: stamp the source path into native @[adaptive] provenance (`"src"`).
    cg.set_source_path(source_path.display().to_string());
    // R17 §12 Q9: freestanding builds never link axon-rt, so the implicit
    // safety-check panic hooks (arith/bounds/refine) get a minimal in-module
    // trap instead of an external symbol nothing will provide.
    cg.set_freestanding(freestanding);
    // R25: architecture-dependent emission (the freestanding trap's inline
    // assembly) needs the resolved triple BEFORE emit_program, not just at
    // object-write time. `None` = the historical x86_64 default.
    cg.set_target_triple(target_triple.unwrap_or_default());
    // AX-80: emission picks some shapes by the level the pipeline below runs
    // at (the cache key already includes it).
    cg.set_opt_level(opt);
    // AX-78: at O1..O3 a recursion through a checked `+` runs as a loop with
    // an accumulator; O0 keeps one frame per source call, and `s`/`z` the
    // single body.
    cg.set_accumulate(opt.optimizes_for_speed());
    laps.lap("ir_gen");
    // Phase 5 §4: elide the runtime refinement-return / scalar-`@[verify]` checks
    // the SMT prover discharged ∀-inputs (empty set without the `smt` feature, so
    // native output is unchanged). Run on the monomorphized program so the proven
    // fn names match the names codegen emits.
    let discharged = compute_discharged(&concrete_program);
    laps.lap("discharge");
    if discharged.total() > 0 {
        eprintln!(
            "axon: SMT discharged {} runtime obligation(s) statically (native checks elided)",
            discharged.total()
        );
    }
    // #303: large hosted executable builds split into codegen units that
    // compile in parallel and are cached one by one (`cgu/<key>.axc`).
    if !emit_obj && !emit_llvm && !freestanding && !shared {
        let triple_str = match target_triple {
            Some(t) => t.to_string(),
            None => String::from_utf8_lossy(
                inkwell::targets::TargetMachine::get_default_triple()
                    .as_str()
                    .to_bytes(),
            )
            .into_owned(),
        };
        let identity = cache_write.map(|(_, v)| v).unwrap_or("");
        let plan = plan_cgus(&concrete_program, identity, &triple_str, opt, &discharged);
        if plan.n_fns >= CGU_MIN_FNS {
            return build_cgus_and_link(
                &concrete_program,
                &plan,
                &module_name,
                source_path,
                output,
                opt,
                target_triple,
                &discharged,
                cache_write,
            );
        }
    }
    cg.set_discharged(discharged);
    cg.declare_functions(&concrete_program);
    cg.emit_program(&concrete_program);
    laps.lap("ir_gen");

    // Abort before linking if emission recorded hard errors (e.g. a known
    // builtin with no native lowering — E0910). Shipping the binary would
    // silently compute a wrong value.
    if !cg.codegen_errors().is_empty() {
        for e in cg.codegen_errors() {
            eprintln!("{e}");
        }
        return Err(format!(
            "{} codegen error(s); build aborted",
            cg.codegen_errors().len()
        ));
    }

    // R17 Slice 2/3: --emit-llvm dumps the IR text and stops (golden-IR tests).
    // Above O0 it is the IR after the optimisation pipeline, i.e. what the
    // backend would compile.
    if emit_llvm {
        let ir = cg.emit_optimized_llvm_ir(opt, target_triple, freestanding, shared)?;
        if emit_llvm_writes_file(output) {
            axon_core::time_passes::time("emit_ir", || std::fs::write(output, &ir))
                .map_err(|e| format!("writing IR: {e}"))?;
        } else {
            axon_core::time_passes::time("emit_ir", || print!("{ir}"));
        }
        return Ok(());
    }

    let out = output.to_string_lossy();
    if freestanding {
        if emit_obj {
            cg.compile_to_freestanding_obj(&out, opt, target_triple, entry_fn)
        } else {
            cg.compile_to_freestanding_binary(&out, opt, target_triple, entry_fn, linker_script)
        }
    } else if shared {
        if emit_obj {
            // `--host mobile` validated an Android `--target` before we got here.
            let triple = target_triple
                .ok_or_else(|| "--host mobile --emit-obj requires --target".to_string())?;
            cg.compile_to_object_for_triple(&out, opt, triple)
        } else {
            // R14: --host mobile → a loadable shared library (.so).
            cg.compile_to_shared_lib(&out, opt, target_triple)
        }
    } else if emit_obj {
        // AX-23: hosted `--emit-obj` writes the program object, no link.
        cg.compile_to_object(&out, opt, target_triple)
    } else {
        // AX-34: the object is cached BEFORE linking, so a link failure does
        // not cost the next build its hit; a hit then only links.
        let obj = cg.compile_to_hosted_object(opt, target_triple)?;
        if let Some((cache_path, compiler_version)) = cache_write {
            axon_core::time_passes::time("cache_write", || {
                let _ = axon_core::write_axc(
                    cache_path,
                    &obj.bytes,
                    obj.links_ai_runtime,
                    compiler_version,
                );
                // #309: keep the cache dir under budget (oldest first).
                if let Some(dir) = cache_path.parent() {
                    let _ = axon_core::evict_to_budget(dir, axon_core::DEFAULT_CACHE_BUDGET_BYTES);
                }
            });
        }
        axon_core::codegen::link_hosted_object(&obj, &out, opt, target_triple)
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn read_source(file: &PathBuf) -> String {
    std::fs::read_to_string(file).unwrap_or_else(|e| {
        let line = format!("error reading {}: {e}", file.display());
        eprintln!("{line}");
        // Fix 8: exit 1 for I/O errors.
        outcome::exit_with_outcome(outcome::Kind::Compile, "source", 1, &line);
    })
}

/// guest-fs GF-1: the whole program from an inherited descriptor
/// (`axon run --source-fd N`). The fd is read to EOF and then closed, so the
/// program can never reach it. fds 0-2 are the program's own streams and are
/// refused, as is anything `fstat` does not call a regular file. Every refusal
/// is rc 1, the class of `error reading FILE`.
#[cfg(unix)]
fn read_source_fd(fd: i32) -> String {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    let refuse = |line: String| -> ! {
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "source", 1, &line);
    };
    if fd < 3 {
        refuse(format!(
            "error: --source-fd {fd}: stdin/stdout/stderr cannot carry the program"
        ));
    }
    // SAFETY: the supervisor that started us handed this fd over for exactly
    // this read. `ManuallyDrop` keeps a refusal from closing an fd that turned
    // out not to be open (or not to be ours); only a successful read closes it.
    let mut f = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) });
    match f.metadata() {
        Ok(m) if m.is_file() => {}
        Ok(_) => refuse(format!("error: --source-fd {fd}: not a regular file")),
        Err(e) => refuse(format!("error reading --source-fd {fd}: {e}")),
    }
    // C-2 (O-GV-12): the outcome fd is the supervisor's channel, not a
    // program. When it is a regular file, the read below would take the
    // record file as the source and the run would write no record at all.
    // Checked after `fstat` so a non-file outcome fd keeps its refusal text.
    if outcome::installed_fd() == Some(fd) {
        refuse(format!(
            "error: --source-fd {fd} is the outcome fd named by AXON_OUTCOME_FD; \
             the program cannot be read from it"
        ));
    }
    let mut s = String::new();
    if let Err(e) = f.read_to_string(&mut s) {
        refuse(format!("error reading --source-fd {fd}: {e}"));
    }
    drop(std::mem::ManuallyDrop::into_inner(f));
    s
}

#[cfg(not(unix))]
fn read_source_fd(fd: i32) -> String {
    let line = format!("error: --source-fd {fd} is supported on unix only");
    eprintln!("{line}");
    outcome::exit_with_outcome(outcome::Kind::Compile, "source", 1, &line);
}

/// Parse for a CLI verb, returning a fully-populated parse diagnostic on error.
///
/// AXON_FOR_RLM §2. `check` and `run` each used to build this diagnostic
/// themselves, and they built *different* ones: `check` located the error and
/// (after §1) attached a fix hint; `run` printed `error: parse error: …` with
/// no code, no location and no hint. Two call sites constructing the same
/// diagnostic is how they came to disagree, so there is now one.
/// The error is boxed because `PipelineDiagnostic` is much larger than a
/// `Program` handle, and clippy's `result_large_err` is right that every
/// success path would otherwise pay for the error's size.
fn parse_source_located_cli(
    src: &str,
    file: &Path,
) -> Result<axon_core::ast::Program, Box<axon_core::PipelineDiagnostic>> {
    // M5: clear the accepted-`mut` sink so a previous parse cannot leak notes
    // into this one. Drained by `mut_notes` after the check pipeline runs.
    axon_core::parser::clear_accepted_mut();
    axon_core::parse_source_located(src).map_err(|(msg, offset)| {
        let (line, col) = axon_core::span::SourceMap::new(src.to_string()).line_col(offset);
        Box::new(axon_core::PipelineDiagnostic {
            // Parse errors use the E0000 catch-all (same as lib::check_pipeline).
            code: "E0000".to_string(),
            // §1: a fix hint keyed on the token actually seen.
            help: axon_core::parse_help::parse_help(&msg, src, offset),
            message: msg,
            file: file.display().to_string(),
            line: line as u32,
            col: col as u32,
            severity: "error".to_string(),
            caret: String::new(),
            expected: None,
            found: None,
        })
    })
}

/// Type-check and return TYPED diagnostics, for call sites that do not already
/// hold the source text.
///
/// `run_check_pipeline_located` needs the source only to turn spans into
/// `(line, col)`. Sites that already read the file pass their own copy — that is
/// the source that was actually parsed, and re-reading could in principle pick
/// up a different file. Sites that never read it (they were handed a `&Program`)
/// use this, which reads it here. A read failure degrades to an empty string,
/// which resolves every span to line 0 — exactly the old flattened behaviour,
/// so the fallback is never worse than what it replaces.
fn check_program_located(
    program: &mut axon_core::ast::Program,
    source_path: &Path,
) -> (
    Vec<axon_core::PipelineDiagnostic>,
    axon_core::infer::InferCtx,
) {
    let src = axon_core::time_passes::time("read", || {
        std::fs::read_to_string(source_path).unwrap_or_default()
    });
    let (diags, ictx, _closure) = run_check_pipeline_located(
        program,
        &src,
        source_path,
        axon_core::entry_dir_of(source_path),
    );
    (diags, ictx)
}

/// The `[CODE] message` string form, for the two JSON reports that publish
/// diagnostics inside a schema (`axon-deploy/1`, `axon-redteam/1`).
///
/// Those payloads are a contract with `axon-web`, so their shape is preserved
/// verbatim while the *diagnostics* those verbs print gain location and help.
/// This is the one place the flattened form survives on purpose.
fn flat_diag(d: &axon_core::PipelineDiagnostic) -> String {
    format!("[{}] {}", d.code, d.message)
}

/// M5: turn each accepted foreign `mut` into an I0002 note.
///
/// The parser no longer refuses `let mut x` — accepting it asserts nothing false,
/// since Axon locals are already reassignable — but a reader should still learn
/// the keyword did nothing, so this is emitted rather than the program silently
/// compiling as though `mut` had never been written.
/// `x = 7 // 2` — Python floor division, silently read as a comment.
///
/// Sibling of `mut_notes`, and emitted alongside it for the same reason: the
/// CLI pipeline is a parallel implementation of `lib::check_pipeline`, so a
/// diagnostic added to one is absent from the other until it is added here too.
/// This one matters more than most — every other foreign habit at least FAILS,
/// while `let x = 7 // 2` compiles clean and evaluates to 7 where Python gives
/// 3, so there is no error for a reader to act on.
/// `let d = {}` — an empty BLOCK bound as if it were a dict literal.
///
/// Sibling of `floor_division_warnings`, and here for the same reason: the CLI
/// pipeline is a parallel implementation, so a diagnostic added to
/// `lib::check_pipeline` alone never reaches `axon check` or `axon run`.
fn empty_block_warnings(src: &str, file: &Path) -> Vec<axon_core::PipelineDiagnostic> {
    let map = axon_core::span::SourceMap::new(src.to_string());
    axon_core::empty_block_binding_offsets(src)
        .into_iter()
        .map(|offset| {
            let (line, col) = map.line_col(offset);
            axon_core::PipelineDiagnostic {
                code: "W0008".to_string(),
                message: "`{}` here is an empty BLOCK, whose value is `()` — Axon \
                          has no dict literal"
                    .to_string(),
                file: file.display().to_string(),
                line: line as u32,
                col: col as u32,
                severity: "warning".to_string(),
                caret: String::new(),
                expected: None,
                found: None,
                help: Some(
                    "start the map empty and fill it: `let d = dict_new()` then \
                     `dict_set(d, \"a\", 1)`; or build it from pairs with \
                     `dict_from_pairs([(\"a\", 1)])`"
                        .to_string(),
                ),
            }
        })
        .collect()
}

fn floor_division_warnings(src: &str, file: &Path) -> Vec<axon_core::PipelineDiagnostic> {
    let map = axon_core::span::SourceMap::new(src.to_string());
    axon_core::floor_division_comment_offsets(src)
        .into_iter()
        .map(|offset| {
            let (line, col) = map.line_col(offset);
            axon_core::PipelineDiagnostic {
                code: "W0007".to_string(),
                message: "`//` starts a comment in Axon — the rest of this line \
                          was discarded, not divided"
                    .to_string(),
                file: file.display().to_string(),
                line: line as u32,
                col: col as u32,
                severity: "warning".to_string(),
                caret: String::new(),
                expected: None,
                found: None,
                help: Some(
                    "if you meant Python's floor division, write `/` (integer `/` \
                     already truncates in Axon); if you meant a comment, move it \
                     to its own line"
                        .to_string(),
                ),
            }
        })
        .collect()
}

fn mut_notes(src: &str, file: &Path) -> Vec<axon_core::PipelineDiagnostic> {
    let map = axon_core::span::SourceMap::new(src.to_string());
    axon_core::parser::take_accepted_mut()
        .into_iter()
        .map(|offset| {
            let (line, col) = map.line_col(offset);
            axon_core::PipelineDiagnostic {
                code: "I0002".to_string(),
                message: "`mut` is not an Axon keyword and was ignored — bindings \
                          are already reassignable"
                    .to_string(),
                file: file.display().to_string(),
                line: line as u32,
                col: col as u32,
                severity: "note".to_string(),
                caret: String::new(),
                expected: None,
                found: None,
                help: Some("drop it: `let x = …`, then assign with `x = …`".to_string()),
            }
        })
        .collect()
}

/// Emit a typed diagnostic, JSON when stderr is not a terminal.
///
/// The tty check is the same one `cmd_check` uses, so a piped `run` and a piped
/// `check` produce the same bytes and an interactive one produces the same
/// prose. Keeping the switch here rather than at each call site is what stops
/// the two drifting again.
fn emit_pipeline_diag(diag: &axon_core::PipelineDiagnostic) {
    if !std::io::stderr().is_terminal() {
        eprintln!("{}", diag.json());
    } else {
        eprintln!("error: {}", diag.display());
    }
}

fn emit_error(msg: &str, as_json: bool) {
    if as_json {
        // R8: a versioned, structured NDJSON object (code/severity/message/help
        // as first-class fields), not an opaque message blob. Hand-rolled JSON
        // (no serde_json — it collides with inkwell's trait universe).
        eprintln!("{}", axon_core::diag_schema::diagnostic_json(msg));
    } else {
        eprintln!("error: {msg}");
    }
}

/// Fix 5: Validate that `file` has a `.ax` extension.
/// Exits with code 1 if the extension is wrong.
fn is_polyglot_target(path: &Path) -> bool {
    if path.is_dir() {
        return path.join("Cargo.toml").is_file()
            || std::fs::read_dir(path)
                .ok()
                .map(|rd| {
                    rd.flatten().any(|e| {
                        let p = e.path();
                        p.extension()
                            .and_then(|s| s.to_str())
                            .map(|s| {
                                matches!(
                                    s.to_ascii_lowercase().as_str(),
                                    "c" | "cpp" | "cc" | "cxx"
                                )
                            })
                            .unwrap_or(false)
                            || (p.is_dir()
                                && matches!(
                                    p.file_name().and_then(|s| s.to_str()),
                                    Some("src" | "include")
                                ))
                    })
                })
                .unwrap_or(false);
    }
    if path.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
        return true;
    }
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("rs" | "py" | "c" | "cpp" | "cc" | "cxx" | "ts" | "mts" | "js")
    )
}

fn is_python_test_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    path.join("pyproject.toml").is_file()
        || path.join("pytest.ini").is_file()
        || std::fs::read_dir(path)
            .ok()
            .map(|rd| {
                rd.flatten().any(|e| {
                    let p = e.path();
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("py"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
}

fn delegate_polyglot_test(
    files: &[PathBuf],
    filter: Option<&str>,
    package: Option<&str>,
    exact: bool,
) {
    let first = &files[0];

    // 1. Rust Cargo workspace (`Cargo.toml` or directory containing `Cargo.toml`)
    let cargo_manifest = if first.is_file()
        && first.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml")
    {
        Some(first.clone())
    } else if first.is_dir() && first.join("Cargo.toml").is_file() {
        Some(first.join("Cargo.toml"))
    } else {
        None
    };
    if let Some(manifest) = cargo_manifest {
        let cargo = if Path::new("/root/.cargo/bin/cargo").is_file() {
            PathBuf::from("/root/.cargo/bin/cargo")
        } else {
            PathBuf::from("cargo")
        };
        let mut cmd = process::Command::new(&cargo);
        cmd.arg("test").arg("--manifest-path").arg(&manifest);
        if let Some(pkg) = package {
            cmd.arg("-p").arg(pkg);
        }
        if let Some(flt) = filter {
            cmd.arg(flt);
            if exact {
                cmd.arg("--").arg("--exact");
            }
        }
        let status = cmd.status().unwrap_or_else(|e| {
            eprintln!("error: failed to launch cargo test: {e}");
            process::exit(1);
        });
        process::exit(status.code().unwrap_or(1));
    }

    // 2. Standalone Rust `.rs` file (`rustc --test`)
    let first_ext = first
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if first_ext == "rs" && files.len() == 1 {
        let rustc = if Path::new("/root/.cargo/bin/rustc").is_file() {
            PathBuf::from("/root/.cargo/bin/rustc")
        } else {
            PathBuf::from("rustc")
        };
        let run_dir = std::env::temp_dir().join("axon_polyglot_test_cache");
        let _ = std::fs::create_dir_all(&run_dir);
        let stem = first
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rs_test");
        let test_bin = run_dir.join(format!("{stem}_test_{}", process::id()));
        let build = process::Command::new(&rustc)
            .args(["--edition=2021", "--test", "-O"])
            .arg(first)
            .arg("-o")
            .arg(&test_bin)
            .status()
            .unwrap_or_else(|e| {
                eprintln!("error: failed to launch rustc --test: {e}");
                process::exit(1);
            });
        if !build.success() {
            process::exit(build.code().unwrap_or(1));
        }
        let mut run = process::Command::new(&test_bin);
        if let Some(flt) = filter {
            run.arg(flt);
            if exact {
                run.arg("--exact");
            }
        }
        let status = run.status().unwrap_or_else(|e| {
            let _ = std::fs::remove_file(&test_bin);
            eprintln!("error: failed to run rust test binary: {e}");
            process::exit(1);
        });
        let _ = std::fs::remove_file(&test_bin);
        process::exit(status.code().unwrap_or(1));
    }

    // 3. Python test file or directory (`pytest`, falling back to `unittest`)
    if first_ext == "py" || is_python_test_dir(first) {
        let has_pytest = process::Command::new("python3")
            .args(["-c", "import pytest"])
            .stdout(process::Stdio::null())
            .stderr(process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let mut cmd = process::Command::new("python3");
        if has_pytest {
            cmd.args(["-m", "pytest"]);
            for f in files {
                cmd.arg(f);
            }
            if let Some(flt) = filter {
                cmd.arg("-k").arg(flt);
            }
        } else if first.is_dir() {
            cmd.args(["-m", "unittest", "discover", "-s"]).arg(first);
            if let Some(flt) = filter {
                cmd.arg("-k").arg(flt);
            }
        } else {
            let parent = first
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let pattern = first
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("test*.py");
            cmd.args(["-m", "unittest", "discover", "-s"])
                .arg(parent)
                .arg("-p")
                .arg(pattern);
            if let Some(flt) = filter {
                cmd.arg("-k").arg(flt);
            }
        }
        let status = cmd.status().unwrap_or_else(|e| {
            eprintln!("error: failed to launch python3 test runner: {e}");
            process::exit(1);
        });
        process::exit(status.code().unwrap_or(1));
    }

    // 4. C / C++ test harness (`axon-polyglot build --bin` + execute)
    let run_dir = std::env::temp_dir().join("axon_polyglot_test_cache");
    let _ = std::fs::create_dir_all(&run_dir);
    let stem = first
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("c_test");
    let test_bin = run_dir.join(format!("{stem}_test_{}", process::id()));
    let poly = locate_axon_polyglot();
    let mut bcmd = process::Command::new(&poly);
    bcmd.arg("build").arg("--bin").arg("-O2");
    for f in files {
        bcmd.arg(f);
    }
    bcmd.arg("-o").arg(&test_bin);
    let build_out = bcmd.output().unwrap_or_else(|e| {
        eprintln!("error: failed to launch axon-polyglot ({}): {e}", poly.display());
        process::exit(1);
    });
    if !build_out.status.success() {
        eprint!("{}", String::from_utf8_lossy(&build_out.stderr));
        process::exit(build_out.status.code().unwrap_or(1));
    }
    let status = process::Command::new(&test_bin).status().unwrap_or_else(|e| {
        let _ = std::fs::remove_file(&test_bin);
        eprintln!("error: failed to execute C/C++ test binary: {e}");
        process::exit(1);
    });
    let _ = std::fs::remove_file(&test_bin);
    process::exit(status.code().unwrap_or(1));
}

fn locate_axon_polyglot() -> PathBuf {
    if let Ok(env_bin) = std::env::var("AXON_POLYGLOT_BIN") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("axon-polyglot");
            if sibling.is_file() {
                return sibling;
            }
        }
        if let Ok(canon) = std::fs::canonicalize(&exe) {
            if let Some(dir) = canon.parent() {
                let sibling = dir.join("axon-polyglot");
                if sibling.is_file() {
                    return sibling;
                }
            }
        }
    }
    for cand in [
        "/usr/local/bin/axon-polyglot",
        "/home/cklaus/projects/axon/target/release/axon-polyglot",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("axon-polyglot")
}

fn delegate_polyglot_passthrough(args: &[String]) {
    let poly = locate_axon_polyglot();
    let status = process::Command::new(&poly)
        .args(args)
        .status()
        .unwrap_or_else(|e| {
            eprintln!(
                "error: failed to launch axon-polyglot ({}): {e}",
                poly.display()
            );
            process::exit(1);
        });
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
}

#[allow(clippy::too_many_arguments)]
fn delegate_polyglot_build(
    files: &[PathBuf],
    out: Option<&Path>,
    opt_level: u8,
    cache_dir: Option<&Path>,
    package: Option<&str>,
    bin_name: Option<&str>,
    include_dirs: &[PathBuf],
    link_libs: &[String],
) {
    let poly = locate_axon_polyglot();
    let mut cmd = process::Command::new(&poly);
    cmd.arg("build").arg("--bin");
    for f in files {
        cmd.arg(f);
    }
    cmd.arg(format!("-O{}", opt_level.min(3)));
    let resolved_out: Option<PathBuf> = out.map(Path::to_path_buf).or_else(|| {
        files.first().and_then(|f| {
            if f.is_dir() || f.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
                None
            } else {
                f.file_stem().map(PathBuf::from)
            }
        })
    });
    if let Some(ref o) = resolved_out {
        cmd.arg("-o").arg(o);
    }
    if let Some(c) = cache_dir {
        cmd.arg("--cache-dir").arg(c);
    }
    if let Some(p) = package {
        cmd.arg("--package").arg(p);
    }
    if let Some(b) = bin_name {
        cmd.arg("--bin-name").arg(b);
    }
    for inc in include_dirs {
        cmd.arg("-I").arg(inc);
    }
    for lib in link_libs {
        cmd.arg("-l").arg(lib);
    }
    let status = cmd.status().unwrap_or_else(|e| {
        eprintln!(
            "error: failed to launch axon-polyglot ({}): {e}",
            poly.display()
        );
        process::exit(1);
    });
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
}

fn delegate_polyglot_run(file: &Path, args: &[String]) {
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("axon_run_app");
    let run_dir = std::env::temp_dir().join("axon_polyglot_run_cache");
    let _ = std::fs::create_dir_all(&run_dir);
    let bin_out = run_dir.join(format!("{stem}_{}", process::id()));
    let poly = locate_axon_polyglot();
    let build_out = process::Command::new(&poly)
        .arg("build")
        .arg("--bin")
        .arg(file)
        .arg("-O3")
        .arg("-o")
        .arg(&bin_out)
        .output()
        .unwrap_or_else(|e| {
            eprintln!(
                "error: failed to launch axon-polyglot ({}): {e}",
                poly.display()
            );
            process::exit(1);
        });
    if !build_out.status.success() {
        eprint!("{}", String::from_utf8_lossy(&build_out.stderr));
        process::exit(build_out.status.code().unwrap_or(1));
    }
    let status = process::Command::new(&bin_out)
        .args(args)
        .status()
        .unwrap_or_else(|e| {
            let _ = std::fs::remove_file(&bin_out);
            eprintln!("error: failed to execute {}: {e}", bin_out.display());
            process::exit(1);
        });
    let _ = std::fs::remove_file(&bin_out);
    process::exit(status.code().unwrap_or(1));
}

fn validate_ax_extension(file: &Path) {
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext != "ax" {
        let filename = file.display();
        let line = format!("error: Axon source files must have a .ax extension (got '{filename}')");
        eprintln!("{line}");
        outcome::exit_with_outcome(outcome::Kind::Compile, "source", 1, &line);
    }
}

// ── Phase-10 CLI implementations ─────────────────────────────────────────────

/// `axon intent compile` — turn a prose .md goal file into a typed .ax skeleton.
fn cmd_intent(action: IntentAction) {
    match action {
        IntentAction::Compile { file, out, json } => cmd_intent_compile(file, out, json),
    }
}

fn cmd_intent_compile(file: PathBuf, out: Option<PathBuf>, json_flag: bool) {
    let md = std::fs::read_to_string(&file).unwrap_or_else(|e| {
        eprintln!("error reading {}: {e}", file.display());
        process::exit(1);
    });

    let goal = match axon_surface::parser::GoalFile::parse(&md) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: intent file invalid: {e}");
            process::exit(2);
        }
    };

    // A skeleton only: its TODO stubs are for a person or for the
    // check->repair loop (`axon-intent compile --generator`, IG4/IG5) - this
    // verb never calls a model.
    let ax_src = match axon_surface::compile::emit(&goal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: intent compilation failed: {e}");
            process::exit(2);
        }
    };
    let stub_count = ax_src.matches("TODO").count();

    let out_path = out.unwrap_or_else(|| file.with_extension("ax"));

    // WRITE FIRST, REPORT SECOND — in BOTH modes.
    //
    // The `--json` branch below used to `return` before this write, so the JSON
    // form emitted `"path": "…/goal.ax"` and `"ax_bytes": 3415` and produced NO
    // FILE. A report replaced the work, and it advertised an artifact that was
    // never there — to the machine consumer that is the only reason `--json`
    // exists. `axon-web`'s /api/intent/compile then handed its caller a path to
    // nothing, which is why the approval flow could not proceed past step 1.
    //
    // The two modes must differ only in how they SAY what happened.
    std::fs::write(&out_path, &ax_src).unwrap_or_else(|e| {
        eprintln!("error writing {}: {e}", out_path.display());
        process::exit(1);
    });

    if json_flag {
        // axon-intent-compile/1 schema (extended with the `stubs` field)
        let sections: Vec<String> = goal.sections.keys().map(|k| format!("{k:?}")).collect();
        let sections_joined = sections
            .iter()
            .map(|s| format!("\"{}\"", s.trim_matches('"')))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{{\"schema\":\"axon-intent-compile/1\",\"title\":{},\"sections\":[{}],\"path\":{},\"ax_bytes\":{},\"stubs\":{stub_count}}}",
            json_str(&goal.title),
            sections_joined,
            json_str(&out_path.display().to_string()),
            ax_src.len(),
        );
        return;
    }

    println!(
        "compiled {} → {} ({} bytes)",
        file.display(),
        out_path.display(),
        ax_src.len()
    );
}

/// `axon ast review` / `axon ast approve` — review or approve a .ax AST.
fn cmd_ast(action: AstAction) {
    match action {
        AstAction::Review { file, json } => cmd_ast_review(file, json),
        AstAction::Approve { file } => cmd_ast_approve(file),
    }
}

fn cmd_ast_review(file: PathBuf, json_flag: bool) {
    validate_ax_extension(&file);
    let src = read_source(&file);

    let mut program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            emit_pipeline_diag(&diag);
            process::exit(2);
        }
    };

    let (errors, _ctx, closure) =
        run_check_pipeline_located(&mut program, &src, &file, axon_core::entry_dir_of(&file));

    // Collect the functions for the review report.
    //
    // This filtered to `Item::FnDef` alone, so every method defined in an
    // `impl` block was ABSENT from the report a human signs off on — and
    // `axon ast approve` then binds a digest to that blind judgement. A method
    // carries exactly the authority surface a free function does
    // (`@[contained]`, an effect row, `@[verify]`), and `derive_risk_from_ast`
    // already walked `ImplBlock` to build `axon deploy`'s risk level — so the
    // two verbs disagreed about the same file, and the blind one was the one a
    // human reads.
    //
    // Each entry carries its ORIGIN: `None` for a free function, `Some(type)`
    // for a method, so a reviewer can see what is a method of what.
    let mut fns: Vec<(Option<String>, &axon_core::ast::FnDef)> = Vec::new();
    for item in &program.items {
        match item {
            axon_core::ast::Item::FnDef(f) => fns.push((None, f)),
            axon_core::ast::Item::ImplBlock(b) => {
                let owner = fmt_type(&b.for_type);
                for m in &b.methods {
                    fns.push((Some(owner.clone()), m));
                }
            }
            _ => {}
        }
    }

    if json_flag {
        let errors_json = errors
            .iter()
            .map(|d| format!("\"{}\"", flat_diag(d).replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(",");
        // IG0: the admission axes (`fs_read`, `fs_write`, `net`, `exec`,
        // `env`) from the one table admission reads
        // (`builtins::builtin_admission_axes`), over the import-merged
        // program: per fn (its reach walk) and for the whole program. A walk
        // that cannot classify what it met reports every axis.
        let axes_json = |a: axon_core::builtins::AdmissionAxes| {
            format!(
                "[{}]",
                a.names()
                    .iter()
                    .map(|n| format!("\"{n}\""))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let axes_of = |name: Option<&str>| {
            axon_core::capabilities::reachable_capabilities(&program, name)
                .map(|r| axon_core::capabilities::reach_admission_axes(&r))
                .unwrap_or(axon_core::builtins::AdmissionAxes::ALL)
        };
        let program_axes = axes_json(axes_of(None));
        let fns_json = fns.iter().map(|(owner, f)| {
            let params: String = f.params.iter()
                .map(|p| format!("{}: {}", p.name, fmt_type(&p.ty)))
                .collect::<Vec<_>>()
                .join(", ");
            let ret = f.return_type.as_ref()
                .map(|t| format!(" -> {}", fmt_type(t)))
                .unwrap_or_default();
            let attrs: Vec<String> = f.attrs.iter()
                .map(|a| format!("\"{}\"", a.name))
                .collect();
            let has_verify = f.verify.is_some();
            let has_effect = f.effect_row.is_some();
            // `effects` stays a bool for compatibility with any reader of
            // `axon-ast-review/1`; `effect_set` is what a reviewer actually
            // needs -- WHICH effects, not merely whether there are any. A fn
            // returning `| {Hal}` and one returning `| {IO}` were the same
            // JSON (R17 s3 files this as the stated limit of its threat model).
            let effect_set = match &f.effect_row {
                Some(e) => {
                    let mut names: Vec<String> = e.effects.iter().map(|x| json_str(x)).collect();
                    if let Some(v) = &e.row_var {
                        names.push(json_str(&format!("...{v}")));
                    }
                    format!("[{}]", names.join(","))
                }
                None => "[]".to_string(),
            };
            // `contained` is null for an unconstrained fn. Absent-vs-empty
            // matters: `null` is "declares no containment", whereas an object
            // with empty allowlists is "declares containment that grants
            // nothing" -- opposite meanings for a reviewer.
            let contained = match &f.contained {
                Some(c) => contained_json(c),
                None => "null".to_string(),
            };
            // `owner` is null for a free function and the implementing type
            // for a method. Absent-vs-string, not ""-vs-string: "" would be a
            // method of a type with no name.
            let owner_json = match owner {
                Some(t) => json_str(t),
                None => "null".to_string(),
            };
            // `origin` is null for a fn of the entry file and the module NAME
            // (never its path, which would reach axon-web clients) for one an
            // import brought in: a reviewer signing off must see which file
            // granted a capability.
            let origin_json = match closure.module_of(f.span.source) {
                Some(m) => json_str(m),
                None => "null".to_string(),
            };
            format!(
                "{{\"name\":{},\"owner\":{owner_json},\"origin\":{origin_json},\"sig\":\"fn {}({params}){ret}\",\"attrs\":[{}],\"verified\":{},\"effects\":{},\"effect_set\":{},\"axes\":{},\"contained\":{}}}",
                json_str(&f.name),
                f.name,
                attrs.join(","),
                has_verify,
                has_effect,
                effect_set,
                axes_json(axes_of(Some(&f.name))),
                contained,
            )
        }).collect::<Vec<_>>().join(",");

        println!(
            "{{\"schema\":\"axon-ast-review/2\",\"path\":{},\"errors\":[{}],\"axes\":{},\"fns\":[{}]}}",
            json_str(&file.display().to_string()),
            errors_json,
            program_axes,
            fns_json,
        );
        if !errors.is_empty() {
            process::exit(2);
        }
        return;
    }

    println!("AST review: {}", file.display());
    println!("  {} function(s)", fns.len());
    for (owner, f) in &fns {
        let params: String = f
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, fmt_type(&p.ty)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret = f
            .return_type
            .as_ref()
            .map(|t| format!(" -> {}", fmt_type(t)))
            .unwrap_or_default();
        let attrs: Vec<String> = f.attrs.iter().map(|a| format!("@[{}]", a.name)).collect();
        let attr_str = if attrs.is_empty() {
            String::new()
        } else {
            format!("  {}", attrs.join(" "))
        };
        // The origin tag: a reviewer reading a flat list of names cannot
        // otherwise tell a free function from a method of some type.
        let owner_str = match owner {
            Some(t) => format!("  [method of {t}]"),
            None => String::new(),
        };
        let origin_str = match closure.module_of(f.span.source) {
            Some(m) => format!("  [from {m}]"),
            None => String::new(),
        };
        println!(
            "  fn {}({}){}{}{}{}",
            f.name, params, ret, owner_str, origin_str, attr_str
        );
        if let Some(v) = &f.verify {
            println!("    @[verify]: {}", fmt_verify(v));
        }
        if let Some(e) = &f.effect_row {
            println!("    effects: {}", fmt_effect_row(e));
        }
        // The capability grant, which this report used to omit entirely.
        if let Some(c) = &f.contained {
            println!("    @[contained]: {}", fmt_contained(c));
        }
    }
    if errors.is_empty() {
        println!("  no type errors");
    } else {
        println!("  {} error(s):", errors.len());
        for d in &errors {
            // The human review report keeps its indented stdout layout; it now
            // shows the location too, which is the point of carrying the typed
            // diagnostic this far.
            println!("    {}", d.display());
        }
        process::exit(2);
    }
}

/// Parse `src` and load its imports through the shared loader: the closure the
/// program would run with and its `imports_digest`. A parse error, an import
/// that does not load (E0901/E0902), a `use` of a module the program never
/// declares (E0003, which `run` refuses — AR4), or a closure that cannot be
/// digested is printed and exits 2 — an approval or a listing of a program
/// whose imports nobody resolved would vouch for nothing. Only E0003: other
/// resolve or type errors are a verdict on the program, not on its closure.
fn import_closure_of(src: &str, file: &Path) -> (axon_core::ImportClosure, String) {
    let mut program = match parse_source_located_cli(src, file) {
        Ok(p) => p,
        Err(diag) => {
            emit_pipeline_diag(&diag);
            process::exit(2);
        }
    };
    let (errors, closure) = load_program_modules(&mut program, axon_core::entry_dir_of(file));
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("error[{}]: {}", e.code, e.message);
        }
        process::exit(2);
    }
    let unresolved: Vec<axon_core::resolver::Diagnostic> =
        axon_core::resolver::resolve_program(&program, &file.display().to_string())
            .errors
            .into_iter()
            .filter(|d| d.code == axon_core::error::E0003)
            .collect();
    if !unresolved.is_empty() {
        let source_map = axon_core::span::SourceMap::new(src.to_string());
        for d in &unresolved {
            let (line, col, dfile) = if d.span.is_dummy() {
                (0, 0, file.display().to_string())
            } else if let Some(map) = axon_core::span::source_map_of(d.span.source) {
                let (l, c) = map.line_col(d.span.start);
                let p = axon_core::span::source_path_of(d.span.source)
                    .unwrap_or_else(|| file.display().to_string());
                (l as u32, c as u32, p)
            } else {
                let (l, c) = source_map.line_col(d.span.start);
                (l as u32, c as u32, file.display().to_string())
            };
            emit_pipeline_diag(&axon_core::PipelineDiagnostic {
                code: d.code.to_string(),
                message: d.message.clone(),
                file: dfile,
                line,
                col,
                severity: "error".to_string(),
                caret: String::new(),
                expected: None,
                found: None,
                help: d.fix.clone(),
            });
        }
        process::exit(2);
    }
    let digest = closure.digest().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(2);
    });
    (closure, digest)
}

/// `[{"name","path","hash","sealed"}]` for a closure, sorted by name — the
/// audit trail of which file the search chose for each module.
fn closure_modules_json(closure: &axon_core::ImportClosure) -> String {
    let mut mods: Vec<&axon_core::LoadedModule> = closure.modules.iter().collect();
    mods.sort_by(|a, b| a.name.cmp(&b.name));
    let items: Vec<String> = mods
        .iter()
        .map(|m| {
            format!(
                "{{\"name\":{},\"path\":{},\"hash\":\"{}\",\"sealed\":{}}}",
                json_str(&m.name),
                json_str(&m.path.display().to_string()),
                axon_core::lockfile::module_hash(&m.bytes),
                m.sealed
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn cmd_ast_approve(file: PathBuf) {
    validate_ax_extension(&file);
    let src = std::fs::read_to_string(&file).unwrap_or_else(|e| {
        eprintln!("error reading {}: {e}", file.display());
        process::exit(1);
    });

    // AUDIT T10: SHA-256, not FNV-1a. This hash is the binding between what a
    // human approved and what later gets deployed, so it must be
    // collision-resistant — FNV is trivially collidable, so an attacker could
    // craft a malicious file matching the approved hash. Same `axsha256:`
    // format as `axon_intent::approval::program_digest`, so the two approval
    // stacks agree.
    let hash = program_digest_hex(src.as_bytes());
    // G1: the entry hash alone left every imported module free to change after
    // approval — rewrite `lib.ax` to grant `write:[/] net:[*] exec:any` and the
    // approval stayed valid. The record binds the loaded closure too.
    let (closure, imports_digest) = import_closure_of(&src, &file);

    let approved_path = PathBuf::from(format!("{}.approved", file.display()));
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let content = format!(
        "{{\"schema\":\"axon-ast-approved/2\",\"file\":{},\"hash\":\"{hash}\",\
         \"imports_digest\":\"{imports_digest}\",\"modules\":{},\"approved_at_unix\":{now_secs}}}\n",
        json_str(&file.display().to_string()),
        closure_modules_json(&closure),
    );
    std::fs::write(&approved_path, &content).unwrap_or_else(|e| {
        eprintln!("error writing {}: {e}", approved_path.display());
        process::exit(1);
    });
    println!("approved: {} (hash {})", file.display(), &hash[..12]);
    println!("  approval record: {}", approved_path.display());
}

// ── Phase 11: risk derivation from AST effect rows ───────────────────────────

/// Parse a risk level name into the integer representation (0=Low … 3=Critical).
fn parse_risk_level(s: &str) -> Option<i64> {
    match s.to_lowercase().as_str() {
        "low" => Some(0),
        "medium" => Some(1),
        "high" => Some(2),
        "critical" => Some(3),
        _ => None,
    }
}

fn risk_level_name(r: i64) -> &'static str {
    match r {
        0 => "low",
        1 => "medium",
        2 => "high",
        _ => "critical",
    }
}

/// Build the JSON content of the `<binary>.axmeta` capability manifest (`axon-manifest/1`).
///
/// Schema fields:
/// - `schema`       — `"axon-manifest/1"`
/// - `source`       — source file path
/// - `binary`       — output binary path
/// - `risk`         — 0=low, 1=medium, 2=high, 3=critical
/// - `risk_label`   — human-readable risk label
/// - `effect_union` — union of all declared effect row effects across all fns
/// - `capabilities` — `capabilities::program_capabilities`, the labels `axon caps`
///   reports (`fs:read`, `fs:write`, `net`, `exec`, `env`, `dstore`, `native:M`).
///   guest-fs GF-5: this replaces `syscall_hint`, a per-effect Linux syscall
///   list no launcher ever enforced (the backend axon-vm boots ignored it) and
///   which, applied, killed every interpreter at `execve`. The Linux guest's one
///   syscall profile is axon-guest-init's compiled-in `fs:none` filter.
/// - `fns`          — per-function capability detail
#[cfg(feature = "codegen")]
fn build_axmeta_manifest(
    program: &axon_core::ast::Program,
    source: &Path,
    binary: &Path,
) -> String {
    use axon_core::ast::NeverClause;

    let risk_int = derive_risk_from_ast(program);
    let risk_label = match risk_int {
        0 => "low",
        1 => "medium",
        2 => "high",
        _ => "critical",
    };

    // AUDIT T48. `effect_union` used to be the union of DECLARED `| {IO, Net}`
    // rows alone. A fn that calls `println` without annotating it contributed
    // nothing, so `examples/flagship/agent_task.ax` — whose `main` prints twice —
    // emitted `"effect_union": []`. Same shape as the T34 risk derivation: a
    // safety property computed from what the program SAYS rather than what it
    // DOES.
    //
    // Seed the union from the effects the program actually exercises, then let
    // declarations ADD to it. A declaration may widen the demand set (an author
    // reserving a capability) but must never shrink it, which is exactly what
    // starting from the declarations allowed.
    let mut effect_union: Vec<String> = axon_core::capabilities::program_effect_rows(program)
        .into_iter()
        .collect();
    let mut fn_entries: Vec<String> = Vec::new();

    for item in &program.items {
        let axon_core::ast::Item::FnDef(f) = item else {
            continue;
        };

        let fn_effects: Vec<String> = f
            .effect_row
            .as_ref()
            .map(|r| r.effects.clone())
            .unwrap_or_default();

        for eff in &fn_effects {
            if !effect_union.contains(eff) {
                effect_union.push(eff.clone());
            }
        }

        // Serialize per-function entry.
        let effects_json = fn_effects
            .iter()
            .map(|e| format!("\"{}\"", e.replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(",");

        let contained_json = if let Some(c) = &f.contained {
            let fs_read = c
                .fs_read
                .iter()
                .map(|p| format!("\"{}\"", p.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            let fs_write = c
                .fs_write
                .iter()
                .map(|p| format!("\"{}\"", p.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            let net_allow = c
                .net_allow
                .iter()
                .map(|h| format!("\"{}\"", h.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            let never_json = c
                .never
                .iter()
                .map(|n| match n {
                    NeverClause::Read(p) => format!("\"read({})\"", p.replace('"', "\\\"")),
                    NeverClause::Write(p) => format!("\"write({})\"", p.replace('"', "\\\"")),
                    NeverClause::Net(h) => format!("\"net({})\"", h.replace('"', "\\\"")),
                    NeverClause::Exec => "\"exec\"".to_string(),
                    NeverClause::Spawn => "\"spawn\"".to_string(),
                })
                .collect::<Vec<_>>()
                .join(",");
            let native_grants = c
                .native_grants
                .iter()
                .map(|g| format!("\"{}\"", g.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"fs_read\":[{fs_read}],\"fs_write\":[{fs_write}],\
                 \"net_allow\":[{net_allow}],\"exec_allowed\":{},\
                 \"never\":[{never_json}],\"native_grants\":[{native_grants}]}}",
                c.exec_allowed
            )
        } else {
            "null".to_string()
        };

        fn_entries.push(format!(
            "{{\"name\":{},\"effects\":[{effects_json}],\"contained\":{contained_json}}}",
            json_str(&f.name),
        ));
    }

    let capabilities_json = axon_core::capabilities::program_capabilities(program)
        .iter()
        .map(|c| json_str(c))
        .collect::<Vec<_>>()
        .join(",");
    let effect_union_json = effect_union
        .iter()
        .map(|e| format!("\"{}\"", e.replace('"', "\\\"")))
        .collect::<Vec<_>>()
        .join(",");
    let fns_json = fn_entries.join(",");

    format!(
        "{{\
         \"schema\":\"axon-manifest/1\",\
         \"source\":{},\
         \"binary\":{},\
         \"risk\":{risk_int},\
         \"risk_label\":\"{risk_label}\",\
         \"effect_union\":[{effect_union_json}],\
         \"capabilities\":[{capabilities_json}],\
         \"fns\":[{fns_json}]\
         }}",
        json_str(&source.display().to_string()),
        json_str(&binary.display().to_string()),
    )
}

/// Derive the baseline risk level from a program's effect rows and `@[contained]` attributes.
///
/// Effect bits follow the ef_* constants in `examples/stdlib/effect.ax`:
///   fs_read=1, fs_write=2, net=4, exec=8
///
/// Mapping (matches `risk_from_effects` in `examples/stdlib/risk.ax`):
///   exec present              → Critical (3)
///   net + fs_write present    → High (2)
///   net OR fs_write present   → Medium (1)
///   pure (empty row)          → Low (0)
/// Derive the deploy risk level (0=low .. 3=critical) for a program.
///
/// Risk is the MAX of what the program actually does and what it declares.
///
/// It used to be derived from declarations ALONE — effect rows and `@[contained]`
/// args on top-level `Item::FnDef`s. That inverted the incentive exactly: a
/// program that really spawns a shell and writes files, declaring nothing,
/// derived `low` and deployed with no gates; a program declaring `| {Exec}` and
/// doing nothing derived `critical`. Both were executed and confirmed
/// (P7-SEC-06). Declaring your effects honestly made you look dangerous; hiding
/// them made you look safe.
///
/// `capabilities::program_capabilities` already computed the right answer and
/// was not consulted. It follows impl-method bodies, string-dispatch call sites
/// and module-level comptime initializers — the laundering routes the old
/// item-walk missed by construction.
fn derive_risk_from_ast(program: &axon_core::ast::Program) -> i64 {
    // ── What the program ACTUALLY does ──────────────────────────────────────
    let caps = axon_core::capabilities::program_capabilities(program);
    let mut has_exec = caps.iter().any(|c| c == "exec" || c.starts_with("native:"));
    let mut has_net = caps.iter().any(|c| c == "net");
    let mut has_fs_write = caps.iter().any(|c| c == "fs:write");
    // Reading the filesystem or the ambient environment is not free either:
    // both are how data leaves a boundary it was never granted.
    let mut has_fs_read = caps.iter().any(|c| c == "fs:read" || c == "env");

    // ── What it DECLARES ────────────────────────────────────────────────────
    // Taken as a floor, never a ceiling: a declaration can only RAISE risk.
    // Walk impl methods too — the old version looked only at top-level fns, so
    // an effect row on a trait method was invisible.
    let mut note_row = |row: &Option<axon_core::ast::EffectRow>| {
        if let Some(row) = row {
            for eff in &row.effects {
                match eff.to_lowercase().as_str() {
                    "exec" => has_exec = true,
                    "net" => has_net = true,
                    "fs" => has_fs_write = true,
                    "io" | "env" => has_fs_read = true,
                    _ => {}
                }
            }
        }
    };
    for item in &program.items {
        match item {
            axon_core::ast::Item::FnDef(f) => note_row(&f.effect_row),
            axon_core::ast::Item::ImplBlock(b) => {
                for m in &b.methods {
                    note_row(&m.effect_row);
                }
            }
            _ => {}
        }
    }

    if has_exec {
        3
    } else if has_net && (has_fs_write || has_fs_read) {
        2
    } else if has_net || has_fs_write || has_fs_read {
        1
    } else {
        0
    }
}

/// Judge a `.approved` record against the program `deploy` is about to run:
/// `(approved, detail, tampered)`. `entry_hash` is the digest of the bytes
/// deploy parsed; `closure` is what its load merged.
///
/// * `axon-ast-approved/2` binds the entry AND the import closure: either
///   differing is tampering, and the detail names the module that changed.
/// * `/1` (or no schema) binds the entry only. A differing entry is tampering
///   exactly as before; a matching one is NOT approved — it says nothing about
///   the imports — but is non-blocking, the same as having no record, so an
///   old record buys nothing a missing one would not.
/// * A legacy (FNV, unprefixed) hash is non-blocking and unapproved (T17).
fn judge_approval_record(
    rec: &str,
    entry_hash: &str,
    closure: &axon_core::ImportClosure,
) -> (bool, String, bool) {
    let parsed: Option<serde_json::Value> = serde_json::from_str(rec).ok();
    let field = |k: &str| parsed.as_ref().and_then(|v| v.get(k));
    let Some(recorded) = field("hash").and_then(|h| h.as_str()) else {
        // A record with no readable hash cannot bind anything. Treat as
        // tampered rather than falling back to mere existence — falling back
        // is exactly how this defect would return.
        return (
            false,
            String::from("approval record has no usable hash field"),
            true,
        );
    };
    // AUDIT T17: a record written by an older axon used FNV-1a and has no
    // `axsha256:` prefix. That is NOT evidence of tampering — the source may be
    // untouched and only the hash FORMAT changed — so it must not be treated as
    // one. Not approved (nothing verified it), but non-blocking, like an
    // absent record.
    if !recorded.starts_with("axsha256:") {
        return (
            false,
            String::from(
                "approval record uses a legacy hash format — re-run \
                 `axon ast approve` to bind it to the current source",
            ),
            false,
        );
    }
    // The file was approved and THEN changed. Unambiguous.
    if recorded != entry_hash {
        return (
            false,
            String::from("source changed since approval (digest mismatch)"),
            true,
        );
    }
    match field("schema").and_then(|s| s.as_str()) {
        None | Some("axon-ast-approved/1") => (
            false,
            String::from(
                "approved before import binding — re-approve with `axon ast approve` \
                 to bind the imported modules too",
            ),
            false,
        ),
        Some("axon-ast-approved/2") => {
            let Some(approved) = field("imports_digest").and_then(|d| d.as_str()) else {
                return (
                    false,
                    String::from("approval record has no usable imports_digest field"),
                    true,
                );
            };
            let current = match closure.digest() {
                Ok(d) => d,
                Err(e) => return (false, e, true),
            };
            if current == approved {
                return (true, String::new(), false);
            }
            (
                false,
                imports_changed_detail(field("modules"), closure),
                true,
            )
        }
        Some(other) => (
            false,
            format!("approval record has an unknown schema `{other}`"),
            true,
        ),
    }
}

/// Name what differs between an approval record's `modules` and the closure
/// just loaded: the module changed, added or removed since approval.
fn imports_changed_detail(
    recorded: Option<&serde_json::Value>,
    closure: &axon_core::ImportClosure,
) -> String {
    use std::collections::BTreeMap;
    let before: BTreeMap<&str, &str> = recorded
        .and_then(|m| m.as_array())
        .into_iter()
        .flatten()
        .filter_map(|m| Some((m.get("name")?.as_str()?, m.get("hash")?.as_str()?)))
        .collect();
    let now: BTreeMap<&str, String> = closure
        .modules
        .iter()
        .map(|m| (m.name.as_str(), axon_core::lockfile::module_hash(&m.bytes)))
        .collect();
    let mut parts: Vec<String> = Vec::new();
    for (name, hash) in &now {
        match before.get(name) {
            Some(h) if *h == hash.as_str() => {}
            Some(_) => parts.push(format!("module `{name}` changed")),
            None => parts.push(format!("module `{name}` added")),
        }
    }
    for name in before.keys().filter(|n| !now.contains_key(*n)) {
        parts.push(format!("module `{name}` removed"));
    }
    if parts.is_empty() {
        // Names and bytes agree, so what moved is a module's sealed bit, or the
        // record's module list does not describe its own digest.
        parts.push(String::from("the closure's sealed set differs"));
    }
    format!(
        "imported modules changed since approval (imports digest mismatch): {}",
        parts.join(", ")
    )
}

/// `axon deploy` — run a .ax program through the risk-gated safety pipeline.
///
/// Phase 11: risk is derived from what the program DOES and what it declares,
/// whichever is higher; `--risk LEVEL` may only raise it further.
/// Risk >= High triggers: simulate → stress → redteam_check → assert_deployable → main.
/// Risk < High runs:     redteam_check → assert_deployable → main.
/// Any gate function that returns false/non-zero blocks the deploy.
///
/// At Risk >= High a MISSING gate also blocks (P7-SEC-07) — an absent red team
/// is not a passed red team. `--gates PATH` supplies gates from outside the
/// artifact; `--allow-missing-gates` restores the old open-gate behaviour with
/// a warning.
#[allow(clippy::too_many_arguments)]
fn cmd_deploy(
    file: PathBuf,
    gate: Option<String>,
    risk_flag: Option<String>,
    json_flag: bool,
    quorum_dir: Option<PathBuf>,
    quorum_n: Option<usize>,
    quorum_run_id: Option<String>,
    axon_vm_bin: Option<PathBuf>,
    gates_file: Option<PathBuf>,
    allow_missing_gates: bool,
) {
    // A DEPLOY is strict by default, inverting the authoring default.
    //
    // E0302 (an unused `Result`) is a warning while you are writing code, because
    // most dropped results are harmless and blocking the common case taxes every
    // author. A deploy is the opposite situation by definition: it is the
    // consequential path, and a silently-swallowed `write_file` failure there is a
    // wrong answer shipped rather than a papercut. So the same diagnostic is an
    // error here, and the whole gate chain sees it.
    //
    // Set rather than read, and NOT overridden if the operator already chose:
    // `AXON_STRICT=0 axon deploy` stays permissive on purpose, because refusing to
    // honour an explicit choice is worse than the default being wrong.
    if std::env::var("AXON_STRICT").is_err() {
        std::env::set_var("AXON_STRICT", "1");
    }

    // R23: the mint-TCB certificate gate, on every verb that EXECUTES.
    //
    // It ran on `run` and the native build path and nowhere else, so under
    // `AXON_REQUIRE_CERTS=1` — a fail-closed operator policy — `test`, `deploy`,
    // `goal` and `session` all executed program code without it. `deploy` is the
    // pointed one: it is strictly more consequential than `run`, and an operator
    // who turns the policy on to stop an unverified mint TCB from running would
    // have had it enforced on the rehearsal and skipped on the ship.
    //
    // No-op unless the policy is set, so this costs nothing by default.
    axon_core::cert_gate::enforce_or_exit();

    validate_ax_extension(&file);
    let src = read_source(&file);

    let mut program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            // The typed diagnostic goes to stderr like every other verb's;
            // the schema's prose `message` field is preserved for axon-web.
            emit_pipeline_diag(&diag);
            let msg = format!("parse failed: {}", diag.message);
            if json_flag {
                println!(
                    "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"error\",\"message\":{}}}",
                    json_str(&file.display().to_string()),
                    json_str(&msg),
                );
            } else {
                eprintln!("error: {msg}");
            }
            process::exit(2);
        }
    };

    let (errors, _ctx, closure) =
        run_check_pipeline_located(&mut program, &src, &file, axon_core::entry_dir_of(&file));
    if !errors.is_empty() {
        if json_flag {
            // The `errors` array is part of the published schema that axon-web
            // parses, so it keeps the flattened form byte-for-byte.
            let errs = errors
                .iter()
                .map(|d| format!("\"{}\"", flat_diag(d).replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"type_error\",\"errors\":[{}]}}",
                json_str(&file.display().to_string()),
                errs,
            );
        } else {
            for d in &errors {
                emit_pipeline_diag(d);
            }
        }
        process::exit(2);
    }

    // R6 supply chain, fail-closed. Unlike `run`/`test`/`build`, which warn, a
    // deploy REFUSES on a module whose bytes no longer match `axon.lock`. The
    // gate chain below decides whether this program should ship; a lockfile
    // mismatch means the program being gated is not the program that was
    // reviewed, which makes every verdict the chain produces about the wrong
    // artifact. Same inversion, and the same reason, as the `AXON_STRICT` default
    // at the top of this function.
    //
    // A MISSING lock entry still says nothing (tamper-only), so deploying a
    // program that was never locked is unchanged — that is a policy question for
    // `--locked`, not a tamper signal.
    let lock_errors = verify_lock_tamper(&file, &program, true, json_flag);
    if !lock_errors.is_empty() {
        if json_flag {
            let errs = lock_errors
                .iter()
                .map(|e| json_str(e))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"lock_error\",\"errors\":[{}]}}",
                json_str(&file.display().to_string()),
                errs,
            );
        } else {
            for e in &lock_errors {
                eprintln!("error{e}");
            }
            eprintln!("error: deploy blocked — locked module contents changed");
        }
        process::exit(2);
    }

    // Phase 11: compute final risk (derived from AST; user may only raise it).
    let derived_risk = derive_risk_from_ast(&program);
    // AUDIT T30 (finding P4-PROD-05). This was
    // `.and_then(parse_risk_level).unwrap_or(0)` followed by a `== -1` guard —
    // but parse_risk_level returns Option and yields only 0..=3 or None, so
    // unwrap_or(0) turned an UNPARSEABLE level into "low" and the guard below it
    // was dead code. `axon deploy --json --risk criticl` (one typo) reported
    // risk:"low", stages_run:[], status:"deployed", exit 0 — the operator asked
    // for the strictest gate and silently got the weakest. Fail-open on a
    // safety flag; refuse instead.
    let declared_risk = match risk_flag.as_deref() {
        None => 0,
        Some(s) => match parse_risk_level(s) {
            Some(r) => r,
            None => {
                eprintln!("error: invalid --risk level '{s}' — expected low|medium|high|critical");
                process::exit(2);
            }
        },
    };
    let risk = std::cmp::max(derived_risk, declared_risk);
    let requires_full_pipeline = risk >= 2; // >= High

    // AUDIT T10 (finding P7-SEC-01). This was `approved_path.exists()`, and the
    // hash written by `ast approve` was read by NO code in the workspace. So
    // approval bound a FILENAME, not a program: approve a benign file, rewrite
    // it to exfiltrate /etc/passwd, and deploy still reported approved:true and
    // ran it. This is the Acid-Test-2 flow, and the shipped web UI proxies the
    // same CLI.
    //
    // Approval now binds the exact program text: recompute the digest of the
    // CURRENT source and compare. A tampered file is not approved. G1: it binds
    // the bytes this deploy PARSED (a second read could see a different file)
    // and, for an `axon-ast-approved/2` record, the import closure the program
    // was just loaded with — the modules it is about to run.
    let approved_path = PathBuf::from(format!("{}.approved", file.display()));
    let (is_approved, approval_detail, approval_tampered) =
        match std::fs::read_to_string(&approved_path) {
            Err(_) => (false, String::from("no .approved file"), false),
            Ok(rec) => judge_approval_record(&rec, &program_digest_hex(src.as_bytes()), &closure),
        };

    // AUDIT T10: refuse to deploy a TAMPERED artifact. A missing approval stays
    // non-blocking (the documented informational behaviour, and a workflow many
    // users rely on), but "approved, then edited" is never legitimate: it is the
    // exact sequence that turns a human sign-off into a lie. Refusing only this
    // case closes the vulnerability without breaking unapproved-deploy flows.
    if approval_tampered {
        if json_flag {
            println!(
                "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"blocked_approval\",\
                 \"exit_code\":8,\"approved\":false,\"reason\":{}}}",
                json_str(&file.display().to_string()),
                json_str(&approval_detail),
            );
        } else {
            eprintln!("deploy REFUSED: {} — {approval_detail}", file.display());
            eprintln!(
                "  the approval record does not match the current source; \
                 re-review and run `axon ast approve {}` again",
                file.display()
            );
        }
        process::exit(8);
    }

    // Phase 11: run the risk-gated pipeline.
    // High/Critical: simulate → stress → redteam_check → assert_deployable
    // Low/Medium:    redteam_check → assert_deployable
    // A gate function that is absent is treated as "passed" (open gate).
    // A gate function that returns false / non-zero halts the deploy.
    const HIGH_RISK_GATES: &[&str] = &["simulate", "stress", "redteam_check", "assert_deployable"];
    const LOW_RISK_GATES: &[&str] = &["redteam_check", "assert_deployable"];
    let gates = if requires_full_pipeline {
        HIGH_RISK_GATES
    } else {
        LOW_RISK_GATES
    };

    // A program cannot be its own red team (P7-SEC-07). `--gates PATH` lets the
    // DEPLOYING operator supply the gate functions; without it they are read from
    // the artifact under review, which is the historical — and self-refereeing —
    // behaviour.
    let gate_program = match &gates_file {
        None => None,
        Some(path) => {
            validate_ax_extension(path);
            let gsrc = read_source(path);
            match parse_source(&gsrc) {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!("error: --gates {}: {e}", path.display());
                    process::exit(2);
                }
            }
        }
    };
    let gate_source = gate_program.as_ref().unwrap_or(&program);

    let mut stages_run: Vec<String> = Vec::new();
    let mut failed_gate: Option<(String, i32)> = None;
    let mut missing_gates: Vec<&str> = Vec::new();

    for &gate_fn in gates {
        if failed_gate.is_some() {
            break;
        }
        match axon_core::interp::run_named_fn_as_bool(gate_source, gate_fn) {
            None => missing_gates.push(gate_fn),
            Some(0) => {
                stages_run.push(gate_fn.to_string());
            }
            Some(code) => {
                stages_run.push(gate_fn.to_string());
                failed_gate = Some((gate_fn.to_string(), code));
            }
        }
    }

    // Fail closed at Risk >= High. Below High the historical open-gate convention
    // is kept: this finding is about the tier where the pipeline is claimed to be
    // mandatory, and where `stages_run:[]` with exit 0 was the whole defect —
    // a Critical deploy that ran no gate at all and reported success.
    if requires_full_pipeline && !missing_gates.is_empty() && failed_gate.is_none() {
        if allow_missing_gates {
            eprintln!(
                "warning: --allow-missing-gates: {} risk deploy proceeding with no {} gate(s) — \
                 an absent gate is NOT a passed gate",
                risk_level_name(risk),
                missing_gates.join(", ")
            );
        } else {
            failed_gate = Some((format!("missing:{}", missing_gates.join(",")), 1));
            eprintln!(
                "error: risk is {} and the pipeline gate(s) {} are not defined{} — \
                 an absent red team is not a passed red team.",
                risk_level_name(risk),
                missing_gates.join(", "),
                match &gates_file {
                    Some(p) => format!(" in {}", p.display()),
                    None => " in the program (a program cannot be its own red team — see --gates)"
                        .to_string(),
                }
            );
            eprintln!(
                "  supply them with:  axon deploy {} --gates <gates.ax>",
                file.display()
            );
            eprintln!(
                "  or override with:  --allow-missing-gates (prints a warning, deploys anyway)"
            );
        }
    }

    // R33 §5.2: quorum gate — only at Risk >= High, and only when the
    // operator opted in via --quorum-dir (absent = open gate, the same
    // convention every other pipeline gate function already follows when
    // it isn't present in the program). A decision audit of this design
    // flagged the open-by-default case as the highest-risk choice in the
    // whole integration (a silent false-sense-of-security failure mode if
    // an operator forgets the flag at Risk >= Critical) — this doesn't
    // change the default (still open, matching every other Phase-11 gate's
    // convention), but makes it NON-silent: a visible stderr warning at
    // exactly the risk tier where skipping it matters most.
    let mut quorum_json: Option<String> = None;
    if failed_gate.is_none() {
        if let Some(dir) = &quorum_dir {
            if !requires_full_pipeline {
                eprintln!(
                    "warning: --quorum-dir given but risk ({}) is below High — quorum gate not enforced",
                    risk_level_name(risk)
                );
            } else {
                let Some(run_id) = quorum_run_id.as_deref() else {
                    eprintln!(
                        "error: --quorum-dir requires --quorum-run-id (T49): without it the \
                         gate counts every .vote in the directory, so approvals gathered for \
                         another proposal would authorize this deploy"
                    );
                    process::exit(2);
                };
                match run_quorum_gate(dir, quorum_n, run_id, &axon_vm_bin) {
                    Ok((quorum_met, exit_code, body)) => {
                        quorum_json = Some(body);
                        stages_run.push("quorum".to_string());
                        if !quorum_met {
                            failed_gate = Some(("quorum".to_string(), exit_code));
                        }
                    }
                    Err(e) => {
                        // The operator explicitly asked for quorum enforcement
                        // (--quorum-dir was given); a gate that can't even run
                        // (binary missing, unparseable output) must be a hard
                        // error, never a silent open gate (I-9).
                        eprintln!("error: R33 quorum gate: {e}");
                        process::exit(2);
                    }
                }
            }
        } else if requires_full_pipeline && risk >= 3 {
            // Risk >= Critical, no --quorum-dir at all: this is the case a
            // decision audit flagged as risking a silent false sense of
            // security. Warn visibly rather than proceeding silently — the
            // deploy still proceeds (the gate stays open by design), but the
            // operator can no longer be unaware they skipped it.
            eprintln!(
                "warning: deploying at Risk {} with no --quorum-dir — the R33 quorum gate is \
                 NOT enforced for this deploy",
                risk_level_name(risk)
            );
        }
    }
    let quorum_field = quorum_json
        .as_ref()
        .map(|q| format!(",\"quorum\":{q}"))
        .unwrap_or_default();

    // The gates that were NEVER DEFINED, and whether an operator overrode the
    // fail-closed check to deploy anyway.
    //
    // stderr already said this ("an absent gate is NOT a passed gate"), but the
    // JSON did not carry it, and the JSON is the machine-readable record --
    // what the Phase-12 web pane renders and what R21's supervisor reads. A
    // High-risk deploy with no gate functions at all emitted
    // `status:"deployed", risk:"high", stages_run:[]` and exit 0:
    // indistinguishable, to any consumer, from a deploy whose gates ran. The
    // partial case is worse -- `stages_run:["redteam_check",
    // "assert_deployable"]` at high risk looks like a gated deploy unless the
    // reader independently knows the risk->gate-set mapping and diffs it.
    //
    // `gates_skipped` is always present (empty = every required gate was
    // defined), so a consumer checks one field rather than reconstructing the
    // expected set. `gates_override` records that --allow-missing-gates was
    // used: overriding a fail-closed safety check is an operator decision that
    // belongs in the audit record, not only in a stderr line nothing captures.
    let skipped_json = missing_gates
        .iter()
        .map(|g| json_str(g))
        .collect::<Vec<_>>()
        .join(",");
    let gates_field = format!(
        ",\"gates_skipped\":[{skipped_json}],\"gates_override\":{}",
        allow_missing_gates && !missing_gates.is_empty()
    );

    let risk_name = risk_level_name(risk);

    if let Some((failed, code)) = failed_gate {
        let stages_json = stages_run
            .iter()
            .map(|s| format!("\"{}\"", s))
            .collect::<Vec<_>>()
            .join(",");
        if json_flag {
            println!(
                "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"blocked_gate\",\
                 \"gate\":\"{failed}\",\"exit_code\":{code},\"risk\":\"{risk_name}\",\
                 \"stages_run\":[{stages_json}],\"approved\":{is_approved}\
                 {gates_field}{quorum_field}}}",
                json_str(&file.display().to_string()),
            );
        } else {
            eprintln!(
                "deploy: {} — BLOCKED at gate '{failed}' (exit {code})",
                file.display()
            );
            if !stages_run.is_empty() {
                eprintln!("  stages run: {}", stages_run.join(" → "));
            }
        }
        process::exit(1);
    }

    // All gates passed — run the program.
    let exit_code = axon_core::interp::run_program(&program);

    // With --gate verify, treat exit 3 (verify failure) as blocking.
    let gate_str = gate.as_deref().unwrap_or("");
    let blocked = exit_code != 0 && (gate_str == "verify" || exit_code == 1);

    let status = if exit_code == 0 {
        "deployed"
    } else if gate_str == "verify" && exit_code == 3 {
        "blocked_verify"
    } else if exit_code == 1 {
        "blocked_deploy"
    } else {
        "error"
    };

    let stages_json = stages_run
        .iter()
        .map(|s| format!("\"{}\"", s))
        .collect::<Vec<_>>()
        .join(",");

    if json_flag {
        println!(
            "{{\"schema\":\"axon-deploy/1\",\"path\":{},\"status\":\"{status}\",\
             \"exit_code\":{exit_code},\"risk\":\"{risk_name}\",\
             \"stages_run\":[{stages_json}],\"approved\":{is_approved}\
             {gates_field}{quorum_field}}}",
            json_str(&file.display().to_string()),
        );
    } else {
        println!("deploy: {} — {status} (risk: {risk_name})", file.display());
        if !is_approved {
            // AUDIT T10: say WHY. "not approved" because the file was edited
            // after approval is a materially different event from "never
            // approved", and the tamper case is the one a human must not miss.
            eprintln!(
                "warning: not approved ({approval_detail}) — run `axon ast approve {}` first",
                file.display()
            );
        }
        if requires_full_pipeline && !stages_run.is_empty() {
            println!("  pipeline stages: {}", stages_run.join(" → "));
        }
        // Restate the skip in the REPORT, not only in the warning emitted
        // earlier: the summary line is what gets pasted into a ticket.
        if !missing_gates.is_empty() {
            println!(
                "  gates NOT run (undefined): {} — an absent gate is not a passed gate",
                missing_gates.join(", ")
            );
        }
    }

    if blocked || exit_code != 0 {
        process::exit(exit_code);
    }
}

/// R33 §5.2 scoped integration: shell out to `axon-vm quorum check` over a
/// directory of pre-collected `.vote` files and parse its `axon-vm-quorum-
/// check/1` JSON output. Returns `(quorum_met, axon_vm_exit_code,
/// quorum_json_body)` on a successful invocation — `quorum_met = false` is
/// a normal, expected outcome (the gate ran and said no), not an `Err`.
/// `Err` is reserved for setup failures (binary not found, spawn failure,
/// unparseable output) — the gate could not even run, which the caller
/// treats as a hard error (exit 2), never a silent open gate, since the
/// operator explicitly opted in via `--quorum-dir`.
///
/// This shells out to a separate binary rather than depending on `axon-vm`
/// as a library crate, matching the cross-binary orchestration pattern
/// `axon-web` already uses to wrap the `axon` CLI (Phase 12) — deliberately
/// NOT adding a new Cargo dependency edge to `axon-core`, the one crate in
/// this workspace with an explicit "keep the fast interpreter build
/// dependency-light" invariant (`BUILD_RESOLVED.md`).
fn run_quorum_gate(
    quorum_dir: &Path,
    quorum_n: Option<usize>,
    run_id: &str,
    axon_vm_bin_override: &Option<PathBuf>,
) -> Result<(bool, i32, String), String> {
    let axon_vm_bin = match axon_vm_bin_override {
        Some(p) => p.clone(),
        None => {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                .ok_or_else(|| "could not determine this binary's own directory".to_string())?;
            exe_dir.join("axon-vm")
        }
    };
    if !axon_vm_bin.exists() {
        return Err(format!(
            "axon-vm binary not found at {} (build with: cargo build -p axon-vm \
             --no-default-features; or pass --axon-vm-bin PATH)",
            axon_vm_bin.display()
        ));
    }

    let n = match quorum_n {
        Some(n) => n,
        None => std::fs::read_dir(quorum_dir)
            .map_err(|e| format!("cannot read --quorum-dir {}: {e}", quorum_dir.display()))?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .map(|ext| ext == "vote")
                    .unwrap_or(false)
            })
            .count(),
    };

    let output = std::process::Command::new(&axon_vm_bin)
        .arg("quorum")
        .arg("check")
        .arg("--responses-dir")
        .arg(quorum_dir)
        .arg("--n")
        .arg(n.to_string())
        .arg("--run-id")
        .arg(run_id)
        .arg("--json")
        .output()
        .map_err(|e| format!("failed to spawn {}: {e}", axon_vm_bin.display()))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).map_err(|e| {
        format!("could not parse axon-vm quorum check JSON output: {e}\nstdout: {stdout}")
    })?;

    let quorum_met = parsed
        .get("quorum_met")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| format!("axon-vm quorum check JSON missing quorum_met: {stdout}"))?;
    let exit_code = output.status.code().unwrap_or(-1);

    Ok((quorum_met, exit_code, parsed.to_string()))
}

/// `axon redteam` — execute the `redteam_check` function (if present).
fn cmd_neural_compile(
    file: PathBuf,
    fn_name: Option<String>,
    out: Option<PathBuf>,
    overflow: String,
    json_flag: bool,
) {
    validate_ax_extension(&file);
    let src = read_source(&file);
    let program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            emit_pipeline_diag(&diag);
            process::exit(2);
        }
    };
    let artifact =
        match axon_core::neural_compile::compile_program_fn(&program, fn_name.as_deref(), &overflow)
        {
            Ok(a) => a,
            Err(e) => {
                if json_flag {
                    println!(
                        "{}",
                        serde_json::json!({
                            "ok": false,
                            "error": e.message,
                        })
                    );
                } else {
                    eprintln!("error: {e}");
                }
                process::exit(1);
            }
        };

    let write_summary = if let Some(ref out_dir) = out {
        match axon_core::neural_compile::write_artifact(&artifact, out_dir) {
            Ok(s) => Some(s),
            Err(e) => {
                if json_flag {
                    println!(
                        "{}",
                        serde_json::json!({
                            "ok": false,
                            "error": e.message,
                        })
                    );
                } else {
                    eprintln!("error: {e}");
                }
                process::exit(1);
            }
        }
    } else {
        None
    };

    if json_flag {
        let mut payload = serde_json::json!({
            "ok": true,
            "fn_name": artifact.fn_name,
            "backend": axon_core::neural_compile::BACKEND_RELU_TENSOR,
            "domain_bounds": {"min_val": artifact.min_val, "max_val": artifact.max_val},
            "overflow_policy": artifact.overflow_policy,
            "n_slots": artifact.n_slots,
            "n_layers": artifact.layers.len(),
            "param_count": artifact.param_count(),
        });
        if let Some(ws) = write_summary {
            payload["out_dir"] = serde_json::json!(ws.out_dir);
            payload["weights_path"] = serde_json::json!(ws.weights_path);
            payload["manifest_path"] = serde_json::json!(ws.manifest_path);
            payload["source_sha256"] = serde_json::json!(ws.source_sha256);
            payload["weights_sha256"] = serde_json::json!(ws.weights_sha256);
        }
        println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    } else {
        println!(
            "axon neural-compile: compiled `{}` -> {} ReLU layers ({} f64 params, bounds=[{}, {}])",
            artifact.fn_name,
            artifact.layers.len(),
            artifact.param_count(),
            artifact.min_val,
            artifact.max_val
        );
        if let Some(ws) = write_summary {
            println!("  weights:  {} (sha256={})", ws.weights_path, ws.weights_sha256);
            println!("  manifest: {}", ws.manifest_path);
        }
    }
}

fn cmd_redteam(file: PathBuf, json_flag: bool) {
    validate_ax_extension(&file);
    let src = read_source(&file);

    let mut program = match parse_source_located_cli(&src, &file) {
        Ok(p) => p,
        Err(diag) => {
            // The typed diagnostic goes to stderr like every other verb's;
            // the schema's prose `message` field is preserved for axon-web.
            emit_pipeline_diag(&diag);
            let msg = format!("parse failed: {}", diag.message);
            if json_flag {
                println!(
                    "{{\"schema\":\"axon-redteam/1\",\"path\":{},\"status\":\"error\",\"message\":{}}}",
                    json_str(&file.display().to_string()),
                    json_str(&msg),
                );
            } else {
                eprintln!("error: {msg}");
            }
            process::exit(2);
        }
    };

    let (errors, _ctx, _closure) =
        run_check_pipeline_located(&mut program, &src, &file, axon_core::entry_dir_of(&file));
    if !errors.is_empty() {
        if json_flag {
            // The `errors` array is part of the published schema that axon-web
            // parses, so it keeps the flattened form byte-for-byte.
            let errs = errors
                .iter()
                .map(|d| format!("\"{}\"", flat_diag(d).replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{{\"schema\":\"axon-redteam/1\",\"path\":{},\"status\":\"type_error\",\"errors\":[{}]}}",
                json_str(&file.display().to_string()),
                errs,
            );
        } else {
            for d in &errors {
                emit_pipeline_diag(d);
            }
        }
        process::exit(2);
    }

    // Check if a redteam_check function exists.
    let has_redteam = program
        .items
        .iter()
        .any(|item| matches!(item, axon_core::ast::Item::FnDef(f) if f.name == "redteam_check"));

    if !has_redteam {
        if json_flag {
            println!(
                "{{\"schema\":\"axon-redteam/1\",\"path\":{},\"status\":\"no_redteam_fn\",\"caught\":false}}",
                json_str(&file.display().to_string()),
            );
        } else {
            // NOT "(pass)". Nothing was run, and a reader scanning for the word
            // reads it as "the adversarial check passed" — which is the
            // absent-vs-passed collapse, in the one verb whose entire job is to
            // say whether something adversarial was found. The JSON arm above
            // has always been honest (`status: no_redteam_fn`); only the human
            // line claimed a result it did not have.
            //
            // The web UI had the same defect more severely (it rendered this as
            // "no adversarial issues found" AND unlocked Deploy) and was fixed
            // in 3d51a44; this is the CLI half.
            println!(
                "redteam: {} — NOT RUN: no `redteam_check` function in this file. \
                 This is not a pass; nothing was checked.",
                file.display()
            );
        }
        return;
    }

    // TWO signals, because there are two ways a red team reports a catch and
    // this verb used to see only one.
    //
    // It ran the whole program and read the process exit code, on the assumption
    // that `main` calls `redteam_check` and exits non-zero. `axon deploy` does
    // something different: it CALLS `redteam_check` as a gate and treats a
    // `false` return as a block. So the same function had two contracts, and the
    // verb whose entire job is this check was the LESS sensitive of the two:
    //
    //   fn redteam_check() -> bool { false }     // catches something
    //   fn main() { println("main ran fine") }   // ...but main succeeds
    //
    //   axon redteam  ->  "safe",  exit 0        <- a false all-clear
    //   axon deploy   ->  BLOCKED at gate 'redteam_check', exit 1
    //
    // Now the gate is called the same way `deploy` calls it, AND the program is
    // still run. Caught if EITHER fires: strictly more sensitive than before, so
    // nothing that used to be caught can stop being caught.
    let gate = axon_core::interp::run_named_fn_as_bool(&program, "redteam_check");
    let gate_caught = matches!(gate, Some(code) if code != 0);
    let exit_code = axon_core::interp::run_program(&program);
    let run_caught = exit_code != 0;
    let caught = gate_caught || run_caught;
    let status = if caught { "caught" } else { "safe" };
    let by = match (gate_caught, run_caught) {
        (true, true) => " (redteam_check returned false, and the program exited non-zero)",
        (true, false) => " (redteam_check returned false)",
        (false, true) => " (the program exited non-zero)",
        (false, false) => "",
    };

    if json_flag {
        println!(
            "{{\"schema\":\"axon-redteam/1\",\"path\":{},\"status\":\"{status}\",\"exit_code\":{exit_code},\"caught\":{caught},\"caught_by_gate\":{gate_caught},\"caught_by_run\":{run_caught}}}",
            json_str(&file.display().to_string()),
        );
    } else {
        println!("redteam: {} — {status}{by}", file.display());
    }

    if caught {
        process::exit(1);
    }
}

// ── Phase-10 helpers ──────────────────────────────────────────────────────────

/// Minimal JSON string escaping (no serde — avoids inkwell trait collision).
/// AUDIT T10: the approval digest. SHA-256 in the same `axsha256:` form as
/// `axon_intent::approval::program_digest`, so the CLI approval stack and the
/// intent approval stack cannot drift on what "the same program" means.
///
/// Replaces FNV-1a, which is not collision-resistant: an attacker who can pick
/// the file contents could craft a malicious program hashing to the approved
/// value. A hash used as a security binding has to resist that.
fn program_digest_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    format!("axsha256:{:x}", h.finalize())
}

/// As [`json_lit`] — including the U+0000..U+001F arm a replace-chain cannot
/// express. Used by the `redteam` / `deploy` / `ast` JSON records, whose
/// `message` fields carry program output.
fn json_str(s: &str) -> String {
    json_lit(s)
}

/// FNV-1a 64-bit hash → hex string (portable, no-dep file fingerprint).
/// AUDIT T10: superseded by `program_digest_hex` for the approval binding
/// (FNV is not collision-resistant). Retained for any non-security use.
#[allow(dead_code)]
fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    format!("{h:016x}")
}

/// Format an [`AxonType`] for display.
fn fmt_type(ty: &axon_core::ast::AxonType) -> String {
    format!("{ty:?}")
        .replace("AxonType::", "")
        .replace("Named(\"", "")
        .replace("\")", "")
        .replace("I64", "i64")
        .replace("F64", "f64")
        .replace("Bool", "bool")
        .replace("Str", "str")
        .replace("Unit", "()")
}

/// Format a [`VerifySpec`] predicate for display.
fn fmt_verify(v: &axon_core::ast::VerifySpec) -> String {
    format!("{:?}", v.predicate)
        .chars()
        .take(60)
        .collect::<String>()
}

/// Format an [`EffectRow`] for display.
/// Render an effect row the way the SOURCE spells it -- `{IO, Net}`, `{IO, ...e}`.
///
/// This used to be `format!("{e:?}").chars().take(40)`: a Rust `Debug` dump,
/// truncated mid-token. A two-effect row printed
/// `EffectRow { effects: ["IO"], row_var: No` -- the `row_var` cut in half, and
/// anything past 40 chars simply gone, with no ellipsis to say so. This is the
/// approval artifact a human signs off on, so a row that silently loses its
/// tail is a reviewer approving effects they were never shown.
fn fmt_effect_row(e: &axon_core::ast::EffectRow) -> String {
    let mut parts: Vec<String> = e.effects.clone();
    if let Some(v) = &e.row_var {
        parts.push(format!("...{v}"));
    }
    format!("{{{}}}", parts.join(", "))
}

/// Render a `@[contained(...)]` capability spec as the reviewer must read it.
///
/// `@[contained]` is parsed OUT of `f.attrs` into `f.contained` (parser.rs
/// `parse_attrs_with_specs`), so a review that walks only `attrs` showed
/// NOTHING for it -- not even the bare name. `fn narrow` granted
/// `fs: [read("./data/")]` and `fn wide` granted `fs: [write("/")], net: ["*"],
/// exec: any` rendered as byte-identical lines. The whole point of the
/// `ast review` step is that a human authorises the capabilities before
/// `deploy`, so the one attribute that GRANTS capability must not be the one
/// attribute the report drops.
fn fmt_contained(c: &axon_core::ast::ContainedSpec) -> String {
    use axon_core::ast::NeverClause;
    let mut parts: Vec<String> = Vec::new();
    let quoted = |v: &Vec<String>| {
        v.iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !c.fs_read.is_empty() {
        parts.push(format!("read: [{}]", quoted(&c.fs_read)));
    }
    if !c.fs_write.is_empty() {
        parts.push(format!("write: [{}]", quoted(&c.fs_write)));
    }
    if !c.net_allow.is_empty() {
        parts.push(format!("net: [{}]", quoted(&c.net_allow)));
    }
    // Printed either way: `exec: none` is a grant decision a reviewer should
    // see stated, not infer from an absence.
    parts.push(format!(
        "exec: {}",
        if c.exec_allowed { "any" } else { "none" }
    ));
    if !c.native_grants.is_empty() {
        parts.push(format!("native: [{}]", quoted(&c.native_grants)));
    }
    if !c.never.is_empty() {
        let never: Vec<String> = c
            .never
            .iter()
            .map(|n| match n {
                NeverClause::Read(p) => format!("read(\"{p}\")"),
                NeverClause::Write(p) => format!("write(\"{p}\")"),
                NeverClause::Net(h) => format!("net(\"{h}\")"),
                NeverClause::Exec => "exec".to_string(),
                NeverClause::Spawn => "spawn".to_string(),
            })
            .collect();
        parts.push(format!("never: [{}]", never.join(", ")));
    }
    parts.join(", ")
}

/// The same capability spec as a JSON object, for the `axon-ast-review/2`
/// `contained` field. Structured rather than the human string, so the web
/// approval pane (and R21's supervisor, which reads declared capabilities from
/// this command) can gate on individual grants instead of matching prose.
fn contained_json(c: &axon_core::ast::ContainedSpec) -> String {
    use axon_core::ast::NeverClause;
    let arr = |v: &Vec<String>| {
        format!(
            "[{}]",
            v.iter().map(|s| json_str(s)).collect::<Vec<_>>().join(",")
        )
    };
    let never: Vec<String> = c
        .never
        .iter()
        .map(|n| match n {
            NeverClause::Read(p) => json_str(&format!("read({p})")),
            NeverClause::Write(p) => json_str(&format!("write({p})")),
            NeverClause::Net(h) => json_str(&format!("net({h})")),
            NeverClause::Exec => json_str("exec"),
            NeverClause::Spawn => json_str("spawn"),
        })
        .collect();
    format!(
        "{{\"read\":{},\"write\":{},\"net\":{},\"exec\":{},\"native\":{},\"never\":[{}]}}",
        arr(&c.fs_read),
        arr(&c.fs_write),
        arr(&c.net_allow),
        c.exec_allowed,
        arr(&c.native_grants),
        never.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // BUG_HUNT #18: the headline regression — a run that climbs to a peak then
    // collapses ends ABOVE where it started, so first-vs-last reads "improving"
    // even though the optimizer ended near its worst. Trajectory-aware slope
    // must not call this improving.
    #[test]
    fn peaked_then_collapsed_is_not_improving() {
        let scores = [10.0, 50.0, 30.0, 5.0, 12.0];
        assert_ne!(trend_label(&scores), "improving");
        // Downward overall slope ⇒ regressing.
        assert_eq!(trend_label(&scores), "regressing");
    }

    #[test]
    fn monotonic_climb_is_improving() {
        assert_eq!(trend_label(&[1.0, 2.0, 3.0, 4.0]), "improving");
    }

    #[test]
    fn monotonic_decline_is_regressing() {
        assert_eq!(trend_label(&[4.0, 3.0, 2.0, 1.0]), "regressing");
    }

    // R25: the friendly `--target zephyr` family expands to the ARM Cortex-M3
    // LLVM triple; an arbitrary triple is passed through unchanged.
    #[cfg(feature = "codegen")]
    #[test]
    fn r25_zephyr_target_alias_expands_to_thumbv7m() {
        for alias in ["zephyr", "arm-zephyr", "cortex-m", "cortex-m3"] {
            assert_eq!(resolve_target_alias(alias), "thumbv7m-none-eabi");
        }
        // A raw LLVM triple is left untouched.
        assert_eq!(
            resolve_target_alias("x86_64-unknown-linux-gnu"),
            "x86_64-unknown-linux-gnu"
        );
        assert_eq!(
            resolve_target_alias("thumbv7em-none-eabihf"),
            "thumbv7em-none-eabihf"
        );
    }

    #[test]
    fn constant_series_is_flat() {
        assert_eq!(trend_label(&[7.0, 7.0, 7.0]), "flat");
    }

    #[test]
    fn dip_then_recover_above_start_is_improving() {
        // Ends well above start with an upward overall slope despite a mid dip.
        assert_eq!(trend_label(&[10.0, 2.0, 20.0, 30.0]), "improving");
    }

    #[test]
    fn single_and_empty_series_are_flat() {
        assert_eq!(trend_label(&[]), "flat");
        assert_eq!(trend_label(&[42.0]), "flat");
    }

    #[test]
    fn noisy_but_net_upward_is_improving() {
        // Endpoints alone are ambiguous (first 5, last 6) but the line clearly rises.
        assert_eq!(trend_label(&[5.0, 1.0, 8.0, 3.0, 9.0, 6.0]), "improving");
    }

    #[test]
    fn improvement_with_equal_endpoints_is_not_flat_by_endpoints() {
        // first == last (both 10) would read "flat" under partial_cmp, but the
        // peak in the middle makes the least-squares line non-trivial. A
        // symmetric rise-and-fall nets to flat — assert we don't crash and the
        // verdict is deterministic.
        let v = trend_label(&[10.0, 20.0, 10.0]);
        assert_eq!(v, "flat");
    }

    /// guest-fs GF-5: the `.axmeta` sidecar carries the `axon caps` labels and no
    /// `syscall_hint`. The hint was a seccomp allowlist nobody enforced; applied,
    /// it killed every interpreter at `execve`, and it granted `openat` for `IO`.
    #[cfg(feature = "codegen")]
    #[test]
    fn manifest_carries_capabilities_not_a_syscall_hint() {
        let src = "fn main() -> i64 {\n    match read_file(\"/etc/hostname\") {\n        Ok(s) => println(s),\n        Err(e) => println(e)\n    }\n    0\n}\n";
        let program = parse_source(src).expect("parses");
        let json = build_axmeta_manifest(&program, Path::new("p.ax"), Path::new("p"));
        let v: serde_json::Value = serde_json::from_str(&json).expect("manifest is JSON");
        assert!(
            v.get("syscall_hint").is_none(),
            "ATTACK: the manifest still emits an unenforced syscall_hint: {json}"
        );
        assert_eq!(
            v.get("capabilities"),
            Some(&serde_json::json!(["fs:read"])),
            "ATTACK: the manifest does not carry the program's capabilities: {json}"
        );
    }
}

#[cfg(all(test, feature = "codegen"))]
mod cgu_tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("axon-cgu-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn many_fns_source(leaf7: &str) -> String {
        let mut s = String::new();
        for i in 0..30 {
            let body = if i == 7 { leaf7.to_string() } else { "x + 1".to_string() };
            s.push_str(&format!("fn f{i}(x: i64) -> i64 {{\n    {body}\n}}\n"));
        }
        s.push_str("fn main() -> i64 {\n    f0(1) - 2\n}\n");
        s
    }

    fn plan_of(src: &str) -> CguPlan {
        let program = parse_source(src).expect("parses");
        plan_cgus(
            &program,
            "test-id",
            "x86_64-unknown-linux-gnu",
            axon_core::codegen::OptLevel::O0,
            &axon_core::verify::Discharged::default(),
        )
    }

    #[test]
    fn cgu_hash_cli_sources_sees_secondary_file_edit() {
        let d = tmpdir("hash");
        let (a, b) = (d.join("a.ax"), d.join("b.ax"));
        std::fs::write(&a, "fn main() -> i64 { 0 }\n").unwrap();
        std::fs::write(&b, "fn g() -> i64 { 1 }\n").unwrap();
        let all = vec![a.clone(), b.clone()];
        let hash = |all: &[PathBuf]| {
            let mut buf = Vec::new();
            hash_cli_sources(&mut buf, &a, all);
            axon_core::cache_key(&buf, "v")
        };
        let h1 = hash(&all);
        assert_eq!(h1, hash(&all), "hash is deterministic");
        std::fs::write(&b, "fn g() -> i64 { 2 }\n").unwrap();
        let h2 = hash(&all);
        let _ = std::fs::remove_dir_all(&d);
        assert_ne!(h1, h2, "editing a secondary CLI file must change the hash");
    }

    #[test]
    fn cgu_keys_change_only_for_the_edited_leaf() {
        let before = plan_of(&many_fns_source("x + 1"));
        // Longer body: shifts every later span offset, which must not matter.
        let after = plan_of(&many_fns_source("x + 12345"));
        assert!(before.n_fns >= CGU_MIN_FNS);
        assert!(before.cgus.len() >= 2);
        assert_eq!(before.interface_hash, after.interface_hash);
        assert_eq!(before.cgus.len(), after.cgus.len());
        let changed = before
            .cgus
            .iter()
            .zip(&after.cgus)
            .filter(|(a, b)| a.key != b.key)
            .count();
        assert_eq!(changed, 1, "exactly the CGU owning f7 must change");
        for (a, b) in before.cgus.iter().zip(&after.cgus) {
            assert_eq!(a.owned_fns, b.owned_fns, "partition is stable");
        }
        assert!(before.cgus[0].owned_fns.contains("main"));
        assert!(before.cgus[0].emit_globals);
    }

    #[test]
    fn cgu_link_two_objects_with_cross_cgu_call_runs() {
        let src = "fn helper(x: i64) -> i64 {\n    x + 1\n}\nfn main() -> i64 {\n    helper(41) - 42\n}\n";
        let program = parse_source(src).expect("parses");
        let mk = |names: &[&str], globals: bool| CguUnit {
            owned_fns: names.iter().map(|s| s.to_string()).collect(),
            emit_globals: globals,
            key: String::new(),
        };
        let opt = axon_core::codegen::OptLevel::O0;
        let d = Path::new("cgu_link_test.ax");
        let dis = axon_core::verify::Discharged::default();
        let o0 = compile_cgu_unit(&program, &mk(&["main"], true), "m", d, opt, None, &dis)
            .expect("cgu 0 compiles");
        let o1 = compile_cgu_unit(&program, &mk(&["helper"], false), "m", d, opt, None, &dis)
            .expect("cgu 1 compiles");
        let dir = tmpdir("link");
        let bin = dir.join("prog");
        let linked = axon_core::codegen::link_hosted_objects(
            &[o0, o1],
            &bin.to_string_lossy(),
            opt,
            None,
        );
        let status = linked.map(|()| std::process::Command::new(&bin).status());
        let _ = std::fs::remove_dir_all(&dir);
        let status = status.expect("links").expect("runs");
        assert!(status.success(), "binary exited with {status}");
    }
}
