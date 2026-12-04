//! `axon-superopt`: Closed-Loop RSI Superoptimizer.
//!
//! Pipeline:
//! 1. **Hot-Function Profiler** (`profiler`): compiles kernels with `/usr/bin/clang -O3 -shared -fPIC`
//!    and measures paired interleaved **ABBA** median/trimmed-mean nanoseconds per call via `dlopen`/`dlsym`.
//! 2. **Multi-Strategy Synthesizer** (`synth` + `llm_proposer`): deterministic algorithmic/branchless/
//!    unroll/SIMD/closed-form strategy bank plus optional Gear-2/Gear-3 live HTTP LLM proposer.
//! 3. **Zero-Tolerance Verifier** (`verify`): `WrongAcc == 0` hard gate over structured boundary
//!    cases and `1,000+` seeded deterministic property fuzz inputs with minimal counterexample capture.
//! 4. **Content-Addressed Lockfile** (`lockfile`): deterministic `superopt.lock.json` replay keyed by
//!    `input_sha256` so verified winning rewrites replay with zero LLM calls.

pub mod compiler;
pub mod engine;
pub mod llm_proposer;
pub mod lockfile;
pub mod profiler;
pub mod synth;
pub mod ticket;
pub mod verify;

pub use compiler::{CompileError, CompiledKernel, CompilerConfig};
pub use engine::{CandidateEvaluation, EngineConfig, EngineError, OptimizationOutcome, SuperoptEngine};
pub use llm_proposer::{
    FailureFeedback, LlmProposer, LlmProposerConfig, LlmProposerError, DEFAULT_FUSEN_ROUTER_URL,
    DEFAULT_LOOPGATE_TEE_URL,
};
pub use lockfile::{LockEntry, LockfileError, SuperoptLockfile};
pub use profiler::{benchmark_abba, profile_kernel, profile_source, AbbaConfig, AbbaResult, ProfileReport};
pub use synth::{Candidate, DeterministicSynthesizer};
pub use ticket::{
    load_tickets_jsonl, parse_tickets_jsonl, sha256_hex, write_tickets_jsonl, ExperimentTicket,
    KernelSignature, SourceLang, TicketError,
};
pub use verify::{verify_kernels, verify_sources, Counterexample, VerificationReport, VerifyConfig};
