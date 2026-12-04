use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical error codes emitted by `axon-meta-exec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ErrorCode {
    #[serde(rename = "E_CAP_FS_READ")]
    CapFsRead,
    #[serde(rename = "E_CAP_FS_WRITE")]
    CapFsWrite,
    #[serde(rename = "E_CAP_NETWORK")]
    CapNetwork,
    #[serde(rename = "E_CAP_SPAWN")]
    CapSpawn,
    #[serde(rename = "E_CAP_ENV")]
    CapEnv,
    #[serde(rename = "E_CAP_SECRETS")]
    CapSecrets,
    #[serde(rename = "E_BUDGET_CPU")]
    BudgetCpu,
    #[serde(rename = "E_BUDGET_MEMORY")]
    BudgetMemory,
    #[serde(rename = "E_BUDGET_ROUNDS")]
    BudgetRounds,
    #[serde(rename = "E_PHASE_VIOLATION")]
    PhaseViolation,
    #[serde(rename = "E_IR_INVALID")]
    IrInvalid,
    #[serde(rename = "E_CYCLE_DETECTED")]
    CycleDetected,
    #[serde(rename = "E_ASSERT_FAILED")]
    AssertFailed,
    #[serde(rename = "E_POLICY_INVALID")]
    PolicyInvalid,
    #[serde(rename = "E_VM_PARSE")]
    VmParse,
    #[serde(rename = "E_VM_RUNTIME")]
    VmRuntime,
    #[serde(rename = "E_IO")]
    Io,
}

impl ErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CapFsRead => "E_CAP_FS_READ",
            Self::CapFsWrite => "E_CAP_FS_WRITE",
            Self::CapNetwork => "E_CAP_NETWORK",
            Self::CapSpawn => "E_CAP_SPAWN",
            Self::CapEnv => "E_CAP_ENV",
            Self::CapSecrets => "E_CAP_SECRETS",
            Self::BudgetCpu => "E_BUDGET_CPU",
            Self::BudgetMemory => "E_BUDGET_MEMORY",
            Self::BudgetRounds => "E_BUDGET_ROUNDS",
            Self::PhaseViolation => "E_PHASE_VIOLATION",
            Self::IrInvalid => "E_IR_INVALID",
            Self::CycleDetected => "E_CYCLE_DETECTED",
            Self::AssertFailed => "E_ASSERT_FAILED",
            Self::PolicyInvalid => "E_POLICY_INVALID",
            Self::VmParse => "E_VM_PARSE",
            Self::VmRuntime => "E_VM_RUNTIME",
            Self::Io => "E_IO",
        }
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Error)]
pub enum MetaError {
    #[error("[E_CAP_FS_READ] filesystem read denied: {0}")]
    CapFsRead(String),

    #[error("[E_CAP_FS_WRITE] filesystem write denied: {0}")]
    CapFsWrite(String),

    #[error("[E_CAP_NETWORK] network capability denied: {0}")]
    CapNetwork(String),

    #[error("[E_CAP_SPAWN] process spawn capability denied: {0}")]
    CapSpawn(String),

    #[error("[E_CAP_ENV] environment read capability denied: {0}")]
    CapEnv(String),

    #[error("[E_CAP_SECRETS] secrets capability denied: {0}")]
    CapSecrets(String),

    #[error("[E_BUDGET_CPU] CPU fuel/time budget exceeded: {0}")]
    BudgetCpu(String),

    #[error("[E_BUDGET_MEMORY] memory budget exceeded: {0}")]
    BudgetMemory(String),

    #[error("[E_BUDGET_ROUNDS] max meta execution rounds exceeded: {0}")]
    BudgetRounds(String),

    #[error("[E_PHASE_VIOLATION] phase monotonicity violation: {0}")]
    PhaseViolation(String),

    #[error("[E_IR_INVALID] invalid semantic IR: {0}")]
    IrInvalid(String),

    #[error("[E_CYCLE_DETECTED] build graph cycle detected: {0}")]
    CycleDetected(String),

    #[error("[E_ASSERT_FAILED] compile-time assertion failed: {0}")]
    AssertFailed(String),

    #[error("[E_POLICY_INVALID] invalid execution policy: {0}")]
    PolicyInvalid(String),

    #[error("[E_VM_PARSE] meta-program parse error: {0}")]
    VmParse(String),

    #[error("[E_VM_RUNTIME] meta-program runtime error: {0}")]
    VmRuntime(String),

    #[error("[E_IO] I/O error: {0}")]
    Io(String),
}

impl MetaError {
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::CapFsRead(_) => ErrorCode::CapFsRead,
            Self::CapFsWrite(_) => ErrorCode::CapFsWrite,
            Self::CapNetwork(_) => ErrorCode::CapNetwork,
            Self::CapSpawn(_) => ErrorCode::CapSpawn,
            Self::CapEnv(_) => ErrorCode::CapEnv,
            Self::CapSecrets(_) => ErrorCode::CapSecrets,
            Self::BudgetCpu(_) => ErrorCode::BudgetCpu,
            Self::BudgetMemory(_) => ErrorCode::BudgetMemory,
            Self::BudgetRounds(_) => ErrorCode::BudgetRounds,
            Self::PhaseViolation(_) => ErrorCode::PhaseViolation,
            Self::IrInvalid(_) => ErrorCode::IrInvalid,
            Self::CycleDetected(_) => ErrorCode::CycleDetected,
            Self::AssertFailed(_) => ErrorCode::AssertFailed,
            Self::PolicyInvalid(_) => ErrorCode::PolicyInvalid,
            Self::VmParse(_) => ErrorCode::VmParse,
            Self::VmRuntime(_) => ErrorCode::VmRuntime,
            Self::Io(_) => ErrorCode::Io,
        }
    }

    pub const fn code_str(&self) -> &'static str {
        self.code().as_str()
    }
}

impl From<std::io::Error> for MetaError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

pub type MetaResult<T> = Result<T, MetaError>;
