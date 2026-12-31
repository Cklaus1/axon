//! Wave F4 (`OS-SCHED`) — Live P0–P3 Inference & Silicon Priority Scheduler.
//!
//! Enforces:
//! - `OS-SCHED-1`: 4 strict latency priority classes (`P0` Interactive Human > `P1` Foreground Agent
//!   > `P2` Background Swarm > `P3` Idle RSI), with immediate `P0` preemption of running `P3` jobs.
//! - `OS-SCHED-4`: Hard Silicon Isolation — any non-production workload targeting GPU 1 is denied
//!   fail-closed (`GpuIsolationDenied`), matching `spec/os/invariants.ax::gpu_placement_admit`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorityClass {
    P0InteractiveHuman = 0,
    P1ForegroundAgent = 1,
    P2BackgroundSwarm = 2,
    P3IdleRsi = 3,
}

impl PriorityClass {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "p0" | "p0_interactive_human" => Some(Self::P0InteractiveHuman),
            "p1" | "p1_foreground_agent" => Some(Self::P1ForegroundAgent),
            "p2" | "p2_background_swarm" => Some(Self::P2BackgroundSwarm),
            "p3" | "p3_idle_rsi" => Some(Self::P3IdleRsi),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadKind {
    ProdInference,
    InteractiveDev,
    RsiOrUntrusted,
}

impl WorkloadKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "prod" | "prod_inference" => Some(Self::ProdInference),
            "dev" | "interactive_dev" => Some(Self::InteractiveDev),
            "rsi" | "untrusted" | "rsi_or_untrusted" => Some(Self::RsiOrUntrusted),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledJob {
    pub job_id: String,
    pub priority: PriorityClass,
    pub kind: WorkloadKind,
    pub target_gpu: u8,
    pub label: String,
    pub status: String, // "running" | "queued" | "preempted" | "completed"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub running_p0: usize,
    pub running_p1: usize,
    pub running_p2: usize,
    pub running_p3: usize,
    pub preempted_total: u64,
    pub jobs: Vec<ScheduledJob>,
}

#[derive(Default)]
pub struct SiliconScheduler {
    next_seq: u64,
    preempted_total: u64,
    jobs: Vec<ScheduledJob>,
}

impl SiliconScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_active_p0(&self) -> bool {
        self.jobs
            .iter()
            .any(|j| j.priority == PriorityClass::P0InteractiveHuman && j.status == "running")
    }

    /// Submit a workload enforcing `OS-SCHED-4` GPU 1 isolation & `OS-SCHED-1` P0 preemption.
    pub fn submit(
        &mut self,
        priority: PriorityClass,
        kind: WorkloadKind,
        target_gpu: u8,
        label: &str,
    ) -> Result<ScheduledJob, String> {
        if target_gpu > 1 {
            return Err(format!("invalid target_gpu `{target_gpu}` (expected 0 or 1)"));
        }
        // OS-SCHED-4 hard silicon isolation invariant (matches spec/os/invariants.ax)
        if target_gpu == 1 && kind != WorkloadKind::ProdInference {
            return Err(
                "GpuIsolationDenied: GPU 1 is strictly isolated for prod_inference only".into(),
            );
        }

        // OS-SCHED-1: Interactive P0 immediately preempts any running P3 Idle RSI on GPU 0!
        if priority == PriorityClass::P0InteractiveHuman && target_gpu == 0 {
            for j in &mut self.jobs {
                if j.target_gpu == 0
                    && j.priority == PriorityClass::P3IdleRsi
                    && j.status == "running"
                {
                    j.status = "preempted".into();
                    self.preempted_total = self.preempted_total.saturating_add(1);
                }
            }
        }

        // If a P3 Idle RSI arrives while P0 is active on GPU 0, queue it instead of competing!
        let status = if priority == PriorityClass::P3IdleRsi && target_gpu == 0 && self.has_active_p0() {
            "queued".to_string()
        } else {
            "running".to_string()
        };

        self.next_seq = self.next_seq.saturating_add(1);
        let job = ScheduledJob {
            job_id: format!("job_{}", self.next_seq),
            priority,
            kind,
            target_gpu,
            label: label.to_string(),
            status,
        };
        self.jobs.push(job.clone());
        Ok(job)
    }

    pub fn complete(&mut self, job_id: &str) -> bool {
        if let Some(j) = self.jobs.iter_mut().find(|j| j.job_id == job_id) {
            j.status = "completed".into();
            return true;
        }
        false
    }

    pub fn status(&self) -> SchedulerStatus {
        let count = |p: PriorityClass| {
            self.jobs
                .iter()
                .filter(|j| j.priority == p && j.status == "running")
                .count()
        };
        SchedulerStatus {
            running_p0: count(PriorityClass::P0InteractiveHuman),
            running_p1: count(PriorityClass::P1ForegroundAgent),
            running_p2: count(PriorityClass::P2BackgroundSwarm),
            running_p3: count(PriorityClass::P3IdleRsi),
            preempted_total: self.preempted_total,
            jobs: self.jobs.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_f4_silicon_scheduler_p0_preemption_and_gpu_isolation() {
        let mut sched = SiliconScheduler::new();

        // OS-SCHED-4: RSI / dev workloads on GPU 1 MUST be denied fail-closed
        assert!(sched
            .submit(PriorityClass::P3IdleRsi, WorkloadKind::RsiOrUntrusted, 1, "bad_rsi")
            .is_err());
        assert!(sched
            .submit(PriorityClass::P1ForegroundAgent, WorkloadKind::InteractiveDev, 1, "bad_dev")
            .is_err());

        // Start a P3 Idle RSI job on GPU 0
        let rsi = sched
            .submit(PriorityClass::P3IdleRsi, WorkloadKind::RsiOrUntrusted, 0, "idle_abba")
            .unwrap();
        assert_eq!(rsi.status, "running");
        assert_eq!(sched.status().running_p3, 1);

        // P0 Interactive Human arrives on GPU 0 -> MUST immediately preempt P3!
        let p0 = sched
            .submit(PriorityClass::P0InteractiveHuman, WorkloadKind::InteractiveDev, 0, "launcher")
            .unwrap();
        assert_eq!(p0.status, "running");
        let st = sched.status();
        assert_eq!(st.running_p0, 1);
        assert_eq!(st.running_p3, 0);
        assert_eq!(st.preempted_total, 1);

        // New P3 while P0 active -> queued, not running
        let rsi2 = sched
            .submit(PriorityClass::P3IdleRsi, WorkloadKind::RsiOrUntrusted, 0, "idle_2")
            .unwrap();
        assert_eq!(rsi2.status, "queued");
        assert!(sched.complete(&p0.job_id));
        assert!(!sched.has_active_p0());
    }
}
