use std::sync::OnceLock;

use crate::game::{splitmix64, StratGame};
use crate::search::MATE_SCORE;

/// 2-player zero-sum strategic Cloud SLA / Resource Contention game (non-board-game StratGame).
/// - 4 critical service nodes (`0..4`), each with health `0..=10`.
/// - Side 0 (Defender / SRE) allocates mitigation & rebalance budgets;
///   Side 1 (Adversary / Traffic Spike) injects load shocks & cascading stress.
/// - 12 discrete strategic actions (`0..12`):
///   - `0..4`: fortify / attack node `i` (+3 / -3 health, costs 2 budget)
///   - `4..8`: light patch / probe node `i` (+1 / -1 health, +1 budget regen)
///   - `8..12`: shift / burst pair `(i, (i+1)%4)` (+2,+1 / -2,-1 health, costs 3 budget)
/// - Horizon: 16 plies (or early SLA breach if any node hits 0).
#[derive(Clone)]
pub struct OpsAllocGame {
    pub health: [i8; 4],
    pub budget: [i8; 2],
    pub side: usize,
    pub plies: u8,
    pub hash: u64,
}

#[derive(Clone, Copy)]
pub struct OpsUndo {
    health: [i8; 4],
    budget: [i8; 2],
    hash: u64,
}

struct OpsZobrist {
    health: [[u64; 11]; 4],
    budget: [[u64; 11]; 2],
    side: u64,
    ply: [u64; 17],
}

static OPS_Z: OnceLock<OpsZobrist> = OnceLock::new();

fn ops_zobrist() -> &'static OpsZobrist {
    OPS_Z.get_or_init(|| {
        let mut rng = 0x095A_110C_2026_F00Du64;
        let mut health = [[0u64; 11]; 4];
        for n in 0..4 {
            for v in 0..11 {
                health[n][v] = splitmix64(&mut rng);
            }
        }
        let mut budget = [[0u64; 11]; 2];
        for s in 0..2 {
            for b in 0..11 {
                budget[s][b] = splitmix64(&mut rng);
            }
        }
        let mut ply = [0u64; 17];
        for p in &mut ply {
            *p = splitmix64(&mut rng);
        }
        OpsZobrist {
            health,
            budget,
            side: splitmix64(&mut rng),
            ply,
        }
    })
}

impl OpsAllocGame {
    pub fn new() -> Self {
        let mut g = Self {
            health: [6, 6, 6, 6],
            budget: [6, 6],
            side: 0,
            plies: 0,
            hash: 0,
        };
        g.hash = g.rehash();
        g
    }

    fn rehash(&self) -> u64 {
        let z = ops_zobrist();
        let mut h = z.ply[(self.plies as usize).min(16)];
        if self.side == 1 {
            h ^= z.side;
        }
        for i in 0..4 {
            h ^= z.health[i][(self.health[i].clamp(0, 10)) as usize];
        }
        for s in 0..2 {
            h ^= z.budget[s][(self.budget[s].clamp(0, 10)) as usize];
        }
        h
    }

    #[inline]
    fn action_cost(mv: u8) -> i8 {
        if mv < 4 { 2 } else if mv < 8 { 0 } else { 3 }
    }
}

impl StratGame for OpsAllocGame {
    type Move = u8;
    type Undo = OpsUndo;

    fn name(&self) -> &'static str {
        "ops_alloc"
    }

    fn num_features(&self) -> usize {
        128
    }

    #[inline]
    fn zobrist_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn phase_bucket(&self) -> usize {
        ((self.plies as usize) / 2).min(7)
    }

    #[inline]
    fn is_in_check(&self) -> bool {
        self.health.iter().any(|&h| h <= 2)
    }

    #[inline]
    fn allow_null_move(&self) -> bool {
        false
    }

    fn make_null_move(&mut self) -> Option<Self::Undo> {
        None
    }

    fn unmake_null_move(&mut self, _undo: Self::Undo) {}

    fn gen_moves(&self, out: &mut Vec<Self::Move>) {
        let b = self.budget[self.side];
        for mv in 0..12u8 {
            if b >= Self::action_cost(mv) {
                out.push(mv);
            }
        }
    }

    fn gen_tactical_moves(&self, _out: &mut Vec<Self::Move>) {}

    #[inline]
    fn move_order_score(&self, mv: Self::Move) -> i32 {
        let idx = (mv % 4) as usize;
        let urgency = 10 - self.health[idx] as i32;
        if mv >= 8 { 600 + urgency * 20 } else if mv < 4 { 500 + urgency * 25 } else { 100 + urgency * 5 }
    }

    fn make_move(&mut self, mv: Self::Move) -> Option<Self::Undo> {
        if mv >= 12 || self.budget[self.side] < Self::action_cost(mv) {
            return None;
        }
        let undo = OpsUndo {
            health: self.health,
            budget: self.budget,
            hash: self.hash,
        };
        let sign: i8 = if self.side == 0 { 1 } else { -1 };
        let node = (mv % 4) as usize;
        if mv < 4 {
            self.health[node] = (self.health[node] + 3 * sign).clamp(0, 10);
            self.budget[self.side] -= 2;
        } else if mv < 8 {
            self.health[node] = (self.health[node] + sign).clamp(0, 10);
            self.budget[self.side] = (self.budget[self.side] + 1).min(10);
        } else {
            let nxt = (node + 1) % 4;
            self.health[node] = (self.health[node] + 2 * sign).clamp(0, 10);
            self.health[nxt] = (self.health[nxt] + sign).clamp(0, 10);
            self.budget[self.side] -= 3;
        }
        self.side ^= 1;
        self.plies += 1;
        self.hash = self.rehash();
        Some(undo)
    }

    fn unmake_move(&mut self, _mv: Self::Move, undo: Self::Undo) {
        self.side ^= 1;
        self.plies -= 1;
        self.health = undo.health;
        self.budget = undo.budget;
        self.hash = undo.hash;
    }

    fn terminal_score(&self, ply: i32) -> Option<i32> {
        // Any node hitting 0 is an immediate SLA breach (win for Adversary side 1)
        if self.health.iter().any(|&h| h <= 0) {
            return Some(if self.side == 0 { -MATE_SCORE + ply } else { MATE_SCORE - ply });
        }
        if self.plies >= 16 {
            return Some(self.eval_heuristic());
        }
        None
    }

    fn extract_features(&self, out: &mut Vec<usize>) {
        for i in 0..4 {
            out.push(i * 11 + (self.health[i].clamp(0, 10)) as usize);
        }
        out.push(44 + (self.budget[0].clamp(0, 10)) as usize);
        out.push(55 + (self.budget[1].clamp(0, 10)) as usize);
        out.push(66 + (self.plies as usize).min(16));
        if self.side == 1 {
            out.push(127);
        }
    }

    fn eval_heuristic(&self) -> i32 {
        let sum_h: i32 = self.health.iter().map(|&h| h as i32).sum();
        let min_h: i32 = *self.health.iter().min().unwrap_or(&0) as i32;
        let def_score = (sum_h - 24) * 40 + (min_h - 5) * 60 + (self.budget[0] as i32 - self.budget[1] as i32) * 15;
        if self.side == 0 { def_score } else { -def_score }
    }

    fn format_move(&self, mv: Self::Move) -> String {
        let n = mv % 4;
        if mv < 4 {
            format!("strong_n{n}")
        } else if mv < 8 {
            format!("regen_n{n}")
        } else {
            format!("pair_n{n}")
        }
    }

    fn parse_move(&self, s: &str) -> Option<Self::Move> {
        for mv in 0..12u8 {
            if self.format_move(mv) == s && self.budget[self.side] >= Self::action_cost(mv) {
                return Some(mv);
            }
        }
        None
    }
}
