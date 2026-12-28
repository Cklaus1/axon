use std::fmt::Debug;

/// Universal game-agnostic strategic domain contract for StratIR-CPU (Tiers 2-4).
pub trait StratGame {
    type Move: Copy + Eq + Debug;
    type Undo: Copy;

    fn name(&self) -> &'static str;
    fn num_features(&self) -> usize;
    fn zobrist_hash(&self) -> u64;
    fn phase_bucket(&self) -> usize;
    fn is_in_check(&self) -> bool;
    fn allow_null_move(&self) -> bool;
    fn make_null_move(&mut self) -> Option<Self::Undo>;
    fn unmake_null_move(&mut self, undo: Self::Undo);
    fn gen_moves(&self, out: &mut Vec<Self::Move>);
    fn gen_tactical_moves(&self, out: &mut Vec<Self::Move>);
    fn move_order_score(&self, mv: Self::Move) -> i32;
    fn make_move(&mut self, mv: Self::Move) -> Option<Self::Undo>;
    fn unmake_move(&mut self, mv: Self::Move, undo: Self::Undo);
    /// Returns `Some(score)` from side-to-move's perspective if the position is terminal.
    fn terminal_score(&self, ply: i32) -> Option<i32>;
    fn extract_features(&self, out: &mut Vec<usize>);
    fn eval_heuristic(&self) -> i32;
    fn format_move(&self, mv: Self::Move) -> String;
    fn parse_move(&self, s: &str) -> Option<Self::Move>;
}

/// Deterministic SplitMix64 PRNG for zero-dependency Zobrist hashing.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
