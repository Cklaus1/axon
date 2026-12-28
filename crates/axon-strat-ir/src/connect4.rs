use std::sync::OnceLock;

use crate::game::{splitmix64, StratGame};
use crate::search::MATE_SCORE;

/// 64-bit bitboard Connect-4 (7 columns x 6 rows + 1 sentinel row per column -> 49 bits).
/// Bit layout: column `c` occupies bits `c*7 .. c*7 + 6`, sentinel at `c*7 + 6`.
#[derive(Clone)]
pub struct Connect4Game {
    pub bb: [u64; 2],
    pub heights: [u8; 7],
    pub side: usize,
    pub plies: u8,
    pub hash: u64,
}

#[derive(Clone, Copy)]
pub struct C4Undo {
    hash: u64,
}

struct C4Zobrist {
    cell: [[u64; 49]; 2],
    side: u64,
}

static C4_Z: OnceLock<C4Zobrist> = OnceLock::new();

fn c4_zobrist() -> &'static C4Zobrist {
    C4_Z.get_or_init(|| {
        let mut rng = 0xC444_0000_BEEF_1337u64;
        let mut cell = [[0u64; 49]; 2];
        for p in 0..2 {
            for s in 0..49 {
                cell[p][s] = splitmix64(&mut rng);
            }
        }
        C4Zobrist {
            cell,
            side: splitmix64(&mut rng),
        }
    })
}

impl Connect4Game {
    pub fn new() -> Self {
        Self {
            bb: [0, 0],
            heights: [0; 7],
            side: 0,
            plies: 0,
            hash: 0,
        }
    }

    #[inline]
    pub fn has_won(mask: u64) -> bool {
        // Horizontal (stride 7), Diagonal \ (stride 6), Diagonal / (stride 8), Vertical (stride 1)
        for shift in [7u32, 6, 8, 1] {
            let m = mask & (mask >> shift);
            if (m & (m >> (2 * shift))) != 0 {
                return true;
            }
        }
        false
    }

    pub fn play_sequence(cols: &[u8]) -> Option<Self> {
        let mut g = Self::new();
        for &c in cols {
            g.make_move(c)?;
        }
        Some(g)
    }
}

impl StratGame for Connect4Game {
    type Move = u8;
    type Undo = C4Undo;

    fn name(&self) -> &'static str {
        "connect4"
    }

    fn num_features(&self) -> usize {
        98 // 2 * 49 bitboard cells
    }

    #[inline]
    fn zobrist_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn phase_bucket(&self) -> usize {
        ((self.plies as usize) / 6).min(7)
    }

    #[inline]
    fn is_in_check(&self) -> bool {
        false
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
        // Center-first ordering: 3, 2, 4, 1, 5, 0, 6
        for &c in &[3u8, 2, 4, 1, 5, 0, 6] {
            if self.heights[c as usize] < 6 {
                out.push(c);
            }
        }
    }

    fn gen_tactical_moves(&self, _out: &mut Vec<Self::Move>) {}

    #[inline]
    fn move_order_score(&self, mv: Self::Move) -> i32 {
        let dist = (mv as i32 - 3).abs();
        let bit = 1u64 << ((mv as usize) * 7 + self.heights[mv as usize] as usize);
        let mut sc = 100 - dist * 15;
        if Self::has_won(self.bb[self.side] | bit) {
            sc += 50_000;
        } else if Self::has_won(self.bb[self.side ^ 1] | bit) {
            sc += 20_000;
        }
        sc
    }

    fn make_move(&mut self, mv: Self::Move) -> Option<Self::Undo> {
        let c = mv as usize;
        if c >= 7 || self.heights[c] >= 6 {
            return None;
        }
        let undo = C4Undo { hash: self.hash };
        let sq = c * 7 + self.heights[c] as usize;
        self.bb[self.side] |= 1u64 << sq;
        self.heights[c] += 1;
        let z = c4_zobrist();
        self.hash ^= z.cell[self.side][sq] ^ z.side;
        self.side ^= 1;
        self.plies += 1;
        Some(undo)
    }

    fn unmake_move(&mut self, mv: Self::Move, undo: Self::Undo) {
        self.side ^= 1;
        self.plies -= 1;
        let c = mv as usize;
        self.heights[c] -= 1;
        let sq = c * 7 + self.heights[c] as usize;
        self.bb[self.side] &= !(1u64 << sq);
        self.hash = undo.hash;
    }

    fn terminal_score(&self, ply: i32) -> Option<i32> {
        // Previous mover just made a move; check if previous side won.
        if Self::has_won(self.bb[self.side ^ 1]) {
            return Some(-MATE_SCORE + ply);
        }
        if Self::has_won(self.bb[self.side]) {
            return Some(MATE_SCORE - ply);
        }
        if self.plies >= 42 {
            return Some(0);
        }
        None
    }

    fn extract_features(&self, out: &mut Vec<usize>) {
        for p in 0..2usize {
            let mut m = self.bb[p];
            while m != 0 {
                let sq = m.trailing_zeros() as usize;
                m &= m - 1;
                out.push(p * 49 + sq);
            }
        }
    }

    fn eval_heuristic(&self) -> i32 {
        // Center column control + immediate winning threats
        let center_mask = 0x3Fu64 << 21; // col 3
        let near_center = (0x3Fu64 << 14) | (0x3Fu64 << 28);
        let us = self.bb[self.side];
        let them = self.bb[self.side ^ 1];
        let mut sc = ((us & center_mask).count_ones() as i32 - (them & center_mask).count_ones() as i32) * 35
            + ((us & near_center).count_ones() as i32 - (them & near_center).count_ones() as i32) * 15;
        for c in 0..7usize {
            if self.heights[c] < 6 {
                let bit = 1u64 << (c * 7 + self.heights[c] as usize);
                if Self::has_won(us | bit) {
                    sc += 250;
                }
                if Self::has_won(them | bit) {
                    sc -= 200;
                }
            }
        }
        sc
    }

    fn format_move(&self, mv: Self::Move) -> String {
        format!("col{mv}")
    }

    fn parse_move(&self, s: &str) -> Option<Self::Move> {
        let stripped = s.strip_prefix("col").unwrap_or(s);
        let c: u8 = stripped.parse().ok()?;
        if (c as usize) < 7 && self.heights[c as usize] < 6 {
            Some(c)
        } else {
            None
        }
    }
}
