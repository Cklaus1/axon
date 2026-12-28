use std::sync::OnceLock;

use crate::game::{splitmix64, StratGame};
use crate::search::MATE_SCORE;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const EMPTY: u8 = 12;

// Piece indices: 0..6 = White P,N,B,R,Q,K; 6..12 = Black p,n,b,r,q,k
pub const WP: u8 = 0;
pub const WN: u8 = 1;
pub const WB: u8 = 2;
pub const WR: u8 = 3;
pub const WQ: u8 = 4;
pub const WK: u8 = 5;
pub const BP: u8 = 6;
pub const BN: u8 = 7;
pub const BB: u8 = 8;
pub const BR: u8 = 9;
pub const BQ: u8 = 10;
pub const BK: u8 = 11;

const FLAG_CAPTURE: u32 = 1 << 15;
const FLAG_EP: u32 = 1 << 16;
const FLAG_CASTLE: u32 = 1 << 17;
const FLAG_DOUBLE: u32 = 1 << 18;

const PIECE_VAL: [i32; 6] = [100, 320, 330, 500, 900, 0];

const PST_PAWN: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, -20, -20, 10, 10, 5,
    5, -5, -10, 0, 0, -10, -5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, 5, 10, 25, 25, 10, 5, 5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
    0, 0, 0, 0, 0, 0, 0, 0,
];

const PST_KNIGHT: [i32; 64] = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
];

struct Tables {
    knight: [u64; 64],
    king: [u64; 64],
    castle_mask: [u8; 64],
    z_piece: [[u64; 64]; 12],
    z_castle: [u64; 16],
    z_ep: [u64; 65],
    z_side: u64,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        let mut castle_mask = [15u8; 64];
        castle_mask[0] &= !2;
        castle_mask[4] &= !3;
        castle_mask[7] &= !1;
        castle_mask[56] &= !8;
        castle_mask[60] &= !12;
        castle_mask[63] &= !4;

        let kn_d: [(i32, i32); 8] = [
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        ];
        let kg_d: [(i32, i32); 8] = [
            (-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1),
        ];
        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;
            for (dr, df) in kn_d {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    knight[sq] |= 1u64 << (nr * 8 + nf);
                }
            }
            for (dr, df) in kg_d {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    king[sq] |= 1u64 << (nr * 8 + nf);
                }
            }
        }

        let mut rng = 0xC4E5_5202_6A00_0042u64;
        let mut z_piece = [[0u64; 64]; 12];
        for p in 0..12 {
            for s in 0..64 {
                z_piece[p][s] = splitmix64(&mut rng);
            }
        }
        let mut z_castle = [0u64; 16];
        for c in &mut z_castle {
            *c = splitmix64(&mut rng);
        }
        let mut z_ep = [0u64; 65];
        for e in &mut z_ep {
            *e = splitmix64(&mut rng);
        }
        let z_side = splitmix64(&mut rng);

        Tables {
            knight,
            king,
            castle_mask,
            z_piece,
            z_castle,
            z_ep,
            z_side,
        }
    })
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub struct ChessMove(pub u32);

impl ChessMove {
    #[inline]
    pub fn new(from: usize, to: usize, promo: u32, flags: u32) -> Self {
        Self((from as u32) | ((to as u32) << 6) | (promo << 12) | flags)
    }
    #[inline]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline]
    pub fn promo(self) -> u32 {
        (self.0 >> 12) & 7
    }
    #[inline]
    pub fn is_capture(self) -> bool {
        (self.0 & FLAG_CAPTURE) != 0
    }
    #[inline]
    pub fn is_ep(self) -> bool {
        (self.0 & FLAG_EP) != 0
    }
    #[inline]
    pub fn is_castle(self) -> bool {
        (self.0 & FLAG_CASTLE) != 0
    }
    #[inline]
    pub fn is_double(self) -> bool {
        (self.0 & FLAG_DOUBLE) != 0
    }
}

#[derive(Clone, Copy)]
pub struct ChessUndo {
    captured: u8,
    castling: u8,
    ep_sq: u8,
    halfmove: u16,
    hash: u64,
}

#[derive(Clone)]
pub struct ChessGame {
    pub bb: [u64; 12],
    pub occ: [u64; 2],
    pub board: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u16,
    pub hash: u64,
}

impl ChessGame {
    pub const STARTPOS: &'static str =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn new() -> Self {
        Self::from_fen(Self::STARTPOS).expect("valid startpos")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN requires at least 4 fields".to_string());
        }
        let mut g = Self {
            bb: [0u64; 12],
            occ: [0u64; 2],
            board: [EMPTY; 64],
            side: WHITE,
            castling: 0,
            ep_sq: 64,
            halfmove: 0,
            hash: 0,
        };
        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in parts[0].chars() {
            if ch == '/' {
                rank -= 1;
                file = 0;
            } else if let Some(d) = ch.to_digit(10) {
                file += d as i32;
            } else {
                let p = match ch {
                    'P' => WP, 'N' => WN, 'B' => WB, 'R' => WR, 'Q' => WQ, 'K' => WK,
                    'p' => BP, 'n' => BN, 'b' => BB, 'r' => BR, 'q' => BQ, 'k' => BK,
                    _ => return Err(format!("invalid FEN piece: {ch}")),
                };
                if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                    return Err("FEN square out of bounds".to_string());
                }
                let sq = (rank * 8 + file) as usize;
                g.put_piece(p, sq);
                file += 1;
            }
        }
        g.side = if parts[1] == "b" { BLACK } else { WHITE };
        for ch in parts[2].chars() {
            match ch {
                'K' => g.castling |= 1,
                'Q' => g.castling |= 2,
                'k' => g.castling |= 4,
                'q' => g.castling |= 8,
                '-' => {}
                _ => return Err(format!("invalid castling char: {ch}")),
            }
        }
        if parts[3] != "-" && parts[3].len() == 2 {
            let b = parts[3].as_bytes();
            let f = b[0].wrapping_sub(b'a');
            let r = b[1].wrapping_sub(b'1');
            if f < 8 && r < 8 {
                g.ep_sq = r * 8 + f;
            }
        }
        if parts.len() >= 5 {
            g.halfmove = parts[4].parse().unwrap_or(0);
        }
        g.hash = g.compute_hash();
        Ok(g)
    }

    #[inline]
    fn put_piece(&mut self, p: u8, sq: usize) {
        let bit = 1u64 << sq;
        self.board[sq] = p;
        self.bb[p as usize] |= bit;
        self.occ[if p < 6 { WHITE } else { BLACK }] |= bit;
    }

    #[inline]
    fn remove_piece(&mut self, sq: usize) -> u8 {
        let p = self.board[sq];
        if p != EMPTY {
            let bit = 1u64 << sq;
            self.board[sq] = EMPTY;
            self.bb[p as usize] &= !bit;
            self.occ[if p < 6 { WHITE } else { BLACK }] &= !bit;
        }
        p
    }

    fn compute_hash(&self) -> u64 {
        let t = tables();
        let mut h = t.z_castle[self.castling as usize] ^ t.z_ep[self.ep_sq as usize];
        if self.side == BLACK {
            h ^= t.z_side;
        }
        for sq in 0..64 {
            let p = self.board[sq];
            if p != EMPTY {
                h ^= t.z_piece[p as usize][sq];
            }
        }
        h
    }

    #[inline]
    fn slider_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
        let mut att = 0u64;
        let r0 = (sq / 8) as i32;
        let f0 = (sq % 8) as i32;
        for &(dr, df) in dirs {
            let mut r = r0 + dr;
            let mut f = f0 + df;
            while (0..8).contains(&r) && (0..8).contains(&f) {
                let s = (r * 8 + f) as usize;
                let bit = 1u64 << s;
                att |= bit;
                if (occ & bit) != 0 {
                    break;
                }
                r += dr;
                f += df;
            }
        }
        att
    }

    #[inline]
    pub fn is_square_attacked(&self, sq: usize, by_side: usize) -> bool {
        let t = tables();
        let base = by_side * 6;
        let r = sq / 8;
        let f = sq % 8;
        // Pawn attacks
        if by_side == WHITE {
            if r > 0 {
                if f > 0 && (self.bb[WP as usize] & (1u64 << (sq - 9))) != 0 {
                    return true;
                }
                if f < 7 && (self.bb[WP as usize] & (1u64 << (sq - 7))) != 0 {
                    return true;
                }
            }
        } else if r < 7 {
            if f > 0 && (self.bb[BP as usize] & (1u64 << (sq + 7))) != 0 {
                return true;
            }
            if f < 7 && (self.bb[BP as usize] & (1u64 << (sq + 9))) != 0 {
                return true;
            }
        }
        if (t.knight[sq] & self.bb[base + 1]) != 0 {
            return true;
        }
        if (t.king[sq] & self.bb[base + 5]) != 0 {
            return true;
        }
        let all = self.occ[WHITE] | self.occ[BLACK];
        let diag = Self::slider_attacks(sq, all, &[(1, 1), (1, -1), (-1, 1), (-1, -1)]);
        if (diag & (self.bb[base + 2] | self.bb[base + 4])) != 0 {
            return true;
        }
        let orth = Self::slider_attacks(sq, all, &[(1, 0), (-1, 0), (0, 1), (0, -1)]);
        if (orth & (self.bb[base + 3] | self.bb[base + 4])) != 0 {
            return true;
        }
        false
    }

    #[inline]
    fn king_sq(&self, side: usize) -> usize {
        let kbb = self.bb[side * 6 + 5];
        if kbb == 0 {
            64
        } else {
            kbb.trailing_zeros() as usize
        }
    }

    fn gen_pseudo_moves(&self, out: &mut Vec<ChessMove>, captures_only: bool) {
        let t = tables();
        let us = self.side;
        let them = us ^ 1;
        let base = us * 6;
        let all = self.occ[WHITE] | self.occ[BLACK];
        let enemy = self.occ[them];

        // Pawns
        let mut pawns = self.bb[base];
        while pawns != 0 {
            let sq = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let r = sq / 8;
            let f = sq % 8;
            let (dir, start_r, promo_r) = if us == WHITE { (8i32, 1, 6) } else { (-8i32, 6, 1) };
            let push_to = (sq as i32 + dir) as usize;
            if !captures_only && (all & (1u64 << push_to)) == 0 {
                if r == promo_r {
                    for pr in 1..=4u32 {
                        out.push(ChessMove::new(sq, push_to, pr, 0));
                    }
                } else {
                    out.push(ChessMove::new(sq, push_to, 0, 0));
                    if r == start_r {
                        let dbl = (sq as i32 + 2 * dir) as usize;
                        if (all & (1u64 << dbl)) == 0 {
                            out.push(ChessMove::new(sq, dbl, 0, FLAG_DOUBLE));
                        }
                    }
                }
            } else if captures_only && r == promo_r && (all & (1u64 << push_to)) == 0 {
                out.push(ChessMove::new(sq, push_to, 4, 0));
            }
            for df in [-1i32, 1i32] {
                let nf = f as i32 + df;
                if !(0..8).contains(&nf) {
                    continue;
                }
                let cap_to = (sq as i32 + dir + df) as usize;
                if (enemy & (1u64 << cap_to)) != 0 {
                    if r == promo_r {
                        for pr in 1..=4u32 {
                            out.push(ChessMove::new(sq, cap_to, pr, FLAG_CAPTURE));
                        }
                    } else {
                        out.push(ChessMove::new(sq, cap_to, 0, FLAG_CAPTURE));
                    }
                } else if self.ep_sq < 64 && cap_to == self.ep_sq as usize {
                    out.push(ChessMove::new(sq, cap_to, 0, FLAG_CAPTURE | FLAG_EP));
                }
            }
        }

        let target_mask = if captures_only { enemy } else { !self.occ[us] };

        // Knights
        let mut knights = self.bb[base + 1];
        while knights != 0 {
            let sq = knights.trailing_zeros() as usize;
            knights &= knights - 1;
            let mut att = t.knight[sq] & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                let fl = if (enemy & (1u64 << to)) != 0 { FLAG_CAPTURE } else { 0 };
                out.push(ChessMove::new(sq, to, 0, fl));
            }
        }

        // Bishops, Rooks, Queens
        for pt in 2..=4usize {
            let mut pieces = self.bb[base + pt];
            while pieces != 0 {
                let sq = pieces.trailing_zeros() as usize;
                pieces &= pieces - 1;
                let mut att = 0u64;
                if pt == 2 || pt == 4 {
                    att |= Self::slider_attacks(sq, all, &[(1, 1), (1, -1), (-1, 1), (-1, -1)]);
                }
                if pt == 3 || pt == 4 {
                    att |= Self::slider_attacks(sq, all, &[(1, 0), (-1, 0), (0, 1), (0, -1)]);
                }
                att &= target_mask;
                while att != 0 {
                    let to = att.trailing_zeros() as usize;
                    att &= att - 1;
                    let fl = if (enemy & (1u64 << to)) != 0 { FLAG_CAPTURE } else { 0 };
                    out.push(ChessMove::new(sq, to, 0, fl));
                }
            }
        }

        // King + Castling
        let ksq = self.king_sq(us);
        if ksq < 64 {
            let mut att = t.king[ksq] & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                let fl = if (enemy & (1u64 << to)) != 0 { FLAG_CAPTURE } else { 0 };
                out.push(ChessMove::new(ksq, to, 0, fl));
            }
            if !captures_only {
                if us == WHITE && ksq == 4 {
                    if (self.castling & 1) != 0
                        && (all & ((1u64 << 5) | (1u64 << 6))) == 0
                        && !self.is_square_attacked(4, BLACK)
                        && !self.is_square_attacked(5, BLACK)
                        && !self.is_square_attacked(6, BLACK)
                    {
                        out.push(ChessMove::new(4, 6, 0, FLAG_CASTLE));
                    }
                    if (self.castling & 2) != 0
                        && (all & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                        && !self.is_square_attacked(4, BLACK)
                        && !self.is_square_attacked(3, BLACK)
                        && !self.is_square_attacked(2, BLACK)
                    {
                        out.push(ChessMove::new(4, 2, 0, FLAG_CASTLE));
                    }
                } else if us == BLACK && ksq == 60 {
                    if (self.castling & 4) != 0
                        && (all & ((1u64 << 61) | (1u64 << 62))) == 0
                        && !self.is_square_attacked(60, WHITE)
                        && !self.is_square_attacked(61, WHITE)
                        && !self.is_square_attacked(62, WHITE)
                    {
                        out.push(ChessMove::new(60, 62, 0, FLAG_CASTLE));
                    }
                    if (self.castling & 8) != 0
                        && (all & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                        && !self.is_square_attacked(60, WHITE)
                        && !self.is_square_attacked(59, WHITE)
                        && !self.is_square_attacked(58, WHITE)
                    {
                        out.push(ChessMove::new(60, 58, 0, FLAG_CASTLE));
                    }
                }
            }
        }
    }

    pub fn perft(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::with_capacity(64);
        self.gen_pseudo_moves(&mut moves, false);
        let mut nodes = 0u64;
        for mv in moves {
            if let Some(undo) = self.make_move(mv) {
                nodes += if depth == 1 { 1 } else { self.perft(depth - 1) };
                self.unmake_move(mv, undo);
            }
        }
        nodes
    }
}

impl StratGame for ChessGame {
    type Move = ChessMove;
    type Undo = ChessUndo;

    fn name(&self) -> &'static str {
        "chess"
    }

    fn num_features(&self) -> usize {
        770
    }

    #[inline]
    fn zobrist_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn phase_bucket(&self) -> usize {
        let total = (self.occ[WHITE] | self.occ[BLACK]).count_ones() as usize;
        ((total.saturating_sub(2)) / 4).min(7)
    }

    #[inline]
    fn is_in_check(&self) -> bool {
        let ksq = self.king_sq(self.side);
        ksq < 64 && self.is_square_attacked(ksq, self.side ^ 1)
    }

    #[inline]
    fn allow_null_move(&self) -> bool {
        let base = self.side * 6;
        (self.bb[base + 1] | self.bb[base + 2] | self.bb[base + 3] | self.bb[base + 4]) != 0
    }

    fn make_null_move(&mut self) -> Option<Self::Undo> {
        let t = tables();
        let undo = ChessUndo {
            captured: EMPTY,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
        };
        self.hash ^= t.z_ep[self.ep_sq as usize];
        self.ep_sq = 64;
        self.hash ^= t.z_ep[64] ^ t.z_side;
        self.side ^= 1;
        Some(undo)
    }

    fn unmake_null_move(&mut self, undo: Self::Undo) {
        self.side ^= 1;
        self.ep_sq = undo.ep_sq;
        self.castling = undo.castling;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
    }

    fn gen_moves(&self, out: &mut Vec<Self::Move>) {
        self.gen_pseudo_moves(out, false);
    }

    fn gen_tactical_moves(&self, out: &mut Vec<Self::Move>) {
        self.gen_pseudo_moves(out, true);
    }

    #[inline]
    fn move_order_score(&self, mv: Self::Move) -> i32 {
        let mut sc = 0;
        if mv.promo() != 0 {
            sc += 9000 + (mv.promo() as i32) * 100;
        }
        if mv.is_capture() {
            let vic = if mv.is_ep() {
                0
            } else {
                let p = self.board[mv.to()];
                if p == EMPTY { 0 } else { (p % 6) as usize }
            };
            let agg = {
                let p = self.board[mv.from()];
                if p == EMPTY { 0 } else { (p % 6) as usize }
            };
            sc += 1000 + PIECE_VAL[vic] * 10 - PIECE_VAL[agg];
        }
        sc
    }

    fn make_move(&mut self, mv: Self::Move) -> Option<Self::Undo> {
        let t = tables();
        let from = mv.from();
        let to = mv.to();
        let moving = self.board[from];
        if moving == EMPTY {
            return None;
        }
        let undo = ChessUndo {
            captured: if mv.is_ep() {
                if self.side == WHITE { BP } else { WP }
            } else {
                self.board[to]
            },
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
        };

        let us = self.side;
        self.hash ^= t.z_castle[self.castling as usize] ^ t.z_ep[self.ep_sq as usize];
        self.ep_sq = 64;

        self.remove_piece(from);
        self.hash ^= t.z_piece[moving as usize][from];

        if mv.is_ep() {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap = self.remove_piece(cap_sq);
            self.hash ^= t.z_piece[cap as usize][cap_sq];
        } else if undo.captured != EMPTY {
            self.remove_piece(to);
            self.hash ^= t.z_piece[undo.captured as usize][to];
        }

        let placed = if mv.promo() != 0 {
            (us as u8) * 6 + (mv.promo() as u8)
        } else {
            moving
        };
        self.put_piece(placed, to);
        self.hash ^= t.z_piece[placed as usize][to];

        if mv.is_castle() {
            let (rf, rt) = match to {
                6 => (7, 5),
                2 => (0, 3),
                62 => (63, 61),
                58 => (56, 59),
                _ => (0, 0),
            };
            let rook = self.remove_piece(rf);
            self.hash ^= t.z_piece[rook as usize][rf];
            self.put_piece(rook, rt);
            self.hash ^= t.z_piece[rook as usize][rt];
        }

        if mv.is_double() {
            self.ep_sq = ((from + to) / 2) as u8;
        }

        self.castling &= t.castle_mask[from] & t.castle_mask[to];
        if (moving % 6) == 0 || undo.captured != EMPTY {
            self.halfmove = 0;
        } else {
            self.halfmove = self.halfmove.saturating_add(1);
        }

        self.side ^= 1;
        self.hash ^= t.z_castle[self.castling as usize] ^ t.z_ep[self.ep_sq as usize] ^ t.z_side;

        let our_king = self.king_sq(us);
        if our_king >= 64 || self.is_square_attacked(our_king, self.side) {
            self.unmake_move(mv, undo);
            return None;
        }
        Some(undo)
    }

    fn unmake_move(&mut self, mv: Self::Move, undo: Self::Undo) {
        self.side ^= 1;
        let us = self.side;
        let from = mv.from();
        let to = mv.to();

        if mv.is_castle() {
            let (rf, rt) = match to {
                6 => (7, 5),
                2 => (0, 3),
                62 => (63, 61),
                58 => (56, 59),
                _ => (0, 0),
            };
            let rook = self.remove_piece(rt);
            self.put_piece(rook, rf);
        }

        let placed = self.remove_piece(to);
        let orig = if mv.promo() != 0 { (us as u8) * 6 } else { placed };
        self.put_piece(orig, from);

        if mv.is_ep() {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            self.put_piece(undo.captured, cap_sq);
        } else if undo.captured != EMPTY {
            self.put_piece(undo.captured, to);
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
    }

    fn terminal_score(&self, _ply: i32) -> Option<i32> {
        if self.halfmove >= 100 {
            return Some(0);
        }
        if self.bb[WK as usize] == 0 {
            return Some(if self.side == WHITE { -MATE_SCORE } else { MATE_SCORE });
        }
        if self.bb[BK as usize] == 0 {
            return Some(if self.side == BLACK { -MATE_SCORE } else { MATE_SCORE });
        }
        None
    }

    fn extract_features(&self, out: &mut Vec<usize>) {
        for sq in 0..64 {
            let p = self.board[sq];
            if p != EMPTY {
                out.push((p as usize) * 64 + sq);
            }
        }
        out.push(768);
        if self.side == BLACK {
            out.push(769);
        }
    }

    fn eval_heuristic(&self) -> i32 {
        let mut score = 0i32;
        for pt in 0..6usize {
            let mut w = self.bb[pt];
            while w != 0 {
                let sq = w.trailing_zeros() as usize;
                w &= w - 1;
                score += PIECE_VAL[pt];
                if pt == 0 {
                    score += PST_PAWN[sq];
                } else if pt == 1 {
                    score += PST_KNIGHT[sq];
                }
            }
            let mut b = self.bb[6 + pt];
            while b != 0 {
                let sq = b.trailing_zeros() as usize;
                b &= b - 1;
                score -= PIECE_VAL[pt];
                let msq = sq ^ 56;
                if pt == 0 {
                    score -= PST_PAWN[msq];
                } else if pt == 1 {
                    score -= PST_KNIGHT[msq];
                }
            }
        }
        if self.side == WHITE { score } else { -score }
    }

    fn format_move(&self, mv: Self::Move) -> String {
        let f = mv.from();
        let t = mv.to();
        let mut s = String::with_capacity(5);
        s.push((b'a' + (f % 8) as u8) as char);
        s.push((b'1' + (f / 8) as u8) as char);
        s.push((b'a' + (t % 8) as u8) as char);
        s.push((b'1' + (t / 8) as u8) as char);
        match mv.promo() {
            1 => s.push('n'),
            2 => s.push('b'),
            3 => s.push('r'),
            4 => s.push('q'),
            _ => {}
        }
        s
    }

    fn parse_move(&self, s: &str) -> Option<Self::Move> {
        let mut moves = Vec::with_capacity(64);
        self.gen_moves(&mut moves);
        let mut copy = self.clone();
        for mv in moves {
            if self.format_move(mv) == s {
                if let Some(u) = copy.make_move(mv) {
                    copy.unmake_move(mv, u);
                    return Some(mv);
                }
            }
        }
        None
    }
}
