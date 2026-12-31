use std::time::{Duration, Instant};

use crate::game::StratGame;
use crate::nnue::DualStratNNUE;

pub const INF: i32 = 1_000_000;
pub const MATE_SCORE: i32 = 100_000;
const TT_EMPTY: u8 = 0;
const TT_EXACT: u8 = 1;
const TT_LOWER: u8 = 2;
const TT_UPPER: u8 = 3;
const MAX_PLY: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct SearchParams {
    pub lmr_base: i32,
    pub lmr_div: i32,
    pub nmp_r: i32,
    pub aspiration_delta: i32,
    pub tt_size_pow2: usize,
    pub nnue_weight_pct: i32,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            lmr_base: 1,
            lmr_div: 6,
            nmp_r: 2,
            aspiration_delta: 60,
            tt_size_pow2: 18, // 262,144 entries (~6 MB)
            nnue_weight_pct: 50,
        }
    }
}

#[derive(Clone, Copy)]
struct TTEntry<M: Copy> {
    key: u64,
    score: i32,
    depth: i16,
    flag: u8,
    best_move: Option<M>,
}

impl<M: Copy> Default for TTEntry<M> {
    fn default() -> Self {
        Self {
            key: 0,
            score: 0,
            depth: -1,
            flag: TT_EMPTY,
            best_move: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchResult<M> {
    pub best_move: Option<M>,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub qnodes: u64,
    pub tt_hits: u64,
    pub elapsed_ms: f64,
}

pub struct SearchEngine<G: StratGame> {
    pub params: SearchParams,
    tt: Vec<TTEntry<G::Move>>,
    tt_mask: usize,
    killers: [[Option<G::Move>; 2]; MAX_PLY],
    nodes: u64,
    qnodes: u64,
    tt_hits: u64,
    deadline: Option<Instant>,
    aborted: bool,
    feat_buf: Vec<usize>,
}

impl<G: StratGame> SearchEngine<G> {
    pub fn new(params: SearchParams) -> Self {
        let pow = params.tt_size_pow2.clamp(10, 22);
        let size = 1usize << pow;
        Self {
            params,
            tt: vec![TTEntry::default(); size],
            tt_mask: size - 1,
            killers: [[None; 2]; MAX_PLY],
            nodes: 0,
            qnodes: 0,
            tt_hits: 0,
            deadline: None,
            aborted: false,
            feat_buf: Vec::with_capacity(64),
        }
    }

    pub fn clear_tt(&mut self) {
        for e in &mut self.tt {
            *e = TTEntry::default();
        }
        self.killers = [[None; 2]; MAX_PLY];
    }

    #[inline]
    fn check_time(&mut self) -> bool {
        if (self.nodes & 2047) == 0 {
            if let Some(dl) = self.deadline {
                if Instant::now() >= dl {
                    self.aborted = true;
                }
            }
        }
        self.aborted
    }

    #[inline]
    fn eval(&mut self, game: &G, nnue: Option<&DualStratNNUE>) -> i32 {
        let h = game.eval_heuristic();
        if let Some(net) = nnue {
            self.feat_buf.clear();
            game.extract_features(&mut self.feat_buf);
            let n = net.evaluate_features(&self.feat_buf, game.phase_bucket());
            let w = self.params.nnue_weight_pct.clamp(0, 100);
            (h * (100 - w) + n * w) / 100
        } else {
            h
        }
    }

    fn quiesce(
        &mut self,
        game: &mut G,
        mut alpha: i32,
        beta: i32,
        qdepth: i32,
        ply: i32,
        nnue: Option<&DualStratNNUE>,
    ) -> i32 {
        self.qnodes += 1;
        if let Some(ts) = game.terminal_score(ply) {
            return ts;
        }
        if self.check_time() {
            return 0;
        }
        let stand_pat = self.eval(game, nnue);
        if stand_pat >= beta {
            return stand_pat;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
        if qdepth <= 0 || (ply as usize) >= MAX_PLY - 1 {
            return alpha;
        }
        let mut moves = Vec::with_capacity(24);
        game.gen_tactical_moves(&mut moves);
        moves.sort_unstable_by_key(|&m| -game.move_order_score(m));
        for mv in moves {
            if let Some(undo) = game.make_move(mv) {
                let score = -self.quiesce(game, -beta, -alpha, qdepth - 1, ply + 1, nnue);
                game.unmake_move(mv, undo);
                if self.aborted {
                    return 0;
                }
                if score >= beta {
                    return score;
                }
                if score > alpha {
                    alpha = score;
                }
            }
        }
        alpha
    }

    fn pvs(
        &mut self,
        game: &mut G,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: i32,
        allow_null: bool,
        nnue: Option<&DualStratNNUE>,
    ) -> i32 {
        self.nodes += 1;
        if let Some(ts) = game.terminal_score(ply) {
            return ts;
        }
        if (ply as usize) >= MAX_PLY - 1 {
            return self.eval(game, nnue);
        }
        if self.check_time() {
            return 0;
        }
        if depth <= 0 {
            return self.quiesce(game, alpha, beta, 4, ply, nnue);
        }

        let alpha_orig = alpha;
        let key = game.zobrist_hash();
        let idx = (key as usize) & self.tt_mask;
        let entry = self.tt[idx];
        let mut tt_move: Option<G::Move> = None;
        if entry.flag != TT_EMPTY && entry.key == key {
            tt_move = entry.best_move;
            if (entry.depth as i32) >= depth && ply > 0 {
                self.tt_hits += 1;
                match entry.flag {
                    TT_EXACT => return entry.score,
                    TT_LOWER => alpha = alpha.max(entry.score),
                    TT_UPPER => beta = beta.min(entry.score),
                    _ => {}
                }
                if alpha >= beta {
                    return entry.score;
                }
            }
        }

        let in_check = game.is_in_check();
        let is_pv = beta - alpha > 1;

        // Null-Move Pruning (NMP)
        if allow_null && !is_pv && !in_check && depth >= 3 && game.allow_null_move() {
            if let Some(undo) = game.make_null_move() {
                let r = self.params.nmp_r.clamp(1, 3);
                let score = -self.pvs(
                    game,
                    (depth - 1 - r).max(0),
                    -beta,
                    -beta + 1,
                    ply + 1,
                    false,
                    nnue,
                );
                game.unmake_null_move(undo);
                if self.aborted {
                    return 0;
                }
                if score >= beta {
                    return score;
                }
            }
        }

        let mut moves = Vec::with_capacity(48);
        game.gen_moves(&mut moves);
        let k0 = self.killers[ply as usize][0];
        let k1 = self.killers[ply as usize][1];
        moves.sort_unstable_by_key(|&m| {
            let mut sc = game.move_order_score(m);
            if tt_move == Some(m) {
                sc += 1_000_000;
            } else if k0 == Some(m) {
                sc += 90_000;
            } else if k1 == Some(m) {
                sc += 80_000;
            }
            -sc
        });

        let mut best_score = -INF;
        let mut best_move: Option<G::Move> = None;
        let mut legal_count = 0i32;

        for mv in moves {
            let Some(undo) = game.make_move(mv) else {
                continue;
            };
            legal_count += 1;
            let tactical = game.move_order_score(mv) > 500;
            let mut score;

            if legal_count == 1 {
                score = -self.pvs(game, depth - 1, -beta, -alpha, ply + 1, true, nnue);
            } else {
                // Late Move Reduction (LMR)
                let mut reduction = 0;
                if depth >= 3 && legal_count >= 4 && !in_check && !tactical && !game.is_in_check() {
                    let div = self.params.lmr_div.max(2);
                    reduction = (self.params.lmr_base + (legal_count / div)).min(depth - 2).max(0);
                }
                score = -self.pvs(
                    game,
                    depth - 1 - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                    nnue,
                );
                if score > alpha && reduction > 0 {
                    score = -self.pvs(game, depth - 1, -alpha - 1, -alpha, ply + 1, true, nnue);
                }
                if score > alpha && score < beta {
                    score = -self.pvs(game, depth - 1, -beta, -alpha, ply + 1, true, nnue);
                }
            }

            game.unmake_move(mv, undo);
            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                if !tactical && (ply as usize) < MAX_PLY {
                    if self.killers[ply as usize][0] != Some(mv) {
                        self.killers[ply as usize][1] = self.killers[ply as usize][0];
                        self.killers[ply as usize][0] = Some(mv);
                    }
                }
                break;
            }
        }

        if legal_count == 0 {
            return if in_check { -MATE_SCORE + ply } else { 0 };
        }

        let flag = if best_score <= alpha_orig {
            TT_UPPER
        } else if best_score >= beta {
            TT_LOWER
        } else {
            TT_EXACT
        };
        if entry.flag == TT_EMPTY || (depth as i16) >= entry.depth {
            self.tt[idx] = TTEntry {
                key,
                score: best_score,
                depth: depth as i16,
                flag,
                best_move,
            };
        }
        best_score
    }

    pub fn search(
        &mut self,
        game: &mut G,
        max_depth: i32,
        movetime_ms: Option<u64>,
        nnue: Option<&DualStratNNUE>,
    ) -> SearchResult<G::Move> {
        let t0 = Instant::now();
        self.nodes = 0;
        self.qnodes = 0;
        self.tt_hits = 0;
        self.aborted = false;
        self.deadline = movetime_ms.map(|ms| t0 + Duration::from_millis(ms.max(1)));

        let mut root_moves = Vec::with_capacity(64);
        game.gen_moves(&mut root_moves);
        let mut legal_root: Vec<G::Move> = Vec::with_capacity(root_moves.len());
        for mv in root_moves {
            if let Some(u) = game.make_move(mv) {
                game.unmake_move(mv, u);
                legal_root.push(mv);
            }
        }
        if legal_root.is_empty() {
            let sc = game.terminal_score(0).unwrap_or(0);
            return SearchResult {
                best_move: None,
                score: sc,
                depth: 0,
                nodes: 0,
                qnodes: 0,
                tt_hits: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let mut best_move = Some(legal_root[0]);
        let mut best_score = 0i32;
        let mut completed_depth = 0i32;
        let max_d = max_depth.clamp(1, 32);

        for d in 1..=max_d {
            // Order previous best move first
            if let Some(bm) = best_move {
                if let Some(pos) = legal_root.iter().position(|&m| m == bm) {
                    legal_root.swap(0, pos);
                }
            }

            let (mut alpha, mut beta) = if d >= 3 && self.params.aspiration_delta > 0 {
                let delta = self.params.aspiration_delta;
                ((best_score - delta).max(-INF), (best_score + delta).min(INF))
            } else {
                (-INF, INF)
            };

            loop {
                let mut iter_best_move = legal_root[0];
                let mut iter_best_score = -INF;
                let mut cur_alpha = alpha;

                for (i, &mv) in legal_root.iter().enumerate() {
                    let Some(undo) = game.make_move(mv) else {
                        continue;
                    };
                    let sc = if i == 0 {
                        -self.pvs(game, d - 1, -beta, -cur_alpha, 1, true, nnue)
                    } else {
                        let mut s = -self.pvs(game, d - 1, -cur_alpha - 1, -cur_alpha, 1, true, nnue);
                        if s > cur_alpha && s < beta {
                            s = -self.pvs(game, d - 1, -beta, -cur_alpha, 1, true, nnue);
                        }
                        s
                    };
                    game.unmake_move(mv, undo);
                    if self.aborted {
                        break;
                    }
                    if sc > iter_best_score {
                        iter_best_score = sc;
                        iter_best_move = mv;
                    }
                    if sc > cur_alpha {
                        cur_alpha = sc;
                    }
                    if cur_alpha >= beta {
                        break;
                    }
                }

                if self.aborted {
                    break;
                }
                if iter_best_score <= alpha && alpha > -INF {
                    alpha = -INF;
                    continue;
                }
                if iter_best_score >= beta && beta < INF {
                    beta = INF;
                    continue;
                }
                best_move = Some(iter_best_move);
                best_score = iter_best_score;
                completed_depth = d;
                break;
            }

            if self.aborted || best_score.abs() >= MATE_SCORE - 100 {
                break;
            }
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: completed_depth.max(1),
            nodes: self.nodes,
            qnodes: self.qnodes,
            tt_hits: self.tt_hits,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}
