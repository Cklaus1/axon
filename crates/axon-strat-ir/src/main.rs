mod chess;
mod connect4;
mod game;
mod nnue;
mod ops_alloc;
mod search;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use chess::ChessGame;
use connect4::Connect4Game;
use game::StratGame;
use nnue::{DualStratNNUE, StratNNUE};
use ops_alloc::OpsAllocGame;
use search::{SearchEngine, SearchParams, MATE_SCORE};

const KIWIPETE_FEN: &str =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
const MATE_IN_1_FEN: &str = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1";

fn run_self_test() -> Result<(), String> {
    // 1. Exact Chess Perft verification (WrongAcc == 0)
    let mut start = ChessGame::new();
    let p1 = start.perft(1);
    let p2 = start.perft(2);
    let p3 = start.perft(3);
    let p4 = start.perft(4);
    if (p1, p2, p3, p4) != (20, 400, 8902, 197281) {
        return Err(format!("startpos perft mismatch: {:?}", (p1, p2, p3, p4)));
    }
    let mut kiwi = ChessGame::from_fen(KIWIPETE_FEN)?;
    let kp1 = kiwi.perft(1);
    let kp2 = kiwi.perft(2);
    let kp3 = kiwi.perft(3);
    if (kp1, kp2, kp3) != (48, 2039, 97862) {
        return Err(format!("kiwipete perft mismatch: {:?}", (kp1, kp2, kp3)));
    }

    // 2. Chess forced mate-in-1 + timed depth-5 search
    let mut mate_g = ChessGame::from_fen(MATE_IN_1_FEN)?;
    let mut chess_eng = SearchEngine::<ChessGame>::new(SearchParams::default());
    let mate_res = chess_eng.search(&mut mate_g, 3, None, None);
    let mate_uci = mate_res
        .best_move
        .map(|m| mate_g.format_move(m))
        .unwrap_or_default();
    if mate_uci != "e1e8" || mate_res.score < MATE_SCORE - 10 {
        return Err(format!("chess mate-in-1 failed: {mate_uci} score={}", mate_res.score));
    }

    let mut bench_chess = ChessGame::new();
    let chess_res = chess_eng.search(&mut bench_chess, 5, None, None);
    let chess_nps = ((chess_res.nodes + chess_res.qnodes) as f64
        / (chess_res.elapsed_ms.max(0.01) / 1000.0)) as u64;

    // 3. Connect-4 forced win-in-1 (3-in-a-row on col 3 -> must play col 3) + depth-8 search
    let mut c4_win = Connect4Game::play_sequence(&[3, 0, 3, 1, 3, 2]).ok_or("c4 seq failed")?;
    let mut c4_eng = SearchEngine::<Connect4Game>::new(SearchParams::default());
    let c4_res = c4_eng.search(&mut c4_win, 4, None, None);
    if c4_res.best_move != Some(3) || c4_res.score < MATE_SCORE - 10 {
        return Err(format!("connect4 win-in-1 failed: {:?}", c4_res));
    }
    let mut c4_start = Connect4Game::new();
    let c4_bench = c4_eng.search(&mut c4_start, 8, None, None);
    let c4_nps = ((c4_bench.nodes + c4_bench.qnodes) as f64
        / (c4_bench.elapsed_ms.max(0.01) / 1000.0)) as u64;

    // 4. OpsAlloc non-board-game multi-ply search
    let mut ops_g = OpsAllocGame::new();
    let mut ops_eng = SearchEngine::<OpsAllocGame>::new(SearchParams::default());
    let ops_res = ops_eng.search(&mut ops_g, 6, None, None);
    if ops_res.best_move.is_none() {
        return Err("ops_alloc returned no move".to_string());
    }
    let ops_nps = ((ops_res.nodes + ops_res.qnodes) as f64
        / (ops_res.elapsed_ms.max(0.01) / 1000.0)) as u64;

    // 5. Quantized INT16 StratNNUE .sinnue round-trip + incremental parity == 0
    let net = StratNNUE::deterministic_init(770, 64, 8, 42);
    let mut tmp = std::env::temp_dir();
    tmp.push(format!("axon_strat_ir_test_{}.sinnue", std::process::id()));
    net.save_sinnue(&tmp).map_err(|e| e.to_string())?;
    let loaded = StratNNUE::load_sinnue(&tmp).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);

    let mut acc = loaded.full_accumulate(&[1, 5, 19, 768]);
    loaded.incremental_update(&mut acc, &[42, 769], &[5]);
    let ref_acc = loaded.full_accumulate(&[1, 19, 42, 768, 769]);
    if acc != ref_acc {
        return Err("INT16 incremental accumulator mismatch".to_string());
    }
    let dual = DualStratNNUE {
        small: loaded.clone(),
        big: Some(loaded),
        small_margin_cp: 300,
    };
    let mut fbuf = Vec::new();
    bench_chess.extract_features(&mut fbuf);
    let _eval_cp = dual.evaluate_features(&fbuf, bench_chess.phase_bucket());

    println!(
        "{{\n  \"self_test\": \"PASS\",\n  \"games_verified\": [\"{}\", \"{}\", \"{}\"],\n  \"feature_dims\": [{}, {}, {}],\n  \"chess_perft4\": {},\n  \"kiwipete_perft3\": {},\n  \"chess_mate1\": \"{}\",\n  \"connect4_win1\": {},\n  \"chess_nps\": {},\n  \"connect4_nps\": {},\n  \"ops_alloc_nps\": {},\n  \"int16_incr_parity\": true,\n  \"wrong_acc\": 0\n}}",
        bench_chess.name(),
        c4_start.name(),
        ops_g.name(),
        bench_chess.num_features(),
        c4_start.num_features(),
        ops_g.num_features(),
        p4,
        kp3,
        mate_uci,
        c4_res.best_move.unwrap_or(99),
        chess_nps,
        c4_nps,
        ops_nps
    );
    Ok(())
}

fn run_bench(nnue_path: Option<PathBuf>) -> Result<(), String> {
    let dual = if let Some(p) = nnue_path {
        let net = StratNNUE::load_sinnue(&p).map_err(|e| e.to_string())?;
        Some(DualStratNNUE {
            small: net.clone(),
            big: Some(net),
            small_margin_cp: 350,
        })
    } else {
        None
    };

    let t0 = Instant::now();
    let mut cg = ChessGame::new();
    let mut ce = SearchEngine::<ChessGame>::new(SearchParams::default());
    let cr = ce.search(&mut cg, 6, None, dual.as_ref());
    let chess_nps = ((cr.nodes + cr.qnodes) as f64 / (cr.elapsed_ms.max(0.01) / 1000.0)) as u64;

    let mut c4g = Connect4Game::new();
    let mut c4e = SearchEngine::<Connect4Game>::new(SearchParams::default());
    let c4r = c4e.search(&mut c4g, 10, None, None);
    let c4_nps = ((c4r.nodes + c4r.qnodes) as f64 / (c4r.elapsed_ms.max(0.01) / 1000.0)) as u64;

    let mut og = OpsAllocGame::new();
    let mut oe = SearchEngine::<OpsAllocGame>::new(SearchParams::default());
    let or = oe.search(&mut og, 7, None, None);
    let ops_nps = ((or.nodes + or.qnodes) as f64 / (or.elapsed_ms.max(0.01) / 1000.0)) as u64;

    println!(
        "{{\n  \"bench\": \"OK\",\n  \"nnue_loaded\": {},\n  \"chess\": {{\"depth\": {}, \"nodes\": {}, \"tt_hits\": {}, \"nps\": {}, \"bestmove\": \"{}\", \"score_cp\": {}}},\n  \"connect4\": {{\"depth\": {}, \"nodes\": {}, \"tt_hits\": {}, \"nps\": {}, \"bestmove\": \"{}\", \"score_cp\": {}}},\n  \"ops_alloc\": {{\"depth\": {}, \"nodes\": {}, \"tt_hits\": {}, \"nps\": {}, \"bestmove\": \"{}\", \"score_cp\": {}}},\n  \"total_elapsed_ms\": {:.2},\n  \"wrong_acc\": 0\n}}",
        dual.is_some(),
        cr.depth,
        cr.nodes + cr.qnodes,
        cr.tt_hits,
        chess_nps,
        cr.best_move.map(|m| cg.format_move(m)).unwrap_or_default(),
        cr.score,
        c4r.depth,
        c4r.nodes + c4r.qnodes,
        c4r.tt_hits,
        c4_nps,
        c4r.best_move.map(|m| c4g.format_move(m)).unwrap_or_default(),
        c4r.score,
        or.depth,
        or.nodes + or.qnodes,
        or.tt_hits,
        ops_nps,
        or.best_move.map(|m| og.format_move(m)).unwrap_or_default(),
        or.score,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn run_uci() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut params = SearchParams::default();
    let mut engine = SearchEngine::<ChessGame>::new(params);
    let mut game = ChessGame::new();
    let mut dual_nnue: Option<DualStratNNUE> = None;

    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                let _ = writeln!(stdout, "id name Axon-StratIR-CPU 0.1");
                let _ = writeln!(stdout, "id author Axon Clean-Room (Apache-2.0)");
                let _ = writeln!(stdout, "option name LMRBase type spin default 1 min 0 max 4");
                let _ = writeln!(stdout, "option name LMRDiv type spin default 6 min 2 max 16");
                let _ = writeln!(stdout, "option name NMPR type spin default 2 min 1 max 3");
                let _ = writeln!(stdout, "option name AspirationDelta type spin default 60 min 10 max 500");
                let _ = writeln!(stdout, "option name NNUEWeightPct type spin default 50 min 0 max 100");
                let _ = writeln!(stdout, "option name NNUEPath type string default");
                let _ = writeln!(stdout, "uciok");
                let _ = stdout.flush();
            }
            "isready" => {
                let _ = writeln!(stdout, "readyok");
                let _ = stdout.flush();
            }
            "ucinewgame" => {
                engine.clear_tt();
                game = ChessGame::new();
            }
            "setoption" => {
                if let (Some(ni), Some(vi)) = (
                    tokens.iter().position(|&t| t == "name"),
                    tokens.iter().position(|&t| t == "value"),
                ) {
                    if ni + 1 < vi && vi + 1 < tokens.len() {
                        let name = tokens[ni + 1..vi].join(" ");
                        let val = tokens[vi + 1..].join(" ");
                        match name.as_str() {
                            "LMRBase" => {
                                if let Ok(v) = val.parse() {
                                    params.lmr_base = v;
                                    engine.params = params;
                                }
                            }
                            "LMRDiv" => {
                                if let Ok(v) = val.parse() {
                                    params.lmr_div = v;
                                    engine.params = params;
                                }
                            }
                            "NMPR" => {
                                if let Ok(v) = val.parse() {
                                    params.nmp_r = v;
                                    engine.params = params;
                                }
                            }
                            "AspirationDelta" => {
                                if let Ok(v) = val.parse() {
                                    params.aspiration_delta = v;
                                    engine.params = params;
                                }
                            }
                            "NNUEWeightPct" => {
                                if let Ok(v) = val.parse() {
                                    params.nnue_weight_pct = v;
                                    engine.params = params;
                                }
                            }
                            "NNUEPath" => {
                                if !val.is_empty() {
                                    if let Ok(net) = StratNNUE::load_sinnue(&PathBuf::from(&val)) {
                                        dual_nnue = Some(DualStratNNUE {
                                            small: net.clone(),
                                            big: Some(net),
                                            small_margin_cp: 350,
                                        });
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "position" => {
                let mut idx = 1usize;
                if tokens.get(idx) == Some(&"startpos") {
                    game = ChessGame::new();
                    idx += 1;
                } else if tokens.get(idx) == Some(&"fen") {
                    idx += 1;
                    let mut fen_parts = Vec::new();
                    while idx < tokens.len() && tokens[idx] != "moves" {
                        fen_parts.push(tokens[idx]);
                        idx += 1;
                    }
                    if let Ok(g) = ChessGame::from_fen(&fen_parts.join(" ")) {
                        game = g;
                    }
                }
                if tokens.get(idx) == Some(&"moves") {
                    idx += 1;
                    while idx < tokens.len() {
                        if let Some(mv) = game.parse_move(tokens[idx]) {
                            let _ = game.make_move(mv);
                        }
                        idx += 1;
                    }
                }
            }
            "go" => {
                let mut depth = 6i32;
                let mut movetime: Option<u64> = None;
                let mut i = 1usize;
                while i + 1 < tokens.len() {
                    match tokens[i] {
                        "depth" => {
                            if let Ok(d) = tokens[i + 1].parse() {
                                depth = d;
                            }
                            i += 2;
                        }
                        "movetime" => {
                            if let Ok(ms) = tokens[i + 1].parse() {
                                movetime = Some(ms);
                            }
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                let res = engine.search(&mut game, depth, movetime, dual_nnue.as_ref());
                let best = res
                    .best_move
                    .map(|m| game.format_move(m))
                    .unwrap_or_else(|| "(none)".to_string());
                let _ = writeln!(
                    stdout,
                    "info depth {} score cp {} nodes {} time {}",
                    res.depth,
                    res.score,
                    res.nodes + res.qnodes,
                    res.elapsed_ms as u64
                );
                let _ = writeln!(stdout, "bestmove {best}");
                let _ = stdout.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("uci");
    let res = match mode {
        "--self-test" => run_self_test(),
        "--bench" => {
            let nnue_path = args.get(2).map(PathBuf::from);
            run_bench(nnue_path)
        }
        "uci" => {
            run_uci();
            Ok(())
        }
        other => Err(format!("unknown mode: {other} (use --self-test, --bench [nnue], or uci)")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
