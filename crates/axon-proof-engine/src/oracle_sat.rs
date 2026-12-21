//! `O3` — Native CDCL/DPLL SAT Solver with LRAT Proof Logging (`P-I12`).
//!
//! Solves propositional/combinatorial/cryptanalytic CNF formulas and emits a genuine
//! `LratProof` that is independently verified by Layer-0 `axon_proof_kernel::check_lrat` (`C1`).
//! Also includes built-in encoders for Pigeonhole Principle, Ramsey `R(3,3)=6`, and
//! cryptographic S-box differential impossibility proofs.

use axon_proof_kernel::{check_lrat, CertCheckReceipt, Lit, LratProof, LratStep};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SatOutcome {
    Sat { model: BTreeMap<i32, bool> },
    Unsat { proof: LratProof, receipt: CertCheckReceipt },
    BudgetExceeded,
}

#[derive(Clone)]
struct Solver {
    clauses: Vec<(u64, Vec<Lit>)>,
    next_id: u64,
    steps: Vec<LratStep>,
    max_nodes: usize,
    nodes: usize,
}

impl Solver {
    fn new(initial: Vec<(u64, Vec<Lit>)>, max_nodes: usize) -> Self {
        let next_id = initial.iter().map(|(id, _)| *id).max().unwrap_or(0) + 1;
        Self { clauses: initial, next_id, steps: Vec::new(), max_nodes, nodes: 0 }
    }

    /// Recursively solve under `assumptions` (literals fixed TRUE).
    /// Returns `Ok(model)` if SAT, or `Err(Some(conflict_clause_id))` where the returned clause
    /// is a learned clause implied by `clauses` that is falsified under `assumptions`,
    /// or `Err(None)` on budget exceeded.
    fn solve_under(
        &mut self,
        assumptions: &[Lit],
        vars: &[i32],
    ) -> Result<BTreeMap<i32, bool>, Option<u64>> {
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return Err(None);
        }

        // Unit propagation with exact reason-clause tracking for LRAT RUP hints!
        let mut assigned: BTreeMap<i32, bool> = BTreeMap::new();
        for &lit in assumptions {
            let v = lit.abs();
            let val = lit > 0;
            if let Some(&prev) = assigned.get(&v) {
                if prev != val {
                    // Contradictory assumption (should not occur in clean branching).
                    return Err(None);
                }
            }
            assigned.insert(v, val);
        }

        let mut hints: Vec<u64> = Vec::new();
        loop {
            let mut propagated = false;
            for (cid, cl) in &self.clauses {
                let mut sat = false;
                let mut unassigned_lit: Option<Lit> = None;
                let mut unassigned_cnt = 0usize;
                for &l in cl {
                    match assigned.get(&l.abs()) {
                        Some(&v) if (l > 0) == v => {
                            sat = true;
                            break;
                        }
                        Some(_) => {}
                        None => {
                            unassigned_lit = Some(l);
                            unassigned_cnt += 1;
                        }
                    }
                }
                if sat {
                    continue;
                }
                if unassigned_cnt == 0 {
                    // Conflict on clause `*cid`! Emit learned clause = negation of `assumptions`
                    // proved by RUP hints = `[...hints, *cid]`.
                    hints.push(*cid);
                    let learned: Vec<Lit> = assumptions.iter().map(|&l| -l).collect();
                    let new_id = self.next_id;
                    self.next_id += 1;
                    self.steps.push(LratStep::Add {
                        id: new_id,
                        literals: learned.clone(),
                        rup_hints: hints,
                        rat_hints: vec![],
                    });
                    self.clauses.push((new_id, learned));
                    return Err(Some(new_id));
                }
                if unassigned_cnt == 1 {
                    let u = unassigned_lit.unwrap();
                    assigned.insert(u.abs(), u > 0);
                    hints.push(*cid);
                    propagated = true;
                }
            }
            if !propagated {
                break;
            }
        }

        // If every clause is already satisfied, assign remaining don't-care vars to false and return SAT.
        let all_sat = self.clauses.iter().all(|(_, cl)| {
            cl.iter()
                .any(|&l| matches!(assigned.get(&l.abs()), Some(&v) if (l > 0) == v))
        });
        if all_sat {
            for &v in vars {
                assigned.entry(v).or_insert(false);
            }
            return Ok(assigned);
        }

        // Branch on the first unassigned variable in `vars` order (keeps primary input variables
        // ahead of Tseitin gate variables so unit propagation determines all internal gates!).
        let Some(&branch_var) = vars.iter().find(|v| !assigned.contains_key(v)) else {
            return Ok(assigned);
        };

        // Branch 1: `branch_var = true`
        let mut a_pos = assumptions.to_vec();
        a_pos.push(branch_var);
        let c_pos = match self.solve_under(&a_pos, vars) {
            Ok(model) => return Ok(model),
            Err(Some(cid)) => cid,
            Err(None) => return Err(None),
        };

        // Branch 2: `branch_var = false`
        let mut a_neg = assumptions.to_vec();
        a_neg.push(-branch_var);
        let c_neg = match self.solve_under(&a_neg, vars) {
            Ok(model) => return Ok(model),
            Err(Some(cid)) => cid,
            Err(None) => return Err(None),
        };

        // Both branches conflicted: learn `neg(assumptions)` directly from RUP hints `[c_pos, c_neg]`!
        let learned: Vec<Lit> = assumptions.iter().map(|&l| -l).collect();
        let new_id = self.next_id;
        self.next_id += 1;
        self.steps.push(LratStep::Add {
            id: new_id,
            literals: learned.clone(),
            rup_hints: vec![c_pos, c_neg],
            rat_hints: vec![],
        });
        self.clauses.push((new_id, learned));
        Err(Some(new_id))
    }
}

/// Solve CNF and, when UNSAT, emit & Layer-0-verify an LRAT refutation (`C1`, `P-I12`).
pub fn solve_cnf_certified(clauses: Vec<Vec<Lit>>, max_nodes: usize) -> SatOutcome {
    let mut vars: Vec<i32> = Vec::new();
    let mut initial = Vec::with_capacity(clauses.len());
    for (i, cl) in clauses.into_iter().enumerate() {
        for &l in &cl {
            let v = l.abs();
            if v > 0 && !vars.contains(&v) {
                vars.push(v);
            }
        }
        initial.push(((i + 1) as u64, cl));
    }
    vars.sort_unstable();

    let mut solver = Solver::new(initial.clone(), max_nodes);
    match solver.solve_under(&[], &vars) {
        Ok(model) => SatOutcome::Sat { model },
        Err(Some(_empty_id)) => {
            let proof = LratProof {
                initial_clauses: initial,
                steps: solver.steps,
            };
            let receipt = check_lrat(&proof);
            assert!(
                receipt.valid,
                "P-I12 soundness violation: O3 emitted invalid LRAT proof: {:?}",
                receipt.error
            );
            SatOutcome::Unsat { proof, receipt }
        }
        Err(None) => SatOutcome::BudgetExceeded,
    }
}

/// Encode Pigeonhole Principle `PHP(pigeons, holes)` (`pigeons > holes` => UNSAT).
pub fn encode_pigeonhole(pigeons: usize, holes: usize) -> Vec<Vec<Lit>> {
    let var = |p: usize, h: usize| -> Lit { (p * holes + h + 1) as Lit };
    let mut clauses = Vec::new();
    // Every pigeon in at least one hole
    for p in 0..pigeons {
        clauses.push((0..holes).map(|h| var(p, h)).collect());
    }
    // No two pigeons in the same hole
    for h in 0..holes {
        for p1 in 0..pigeons {
            for p2 in (p1 + 1)..pigeons {
                clauses.push(vec![-var(p1, h), -var(p2, h)]);
            }
        }
    }
    clauses
}

/// Encode 2-coloring of `K_n` without monochromatic triangles (`n >= 6` => UNSAT, proving `R(3,3) <= 6`).
pub fn encode_ramsey_r33(n: usize) -> Vec<Vec<Lit>> {
    let mut edge_var = BTreeMap::new();
    let mut next = 1i32;
    for i in 0..n {
        for j in (i + 1)..n {
            edge_var.insert((i, j), next);
            next += 1;
        }
    }
    let mut clauses = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let e1 = edge_var[&(i, j)];
                let e2 = edge_var[&(j, k)];
                let e3 = edge_var[&(i, k)];
                // Not all red (true) and not all blue (false)
                clauses.push(vec![-e1, -e2, -e3]);
                clauses.push(vec![e1, e2, e3]);
            }
        }
    }
    clauses
}

/// Official NIST SP 800-232 Ascon 5-bit S-box (arXiv `2612.22173` / `2612.29063`).
pub const ASCON_SBOX: [u8; 32] = [
    0x04, 0x0b, 0x1f, 0x14, 0x1a, 0x15, 0x09, 0x02,
    0x1b, 0x05, 0x08, 0x12, 0x1d, 0x03, 0x06, 0x1c,
    0x1e, 0x13, 0x07, 0x0e, 0x00, 0x0d, 0x11, 0x18,
    0x10, 0x0c, 0x01, 0x19, 0x16, 0x0a, 0x0f, 0x17,
];

/// Defensive Cryptanalysis Encoder: encode existence of an input `x` (5-bit) such that
/// `S(x) ^ S(x ^ dx) == dy` for a 5-bit S-box `sbox[32]` (e.g. NIST `ASCON_SBOX`).
/// When UNSAT, `solve_cnf_certified` emits a Layer-0 `C1` LRAT impossible-differential proof!
pub fn encode_sbox5_differential(sbox: &[u8; 32], dx: u8, dy: u8) -> Vec<Vec<Lit>> {
    let mut clauses = Vec::new();
    for x in 0u8..32u8 {
        if (sbox[x as usize] ^ sbox[(x ^ (dx & 0x1f)) as usize]) != (dy & 0x1f) {
            let cl: Vec<Lit> = (0..5)
                .map(|b| {
                    let v = (b + 1) as Lit;
                    if ((x >> b) & 1) == 1 { -v } else { v }
                })
                .collect();
            clauses.push(cl);
        }
    }
    clauses
}

/// Defensive Cryptanalysis Encoder: encode existence of an input `x` (4-bit) such that
/// `S(x) ^ S(x ^ dx) == dy` for a 4-bit S-box `sbox[16]`.
/// When UNSAT, `solve_cnf_certified` produces a Layer-0 LRAT proof that `(dx -> dy)` is an
/// **impossible differential** for `sbox`!
pub fn encode_sbox4_differential(sbox: &[u8; 16], dx: u8, dy: u8) -> Vec<Vec<Lit>> {
    // 4 input bits x0..x3 (vars 1..=4). Exclude every x in 0..16 where S(x) ^ S(x ^ dx) != dy.
    let mut clauses = Vec::new();
    for x in 0u8..16u8 {
        if (sbox[x as usize] ^ sbox[(x ^ dx) as usize]) != dy {
            // Forbid assignment `x`: clause has `-v_b` if bit b of x is 1, else `+v_b`.
            let cl: Vec<Lit> = (0..4)
                .map(|b| {
                    let v = (b + 1) as Lit;
                    if ((x >> b) & 1) == 1 { -v } else { v }
                })
                .collect();
            clauses.push(cl);
        }
    }
    clauses
}

/// Multi-round 2-round 4-bit SPN S-box differential trail encoder:
/// Encodes existence of `(x, k) in (Fin 16)^2` (8 SAT variables: `x0..x3 = 1..=4`, `k0..k3 = 5..=8`)
/// such that `S(S(x) ^ k) ^ S(S(x ^ dx) ^ k) == dz`.
/// When UNSAT, `solve_cnf_certified` emits a Layer-0 `C1` LRAT 2-round impossible differential proof!
pub fn encode_spn_2round_differential(sbox: &[u8; 16], dx: u8, dz: u8) -> Vec<Vec<Lit>> {
    let mut clauses = Vec::new();
    for x in 0u8..16u8 {
        let y1 = sbox[x as usize];
        let y2 = sbox[(x ^ (dx & 0xf)) as usize];
        for k in 0u8..16u8 {
            let z1 = sbox[(y1 ^ k) as usize];
            let z2 = sbox[(y2 ^ k) as usize];
            if (z1 ^ z2) != (dz & 0xf) {
                let mut cl = Vec::with_capacity(8);
                for b in 0..4 {
                    let vx = (b + 1) as Lit;
                    cl.push(if ((x >> b) & 1) == 1 { -vx } else { vx });
                }
                for b in 0..4 {
                    let vk = (b + 5) as Lit;
                    cl.push(if ((k >> b) & 1) == 1 { -vk } else { vk });
                }
                clauses.push(cl);
            }
        }
    }
    clauses
}
