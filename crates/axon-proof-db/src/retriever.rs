//! Hybrid Structural Term-Graph + Weighted Token Premise Retriever (`< 1 ms` over `amdb`).

use crate::amdb::MathDb;
use axon_proof_kernel::{ExprNode, TermId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PremiseHit {
    pub name: String,
    pub pack: String,
    pub domain: String,
    pub score: f64,
    pub decl_hash: String,
    pub statement_text: String,
}

#[derive(Clone, Debug, Default)]
pub struct PremiseIndex {
    entries: Vec<IndexedPremise>,
    idf: HashMap<String, f64>,
    inverted: HashMap<String, Vec<usize>>,
}

#[derive(Clone, Debug)]
struct IndexedPremise {
    name: String,
    pack: String,
    domain: String,
    decl_hash: String,
    statement_text: String,
    features: HashMap<String, f64>,
    norm: f64,
}

impl PremiseIndex {
    pub fn build(db: &MathDb) -> Self {
        let mut raw: Vec<(String, String, String, String, String, HashMap<String, f64>)> =
            Vec::with_capacity(db.meta.len());
        let mut df: HashMap<String, usize> = HashMap::new();

        for (name, meta) in &db.meta {
            let mut feats = extract_text_features(&meta.statement_text, &meta.tags, &meta.domain);
            if let Some(decl) = db.env.decls.get(name) {
                extract_term_features(&db.env, decl.ty(), &mut feats);
            }
            for k in feats.keys() {
                *df.entry(k.clone()).or_insert(0) += 1;
            }
            raw.push((
                name.clone(),
                meta.pack.clone(),
                meta.domain.clone(),
                meta.decl_hash.clone(),
                meta.statement_text.clone(),
                feats,
            ));
        }

        let n_docs = raw.len().max(1) as f64;
        let idf: HashMap<String, f64> = df
            .into_iter()
            .map(|(k, c)| (k, ((n_docs + 1.0) / (c as f64 + 1.0)).ln() + 1.0))
            .collect();

        let mut entries = Vec::with_capacity(raw.len());
        let mut inverted: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, (name, pack, domain, decl_hash, statement_text, feats)) in raw.into_iter().enumerate() {
            let mut weighted = HashMap::with_capacity(feats.len());
            let mut norm_sq = 0.0f64;
            for (k, tf) in feats {
                let w = tf * idf.get(&k).copied().unwrap_or(1.0);
                norm_sq += w * w;
                inverted.entry(k.clone()).or_default().push(idx);
                weighted.insert(k, w);
            }
            entries.push(IndexedPremise {
                name,
                pack,
                domain,
                decl_hash,
                statement_text,
                features: weighted,
                norm: norm_sq.sqrt().max(1e-9),
            });
        }

        Self { entries, idf, inverted }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Retrieve top-k most relevant premises via inverted-index TF-IDF cosine similarity.
    pub fn query(&self, goal_text: &str, domain_hint: Option<&str>, k: usize) -> Vec<PremiseHit> {
        let tags: Vec<String> = domain_hint.map(|d| vec![d.to_string()]).unwrap_or_default();
        let raw_q = extract_text_features(goal_text, &tags, domain_hint.unwrap_or(""));
        let mut q_vec = HashMap::with_capacity(raw_q.len());
        let mut q_norm_sq = 0.0f64;
        let mut candidates = HashSet::new();

        let n_entries = self.entries.len();
        for (feat, tf) in raw_q {
            let w = tf * self.idf.get(&feat).copied().unwrap_or(1.0);
            q_norm_sq += w * w;
            if let Some(list) = self.inverted.get(&feat) {
                // Prune ultra-high-DF stop tokens (>20% of corpus) on large AMDBs to avoid O(N) fanout!
                if n_entries < 100 || list.len() * 5 <= n_entries {
                    for &idx in list {
                        candidates.insert(idx);
                    }
                }
            }
            q_vec.insert(feat, w);
        }
        let q_norm = q_norm_sq.sqrt().max(1e-9);

        let mut scored: Vec<(f64, &IndexedPremise)> = candidates
            .into_iter()
            .map(|idx| {
                let e = &self.entries[idx];
                let mut dot = 0.0f64;
                for (feat, qw) in &q_vec {
                    if let Some(ew) = e.features.get(feat) {
                        dot += qw * ew;
                    }
                }
                let cos = dot / (q_norm * e.norm);
                (cos, e)
            })
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        scored
            .into_iter()
            .take(k)
            .map(|(score, e)| PremiseHit {
                name: e.name.clone(),
                pack: e.pack.clone(),
                domain: e.domain.clone(),
                score: (score * 10000.0).round() / 10000.0,
                decl_hash: e.decl_hash.clone(),
                statement_text: e.statement_text.clone(),
            })
            .collect()
    }
}

fn extract_text_features(text: &str, tags: &[String], domain: &str) -> HashMap<String, f64> {
    let mut feats: HashMap<String, f64> = HashMap::new();
    for tok in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.') {
        let t = tok.trim().to_ascii_lowercase();
        if t.len() >= 2 {
            *feats.entry(format!("tok:{t}")).or_insert(0.0) += 1.0;
        }
    }
    for (op, name) in [
        ("<=", "op:le"),
        (">=", "op:ge"),
        ("==", "op:eq"),
        ("!=", "op:ne"),
        ("^", "op:pow"),
        ("*", "op:mul"),
        ("+", "op:add"),
        ("-", "op:sub"),
        ("/", "op:div"),
        ("%", "op:mod"),
    ] {
        if text.contains(op) {
            *feats.entry(name.to_string()).or_insert(0.0) += 1.5;
        }
    }
    for tag in tags {
        *feats.entry(format!("tag:{}", tag.to_ascii_lowercase())).or_insert(0.0) += 2.0;
    }
    if !domain.is_empty() {
        *feats.entry(format!("dom:{}", domain.to_ascii_lowercase())).or_insert(0.0) += 2.0;
    }
    feats
}

fn extract_term_features(env: &axon_proof_kernel::KernelEnv, root: TermId, out: &mut HashMap<String, f64>) {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match env.arena.get(cur) {
            ExprNode::Const(n, _) => {
                *out.entry(format!("const:{n}")).or_insert(0.0) += 2.0;
            }
            ExprNode::App(f, a) => {
                stack.push(*f);
                stack.push(*a);
            }
            ExprNode::Pi(_, d, c, _) | ExprNode::Lam(_, d, c, _) => {
                *out.entry("ast:binder".into()).or_insert(0.0) += 0.5;
                stack.push(*d);
                stack.push(*c);
            }
            ExprNode::Let(_, t, v, b) => {
                stack.push(*t);
                stack.push(*v);
                stack.push(*b);
            }
            ExprNode::Proj(s, _, t) => {
                *out.entry(format!("proj:{s}")).or_insert(0.0) += 1.5;
                stack.push(*t);
            }
            _ => {}
        }
    }
}
