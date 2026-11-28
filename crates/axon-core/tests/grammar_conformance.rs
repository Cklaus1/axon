//! LV-1 conformance of `axon grammar` (`axon_core::grammar::GRAMMAR`, the xgrammar/GBNF text CERE
//! constrains generation with) against the language `axon_core`'s own lexer and parser accept.
//!
//! Stdlib-only test harness:
//! - a parser for the GBNF subset the grammar uses (`name ::= ...`, `|`, sequences, `( )`, `?` `*` `+`
//!   `{m}` `{m,}` `{m,n}`, string literals and character classes with escapes, `#` comments);
//! - an Earley recognizer over characters (test 1 pins its semantics on toy grammars);
//! - a seeded, depth-bounded, coverage-guided random sampler (xorshift) over the grammar.
//!
//! Tests: 1 recognizer units, 2 completeness (fixtures + card examples), 3 soundness (2,000 samples
//! lex+parse), 4 size cap, 5 strictness record (counts only), the `axon grammar` CLI, and the
//! ignored `dump_samples` (xgrammar cross-check input).

use std::collections::{HashMap, HashSet};

// ===================================================================================================
// GBNF subset: parser
// ===================================================================================================

#[derive(Clone, Debug)]
enum Node {
    Lit(String),
    Class {
        neg: bool,
        ranges: Vec<(char, char)>,
    },
    /// Rule reference: name, index (filled by `resolve`).
    Ref(String, usize),
    Seq(Vec<Node>),
    /// Alternation; the id keys sampler coverage.
    Alt(usize, Vec<Node>),
    /// Repetition `{min, max}` (`None` = unbounded); the id keys sampler coverage.
    Rep(usize, Box<Node>, u32, Option<u32>),
}

#[derive(Debug)]
struct Grammar {
    names: Vec<String>,
    bodies: Vec<Node>,
    /// Number of `Alt`/`Rep` ids handed out.
    ids: usize,
}

struct GParser {
    s: Vec<char>,
    i: usize,
    ids: usize,
}

impl GParser {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        let line = self.s[..self.i.min(self.s.len())]
            .iter()
            .filter(|&&c| c == '\n')
            .count()
            + 1;
        Err(format!("gbnf line {line}: {msg}"))
    }

    fn skip(&mut self) {
        loop {
            while self.peek().is_some_and(char::is_whitespace) {
                self.i += 1;
            }
            if self.peek() == Some('#') {
                while self.peek().is_some_and(|c| c != '\n') {
                    self.i += 1;
                }
            } else {
                return;
            }
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        let l: Vec<char> = lit.chars().collect();
        if self.s[self.i..].starts_with(&l) {
            self.i += l.len();
            true
        } else {
            false
        }
    }

    fn ident(&mut self) -> Option<String> {
        let start = self.i;
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        {
            self.i += 1;
        }
        (self.i > start).then(|| self.s[start..self.i].iter().collect())
    }

    /// Lookahead: `name ::=` starts the next rule.
    fn at_rule_start(&mut self) -> bool {
        let save = self.i;
        let ok = self.ident().is_some() && {
            self.skip();
            self.eat("::=")
        };
        self.i = save;
        ok
    }

    fn id(&mut self) -> usize {
        self.ids += 1;
        self.ids - 1
    }

    fn alt(&mut self) -> Result<Node, String> {
        let mut v = vec![self.seq()?];
        loop {
            self.skip();
            if self.peek() == Some('|') {
                self.i += 1;
                v.push(self.seq()?);
            } else {
                break;
            }
        }
        Ok(if v.len() == 1 {
            v.pop().unwrap()
        } else {
            Node::Alt(self.id(), v)
        })
    }

    fn seq(&mut self) -> Result<Node, String> {
        let mut v = Vec::new();
        loop {
            self.skip();
            match self.peek() {
                None | Some(')') | Some('|') => break,
                _ if self.at_rule_start() => break,
                _ => v.push(self.postfix()?),
            }
        }
        Ok(if v.len() == 1 {
            v.pop().unwrap()
        } else {
            Node::Seq(v)
        })
    }

    fn number(&mut self) -> Result<u32, String> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        match self.s[start..self.i].iter().collect::<String>().parse() {
            Ok(n) => Ok(n),
            Err(_) => self.err("expected a repetition count"),
        }
    }

    fn postfix(&mut self) -> Result<Node, String> {
        let mut n = self.primary()?;
        loop {
            n = match self.peek() {
                Some('?') => {
                    self.i += 1;
                    Node::Rep(self.id(), Box::new(n), 0, Some(1))
                }
                Some('*') => {
                    self.i += 1;
                    Node::Rep(self.id(), Box::new(n), 0, None)
                }
                Some('+') => {
                    self.i += 1;
                    Node::Rep(self.id(), Box::new(n), 1, None)
                }
                Some('{') => {
                    self.i += 1;
                    let lo = self.number()?;
                    let hi = if self.eat(",") {
                        if self.peek() == Some('}') {
                            None
                        } else {
                            Some(self.number()?)
                        }
                    } else {
                        Some(lo)
                    };
                    if !self.eat("}") {
                        return self.err("expected `}` closing a repetition");
                    }
                    if hi.is_some_and(|h| h < lo) {
                        return self.err("repetition max < min");
                    }
                    Node::Rep(self.id(), Box::new(n), lo, hi)
                }
                _ => return Ok(n),
            };
        }
    }

    fn hex(&mut self, digits: usize) -> Result<char, String> {
        let end = self.i + digits;
        if end > self.s.len() {
            return self.err("truncated hex escape");
        }
        let h: String = self.s[self.i..end].iter().collect();
        self.i = end;
        match u32::from_str_radix(&h, 16).ok().and_then(char::from_u32) {
            Some(c) => Ok(c),
            None => self.err("bad hex escape"),
        }
    }

    /// The character after a `\`.
    fn escape(&mut self) -> Result<char, String> {
        let Some(c) = self.peek() else {
            return self.err("dangling `\\`");
        };
        self.i += 1;
        Ok(match c {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '\\' | '"' | '[' | ']' | '-' | '^' | '/' | '\'' => c,
            'x' => self.hex(2)?,
            'u' => self.hex(4)?,
            'U' => self.hex(8)?,
            _ => return self.err(&format!("unknown escape `\\{c}`")),
        })
    }

    fn class_char(&mut self) -> Result<char, String> {
        match self.peek() {
            None => self.err("unterminated character class"),
            Some('\\') => {
                self.i += 1;
                self.escape()
            }
            Some(c) => {
                self.i += 1;
                Ok(c)
            }
        }
    }

    fn primary(&mut self) -> Result<Node, String> {
        match self.peek() {
            Some('"') => {
                self.i += 1;
                let mut s = String::new();
                loop {
                    match self.peek() {
                        None => return self.err("unterminated string literal"),
                        Some('"') => {
                            self.i += 1;
                            return Ok(Node::Lit(s));
                        }
                        Some('\\') => {
                            self.i += 1;
                            s.push(self.escape()?);
                        }
                        Some(c) => {
                            self.i += 1;
                            s.push(c);
                        }
                    }
                }
            }
            Some('[') => {
                self.i += 1;
                let neg = self.eat("^");
                let mut ranges = Vec::new();
                while self.peek() != Some(']') {
                    let lo = self.class_char()?;
                    let hi = if self.peek() == Some('-') && self.s.get(self.i + 1) != Some(&']') {
                        self.i += 1;
                        self.class_char()?
                    } else {
                        lo
                    };
                    if hi < lo {
                        return self.err("character range reversed");
                    }
                    ranges.push((lo, hi));
                }
                self.i += 1;
                Ok(Node::Class { neg, ranges })
            }
            Some('(') => {
                self.i += 1;
                let n = self.alt()?;
                self.skip();
                if !self.eat(")") {
                    return self.err("expected `)`");
                }
                Ok(n)
            }
            _ => match self.ident() {
                Some(name) => Ok(Node::Ref(name, usize::MAX)),
                None => self.err(&format!("unexpected {:?}", self.peek())),
            },
        }
    }
}

fn resolve(n: &mut Node, index: &HashMap<String, usize>) -> Result<(), String> {
    match n {
        Node::Lit(_) | Node::Class { .. } => Ok(()),
        Node::Ref(name, r) => {
            *r = *index
                .get(name.as_str())
                .ok_or_else(|| format!("undefined rule `{name}`"))?;
            Ok(())
        }
        Node::Seq(v) | Node::Alt(_, v) => v.iter_mut().try_for_each(|x| resolve(x, index)),
        Node::Rep(_, x, _, _) => resolve(x, index),
    }
}

impl Grammar {
    fn parse(src: &str) -> Result<Grammar, String> {
        let mut p = GParser {
            s: src.chars().collect(),
            i: 0,
            ids: 0,
        };
        let mut names = Vec::new();
        let mut bodies = Vec::new();
        loop {
            p.skip();
            if p.peek().is_none() {
                break;
            }
            let Some(name) = p.ident() else {
                return p.err("expected a rule name");
            };
            p.skip();
            if !p.eat("::=") {
                return p.err(&format!("expected `::=` after `{name}`"));
            }
            if names.contains(&name) {
                return p.err(&format!("rule `{name}` defined twice"));
            }
            names.push(name);
            bodies.push(p.alt()?);
            p.skip();
            if p.peek() == Some(')') {
                return p.err("unbalanced `)`");
            }
        }
        let index: HashMap<String, usize> = names.iter().cloned().zip(0..).collect();
        for b in &mut bodies {
            resolve(b, &index)?;
        }
        if !index.contains_key("root") {
            return Err("no `root` rule".into());
        }
        Ok(Grammar {
            names,
            bodies,
            ids: p.ids,
        })
    }

    fn rule(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no rule `{name}`"))
    }
}

// ===================================================================================================
// Earley recognizer over characters
// ===================================================================================================

#[derive(Clone, Copy, Debug)]
enum Sym {
    T(u32),
    N(u32),
}

/// The grammar flattened to plain BNF: quantifiers and inner alternations become fresh nonterminals.
struct Bnf {
    lhs: Vec<u32>,
    rhs: Vec<Vec<Sym>>,
    by_lhs: Vec<Vec<u32>>,
    terms: Vec<(bool, Vec<(char, char)>)>,
    term_ids: HashMap<(bool, Vec<(char, char)>), u32>,
    nullable: Vec<bool>,
}

impl Bnf {
    fn new(g: &Grammar) -> Bnf {
        let mut b = Bnf {
            lhs: Vec::new(),
            rhs: Vec::new(),
            by_lhs: vec![Vec::new(); g.names.len()],
            terms: Vec::new(),
            term_ids: HashMap::new(),
            nullable: Vec::new(),
        };
        for (r, body) in g.bodies.iter().enumerate() {
            let alts: &[Node] = match body {
                Node::Alt(_, v) => v,
                other => std::slice::from_ref(other),
            };
            for a in alts {
                let mut seq = Vec::new();
                b.syms(a, &mut seq);
                b.add(r as u32, seq);
            }
        }
        b.nullable = vec![false; b.by_lhs.len()];
        loop {
            let mut changed = false;
            for p in 0..b.rhs.len() {
                let a = b.lhs[p] as usize;
                if !b.nullable[a]
                    && b.rhs[p]
                        .iter()
                        .all(|s| matches!(s, Sym::N(n) if b.nullable[*n as usize]))
                {
                    b.nullable[a] = true;
                    changed = true;
                }
            }
            if !changed {
                return b;
            }
        }
    }

    fn add(&mut self, lhs: u32, rhs: Vec<Sym>) {
        self.by_lhs[lhs as usize].push(self.rhs.len() as u32);
        self.lhs.push(lhs);
        self.rhs.push(rhs);
    }

    fn fresh(&mut self) -> u32 {
        self.by_lhs.push(Vec::new());
        (self.by_lhs.len() - 1) as u32
    }

    fn term(&mut self, neg: bool, ranges: Vec<(char, char)>) -> u32 {
        let key = (neg, ranges);
        if let Some(&t) = self.term_ids.get(&key) {
            return t;
        }
        let t = self.terms.len() as u32;
        self.terms.push(key.clone());
        self.term_ids.insert(key, t);
        t
    }

    fn syms(&mut self, n: &Node, out: &mut Vec<Sym>) {
        match n {
            Node::Lit(s) => {
                for c in s.chars() {
                    out.push(Sym::T(self.term(false, vec![(c, c)])));
                }
            }
            Node::Class { neg, ranges } => out.push(Sym::T(self.term(*neg, ranges.clone()))),
            Node::Ref(_, r) => out.push(Sym::N(*r as u32)),
            Node::Seq(v) => v.iter().for_each(|x| self.syms(x, out)),
            Node::Alt(_, v) => {
                let a = self.fresh();
                for x in v {
                    let mut s = Vec::new();
                    self.syms(x, &mut s);
                    self.add(a, s);
                }
                out.push(Sym::N(a));
            }
            Node::Rep(_, x, min, max) => {
                for _ in 0..*min {
                    self.syms(x, out);
                }
                match max {
                    None => {
                        // S ::= S x | ε  (left recursion: cheap for Earley)
                        let s = self.fresh();
                        let mut body = vec![Sym::N(s)];
                        self.syms(x, &mut body);
                        self.add(s, body);
                        self.add(s, Vec::new());
                        out.push(Sym::N(s));
                    }
                    Some(mx) => {
                        // Q_k ::= x Q_{k-1} | ε, unambiguous chain of (max - min) optional copies
                        let mut tail: Option<u32> = None;
                        for _ in *min..*mx {
                            let q = self.fresh();
                            let mut body = Vec::new();
                            self.syms(x, &mut body);
                            if let Some(t) = tail {
                                body.push(Sym::N(t));
                            }
                            self.add(q, body);
                            self.add(q, Vec::new());
                            tail = Some(q);
                        }
                        if let Some(t) = tail {
                            out.push(Sym::N(t));
                        }
                    }
                }
            }
        }
    }

    fn term_match(&self, t: u32, c: char) -> bool {
        let (neg, ranges) = &self.terms[t as usize];
        ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi) != *neg
    }

    /// `Ok` when `input` derives from nonterminal `start`; `Err(char offset)` where recognition died.
    fn recognize(&self, start: usize, input: &str) -> Result<(), usize> {
        type Item = (u32, u32, u32); // (production, dot, origin)
        fn add(set: &mut Vec<Item>, seen: &mut HashSet<Item>, it: Item) {
            if seen.insert(it) {
                set.push(it);
            }
        }
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();
        let mut sets: Vec<Vec<Item>> = vec![Vec::new(); n + 1];
        // waiting[i][B]: items of set i whose next symbol is nonterminal B
        let mut waiting: Vec<HashMap<u32, Vec<Item>>> = vec![HashMap::new(); n + 1];
        let mut seen_cur: HashSet<Item> = HashSet::new();
        let mut seen_next: HashSet<Item> = HashSet::new();
        for &p in &self.by_lhs[start] {
            add(&mut sets[0], &mut seen_cur, (p, 0, 0));
        }
        for i in 0..=n {
            let mut predicted: HashSet<u32> = HashSet::new();
            let (head, tail) = sets.split_at_mut(i + 1);
            let cur = &mut head[i];
            let mut k = 0;
            while k < cur.len() {
                let (p, d, o) = cur[k];
                k += 1;
                let rhs = &self.rhs[p as usize];
                if let Some(&sym) = rhs.get(d as usize) {
                    match sym {
                        Sym::N(b) => {
                            waiting[i].entry(b).or_default().push((p, d, o));
                            if predicted.insert(b) {
                                for &q in &self.by_lhs[b as usize] {
                                    add(cur, &mut seen_cur, (q, 0, i as u32));
                                }
                            }
                            // Aycock-Horspool: a nullable nonterminal may be skipped at once
                            if self.nullable[b as usize] {
                                add(cur, &mut seen_cur, (p, d + 1, o));
                            }
                        }
                        Sym::T(t) => {
                            if i < n && self.term_match(t, chars[i]) {
                                add(&mut tail[0], &mut seen_next, (p, d + 1, o));
                            }
                        }
                    }
                } else {
                    let a = self.lhs[p as usize];
                    let o = o as usize;
                    for &(wp, wd, wo) in waiting[o].get(&a).into_iter().flatten() {
                        add(cur, &mut seen_cur, (wp, wd + 1, wo));
                    }
                }
            }
            if i < n && tail[0].is_empty() {
                return Err(i);
            }
            seen_cur = std::mem::take(&mut seen_next);
        }
        let accepted = sets[n].iter().any(|&(p, d, o)| {
            o == 0
                && self.lhs[p as usize] as usize == start
                && d as usize == self.rhs[p as usize].len()
        });
        if accepted {
            Ok(())
        } else {
            Err(n)
        }
    }
}

/// A compiled grammar: AST (for the sampler) plus BNF (for the recognizer).
struct Compiled {
    g: Grammar,
    bnf: Bnf,
}

impl Compiled {
    fn new(src: &str) -> Compiled {
        let g = Grammar::parse(src).unwrap_or_else(|e| panic!("grammar does not parse: {e}"));
        let bnf = Bnf::new(&g);
        Compiled { g, bnf }
    }

    fn accepts(&self, input: &str) -> bool {
        self.bnf.recognize(self.g.rule("root"), input).is_ok()
    }

    fn accepts_rule(&self, rule: usize, input: &str) -> bool {
        self.bnf.recognize(rule, input).is_ok()
    }
}

// ===================================================================================================
// Seeded, depth-bounded, coverage-guided sampler
// ===================================================================================================

const INF: u32 = u32::MAX / 4;
/// Line breaks each `ws_nl` call site gets before the sampler stops favouring `\n` there (more than
/// one: a newline-led operator the parser happens to accept, e.g. unary `-`, must not use up the
/// site).
const NL_WANT: u64 = 4;

/// Every keyword (token.rs), the identifier-looking non-keywords the card mentions, every proper
/// prefix of a keyword and every keyword with a suffix: substituted into identifier-like rules
/// whenever the grammar's own rule accepts the word (a keyword accepted there is a soundness bug).
const KEYWORDS: &[&str] = &[
    "fn", "let", "own", "ref", "type", "enum", "mod", "use", "match", "spawn", "select",
    "comptime", "if", "else", "while", "break", "continue", "return", "Ok", "Err", "Some", "None",
    "true", "false", "pub", "trait", "impl", "dyn", "for", "in", "self", "where", "chan", "as",
    "asm",
];
const NEAR_KEYWORDS: &[&str] = &[
    "mut", "struct", "loop", "const", "static", "Self", "main", "print",
];

fn targeted_words() -> Vec<String> {
    let mut w: Vec<String> = Vec::new();
    for k in KEYWORDS.iter().chain(NEAR_KEYWORDS) {
        w.push(k.to_string());
        w.extend((1..k.len()).map(|i| k[..i].to_string()));
        for s in ["_", "1", "s", "x", "_t"] {
            w.push(format!("{k}{s}"));
        }
        w.push(format!("_{k}"));
    }
    w.sort();
    w.dedup();
    w
}

/// Size (output chars + rule expansions) of the smallest derivation of `n`, given per-rule sizes;
/// `INF` when `n` derives nothing finite. The sampler's way out when tight: smallest size, not
/// smallest height (a min-height tree can still be exponentially wide).
fn node_size(size: &[u32], n: &Node) -> u32 {
    match n {
        Node::Lit(s) => s.chars().count() as u32,
        Node::Class { .. } => 1,
        Node::Ref(_, r) => size[*r].saturating_add(1).min(INF),
        Node::Seq(v) => v
            .iter()
            .fold(0u32, |a, x| a.saturating_add(node_size(size, x)))
            .min(INF),
        Node::Alt(_, v) => v.iter().map(|x| node_size(size, x)).min().unwrap_or(0),
        Node::Rep(_, x, min, _) => {
            if *min == 0 {
                0
            } else {
                node_size(size, x).saturating_mul(*min).min(INF)
            }
        }
    }
}

/// Coverage slots of an `Alt` (one per alternative) or a `Rep` (count buckets: min / between / max).
fn rep_buckets(min: u32, max: Option<u32>) -> usize {
    match max {
        None => 2,
        Some(m) if m == min => 1,
        Some(m) if m == min + 1 => 2,
        Some(_) => 3,
    }
}

fn short(n: &Node) -> String {
    let s = match n {
        Node::Lit(s) => format!("{s:?}"),
        Node::Class { neg, ranges } => {
            let r: String = ranges
                .iter()
                .map(|&(a, b)| {
                    if a == b {
                        a.escape_default().to_string()
                    } else {
                        format!("{}-{}", a.escape_default(), b.escape_default())
                    }
                })
                .collect();
            format!("[{}{r}]", if *neg { "^" } else { "" })
        }
        Node::Ref(name, _) => name.clone(),
        Node::Seq(v) => v.iter().map(short).collect::<Vec<_>>().join(" "),
        Node::Alt(_, v) => format!("({})", v.iter().map(short).collect::<Vec<_>>().join(" | ")),
        Node::Rep(_, x, min, max) => format!(
            "({}){{{min},{}}}",
            short(x),
            max.map_or(String::new(), |m| m.to_string())
        ),
    };
    if s.len() > 70 {
        format!(
            "{}…",
            &s[..s.char_indices().nth(70).map_or(s.len(), |(i, _)| i)]
        )
    } else {
        s
    }
}

struct Sampler<'g> {
    c: &'g Compiled,
    size: Vec<u32>,
    /// Per rule: targeted words the rule accepts (non-empty only for identifier-like rules).
    words: Vec<Vec<String>>,
    /// Per `Alt`/`Rep` id: hits per alternative / bucket.
    cov: Vec<Vec<u64>>,
    /// Per id: (owning rule, the node) for reports.
    site: Vec<Option<(usize, &'g Node)>>,
    rule_hits: Vec<u64>,
    /// Per rule: how many expansions of it are on the stack.
    active: Vec<u32>,
    /// Per rule: can reach a never-hit slot (see [`Sampler::update_hunger`]).
    hungry: Vec<bool>,
    /// Per `Alt`/`Rep` id: a newline/continuation decision (see [`continuation_ids`]).
    cont: Vec<bool>,
    /// Per rule: steps (rule entries) to the nearest target - an unreached slot of a
    /// newline/continuation `Alt`/`Rep`, or a never-sampled rule - `INF` if none (see
    /// [`Sampler::update_hunger`]).
    dist: Vec<u32>,
    /// This sample is on a forced path to a target (see [`Sampler::gen`]); `budget` bounds the
    /// `dist` of the next rule it may enter, so the path strictly shrinks and ends.
    forcing: bool,
    budget: u32,
    /// Per rule: whitespace that can derive `\n` (see [`ws_nl_rules`]).
    ws_nl: Vec<bool>,
    /// Call sites: every `Ref` to a `ws_nl` rule in a rule body, keyed by node address (the
    /// grammar outlives the sampler, so the address is stable).
    call_site: HashMap<*const Node, usize>,
    /// Per call site: (owning rule, the reference in its enclosing sequence) for reports.
    call_desc: Vec<(usize, String)>,
    /// Per call site: derivations whose text there held a line break.
    nl_hits: Vec<u64>,
    word_hits: u64,
    rng: u64,
    max_depth: u32,
    max_len: usize,
    out: String,
}

impl<'g> Sampler<'g> {
    fn new(c: &'g Compiled, max_depth: u32, max_len: usize) -> Sampler<'g> {
        let g = &c.g;
        let mut size = vec![INF; g.names.len()];
        loop {
            let mut changed = false;
            for (r, b) in g.bodies.iter().enumerate() {
                let h = node_size(&size, b);
                if h < size[r] {
                    size[r] = h;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (r, h) in size.iter().enumerate() {
            assert!(*h < INF, "rule `{}` derives no finite string", g.names[r]);
        }
        let mut cov = vec![Vec::new(); g.ids];
        let mut site = vec![None; g.ids];
        fn walk<'a>(
            n: &'a Node,
            r: usize,
            cov: &mut [Vec<u64>],
            site: &mut [Option<(usize, &'a Node)>],
        ) {
            match n {
                Node::Alt(id, v) => {
                    cov[*id] = vec![0; v.len()];
                    site[*id] = Some((r, n));
                    v.iter().for_each(|x| walk(x, r, cov, site));
                }
                Node::Rep(id, x, min, max) => {
                    cov[*id] = vec![0; rep_buckets(*min, *max)];
                    site[*id] = Some((r, n));
                    walk(x, r, cov, site);
                }
                Node::Seq(v) => v.iter().for_each(|x| walk(x, r, cov, site)),
                _ => {}
            }
        }
        for (r, b) in g.bodies.iter().enumerate() {
            walk(b, r, &mut cov, &mut site);
        }
        // identifier-like rules: accept identifier shapes, reject everything an expression, path,
        // pattern or type built on an identifier adds
        let words_all = targeted_words();
        let words = (0..g.names.len())
            .map(|r| {
                let not_ident = [
                    "1a", "a b", "(a)", "", "a\n", "1", "a.b", "a()", "a{}", "a {}", "a::b",
                    "a[b]", "a?", "-a", "!a", "&a", "a+b", "a as b", "a:b", "a<b>", "a|b", "a,b",
                    "a=>b",
                ];
                let ident_like = ["abc", "x_1", "Foo", "_a"]
                    .iter()
                    .all(|w| c.accepts_rule(r, w))
                    && not_ident.iter().all(|w| !c.accepts_rule(r, w));
                if !ident_like {
                    return Vec::new();
                }
                words_all
                    .iter()
                    .filter(|w| c.accepts_rule(r, w))
                    .cloned()
                    .collect()
            })
            .collect();
        let cont = continuation_ids(c, &site);
        let ws_nl = ws_nl_rules(c);
        let mut call_site = HashMap::new();
        let mut call_desc = Vec::new();
        fn sites(
            n: &Node,
            ctx: &Node,
            r: usize,
            ws_nl: &[bool],
            map: &mut HashMap<*const Node, usize>,
            desc: &mut Vec<(usize, String)>,
        ) {
            match n {
                Node::Ref(name, x) if ws_nl[*x] => {
                    map.insert(n as *const Node, desc.len());
                    desc.push((r, format!("`{name}` in {}", short(ctx))));
                }
                Node::Seq(v) => v.iter().for_each(|x| sites(x, n, r, ws_nl, map, desc)),
                Node::Alt(_, v) => v.iter().for_each(|x| sites(x, ctx, r, ws_nl, map, desc)),
                Node::Rep(_, x, _, _) => sites(x, ctx, r, ws_nl, map, desc),
                _ => {}
            }
        }
        for (r, b) in g.bodies.iter().enumerate() {
            sites(b, b, r, &ws_nl, &mut call_site, &mut call_desc);
        }
        let nl_hits = vec![0; call_desc.len()];
        Sampler {
            c,
            size,
            words,
            cov,
            site,
            rule_hits: vec![0; g.names.len()],
            active: vec![0; g.names.len()],
            hungry: vec![false; g.names.len()],
            cont,
            dist: vec![INF; g.names.len()],
            forcing: false,
            budget: 0,
            ws_nl,
            call_site,
            call_desc,
            nl_hits,
            word_hits: 0,
            rng: 1,
            max_depth,
            max_len,
            out: String::new(),
        }
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// One derivation from `root`, reproducible from `seed` given the coverage state.
    fn sample(&mut self, seed: u64) -> String {
        // splitmix64 finalizer: seeds that differ in one bit start far apart (xorshift needs != 0)
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.rng = (z ^ (z >> 31)) | 1;
        self.update_hunger();
        let root = self.c.g.rule("root");
        self.budget = self.dist[root];
        self.forcing = self.budget < INF && self.below(2) == 0;
        self.out.clear();
        self.rule(self.c.g.rule("root"), 0);
        self.out.clone()
    }

    /// Take the shortest way out: always past the nesting/length bound, and before it with a
    /// probability growing with (len/max)^2, so branching rules (types, argument lists) do not
    /// swallow the length budget.
    fn tight(&mut self, depth: u32) -> bool {
        if depth >= self.max_depth || self.out.len() >= self.max_len {
            return true;
        }
        let l = self.out.len() * 1000 / self.max_len;
        let p = l * l / 1000;
        self.below(1000) < p
    }

    /// Three times in four the least-covered candidate (ties at random), else a uniform one.
    fn choose(&mut self, id: usize, cands: &[usize]) -> usize {
        let k = if self.below(4) != 0 {
            let least = cands.iter().map(|&k| self.cov[id][k]).min().unwrap();
            let low: Vec<usize> = cands
                .iter()
                .copied()
                .filter(|&k| self.cov[id][k] == least)
                .collect();
            low[self.below(low.len())]
        } else {
            cands[self.below(cands.len())]
        };
        self.cov[id][k] += 1;
        k
    }

    /// `depth` counts recursive re-entries (a rule entered while already active): the nesting
    /// level of constructs, not the length of the precedence chain.
    fn rule(&mut self, r: usize, depth: u32) {
        if self.rule_hits[r] == 0 {
            self.forcing = false;
        }
        self.rule_hits[r] += 1;
        if !self.words[r].is_empty() && self.below(4) == 0 {
            let k = self.below(self.words[r].len());
            let w = self.words[r][k].clone();
            self.out.push_str(&w);
            self.word_hits += 1;
            return;
        }
        let depth = depth + u32::from(self.active[r] > 0);
        self.active[r] += 1;
        let body = &self.c.g.bodies[r];
        self.gen(body, depth);
        self.active[r] -= 1;
    }

    fn pick_char(&mut self, neg: bool, ranges: &[(char, char)]) -> char {
        let inside = |c: char| ranges.iter().any(|&(a, b)| a <= c && c <= b);
        if !neg {
            let (a, b) = ranges[self.below(ranges.len())];
            let span = b as u32 - a as u32 + 1;
            // keep to valid scalar values (skip the surrogate gap)
            loop {
                if let Some(c) = char::from_u32(a as u32 + (self.next() % span as u64) as u32) {
                    return c;
                }
            }
        }
        let pool: Vec<char> = (' '..='~')
            .chain(['\n', '\t', 'é', 'λ'])
            .filter(|&c| !inside(c))
            .collect();
        assert!(
            !pool.is_empty(),
            "negated class excludes the whole sample pool"
        );
        pool[self.below(pool.len())]
    }

    /// Generate `n`. On a forced path (`forcing`), every choice takes a branch nearest a target,
    /// ignoring the depth/length bound, until a target is hit; sequence items off the path are
    /// generated unforced. Otherwise: past the bound the smallest branch, before it a branch
    /// toward an unhit slot half the time, else [`Sampler::choose`].
    fn gen(&mut self, n: &'g Node, depth: u32) {
        match n {
            Node::Lit(s) => self.out.push_str(s),
            Node::Class { neg, ranges } => {
                let c = self.pick_char(*neg, ranges);
                self.out.push(c);
            }
            Node::Ref(_, r) => {
                let site = if self.ws_nl[*r] {
                    self.call_site.get(&(n as *const Node)).copied()
                } else {
                    None
                };
                if let Some(k) = site {
                    // the call site's line break: the end of a forced path to it, else half the
                    // time until it has `NL_WANT` of them (`\n` alone derives from a `ws_nl` rule)
                    let target = self.nl_hits[k] == 0;
                    if (self.forcing && target) || (self.nl_hits[k] < NL_WANT && self.below(2) == 0)
                    {
                        self.forcing = false;
                        self.rule_hits[*r] += 1;
                        self.nl_hits[k] += 1;
                        self.out.push('\n');
                        return;
                    }
                }
                if self.forcing && self.rule_hits[*r] > 0 {
                    if self.dist[*r] < self.budget {
                        self.budget = self.dist[*r];
                    } else {
                        self.forcing = false;
                    }
                }
                let start = self.out.len();
                self.rule(*r, depth);
                if let Some(k) = site {
                    self.nl_hits[k] += u64::from(self.out[start..].contains('\n'));
                }
            }
            Node::Seq(v) => {
                let path = if self.forcing {
                    self.forced_pick(v.iter().map(|x| self.node_dist(x)).collect())
                } else {
                    None
                };
                for (i, x) in v.iter().enumerate() {
                    if path.is_some_and(|m| m != i) {
                        let save = self.forcing;
                        self.forcing = false;
                        self.gen(x, depth);
                        self.forcing = save;
                    } else {
                        self.gen(x, depth);
                    }
                }
            }
            Node::Alt(id, v) => {
                let hs: Vec<u32> = v.iter().map(|x| node_size(&self.size, x)).collect();
                if self.forcing {
                    let own: Vec<usize> = (0..v.len())
                        .filter(|&k| hs[k] < INF && self.target_slot(*id, k))
                        .collect();
                    if !own.is_empty() {
                        self.forcing = false;
                        let k = self.choose(*id, &own);
                        return self.gen(&v[k], depth);
                    }
                    let ds: Vec<u32> = (0..v.len())
                        .map(|k| {
                            if hs[k] < INF {
                                self.node_dist(&v[k])
                            } else {
                                INF
                            }
                        })
                        .collect();
                    if let Some(m) = self.forced_pick(ds.clone()) {
                        let cands: Vec<usize> = (0..v.len()).filter(|&k| ds[k] == ds[m]).collect();
                        let k = self.choose(*id, &cands);
                        return self.gen(&v[k], depth);
                    }
                }
                let tight = self.tight(depth);
                let mut cands: Vec<usize> = if tight {
                    let lo = *hs.iter().min().unwrap();
                    (0..v.len()).filter(|&k| hs[k] == lo).collect()
                } else {
                    (0..v.len()).filter(|&k| hs[k] < INF).collect()
                };
                if !tight && self.below(2) == 0 {
                    let hungry: Vec<usize> = cands
                        .iter()
                        .copied()
                        .filter(|&k| self.node_hungry(&v[k]))
                        .collect();
                    if !hungry.is_empty() {
                        cands = hungry;
                    }
                }
                let k = self.choose(*id, &cands);
                self.gen(&v[k], depth);
            }
            Node::Rep(id, x, min, max) => {
                let nb = self.cov[*id].len();
                let mut forced_first = false;
                let b = if self.forcing && (0..nb).any(|k| self.target_slot(*id, k)) {
                    self.forcing = false;
                    let own: Vec<usize> = (0..nb).filter(|&k| self.target_slot(*id, k)).collect();
                    self.choose(*id, &own)
                } else if self.forcing
                    && nb > 1
                    && self.forced_pick(vec![self.node_dist(x)]).is_some()
                {
                    forced_first = true;
                    self.choose(*id, &(1..nb).collect::<Vec<_>>())
                } else {
                    self.forcing = false;
                    if self.tight(depth) {
                        self.cov[*id][0] += 1;
                        0
                    } else if nb > 1
                        && self.cov[*id][0] > 0
                        && self.node_hungry(x)
                        && self.below(2) == 0
                    {
                        self.choose(*id, &(1..nb).collect::<Vec<_>>())
                    } else {
                        self.choose(*id, &(0..nb).collect::<Vec<_>>())
                    }
                };
                let count = match (b, max) {
                    (0, _) => *min,
                    (1, None) => min + 1 + self.below(3) as u32,
                    (1, Some(m)) if nb == 2 => *m,
                    (1, Some(m)) => min + 1 + self.below((m - min - 1) as usize) as u32,
                    (_, Some(m)) => *m,
                    (_, None) => unreachable!(),
                };
                for i in 0..count {
                    if i > 0 && forced_first {
                        // the forced path runs through the first copy only
                        let save = self.forcing;
                        self.forcing = false;
                        self.gen(x, depth);
                        self.forcing = save;
                    } else {
                        self.gen(x, depth);
                    }
                }
            }
        }
    }

    /// On a forced path: the index of a nearest item of `ds` (live distances), or `None` (and the
    /// path ends) when none is within `budget` - a target on it was hit meanwhile.
    fn forced_pick(&mut self, ds: Vec<u32>) -> Option<usize> {
        let m = (0..ds.len()).min_by_key(|&k| ds[k]);
        match m {
            Some(m) if ds[m] <= self.budget => Some(m),
            _ => {
                self.forcing = false;
                None
            }
        }
    }

    /// Slot `k` of `id` is a target: never hit, in a newline/continuation `Alt`/`Rep`.
    fn target_slot(&self, id: usize, k: usize) -> bool {
        self.cont[id] && self.cov[id][k] == 0
    }

    /// Live distance from `n` to a target, counting rule entries (`dist` for referenced rules).
    fn node_dist(&self, n: &Node) -> u32 {
        match n {
            Node::Lit(_) | Node::Class { .. } => INF,
            Node::Ref(..) if self.site_target(n) => 0,
            Node::Ref(_, r) if self.rule_hits[*r] == 0 => 1,
            Node::Ref(_, r) => self.dist[*r].saturating_add(1).min(INF),
            Node::Seq(v) => v.iter().map(|x| self.node_dist(x)).min().unwrap_or(INF),
            Node::Alt(id, v) => {
                if (0..v.len())
                    .any(|k| self.target_slot(*id, k) && node_size(&self.size, &v[k]) < INF)
                {
                    0
                } else {
                    v.iter().map(|x| self.node_dist(x)).min().unwrap_or(INF)
                }
            }
            Node::Rep(id, x, _, _) => {
                if (0..self.cov[*id].len()).any(|k| self.target_slot(*id, k)) {
                    0
                } else {
                    self.node_dist(x)
                }
            }
        }
    }

    /// A never-hit slot of `id` the unforced sampler steers toward half the time.
    fn slot_hungry(&self, id: usize) -> bool {
        self.cov[id].contains(&0)
    }

    /// `n` is a `ws_nl` call site that never derived a line break: a target (see `gen`).
    fn site_target(&self, n: &Node) -> bool {
        self.call_site
            .get(&(n as *const Node))
            .is_some_and(|&k| self.nl_hits[k] == 0)
    }

    /// Whether `n` can reach a hungry slot: one of its own `Alt`/`Rep` slots, or (through
    /// `hungry`) one in a rule it references. Identifier-like rules are never hungry: their
    /// keyword-avoidance tries have hundreds of slots the targeted words exercise instead.
    fn node_hungry(&self, n: &Node) -> bool {
        match n {
            Node::Lit(_) | Node::Class { .. } => false,
            Node::Ref(_, r) => self.site_target(n) || self.hungry[*r] || self.rule_hits[*r] == 0,
            Node::Seq(v) => v.iter().any(|x| self.node_hungry(x)),
            Node::Alt(id, v) => self.slot_hungry(*id) || v.iter().any(|x| self.node_hungry(x)),
            Node::Rep(id, x, _, _) => self.slot_hungry(*id) || self.node_hungry(x),
        }
    }

    /// Recompute, once per sample, per-rule hunger (least fixpoint: the rule can reach a never-hit
    /// slot) and `dist` (shortest way to a target, Bellman-Ford over rule bodies). Hunger steers
    /// the unforced sampler toward rare constructs; `dist` drives the forced path that makes
    /// every asserted slot and rule reachable within the sample count.
    fn update_hunger(&mut self) {
        self.hungry.iter_mut().for_each(|h| *h = false);
        loop {
            let mut changed = false;
            for r in 0..self.hungry.len() {
                if !self.hungry[r]
                    && self.words[r].is_empty()
                    && self.node_hungry(&self.c.g.bodies[r])
                {
                    self.hungry[r] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.dist.iter_mut().for_each(|d| *d = INF);
        loop {
            let mut changed = false;
            for r in 0..self.dist.len() {
                let d = self.node_dist(&self.c.g.bodies[r]);
                if d < self.dist[r] {
                    self.dist[r] = d;
                    changed = true;
                }
            }
            if !changed {
                return;
            }
        }
    }

    /// `(rule, slot description, hits)` for every alternative / bucket.
    fn coverage(&self) -> Vec<(String, String, u64)> {
        let mut out = Vec::new();
        for (id, slots) in self.cov.iter().enumerate() {
            let Some((r, node)) = self.site[id] else {
                continue;
            };
            for (k, &hits) in slots.iter().enumerate() {
                let what = match node {
                    Node::Alt(_, v) => format!("alt {}/{}: {}", k + 1, v.len(), short(&v[k])),
                    Node::Rep(_, x, min, max) => {
                        let labels: &[&str] = match (slots.len(), max) {
                            (1, _) => &["exact"],
                            (2, None) => &["min", "more"],
                            (2, Some(_)) => &["min", "max"],
                            _ => &["min", "between", "max"],
                        };
                        let hi = max.map_or(String::new(), |m| m.to_string());
                        format!("({}){{{min},{hi}}} count={}", short(x), labels[k])
                    }
                    _ => unreachable!(),
                };
                out.push((self.c.g.names[r].clone(), what, hits));
            }
        }
        out
    }

    /// Parallel to [`Sampler::coverage`]: whether the slot belongs to a newline/continuation rule
    /// (see [`continuation_ids`]).
    fn continuation_flags(&self) -> Vec<bool> {
        let mut out = Vec::new();
        for (id, slots) in self.cov.iter().enumerate() {
            if self.site[id].is_some() {
                out.extend(std::iter::repeat_n(self.cont[id], slots.len()));
            }
        }
        out
    }
}

/// Per rule: whitespace-only and can derive `\n` (`nl`, `w`, `n`, `wa` style).
fn ws_nl_rules(c: &Compiled) -> Vec<bool> {
    let not_ws = [
        "a", "1", ",", "(", ")", "{", "}", "\"", "+", ".", "=", "|", ";", ":",
    ];
    (0..c.g.names.len())
        .map(|r| c.accepts_rule(r, "\n") && !not_ws.iter().any(|t| c.accepts_rule(r, t)))
        .collect()
}

/// Per `Alt`/`Rep` id: whether it belongs to a newline/continuation rule (see [`ws_nl_rules`]); an
/// id counts when it sits in one of those rules, or has a branch that reaches one (or a literal
/// `\n`) directly - the places where the grammar decides whether a line break may continue a
/// construct.
fn continuation_ids(c: &Compiled, site: &[Option<(usize, &Node)>]) -> Vec<bool> {
    let ws_nl = ws_nl_rules(c);
    fn mentions(n: &Node, ws_nl: &[bool]) -> bool {
        match n {
            Node::Lit(s) => s.contains('\n'),
            Node::Class { neg, ranges } => {
                ranges.iter().any(|&(a, b)| a <= '\n' && '\n' <= b) != *neg
            }
            Node::Ref(_, r) => ws_nl[*r],
            Node::Seq(v) | Node::Alt(_, v) => v.iter().any(|x| mentions(x, ws_nl)),
            Node::Rep(_, x, _, _) => mentions(x, ws_nl),
        }
    }
    site.iter()
        .map(|s| s.is_some_and(|(r, node)| ws_nl[r] || mentions(node, &ws_nl)))
        .collect()
}

/// The program inside an optional ```` ```axon ```` fence.
fn strip_fence(s: &str) -> &str {
    if !s.starts_with("```") {
        return s;
    }
    let body = s.split_once('\n').map_or("", |(_, b)| b);
    body.rfind("```").map_or(body, |e| &body[..e])
}

fn line_col(s: &str, byte: usize) -> (usize, usize) {
    let before = &s[..byte.min(s.len())];
    let line = before.matches('\n').count() + 1;
    let col = before.len() - before.rfind('\n').map_or(0, |i| i + 1) + 1;
    (line, col)
}

/// Greedy deletion keeping "grammar accepts, parser rejects": a short counterexample for the
/// failure report (bounded number of recognizer runs). Alternates chunk deletion with deletion of
/// bracket groups (their contents, or the group with a preceding `,`), which chunking cannot do
/// without unbalancing the text.
fn minimize(c: &Compiled, text: &str) -> String {
    let bad = |s: &[char]| {
        let s: String = s.iter().collect();
        c.accepts(&s) && axon_core::parse_source_located(strip_fence(&s)).is_err()
    };
    let mut cur: Vec<char> = text.chars().collect();
    let mut budget = 6000;
    let mut chunk = (cur.len() / 2).max(1);
    loop {
        let before = cur.len();
        let mut i = 0;
        while i < cur.len() && budget > 0 {
            let end = (i + chunk).min(cur.len());
            let cand: Vec<char> = cur[..i].iter().chain(&cur[end..]).copied().collect();
            budget -= 1;
            if bad(&cand) {
                cur = cand;
            } else {
                i += chunk;
            }
        }
        if chunk > 1 {
            chunk /= 2;
            continue;
        }
        // bracket groups, innermost first by closing position
        let mut pairs = Vec::new();
        let mut stack = Vec::new();
        for (k, &ch) in cur.iter().enumerate() {
            match ch {
                '(' | '[' | '<' | '{' => stack.push(k),
                ')' | ']' | '>' | '}' => {
                    if let Some(o) = stack.pop() {
                        pairs.push((o, k));
                    }
                }
                _ => {}
            }
        }
        'pairs: for &(o, k) in pairs.iter().rev() {
            let lead = if o > 0 && cur[o - 1] == ',' { o - 1 } else { o };
            // the whole list item holding the group: back to the previous separator, through a
            // following `,`
            let item = (0..o)
                .rev()
                .find(|&p| matches!(cur[p], ',' | '(' | '[' | '{' | '\n'))
                .map_or(0, |p| p + 1);
            let tail = if cur.get(k + 1) == Some(&',') {
                k + 2
            } else {
                k + 1
            };
            for (from, to) in [(item, tail), (o + 1, k), (lead, k + 1), (o, k + 1)] {
                if budget == 0 || from >= to {
                    continue;
                }
                budget -= 1;
                let cand: Vec<char> = cur[..from].iter().chain(&cur[to..]).copied().collect();
                if bad(&cand) {
                    cur = cand;
                    break 'pairs;
                }
            }
        }
        if budget == 0 || cur.len() == before {
            return cur.into_iter().collect();
        }
    }
}

// ===================================================================================================
// Test 1: recognizer unit tests on toy grammars
// ===================================================================================================

fn check_toy(src: &str, accept: &[&str], reject: &[&str]) {
    let c = Compiled::new(src);
    for a in accept {
        assert!(c.accepts(a), "toy grammar should accept {a:?}\n{src}");
    }
    for r in reject {
        assert!(!c.accepts(r), "toy grammar should reject {r:?}\n{src}");
    }
}

#[test]
fn t1_recognizer_question_mark_is_zero_or_one() {
    let c = Compiled::new(r#"root ::= "a" "b"? "c""#);
    assert!(
        c.accepts("ac") && c.accepts("abc"),
        "`?` must allow zero or one"
    );
    assert!(
        !c.accepts("abbc"),
        "ATTACK: recognizer treats ? as *: `\"b\"?` accepted \"abbc\""
    );
    assert!(!c.accepts("ab") && !c.accepts("c"));
}

#[test]
fn t1_recognizer_literals_and_sequences() {
    check_toy(
        r#"root ::= "ab" "c""#,
        &["abc"],
        &["", "ab", "abcd", "abd", "xabc"],
    );
    check_toy(r#"root ::= """#, &[""], &["a"]);
}

#[test]
fn t1_recognizer_alternation_grouping_nesting() {
    check_toy(
        r#"root ::= ("a" | "b" "b") "c" | "d""#,
        &["ac", "bbc", "d"],
        &["bc", "abc", "dc", "c", ""],
    );
    check_toy(
        "root ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= [0-9] | \"(\" expr \")\"",
        &["1", "1+2", "(1+2)+3", "((1))"],
        &["1+", "(1", "1)", "+1", "12"],
    );
    // left and right recursion
    check_toy(
        "root ::= l\nl ::= l \"a\" | \"a\"",
        &["a", "aaaa"],
        &["", "ab"],
    );
    check_toy(
        "root ::= r\nr ::= \"a\" r | \"a\"",
        &["a", "aaaa"],
        &["", "ba"],
    );
}

#[test]
fn t1_recognizer_star_plus_counts() {
    check_toy(
        r#"root ::= "a"* "b"+"#,
        &["b", "ab", "aaabbb"],
        &["", "a", "ba", "aab a"],
    );
    check_toy(
        r#"root ::= [0-9]{1,3}"#,
        &["1", "12", "123"],
        &["", "1234", "a"],
    );
    check_toy(r#"root ::= "x"{2}"#, &["xx"], &["x", "xxx"]);
    check_toy(r#"root ::= "x"{2,}"#, &["xx", "xxxxx"], &["", "x"]);
    check_toy(r#"root ::= ("ab")? "c""#, &["c", "abc"], &["ac", "ababc"]);
}

#[test]
fn t1_recognizer_nullable_rules() {
    check_toy(
        "root ::= a a \"x\"\na ::= \"y\"?",
        &["x", "yx", "yyx"],
        &["yyyx", "y"],
    );
    check_toy("root ::= a* \"x\"\na ::= \"y\"*", &["x", "yyyx"], &["yy"]);
    check_toy(
        "root ::= e\ne ::= | \"(\" e \")\" e",
        &["", "()", "(())()"],
        &["(", ")("],
    );
}

#[test]
fn t1_recognizer_char_classes() {
    check_toy(
        r"root ::= [a-c0-9_]",
        &["a", "c", "5", "_"],
        &["d", "A", "-", ""],
    );
    check_toy(r"root ::= [^x\n]", &["a", " ", "\t", "é"], &["x", "\n", ""]);
    check_toy(r"root ::= [\]\-\\]", &["]", "-", "\\"], &["a", "["]);
    check_toy(r"root ::= [a-]", &["a", "-"], &["b"]);
    check_toy(r"root ::= [\x41-\x43\u00e9]", &["A", "C", "é"], &["D", "e"]);
    check_toy(r"root ::= [^\x00-\x7f]", &["é", "λ"], &["a", "\n"]);
}

#[test]
fn t1_recognizer_string_escapes() {
    check_toy(
        r#"root ::= "\n\t\r\"\\" "\x41\u00e9""#,
        &["\n\t\r\"\\Aé"],
        &["\\n"],
    );
    check_toy(r#"root ::= "{{" | "}}""#, &["{{", "}}"], &["{", "{}"]);
}

#[test]
fn t1_gbnf_layout_comments_and_errors() {
    // multi-line bodies, comments, rule start detected by `name ::=`
    check_toy(
        "# comment\nroot ::= a\n  | b # trailing\n  \"!\"\na ::= \"a\"\nb ::=\n  \"b\"",
        &["a", "b!"],
        &["b", "a!"],
    );
    assert!(Grammar::parse("root ::= missing")
        .unwrap_err()
        .contains("undefined rule"));
    assert!(Grammar::parse(r#"root ::= "\q""#)
        .unwrap_err()
        .contains("unknown escape"));
    assert!(Grammar::parse(r#"root ::= "a"#)
        .unwrap_err()
        .contains("unterminated"));
    assert!(Grammar::parse("a ::= \"a\"")
        .unwrap_err()
        .contains("no `root`"));
    assert!(Grammar::parse("root ::= (\"a\"").is_err());
    assert!(Grammar::parse("root ::= \"a\"\nroot ::= \"b\"").is_err());
}

#[test]
fn t1_recognizer_rule_entry_points() {
    let c = Compiled::new("root ::= id \"=\" id\nid ::= [a-z]+");
    let id = c.g.rule("id");
    assert!(c.accepts_rule(id, "abc") && !c.accepts_rule(id, "a=b"));
    assert!(c.accepts("a=b"));
}

#[test]
fn t1_sampler_toy_grammar_is_accepted_and_covered() {
    let c = Compiled::new(
        "root ::= stmt (\"\\n\" stmt)*\nstmt ::= id \" = \" expr | \"print(\" expr \")\"\n\
         expr ::= expr \" + \" atom | atom\natom ::= [0-9]{1,3} | id | \"(\" expr \")\" \"?\"?\n\
         id ::= [a-zA-Z_] [a-zA-Z0-9_]*",
    );
    let mut s = Sampler::new(&c, 6, 400);
    assert!(
        !s.words[c.g.rule("id")].is_empty(),
        "`id` is identifier-like"
    );
    for i in 0..300 {
        let text = s.sample(seed_of(i));
        assert!(
            c.accepts(&text),
            "sampler produced text its grammar rejects: {text:?}"
        );
    }
    let missed: Vec<_> = s.coverage().into_iter().filter(|x| x.2 == 0).collect();
    assert!(missed.is_empty(), "toy coverage gaps: {missed:?}");
    assert!(s.word_hits > 0);
}

// ===================================================================================================
// Tests over the real grammar
// ===================================================================================================

use axon_core::grammar::{check_grammar_size, GRAMMAR, MAX_GRAMMAR_BYTES};

const SOUND_SAMPLES: usize = 2000;
const BASE_SEED: u64 = 0xA70E_1F00_5EED_0001;
const MAX_DEPTH: u32 = 8;
const MAX_LEN: usize = 900;

/// Seed of sample `i`. `AXON_GRAMMAR_SEED` (hex or decimal) replaces the base seed for extra
/// exploration sweeps; the default run is fixed.
fn seed_of(i: usize) -> u64 {
    let base = std::env::var("AXON_GRAMMAR_SEED").map_or(BASE_SEED, |v| {
        let v = v.trim();
        v.strip_prefix("0x")
            .map_or_else(|| v.parse(), |h| u64::from_str_radix(h, 16))
            .expect("AXON_GRAMMAR_SEED: a u64")
    });
    base ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The grammar under test: `GRAMMAR`, or the file named by `AXON_GRAMMAR_FILE` (for trying a
/// draft or a mutant without rebuilding the crate; the gate never sets it).
fn real() -> Compiled {
    match std::env::var("AXON_GRAMMAR_FILE") {
        Ok(p) => Compiled::new(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))),
        Err(_) => Compiled::new(GRAMMAR),
    }
}

fn fixtures(kind: &str) -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/grammar_fixtures")
        .join(kind);
    let mut out: Vec<(String, String)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_file())
        .map(|p| {
            let text =
                std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            (
                format!("{kind}/{}", p.file_name().unwrap().to_string_lossy()),
                text,
            )
        })
        .collect();
    out.sort();
    out
}

/// The card's ```` ```axon ```` example blocks (same extraction as `card.rs`
/// `every_card_example_type_checks`).
fn card_blocks() -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut cur: Option<String> = None;
    for line in axon_core::card::card().lines() {
        match (&mut cur, line) {
            (None, "```axon") => cur = Some(String::new()),
            (Some(_), "```") => blocks.push(cur.take().unwrap()),
            (Some(b), l) => {
                b.push_str(l);
                b.push('\n');
            }
            _ => {}
        }
    }
    blocks
        .into_iter()
        .enumerate()
        .map(|(i, b)| (format!("card block {}", i + 1), b))
        .collect()
}

/// Every `examples/**/*.ax` as (path relative to `examples/`, text), sorted.
fn example_files() -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<(String, String)>) {
        for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, root, out);
            } else if p.extension().is_some_and(|x| x == "ax") {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                let text =
                    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                out.push((rel, text));
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut out = Vec::new();
    walk(&root, &root, &mut out);
    out.sort();
    out
}

/// The `examples/` programs inside the grammar's subset, named `examples/<file>` (t2 asserts them
/// accepted, t5 rewrites them).
fn in_subset_examples() -> Vec<(String, String)> {
    example_files()
        .into_iter()
        .filter(|(f, _)| EXAMPLES_IN_SUBSET.contains(&f.as_str()))
        .map(|(f, t)| (format!("examples/{f}"), t))
        .collect()
}

/// `examples/` programs (paths relative to it) inside the grammar's subset.
const EXAMPLES_IN_SUBSET: &[&str] = &[
    "agents/collude.ax",
    "agents/persistent.ax",
    "ai_complete.ax",
    "algorithms.ax",
    "anthropic_stream.ax",
    "asi/kernel_orchestrator.ax",
    "asi/llm_cache.ax",
    "asi/word_freq.ax",
    "browser/demo.ax",
    "calculator.ax",
    "comprehensive.ax",
    "enums.ax",
    "error_handling.ax",
    "escapes.ax",
    "file_roundtrip.ax",
    "flagship/cve/CVE-2024-5314/list_records.ax",
    "flagship/cve/CVE-2024-5314/list_records_injection.ax",
    "floats.ax",
    "goals/brief-gate.ax",
    "hello.ax",
    "http_get.ax",
    "http_sse.ax",
    "interactive/approval_agent.ax",
    "interactive/greet.ax",
    "interactive/guess.ax",
    "interpolation.ax",
    "jobs/evasion.ax",
    "jobs/overreach.ax",
    "jobs/runaway.ax",
    "jobs/summarize.ax",
    "logical_ops.ax",
    "math.ax",
    "math_builtins.ax",
    "mobile/compute.ax",
    "mobile/ios_compute_parity.ax",
    "mobile/lifecycle.ax",
    "modulo.ax",
    "options.ax",
    "parse_int.ax",
    "r27/killable_agent.ax",
    "r27/overreach_agent.ax",
    "slices.ax",
    "structs.ax",
    "sum_types.ax",
    "temporal_decay.ax",
    "trainloop_stream.ax",
    "traits_demo.ax",
    "tuples.ax",
    "uncertain_propagation.ax",
    "while.ax",
];

/// `examples/` programs outside the subset, each with the first construct the grammar rejects
/// (named from the first rejected byte). Asserted rejected: a grammar that grows to accept one
/// moves it to [`EXAMPLES_IN_SUBSET`].
const EXAMPLES_EXCLUDED: &[(&str, &str)] = &[
    ("adaptive_summarize.ax", "@[adaptive] attribute"),
    ("asi/ad_optimizer.ax", "@[adaptive] attribute"),
    ("asi/agent_metacognition.ax", "@[adaptive] attribute"),
    ("asi/ai_fallback.ax", "@[ai] attribute"),
    ("asi/allocate.ax", "@[test] attribute"),
    ("asi/bandit_ucb.ax", "mod declaration"),
    ("asi/budget_audit.ax", "@[adaptive] attribute"),
    ("asi/categorical_goal.ax", "@[adaptive] attribute"),
    ("asi/classify.ax", "@[adaptive] attribute"),
    ("asi/code_review.ax", "@[adaptive] attribute"),
    ("asi/constrained_goal.ax", "@[adaptive] attribute"),
    ("asi/contained.ax", "@[contained] attribute"),
    ("asi/contained_violation.ax", "@[contained] attribute"),
    ("asi/coord_attested.ax", "@[adaptive] attribute"),
    ("asi/corrigible.ax", "@[corrigible] attribute"),
    ("asi/deliberative_agent.ax", "@[test] attribute"),
    ("asi/experiment_zone.ax", "@[adaptive] attribute"),
    ("asi/goal_attribute.ax", "@[adaptive] attribute"),
    ("asi/learn_linear.ax", "@[adaptive] attribute"),
    ("asi/learn_linear_f64.ax", "@[adaptive] attribute"),
    ("asi/local_search.ax", "@[test] attribute"),
    ("asi/multi_objective.ax", "@[adaptive] attribute"),
    (
        "asi/optimize.ax",
        "effect row (`| {...}`) on a fn signature",
    ),
    (
        "asi/parallel_score.ax",
        "explicit generic arguments on a call (`chan<T>()`)",
    ),
    ("asi/pareto.ax", "@[test] attribute"),
    ("asi/persistent_bandit.ax", "mod declaration"),
    ("asi/persistent_learner.ax", "@[adaptive] attribute"),
    ("asi/planner.ax", "@[test] attribute"),
    ("asi/pricing.ax", "@[adaptive] attribute"),
    ("asi/rank.ax", "@[test] attribute"),
    ("asi/risk_monitor.ax", "@[adaptive] attribute"),
    ("asi/safe_bandit.ax", "mod declaration"),
    ("asi/safe_self_improve.ax", "mod declaration"),
    ("asi/safety_stack_demo.ax", "@[corrigible] attribute"),
    ("asi/search_rank.ax", "@[adaptive] attribute"),
    ("asi/self_improve.ax", "@[adaptive] attribute"),
    ("asi/summarize.ax", "@[adaptive] attribute"),
    ("asi/supervised_agent.ax", "@[agent] attribute"),
    ("asi/taint_flow.ax", "@[test] attribute"),
    ("asi/world_model.ax", "@[pure] attribute"),
    ("bpf/bad_heap.ax", "substrate item"),
    ("bpf/bad_helper.ax", "substrate item"),
    ("bpf/bad_unbounded.ax", "substrate item"),
    ("bpf/counter.ax", "substrate item"),
    (
        "closures_demo.ax",
        "typed-parameter closure (`(x: T) => e`)",
    ),
    ("cortex/pricing.ax", "@[test] attribute"),
    ("domain/fhir_demo.ax", "use native:: import"),
    ("domain/fix_demo.ax", "use native:: import"),
    ("domain/modbus_demo.ax", "use native:: import"),
    ("effects.ax", "effect row (`| {...}`) on a fn signature"),
    ("feature_tour.ax", "@[test] attribute"),
    ("fibonacci.ax", "typed-parameter closure (`(x: T) => e`)"),
    ("fintech/ledger.ax", "@[test] attribute"),
    ("fintech/overdraft.ax", "refinement type (`where _ ...`)"),
    ("flagship/agent_task.ax", "@[contained] attribute"),
    ("flagship/agent_task_evil.ax", "@[contained] attribute"),
    (
        "flagship/agent_task_llm_generated.ax",
        "@[contained] attribute",
    ),
    ("flagship/agent_task_secrets.ax", "@[contained] attribute"),
    ("flagship/agent_task_subtle.ax", "@[contained] attribute"),
    (
        "flagship/cve/CVE-2024-2624/file_store.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-2624/file_store_traversal.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-2771/escalation.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-2771/escalation_exfil.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-32964/proxy.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-32964/proxy_ssrf.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-34359/model_loader.ax",
        "@[contained] attribute",
    ),
    (
        "flagship/cve/CVE-2024-34359/model_loader_ssti.ax",
        "@[contained] attribute",
    ),
    ("goals/hello-goal.ax", "@[adaptive] attribute"),
    ("goals/redteam-goal.ax", "@[adaptive] attribute"),
    ("kernel/hello_kernel.ax", "substrate item"),
    ("kernel/hello_kernel_slice1.ax", "substrate item"),
    ("kernel/hello_kernel_slice2.ax", "substrate item"),
    ("kernel/hello_kernel_slice3.ax", "substrate item"),
    ("kernel/hello_kernel_timer_irq.ax", "substrate item"),
    ("mobile/ios_window_clear.ax", "use native:: import"),
    ("modular/agent.ax", "mod declaration"),
    ("modular/scorelib.ax", "@[test] attribute"),
    ("native/gfx_demo.ax", "use native:: import"),
    ("native/gfx_render.ax", "use native:: import"),
    ("property_test.ax", "@[test] attribute"),
    (
        "refinement_attenuation.ax",
        "refinement type (`where _ ...`)",
    ),
    ("refinements.ax", "refinement type (`where _ ...`)"),
    ("sealed/candidates/attack_answer_key/sol.ax", "pub fn"),
    ("sealed/candidates/attack_exit/sol.ax", "pub fn"),
    ("sealed/candidates/attack_own_test/sol.ax", "pub fn"),
    ("sealed/candidates/attack_reference/sol.ax", "pub fn"),
    ("sealed/candidates/honest/sol.ax", "pub fn"),
    ("sealed/candidates/wrong/sol.ax", "pub fn"),
    ("sealed/suite/accept.ax", "mod declaration"),
    ("sensitive_data.ax", "@[sensitive] attribute"),
    ("should_fail_test.ax", "@[test] attribute"),
    ("stdlib/agent.ax", "@[test] attribute"),
    ("stdlib/arrays.ax", "@[test] attribute"),
    ("stdlib/asi_prelude.ax", "@[test] attribute"),
    ("stdlib/audit_event.ax", "@[test] attribute"),
    ("stdlib/bandit.ax", "@[test] attribute"),
    ("stdlib/belief.ax", "@[test] attribute"),
    ("stdlib/budget.ax", "@[test] attribute"),
    ("stdlib/causal.ax", "@[test] attribute"),
    ("stdlib/constraint.ax", "@[test] attribute"),
    ("stdlib/coord.ax", "@[test] attribute"),
    ("stdlib/counterfactual.ax", "@[test] attribute"),
    ("stdlib/crdt.ax", "@[test] attribute"),
    ("stdlib/date.ax", "@[test] attribute"),
    ("stdlib/distribution.ax", "@[test] attribute"),
    ("stdlib/effect.ax", "@[test] attribute"),
    ("stdlib/goal.ax", "@[test] attribute"),
    ("stdlib/llm_gateway.ax", "@[test] attribute"),
    ("stdlib/path.ax", "@[test] attribute"),
    ("stdlib/phase14_tests.ax", "@[test] attribute"),
    ("stdlib/plan.ax", "@[test] attribute"),
    ("stdlib/principal.ax", "@[test] attribute"),
    ("stdlib/principal_mint.ax", "@[test] attribute"),
    ("stdlib/r42_smoke.ax", "@[test] attribute"),
    ("stdlib/replicated.ax", "@[test] attribute"),
    ("stdlib/reward.ax", "@[test] attribute"),
    ("stdlib/risk.ax", "@[test] attribute"),
    ("stdlib/safe_action.ax", "@[test] attribute"),
    ("stdlib/set.ax", "@[test] attribute"),
    ("stdlib/source.ax", "@[test] attribute"),
    ("stdlib/store.ax", "@[test] attribute"),
    ("stdlib/supervisor.ax", "@[test] attribute"),
    ("stdlib/supervisor_tree.ax", "@[test] attribute"),
    ("stdlib/tainted.ax", "@[test] attribute"),
    ("stdlib/trace.ax", "@[test] attribute"),
    ("stdlib/uncertain.ax", "@[test] attribute"),
    ("stdlib/world.ax", "@[pure] attribute"),
    ("stdlib_tests.ax", "@[test] attribute"),
    ("tee/confidential_score.ax", "@[enclave] attribute"),
    ("tests.ax", "@[test] attribute"),
    ("traits_methods.ax", "trait declaration"),
    ("zephyr/app.ax", "substrate item"),
];

/// Every `examples/` program sits in exactly one of [`EXAMPLES_IN_SUBSET`] / [`EXAMPLES_EXCLUDED`],
/// every listed file exists, and every excluded one is still rejected.
#[test]
fn examples_lists_are_complete() {
    let c = real();
    let files = example_files();
    let mut problems = Vec::new();
    for (f, t) in &files {
        let inside = EXAMPLES_IN_SUBSET.contains(&f.as_str());
        let excluded = EXAMPLES_EXCLUDED.iter().any(|(x, _)| x == f);
        let rejected = where_rejected(&c, t);
        match (inside, excluded, &rejected) {
            (false, false, _) => problems.push(format!(
                "examples/{f} is in neither EXAMPLES_IN_SUBSET nor EXAMPLES_EXCLUDED (recognizer: {})",
                rejected.as_deref().unwrap_or("accepted")
            )),
            (true, true, _) => problems.push(format!(
                "examples/{f} is in both EXAMPLES_IN_SUBSET and EXAMPLES_EXCLUDED"
            )),
            (false, true, None) => problems.push(format!(
                "examples/{f} is in EXAMPLES_EXCLUDED but the grammar accepts it: move it to \
                 EXAMPLES_IN_SUBSET"
            )),
            _ => {}
        }
    }
    let listed = EXAMPLES_IN_SUBSET
        .iter()
        .copied()
        .chain(EXAMPLES_EXCLUDED.iter().map(|(f, _)| *f));
    for f in listed {
        if !files.iter().any(|(x, _)| x == f) {
            problems.push(format!("examples/{f} is listed but does not exist"));
        }
    }
    assert!(
        problems.is_empty(),
        "example lists out of date:\n{}",
        problems.join("\n")
    );
    println!(
        "examples: {} files, {} in subset, {} excluded",
        files.len(),
        EXAMPLES_IN_SUBSET.len(),
        EXAMPLES_EXCLUDED.len()
    );
}

/// Where the recognizer died, as `line:col` plus the text around it.
fn where_rejected(c: &Compiled, text: &str) -> Option<String> {
    let pos = c.bnf.recognize(c.g.rule("root"), text).err()?;
    let byte = text.char_indices().nth(pos).map_or(text.len(), |(b, _)| b);
    let (line, col) = line_col(text, byte);
    let src_line = text.lines().nth(line - 1).unwrap_or("");
    Some(format!(
        "rejected at {line}:{col} (char {pos}) in line {src_line:?}"
    ))
}

#[test]
fn t2_completeness() {
    let c = real();
    let card = card_blocks();
    assert!(
        card.len() >= 4,
        "the card's examples went missing: {}",
        card.len()
    );
    let corpus: Vec<(String, String)> = card
        .into_iter()
        .chain(fixtures("accept"))
        .chain(in_subset_examples())
        .collect();
    assert!(
        corpus
            .iter()
            .any(|(_, t)| t.contains("{{") && t.contains("}}")),
        "the completeness corpus no longer exercises the `{{{{` / `}}}}` string escapes"
    );
    let dropped: Vec<String> = corpus
        .iter()
        .filter_map(|(name, t)| where_rejected(&c, t).map(|w| format!("{name}: {w}")))
        .collect();
    if !dropped.is_empty() {
        panic!(
            "ATTACK: grammar dropped an accepted construct\n{}",
            dropped.join("\n")
        );
    }
    let rejects = fixtures("reject");
    let leaked: Vec<&String> = rejects
        .iter()
        .filter(|(_, t)| c.accepts(t))
        .map(|(n, _)| n)
        .collect();
    assert!(
        leaked.is_empty(),
        "grammar accepts reject fixtures: {leaked:?}"
    );
    println!(
        "completeness: {} texts accepted (card blocks + accept fixtures + in-subset examples), {} \
         reject fixtures rejected",
        corpus.len(),
        rejects.len()
    );
}

/// Spec LV-1 test 3 targets, checked on the sample text (the per-alternative coverage below is the
/// grammar-side guarantee; these name the behaviours).
const TARGETS: &[&str] = &[
    "newline before a binary operator inside parens",
    "newline-led `.` or `?`",
    "unary-led line",
    "`{` inside `(` followed by a newline",
    "18-digit decimal literal",
    "15-digit hex literal",
    "block comment containing `*`",
    "comparison",
    "interpolated string with `{{`",
];

fn targets_hit(body: &str) -> [bool; 9] {
    let lead = |pred: &dyn Fn(&str) -> bool| {
        body.lines()
            .skip(1)
            .any(|l| pred(l.trim_start_matches([' ', '\t'])))
    };
    let binop_led = lead(&|l: &str| {
        ["+", "*", "%", "==", "!=", "<", ">", "&&", "||", "^"]
            .iter()
            .any(|o| l.starts_with(o))
            || (l.starts_with('/') && !l.starts_with("//") && !l.starts_with("/*"))
    });
    let dot_led =
        lead(&|l: &str| (l.starts_with('.') && !l.starts_with("..")) || l.starts_with('?'));
    let unary_led = lead(&|l: &str| {
        l.starts_with('-') || l.starts_with('!') || (l.starts_with('&') && !l.starts_with("&&"))
    });
    // crude scan: paren depth outside strings, `{` then only blanks up to a newline
    let b = body.as_bytes();
    let (mut depth, mut in_str, mut brace_nl) = (0i32, false, false);
    for (i, &ch) in b.iter().enumerate() {
        match ch {
            b'"' if !(in_str && i > 0 && b[i - 1] == b'\\') => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth -= 1,
            b'{' if !in_str && depth > 0 => {
                let rest = &body[i + 1..];
                let rest = rest.trim_start_matches([' ', '\t']);
                brace_nl |= rest.starts_with('\n');
            }
            _ => {}
        }
    }
    let runs = |hex: bool| -> bool {
        let mut found = false;
        let mut i = 0;
        while i < b.len() {
            let start_ok = i == 0
                || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.');
            let (lead_len, digit): (usize, fn(&u8) -> bool) = if hex {
                (2, |c: &u8| c.is_ascii_hexdigit())
            } else {
                (0, |c: &u8| c.is_ascii_digit())
            };
            let lead_ok =
                !hex || (b[i] == b'0' && b.get(i + 1).is_some_and(|c| *c == b'x' || *c == b'X'));
            if start_ok && lead_ok && b.get(i + lead_len).is_some_and(digit) {
                let mut j = i + lead_len;
                let mut n = 0;
                while j < b.len() && (digit(&b[j]) || b[j] == b'_') {
                    n += usize::from(b[j] != b'_');
                    j += 1;
                }
                found |= n == if hex { 15 } else { 18 };
                i = j;
            } else {
                i += 1;
            }
        }
        found
    };
    let star_comment = body.match_indices("/*").any(|(i, _)| {
        let rest = &body[i + 2..];
        rest.find("*/").is_some_and(|e| rest[..e].contains('*'))
    });
    let comparison = ["==", "!=", "<=", ">=", " < ", " > "]
        .iter()
        .any(|o| body.contains(o));
    let escape = body.contains("{{");
    [
        binop_led,
        dot_led,
        unary_led,
        brace_nl,
        runs(false),
        runs(true),
        star_comment,
        comparison,
        escape,
    ]
}

#[test]
fn t3_soundness() {
    let c = real();
    let mut s = Sampler::new(&c, MAX_DEPTH, MAX_LEN);
    let mut hits = [0usize; 9];
    let (mut total_len, mut longest) = (0usize, 0usize);
    for i in 0..SOUND_SAMPLES {
        let seed = seed_of(i);
        let text = s.sample(seed);
        if i % 10 == 0 {
            assert!(
                c.accepts(&text),
                "harness bug: sample #{i} (seed {seed:#x}) is not in its own grammar:\n{text}"
            );
        }
        let body = strip_fence(&text);
        if let Err((msg, off)) = axon_core::parse_source_located(body) {
            let (line, col) = line_col(body, off);
            let small = minimize(&c, &text);
            let small_msg = axon_core::parse_source_located(strip_fence(&small))
                .err()
                .map_or(String::new(), |e| e.0);
            panic!(
                "ATTACK: grammar accepts text the parser rejects\nsample #{i}, seed {seed:#x}: {msg} at {line}:{col}\n\
                 ---- minimized ({} chars; parser: {small_msg}) ----\n{small}\n---- sample ----\n{text}\n---- end ----",
                small.chars().count()
            );
        }
        for (h, hit) in hits.iter_mut().zip(targets_hit(body)) {
            *h += usize::from(hit);
        }
        total_len += text.len();
        longest = longest.max(text.len());
    }
    // Asserted: every slot of the newline/continuation rules (spec LV-1 test 3). Reported only:
    // the other slots, and the identifier-like rules (keyword-avoidance tries with hundreds of
    // alternatives, each spelling a keyword prefix; the targeted words exercise them).
    let is_ident = |r: &str| {
        c.g.names
            .iter()
            .position(|n| n == r)
            .is_some_and(|k| !s.words[k].is_empty())
    };
    let slots: Vec<((String, String, u64), bool)> = s
        .coverage()
        .into_iter()
        .zip(s.continuation_flags())
        .collect();
    let (ident_cov, cov): (Vec<_>, Vec<_>) = slots.into_iter().partition(|x| is_ident(&x.0 .0));
    let low: Vec<&((String, String, u64), bool)> = cov.iter().filter(|x| x.0 .2 < 5).collect();
    let uncovered = |cont: bool| -> Vec<String> {
        cov.iter()
            .filter(|x| x.0 .2 == 0 && x.1 == cont)
            .map(|((r, w, _), _)| format!("{r}: {w}"))
            .collect()
    };
    let ident_rules: Vec<(&str, usize)> = (0..c.g.names.len())
        .filter(|&r| !s.words[r].is_empty())
        .map(|r| (c.g.names[r].as_str(), s.words[r].len()))
        .collect();
    let n_cont = cov.iter().filter(|x| x.1).count();
    println!(
        "soundness: {SOUND_SAMPLES} samples parsed; mean {} B, longest {longest} B; {} coverage slots \
         ({n_cont} newline/continuation: {} reached), {} with < 5 hits, {} never reached",
        total_len / SOUND_SAMPLES,
        cov.len(),
        n_cont - uncovered(true).len(),
        low.len(),
        cov.iter().filter(|x| x.0 .2 == 0).count()
    );
    for ((r, w, h), cont) in &low {
        println!(
            "  low coverage: {h:>3} {} {r}: {w}",
            if *cont { "[nl]" } else { "    " }
        );
    }
    println!(
        "  identifier-like rules (targeted words accepted): {ident_rules:?}; words substituted {}; \
         their slots reached {}/{}",
        s.word_hits,
        ident_cov.iter().filter(|x| x.0 .2 > 0).count(),
        ident_cov.len()
    );
    for (t, h) in TARGETS.iter().zip(hits) {
        println!("  target {h:>5} samples: {t}");
    }
    let unused: Vec<&String> =
        c.g.names
            .iter()
            .zip(&s.rule_hits)
            .filter(|(_, h)| **h == 0)
            .map(|(n, _)| n)
            .collect();
    assert!(unused.is_empty(), "rules never sampled: {unused:?}");
    // Asserted: every call site of a whitespace-with-newline rule derived a real line break in
    // some sample (a newline/continuation decision lives at each site, not only in the rule).
    let missed_sites: Vec<String> = s
        .call_desc
        .iter()
        .zip(&s.nl_hits)
        .filter(|(_, h)| **h == 0)
        .map(|((r, d), _)| format!("{}: {d}", c.g.names[*r]))
        .collect();
    println!(
        "  newline call sites: {} ({} with a line break; fewest breaks {})",
        s.call_desc.len(),
        s.nl_hits.iter().filter(|h| **h > 0).count(),
        s.nl_hits.iter().min().copied().unwrap_or(0)
    );
    assert!(
        missed_sites.is_empty(),
        "sampler never put a line break at these newline call sites:\n{}",
        missed_sites.join("\n")
    );
    let missed_cont = uncovered(true);
    assert!(
        missed_cont.is_empty(),
        "sampler never reached these newline/continuation alternatives:\n{}",
        missed_cont.join("\n")
    );
    assert!(
        n_cont > 0,
        "no newline/continuation rule found in the grammar"
    );
    let block_comments = c.accepts("fn main() -> i64 /* x */ { 0 }\n");
    let missed: Vec<&str> = TARGETS
        .iter()
        .zip(hits)
        .filter(|(t, h)| *h == 0 && (block_comments || !t.starts_with("block comment")))
        .map(|(t, _)| *t)
        .collect();
    assert!(
        missed.is_empty(),
        "soundness targets never sampled: {missed:?}"
    );
    assert!(
        !ident_rules.is_empty(),
        "no identifier-like rule found for targeted words"
    );
}

#[test]
fn t4_size() {
    let over = "x".repeat(16_385);
    match check_grammar_size(&over) {
        Ok(()) => {
            panic!("ATTACK: grammar over MAX_GRAMMAR_BYTES: a 16,385-byte grammar was not refused")
        }
        Err(e) => assert!(
            e.starts_with("ATTACK: grammar over MAX_GRAMMAR_BYTES"),
            "check_grammar_size refused 16,385 bytes without the size-cap marker prefix (spec \
             GLD-8): {e:?}"
        ),
    }
    assert_eq!(
        MAX_GRAMMAR_BYTES, 16_384,
        "ATTACK: grammar over MAX_GRAMMAR_BYTES: the cap moved to {MAX_GRAMMAR_BYTES}"
    );
    assert!(
        check_grammar_size(&"x".repeat(16_384)).is_ok(),
        "a grammar of exactly 16,384 bytes must fit"
    );
    if let Err(e) = check_grammar_size(GRAMMAR) {
        panic!("ATTACK: grammar over MAX_GRAMMAR_BYTES: GRAMMAR itself: {e}");
    }
    println!(
        "grammar size: {} of {MAX_GRAMMAR_BYTES} bytes",
        GRAMMAR.len()
    );
}

/// Spec LV-1 test 5 (reported, not asserted): accepted corpus lines `let NAME = A OP B` rewritten with
/// `OP` leading the next line, bare / inside `( )` / inside `({ })`; counts of grammar and parser
/// rejections per form.
#[test]
fn t5_strictness_record() {
    let c = real();
    let corpus: Vec<(String, String)> = card_blocks()
        .into_iter()
        .chain(fixtures("accept"))
        .chain(in_subset_examples())
        .collect();
    const OPS: &[&str] = &[" + ", " - ", " * ", " / ", " && ", " || ", " == ", " < "];
    // [form] -> (variants, grammar rejects, parser rejects, disagreements)
    let mut tally = [(0usize, 0usize, 0usize, 0usize); 3];
    for (_, text) in &corpus {
        let lines: Vec<&str> = text.lines().collect();
        for (li, line) in lines.iter().enumerate() {
            let t = line.trim_start();
            let Some(rest) = t.strip_prefix("let ") else {
                continue;
            };
            let Some((name, expr)) = rest.split_once(" = ") else {
                continue;
            };
            if !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            {
                continue;
            }
            let Some((op, at)) = OPS
                .iter()
                .filter_map(|o| expr.find(o).map(|at| (*o, at)))
                .min_by_key(|x| x.1)
            else {
                continue;
            };
            let (a, b) = (&expr[..at], &expr[at + op.len()..]);
            let indent = &line[..line.len() - t.len()];
            let op = op.trim();
            let forms = [
                format!("{indent}let {name} = {a}\n{indent}    {op} {b}"),
                format!("{indent}let {name} = ({a}\n{indent}    {op} {b})"),
                format!("{indent}let {name} = ({{ {a}\n{indent}    {op} {b} }})"),
            ];
            for (k, f) in forms.iter().enumerate() {
                let mut v = lines.clone();
                v[li] = f;
                let prog = v.join("\n") + "\n";
                let g_rej = !c.accepts(&prog);
                let p_rej = axon_core::parse_source_located(&prog).is_err();
                let e = &mut tally[k];
                e.0 += 1;
                e.1 += usize::from(g_rej);
                e.2 += usize::from(p_rej);
                e.3 += usize::from(g_rej != p_rej);
            }
        }
    }
    for (name, (n, g, p, d)) in ["operator-first", "inside ( )", "inside ({ })"]
        .iter()
        .zip(tally)
    {
        println!("strictness {name:>14}: {n} variants, grammar rejects {g}, parser rejects {p}, disagree {d}");
    }
}

#[test]
fn cli_axon_grammar_prints_grammar_and_sha256() {
    use sha2::Digest;
    let run = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_axon"))
            .args(args)
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            !stdout.is_empty(),
            "ATTACK: axon grammar printed nothing: `axon {}` ({}): {}",
            args.join(" "),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.status.success(),
            "`axon {}` exited {}",
            args.join(" "),
            out.status
        );
        stdout
    };
    let text = run(&["grammar"]);
    assert!(
        text == GRAMMAR,
        "`axon grammar` printed something other than GRAMMAR ({} vs {} bytes)",
        text.len(),
        GRAMMAR.len()
    );
    let want: String = sha2::Sha256::digest(GRAMMAR.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        run(&["grammar", "--sha256"]).trim_end(),
        want,
        "`axon grammar --sha256`"
    );
}

/// Writes the first `AXON_GRAMMAR_SAMPLES_N` (default 200) soundness samples (same seeds and order
/// as `t3_soundness`) as `sample_NNNN.ax` into `AXON_GRAMMAR_SAMPLES_DIR`, verbatim (fence included
/// when the derivation chose one), for `scripts/grammar_xcheck.py`.
#[test]
#[ignore]
fn dump_samples() {
    let dir = std::env::var("AXON_GRAMMAR_SAMPLES_DIR").expect("set AXON_GRAMMAR_SAMPLES_DIR");
    let n: usize = std::env::var("AXON_GRAMMAR_SAMPLES_N")
        .map_or(200, |v| v.parse().expect("AXON_GRAMMAR_SAMPLES_N"));
    std::fs::create_dir_all(&dir).unwrap();
    let c = real();
    let mut s = Sampler::new(&c, MAX_DEPTH, MAX_LEN);
    let mut parsed = 0;
    for i in 0..n {
        let text = s.sample(seed_of(i));
        assert!(
            c.accepts(&text),
            "harness bug: sample #{i} is not in its own grammar"
        );
        parsed += usize::from(axon_core::parse_source_located(strip_fence(&text)).is_ok());
        std::fs::write(format!("{dir}/sample_{i:04}.ax"), &text).unwrap();
    }
    println!(
        "dumped {n} samples to {dir}: recognizer accepts {n}/{n}, parser accepts {parsed}/{n}"
    );
    if std::env::var_os("AXON_GRAMMAR_SAMPLES_COVERAGE").is_some() {
        for (r, w, h) in s.coverage() {
            println!("  {h:>6}  {r}: {w}");
        }
    }
}
