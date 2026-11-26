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
    Class { neg: bool, ranges: Vec<(char, char)> },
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
        let line = self.s[..self.i.min(self.s.len())].iter().filter(|&&c| c == '\n').count() + 1;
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
        while self.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.') {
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
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Node::Alt(self.id(), v) })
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
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Node::Seq(v) })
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
                        if self.peek() == Some('}') { None } else { Some(self.number()?) }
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
        let Some(c) = self.peek() else { return self.err("dangling `\\`") };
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
            *r = *index.get(name.as_str()).ok_or_else(|| format!("undefined rule `{name}`"))?;
            Ok(())
        }
        Node::Seq(v) | Node::Alt(_, v) => v.iter_mut().try_for_each(|x| resolve(x, index)),
        Node::Rep(_, x, _, _) => resolve(x, index),
    }
}

impl Grammar {
    fn parse(src: &str) -> Result<Grammar, String> {
        let mut p = GParser { s: src.chars().collect(), i: 0, ids: 0 };
        let mut names = Vec::new();
        let mut bodies = Vec::new();
        loop {
            p.skip();
            if p.peek().is_none() {
                break;
            }
            let Some(name) = p.ident() else { return p.err("expected a rule name") };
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
        Ok(Grammar { names, bodies, ids: p.ids })
    }

    fn rule(&self, name: &str) -> usize {
        self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no rule `{name}`"))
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
                    && b.rhs[p].iter().all(|s| matches!(s, Sym::N(n) if b.nullable[*n as usize]))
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
                    let len = waiting[o].get(&a).map_or(0, Vec::len);
                    for j in 0..len {
                        let (wp, wd, wo) = waiting[o][&a][j];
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
            o == 0 && self.lhs[p as usize] as usize == start && d as usize == self.rhs[p as usize].len()
        });
        if accepted { Ok(()) } else { Err(n) }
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
    assert!(c.accepts("ac") && c.accepts("abc"), "`?` must allow zero or one");
    assert!(!c.accepts("abbc"), "ATTACK: recognizer treats ? as *: `\"b\"?` accepted \"abbc\"");
    assert!(!c.accepts("ab") && !c.accepts("c"));
}

#[test]
fn t1_recognizer_literals_and_sequences() {
    check_toy(r#"root ::= "ab" "c""#, &["abc"], &["", "ab", "abcd", "abd", "xabc"]);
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
    check_toy("root ::= l\nl ::= l \"a\" | \"a\"", &["a", "aaaa"], &["", "ab"]);
    check_toy("root ::= r\nr ::= \"a\" r | \"a\"", &["a", "aaaa"], &["", "ba"]);
}

#[test]
fn t1_recognizer_star_plus_counts() {
    check_toy(r#"root ::= "a"* "b"+"#, &["b", "ab", "aaabbb"], &["", "a", "ba", "aab a"]);
    check_toy(r#"root ::= [0-9]{1,3}"#, &["1", "12", "123"], &["", "1234", "a"]);
    check_toy(r#"root ::= "x"{2}"#, &["xx"], &["x", "xxx"]);
    check_toy(r#"root ::= "x"{2,}"#, &["xx", "xxxxx"], &["", "x"]);
    check_toy(r#"root ::= ("ab")? "c""#, &["c", "abc"], &["ac", "ababc"]);
}

#[test]
fn t1_recognizer_nullable_rules() {
    check_toy("root ::= a a \"x\"\na ::= \"y\"?", &["x", "yx", "yyx"], &["yyyx", "y"]);
    check_toy("root ::= a* \"x\"\na ::= \"y\"*", &["x", "yyyx"], &["yy"]);
    check_toy("root ::= e\ne ::= | \"(\" e \")\" e", &["", "()", "(())()"], &["(", ")("]);
}

#[test]
fn t1_recognizer_char_classes() {
    check_toy(r"root ::= [a-c0-9_]", &["a", "c", "5", "_"], &["d", "A", "-", ""]);
    check_toy(r"root ::= [^x\n]", &["a", " ", "\t", "é"], &["x", "\n", ""]);
    check_toy(r"root ::= [\]\-\\]", &["]", "-", "\\"], &["a", "["]);
    check_toy(r"root ::= [a-]", &["a", "-"], &["b"]);
    check_toy(r"root ::= [\x41-\x43\u00e9]", &["A", "C", "é"], &["D", "e"]);
    check_toy(r"root ::= [^\x00-\x7f]", &["é", "λ"], &["a", "\n"]);
}

#[test]
fn t1_recognizer_string_escapes() {
    check_toy(r#"root ::= "\n\t\r\"\\" "\x41\u00e9""#, &["\n\t\r\"\\Aé"], &["\\n"]);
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
    assert!(Grammar::parse("root ::= missing").unwrap_err().contains("undefined rule"));
    assert!(Grammar::parse(r#"root ::= "\q""#).unwrap_err().contains("unknown escape"));
    assert!(Grammar::parse(r#"root ::= "a"#).unwrap_err().contains("unterminated"));
    assert!(Grammar::parse("a ::= \"a\"").unwrap_err().contains("no `root`"));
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
