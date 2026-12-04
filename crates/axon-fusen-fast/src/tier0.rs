//! `#137` In-Process Zero-Lock Trie + Native Tier-0 Deterministic Intercept Engine.
//!
//! Designed for sub-150µs (typically 0.3–5µs) in-process evaluation with:
//! - A flat, immutable, zero-lock ASCII prefix/keyword trie (`Sync + Send`, zero
//!   mutexes and zero heap allocations during lookup).
//! - Deterministic evaluators for:
//!   1. Exact rational arithmetic (`(a/b) op (c/d)`)
//!   2. SemVer 2.0.0 comparison and version bumping
//!   3. Bitmask / hex / binary / octal integer arithmetic
//!   4. 5-field cron schedule humanization
//!   5. Unit conversions (`ns/us/ms/s/min/h`, `B/KiB/MiB/GiB/TiB/KB/MB/GB/TB`, `C/F/K`)
//!   6. Single-pass RFC 8259 JSON minifier and validator (no DOM allocation)

use std::cmp::Ordering;
use std::fmt;

/// Deterministic Tier-0 intercept categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier0Kind {
    RationalMath,
    Semver,
    BitmaskMath,
    CronHumanize,
    UnitConvert,
    JsonMinify,
    JsonValidate,
}

impl Tier0Kind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RationalMath => "rational_math",
            Self::Semver => "semver",
            Self::BitmaskMath => "bitmask_math",
            Self::CronHumanize => "cron_humanize",
            Self::UnitConvert => "unit_convert",
            Self::JsonMinify => "json_minify",
            Self::JsonValidate => "json_validate",
        }
    }
}

/// Output produced by a Tier-0 intercept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier0Result {
    pub kind: Tier0Kind,
    pub output: String,
}

// ---------------------------------------------------------------------------
// Zero-Lock Flat ASCII Prefix/Keyword Trie
// ---------------------------------------------------------------------------

const NO_CHILD: u16 = u16::MAX;

#[derive(Clone)]
struct TrieNode {
    children: [u16; 128],
    value: Option<Tier0Kind>,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: [NO_CHILD; 128],
            value: None,
        }
    }
}

/// Immutable, flat-arena ASCII prefix trie.
///
/// Built once at startup and queried through `&self` with zero locking and zero
/// heap allocations. Lookup performs a single array index per byte.
pub struct ZeroLockTrie {
    nodes: Vec<TrieNode>,
}

impl ZeroLockTrie {
    /// Construct a trie from `(prefix, kind)` pairs. Prefixes are stored lowercased.
    pub fn from_entries(entries: &[(&str, Tier0Kind)]) -> Self {
        let mut nodes = Vec::with_capacity(64);
        nodes.push(TrieNode::new());
        for &(prefix, kind) in entries {
            let mut cur = 0usize;
            for &b in prefix.as_bytes() {
                let idx = b.to_ascii_lowercase() as usize;
                if idx >= 128 {
                    continue;
                }
                let next = nodes[cur].children[idx];
                if next == NO_CHILD {
                    let new_id = nodes.len();
                    debug_assert!(new_id < NO_CHILD as usize);
                    nodes.push(TrieNode::new());
                    nodes[cur].children[idx] = new_id as u16;
                    cur = new_id;
                } else {
                    cur = next as usize;
                }
            }
            nodes[cur].value = Some(kind);
        }
        Self { nodes }
    }

    /// Zero-allocation longest prefix match.
    ///
    /// Returns `(kind, matched_byte_len)` when a prefix matches cleanly on a
    /// boundary (end of input, whitespace, `:`, or `(`).
    #[inline]
    pub fn longest_prefix_match(&self, input: &[u8]) -> Option<(Tier0Kind, usize)> {
        let mut cur = 0usize;
        let mut best: Option<(Tier0Kind, usize)> = None;
        for (i, &b) in input.iter().enumerate() {
            if b >= 128 {
                break;
            }
            let next = self.nodes[cur].children[b.to_ascii_lowercase() as usize];
            if next == NO_CHILD {
                break;
            }
            cur = next as usize;
            if let Some(kind) = self.nodes[cur].value {
                let end = i + 1;
                let boundary_ok = end == input.len()
                    || matches!(
                        input[end],
                        b' ' | b'\t' | b'\n' | b'\r' | b':' | b'(' | b'{' | b'['
                    );
                if boundary_ok {
                    best = Some((kind, end));
                }
            }
        }
        best
    }

    /// Exact keyword lookup (zero allocations, case-insensitive ASCII).
    #[inline]
    pub fn lookup_exact(&self, word: &[u8]) -> Option<Tier0Kind> {
        let mut cur = 0usize;
        for &b in word {
            if b >= 128 {
                return None;
            }
            let next = self.nodes[cur].children[b.to_ascii_lowercase() as usize];
            if next == NO_CHILD {
                return None;
            }
            cur = next as usize;
        }
        self.nodes[cur].value
    }

    /// Number of nodes allocated in the flat arena.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

// ---------------------------------------------------------------------------
// Tier-0 Engine
// ---------------------------------------------------------------------------

/// Native in-process Tier-0 intercept engine.
///
/// Immutable after construction (`Sync + Send`), safe to share across proxy
/// worker threads via `Arc<Tier0Engine>` without any synchronization overhead.
pub struct Tier0Engine {
    prefix_trie: ZeroLockTrie,
}

impl Default for Tier0Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier0Engine {
    pub fn new() -> Self {
        let prefix_trie = ZeroLockTrie::from_entries(&[
            // Rational math
            ("rational", Tier0Kind::RationalMath),
            ("fraction", Tier0Kind::RationalMath),
            ("frac", Tier0Kind::RationalMath),
            ("calc", Tier0Kind::RationalMath),
            ("eval", Tier0Kind::RationalMath),
            ("math", Tier0Kind::RationalMath),
            // SemVer
            ("semver", Tier0Kind::Semver),
            ("compare semver", Tier0Kind::Semver),
            ("bump semver", Tier0Kind::Semver),
            ("version compare", Tier0Kind::Semver),
            ("version bump", Tier0Kind::Semver),
            // Bitmask / hex / binary
            ("bitmask", Tier0Kind::BitmaskMath),
            ("bitwise", Tier0Kind::BitmaskMath),
            ("bit", Tier0Kind::BitmaskMath),
            ("hex", Tier0Kind::BitmaskMath),
            ("bin", Tier0Kind::BitmaskMath),
            ("popcount", Tier0Kind::BitmaskMath),
            ("clz", Tier0Kind::BitmaskMath),
            ("ctz", Tier0Kind::BitmaskMath),
            // Cron
            ("cron", Tier0Kind::CronHumanize),
            ("humanize cron", Tier0Kind::CronHumanize),
            ("explain cron", Tier0Kind::CronHumanize),
            ("schedule", Tier0Kind::CronHumanize),
            // Unit conversion
            ("convert", Tier0Kind::UnitConvert),
            ("unit", Tier0Kind::UnitConvert),
            ("units", Tier0Kind::UnitConvert),
            // JSON
            ("json minify", Tier0Kind::JsonMinify),
            ("minify json", Tier0Kind::JsonMinify),
            ("minify", Tier0Kind::JsonMinify),
            ("json validate", Tier0Kind::JsonValidate),
            ("validate json", Tier0Kind::JsonValidate),
            ("json check", Tier0Kind::JsonValidate),
        ]);
        Self { prefix_trie }
    }

    #[inline]
    pub fn trie(&self) -> &ZeroLockTrie {
        &self.prefix_trie
    }

    /// Attempt to deterministically intercept and evaluate `input` in-process.
    ///
    /// Returns `None` if the prompt is not a Tier-0 deterministic request, in
    /// which case the caller forwards it to the semantic memo index or upstream.
    pub fn intercept(&self, input: &str) -> Option<Tier0Result> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return None;
        }

        // Fast path 1: Zero-lock prefix trie dispatch.
        if let Some((kind, matched_len)) = self.prefix_trie.longest_prefix_match(trimmed.as_bytes())
        {
            let rest = trimmed[matched_len..]
                .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ':')
                .trim();

            // Special handling for unary bitmask keywords that remain part of the command.
            let prefix_lower = trimmed[..matched_len].trim();
            if kind == Tier0Kind::BitmaskMath
                && eq_icase_any(prefix_lower, &["hex", "bin", "popcount", "clz", "ctz"])
            {
                if let Ok(output) = eval_bitmask(trimmed) {
                    return Some(Tier0Result { kind, output });
                }
            }

            if !rest.is_empty() {
                if let Some(res) = self.dispatch_kind(kind, rest) {
                    return Some(res);
                }
            }
        }

        // Fast path 2: Zero-allocation structural sniffers for bare prompts
        // without an explicit keyword prefix.
        let bytes = trimmed.as_bytes();

        // Bare cron alias or 5-field cron expression
        if bytes[0] == b'@' || looks_like_cron(trimmed) {
            if let Ok(output) = eval_cron(trimmed) {
                return Some(Tier0Result {
                    kind: Tier0Kind::CronHumanize,
                    output,
                });
            }
        }

        // Bare bitmask expression (contains 0x/0b/0o or bitwise operators)
        if looks_like_bitmask(trimmed) {
            if let Ok(output) = eval_bitmask(trimmed) {
                return Some(Tier0Result {
                    kind: Tier0Kind::BitmaskMath,
                    output,
                });
            }
        }

        // Bare unit conversion (e.g. "1024 KiB to MiB", "100 C to F")
        if looks_like_unit_conversion(trimmed) {
            if let Ok(output) = eval_unit(trimmed) {
                return Some(Tier0Result {
                    kind: Tier0Kind::UnitConvert,
                    output,
                });
            }
        }

        // Bare rational arithmetic expression (e.g. "(3/4) + (5/6)")
        if looks_like_rational(trimmed) {
            if let Ok(output) = eval_rational(trimmed) {
                return Some(Tier0Result {
                    kind: Tier0Kind::RationalMath,
                    output,
                });
            }
        }

        None
    }

    fn dispatch_kind(&self, kind: Tier0Kind, payload: &str) -> Option<Tier0Result> {
        match kind {
            Tier0Kind::RationalMath => eval_rational(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::Semver => eval_semver(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::BitmaskMath => eval_bitmask(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::CronHumanize => eval_cron(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::UnitConvert => eval_unit(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::JsonMinify => eval_json_minify(payload).ok().map(|output| Tier0Result {
                kind,
                output,
            }),
            Tier0Kind::JsonValidate => Some(Tier0Result {
                kind,
                output: eval_json_validate(payload),
            }),
        }
    }
}

// ===========================================================================
// 1. Exact Rational Arithmetic: (a/b) op (c/d)
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    pub num: i128,
    pub den: i128,
}

impl Rational {
    pub fn new(mut num: i128, mut den: i128) -> Result<Self, &'static str> {
        if den == 0 {
            return Err("division by zero");
        }
        if den < 0 {
            num = num.checked_neg().ok_or("overflow")?;
            den = den.checked_neg().ok_or("overflow")?;
        }
        if num == 0 {
            return Ok(Self { num: 0, den: 1 });
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    pub fn add(self, rhs: Self) -> Result<Self, &'static str> {
        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let a = self.num.checked_mul(rhs.den / g).ok_or("overflow")?;
        let b = rhs.num.checked_mul(self.den / g).ok_or("overflow")?;
        let num = a.checked_add(b).ok_or("overflow")?;
        let den = (self.den / g).checked_mul(rhs.den).ok_or("overflow")?;
        Self::new(num, den)
    }

    pub fn sub(self, rhs: Self) -> Result<Self, &'static str> {
        self.add(Self {
            num: rhs.num.checked_neg().ok_or("overflow")?,
            den: rhs.den,
        })
    }

    pub fn mul(self, rhs: Self) -> Result<Self, &'static str> {
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs()) as i128;
        let num = (self.num / g1)
            .checked_mul(rhs.num / g2)
            .ok_or("overflow")?;
        let den = (self.den / g2)
            .checked_mul(rhs.den / g1)
            .ok_or("overflow")?;
        Self::new(num, den)
    }

    pub fn div(self, rhs: Self) -> Result<Self, &'static str> {
        if rhs.num == 0 {
            return Err("division by zero");
        }
        self.mul(Self::new(rhs.den, rhs.num)?)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

struct RatParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RatParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<Rational, &'static str> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    lhs = lhs.add(self.parse_term()?)?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs = lhs.sub(self.parse_term()?)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<Rational, &'static str> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    self.pos += 1;
                    lhs = lhs.mul(self.parse_unary()?)?;
                }
                b'/' => {
                    self.pos += 1;
                    lhs = lhs.div(self.parse_unary()?)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Rational, &'static str> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                let v = self.parse_unary()?;
                Rational::new(v.num.checked_neg().ok_or("overflow")?, v.den)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Rational, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("missing closing parenthesis");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_digit() => {
                let start = self.pos;
                let mut val: i128 = 0;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    let d = (self.bytes[self.pos] - b'0') as i128;
                    val = val
                        .checked_mul(10)
                        .and_then(|x| x.checked_add(d))
                        .ok_or("integer overflow")?;
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err("expected integer");
                }
                Ok(Rational { num: val, den: 1 })
            }
            _ => Err("unexpected token in rational expression"),
        }
    }
}

/// Evaluate an exact rational arithmetic expression like `(3/4) + (5/6)`.
pub fn eval_rational(expr: &str) -> Result<String, &'static str> {
    let mut p = RatParser::new(expr);
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing tokens in rational expression");
    }
    Ok(val.to_string())
}

#[inline]
fn looks_like_rational(s: &str) -> bool {
    let mut has_digit = false;
    let mut has_op = false;
    for &b in s.as_bytes() {
        match b {
            b'0'..=b'9' => has_digit = true,
            b'+' | b'-' | b'*' | b'/' => has_op = true,
            b'(' | b')' | b' ' | b'\t' => {}
            _ => return false,
        }
    }
    has_digit && has_op
}

// ===========================================================================
// 2. SemVer 2.0.0 Compare / Bump
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreIdent {
    Numeric(u64),
    AlphaNum(String),
}

impl Ord for PreIdent {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Numeric(a), Self::Numeric(b)) => a.cmp(b),
            (Self::Numeric(_), Self::AlphaNum(_)) => Ordering::Less,
            (Self::AlphaNum(_), Self::Numeric(_)) => Ordering::Greater,
            (Self::AlphaNum(a), Self::AlphaNum(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreIdent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pre: Vec<PreIdent>,
    build: Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let s = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
        let (main_and_pre, build) = match s.split_once('+') {
            Some((left, b)) => {
                if b.is_empty() {
                    return Err("empty build metadata");
                }
                (left, Some(b.to_string()))
            }
            None => (s, None),
        };
        let (core, pre_str) = match main_and_pre.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (main_and_pre, None),
        };
        let mut parts = core.split('.');
        let major = parts
            .next()
            .ok_or("missing major")?
            .parse::<u64>()
            .map_err(|_| "invalid major")?;
        let minor = parts
            .next()
            .ok_or("missing minor")?
            .parse::<u64>()
            .map_err(|_| "invalid minor")?;
        let patch = parts
            .next()
            .ok_or("missing patch")?
            .parse::<u64>()
            .map_err(|_| "invalid patch")?;
        if parts.next().is_some() {
            return Err("too many version segments");
        }
        let mut pre = Vec::new();
        if let Some(p) = pre_str {
            if p.is_empty() {
                return Err("empty prerelease");
            }
            for seg in p.split('.') {
                if seg.is_empty() {
                    return Err("empty prerelease identifier");
                }
                if seg.bytes().all(|b| b.is_ascii_digit()) {
                    let n = seg.parse::<u64>().map_err(|_| "invalid numeric prerelease")?;
                    pre.push(PreIdent::Numeric(n));
                } else {
                    pre.push(PreIdent::AlphaNum(seg.to_string()));
                }
            }
        }
        Ok(Self {
            major,
            minor,
            patch,
            pre,
            build,
        })
    }

    pub fn bump_major(&self) -> Self {
        Self {
            major: self.major + 1,
            minor: 0,
            patch: 0,
            pre: Vec::new(),
            build: None,
        }
    }

    pub fn bump_minor(&self) -> Self {
        Self {
            major: self.major,
            minor: self.minor + 1,
            patch: 0,
            pre: Vec::new(),
            build: None,
        }
    }

    pub fn bump_patch(&self) -> Self {
        Self {
            major: self.major,
            minor: self.minor,
            patch: self.patch + 1,
            pre: Vec::new(),
            build: None,
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre.is_empty() {
            write!(f, "-")?;
            for (i, seg) in self.pre.iter().enumerate() {
                if i > 0 {
                    write!(f, ".")?;
                }
                match seg {
                    PreIdent::Numeric(n) => write!(f, "{n}")?,
                    PreIdent::AlphaNum(s) => write!(f, "{s}")?,
                }
            }
        }
        if let Some(ref b) = self.build {
            write!(f, "+{b}")?;
        }
        Ok(())
    }
}

/// Evaluate SemVer compare or bump commands.
///
/// Supported forms:
/// - `compare <v1> <v2>` / `<v1> vs <v2>` / `<v1> <v2>`
/// - `bump major|minor|patch <v>` / `major|minor|patch <v>`
pub fn eval_semver(payload: &str) -> Result<String, &'static str> {
    let tokens: Vec<&str> = payload.split_whitespace().collect();
    if tokens.is_empty() {
        return Err("empty semver command");
    }

    let first = tokens[0];
    if first.as_bytes().eq_ignore_ascii_case(b"bump") {
        if tokens.len() < 3 {
            return Err("usage: semver bump major|minor|patch <version>");
        }
        // Support both `bump minor 1.2.3` and `bump 1.2.3 minor`.
        let (part, ver_str) = if matches!(
            tokens[1],
            "major" | "minor" | "patch"
        ) || tokens[1].as_bytes().eq_ignore_ascii_case(b"major")
            || tokens[1].as_bytes().eq_ignore_ascii_case(b"minor")
            || tokens[1].as_bytes().eq_ignore_ascii_case(b"patch")
        {
            (tokens[1], tokens[2])
        } else {
            (tokens[2], tokens[1])
        };
        let v = SemVer::parse(ver_str)?;
        let pb = part.as_bytes();
        let bumped = if pb.eq_ignore_ascii_case(b"major") {
            v.bump_major()
        } else if pb.eq_ignore_ascii_case(b"minor") {
            v.bump_minor()
        } else if pb.eq_ignore_ascii_case(b"patch") {
            v.bump_patch()
        } else {
            return Err("unknown bump level");
        };
        return Ok(bumped.to_string());
    }

    let fb = first.as_bytes();
    if (fb.eq_ignore_ascii_case(b"major") || fb.eq_ignore_ascii_case(b"minor") || fb.eq_ignore_ascii_case(b"patch")) && tokens.len() == 2 {
        let v = SemVer::parse(tokens[1])?;
        let bumped = if fb.eq_ignore_ascii_case(b"major") {
            v.bump_major()
        } else if fb.eq_ignore_ascii_case(b"minor") {
            v.bump_minor()
        } else {
            v.bump_patch()
        };
        return Ok(bumped.to_string());
    }

    let (v1_str, v2_str) = if first == "compare" || first == "cmp" {
        if tokens.len() == 3 {
            (tokens[1], tokens[2])
        } else if tokens.len() == 4 && tokens[2].eq_ignore_ascii_case("vs") {
            (tokens[1], tokens[3])
        } else {
            return Err("usage: semver compare <v1> <v2>");
        }
    } else if tokens.len() == 3
        && (tokens[1].eq_ignore_ascii_case("vs") || tokens[1] == "and" || tokens[1] == ",")
    {
        (tokens[0], tokens[2])
    } else if tokens.len() == 2 {
        (tokens[0], tokens[1])
    } else {
        return Err("unrecognized semver command");
    };

    let v1 = SemVer::parse(v1_str)?;
    let v2 = SemVer::parse(v2_str)?;
    let sym = match v1.cmp(&v2) {
        Ordering::Less => "<",
        Ordering::Equal => "=",
        Ordering::Greater => ">",
    };
    Ok(format!("{v1} {sym} {v2}"))
}

// ===========================================================================
// 3. Bitmask / Hex / Binary Math
// ===========================================================================

struct BitParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BitParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_or(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_xor()?;
        while self.peek() == Some(b'|') {
            self.pos += 1;
            lhs |= self.parse_xor()?;
        }
        Ok(lhs)
    }

    fn parse_xor(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(b'^') {
            self.pos += 1;
            lhs ^= self.parse_and()?;
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_shift()?;
        while self.peek() == Some(b'&') {
            self.pos += 1;
            lhs &= self.parse_shift()?;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.pos + 1 < self.bytes.len() {
                if &self.bytes[self.pos..self.pos + 2] == b"<<" {
                    self.pos += 2;
                    let rhs = self.parse_add()?;
                    if rhs >= 64 {
                        lhs = 0;
                    } else {
                        lhs = lhs.wrapping_shl(rhs as u32);
                    }
                    continue;
                }
                if &self.bytes[self.pos..self.pos + 2] == b">>" {
                    self.pos += 2;
                    let rhs = self.parse_add()?;
                    if rhs >= 64 {
                        lhs = 0;
                    } else {
                        lhs = lhs.wrapping_shr(rhs as u32);
                    }
                    continue;
                }
            }
            break;
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    lhs = lhs.wrapping_add(self.parse_mul()?);
                }
                b'-' => {
                    self.pos += 1;
                    lhs = lhs.wrapping_sub(self.parse_mul()?);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<u64, &'static str> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    self.pos += 1;
                    lhs = lhs.wrapping_mul(self.parse_unary()?);
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err("division by zero");
                    }
                    lhs /= rhs;
                }
                b'%' => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err("modulo by zero");
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<u64, &'static str> {
        match self.peek() {
            Some(b'~') | Some(b'!') => {
                self.pos += 1;
                Ok(!self.parse_unary()?)
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(self.parse_unary()?.wrapping_neg())
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<u64, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_or()?;
                if self.peek() != Some(b')') {
                    return Err("missing closing parenthesis");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_digit() => self.parse_number(),
            _ => Err("unexpected token in bitmask expression"),
        }
    }

    fn parse_number(&mut self) -> Result<u64, &'static str> {
        self.skip_ws();
        let radix: u32 = if self.pos + 1 < self.bytes.len() && self.bytes[self.pos] == b'0' {
            match self.bytes[self.pos + 1] {
                b'x' | b'X' => {
                    self.pos += 2;
                    16
                }
                b'b' | b'B' => {
                    self.pos += 2;
                    2
                }
                b'o' | b'O' => {
                    self.pos += 2;
                    8
                }
                _ => 10,
            }
        } else {
            10
        };

        let mut val: u64 = 0;
        let mut digits = 0usize;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'_' {
                self.pos += 1;
                continue;
            }
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => break,
            };
            if digit >= radix {
                return Err("invalid digit for radix");
            }
            val = val
                .checked_mul(radix as u64)
                .and_then(|x| x.checked_add(digit as u64))
                .ok_or("u64 overflow")?;
            digits += 1;
            self.pos += 1;
        }
        if digits == 0 {
            return Err("expected digits");
        }
        Ok(val)
    }
}

/// Evaluate a bitmask/hex/binary expression or bit-inspection command.
pub fn eval_bitmask(input: &str) -> Result<String, &'static str> {
    let trimmed = input.trim();
    if let Some((cmd, rest)) = split_first_word(trimmed) {
        let rest = rest.trim();
        if !rest.is_empty() {
            let cb = cmd.as_bytes();
            if cb.eq_ignore_ascii_case(b"popcount") {
                let v = parse_bit_expr(rest)?;
                return Ok(v.count_ones().to_string());
            } else if cb.eq_ignore_ascii_case(b"clz") {
                let v = parse_bit_expr(rest)?;
                return Ok(v.leading_zeros().to_string());
            } else if cb.eq_ignore_ascii_case(b"ctz") {
                let v = parse_bit_expr(rest)?;
                return Ok(v.trailing_zeros().to_string());
            } else if cb.eq_ignore_ascii_case(b"hex") {
                let v = parse_bit_expr(rest)?;
                return Ok(format!("0x{v:x}"));
            } else if cb.eq_ignore_ascii_case(b"bin") {
                let v = parse_bit_expr(rest)?;
                return Ok(format!("0b{v:b}"));
            }
        }
    }

    let val = parse_bit_expr(trimmed)?;
    Ok(format!("{val} (0x{val:x}, 0b{val:b})"))
}

fn parse_bit_expr(expr: &str) -> Result<u64, &'static str> {
    let mut p = BitParser::new(expr);
    let v = p.parse_or()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing tokens in bitmask expression");
    }
    Ok(v)
}

#[inline]
fn eq_icase_any<'a>(s: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|&c| s.as_bytes().eq_ignore_ascii_case(c.as_bytes()))
}

#[inline]
fn split_first_word(s: &str) -> Option<(&str, &str)> {
    let idx = s.find(|c: char| c.is_ascii_whitespace())?;
    Some((&s[..idx], &s[idx..]))
}

#[inline]
fn looks_like_bitmask(s: &str) -> bool {
    let b = s.as_bytes();
    let has_radix_prefix = b.windows(2).any(|w| {
        w[0] == b'0' && matches!(w[1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    });
    let has_bit_op = b
        .iter()
        .any(|&c| matches!(c, b'&' | b'|' | b'^' | b'~'))
        || b.windows(2).any(|w| w == b"<<" || w == b">>");
    has_radix_prefix || has_bit_op
}

// ===========================================================================
// 4. Cron Schedule Humanizer
// ===========================================================================

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

#[derive(Debug, Clone)]
enum CronField {
    Any,
    Step(u32),
    Range(u32, u32),
    RangeStep(u32, u32, u32),
    Value(u32),
    List(Vec<u32>),
}

fn parse_cron_atom(tok: &str, min: u32, max: u32, is_month: bool, is_dow: bool) -> Result<u32, &'static str> {
    let tb = tok.as_bytes();
    if is_month {
        if tb.eq_ignore_ascii_case(b"JAN") { return Ok(1); }
        if tb.eq_ignore_ascii_case(b"FEB") { return Ok(2); }
        if tb.eq_ignore_ascii_case(b"MAR") { return Ok(3); }
        if tb.eq_ignore_ascii_case(b"APR") { return Ok(4); }
        if tb.eq_ignore_ascii_case(b"MAY") { return Ok(5); }
        if tb.eq_ignore_ascii_case(b"JUN") { return Ok(6); }
        if tb.eq_ignore_ascii_case(b"JUL") { return Ok(7); }
        if tb.eq_ignore_ascii_case(b"AUG") { return Ok(8); }
        if tb.eq_ignore_ascii_case(b"SEP") { return Ok(9); }
        if tb.eq_ignore_ascii_case(b"OCT") { return Ok(10); }
        if tb.eq_ignore_ascii_case(b"NOV") { return Ok(11); }
        if tb.eq_ignore_ascii_case(b"DEC") { return Ok(12); }
    }
    if is_dow {
        if tb.eq_ignore_ascii_case(b"SUN") { return Ok(0); }
        if tb.eq_ignore_ascii_case(b"MON") { return Ok(1); }
        if tb.eq_ignore_ascii_case(b"TUE") { return Ok(2); }
        if tb.eq_ignore_ascii_case(b"WED") { return Ok(3); }
        if tb.eq_ignore_ascii_case(b"THU") { return Ok(4); }
        if tb.eq_ignore_ascii_case(b"FRI") { return Ok(5); }
        if tb.eq_ignore_ascii_case(b"SAT") { return Ok(6); }
    }
    let mut n = tok.parse::<u32>().map_err(|_| "invalid cron integer")?;
    if is_dow && n == 7 {
        n = 0;
    }
    if n < min || n > max {
        return Err("cron value out of range");
    }
    Ok(n)
}

fn parse_cron_field(s: &str, min: u32, max: u32, is_month: bool, is_dow: bool) -> Result<CronField, &'static str> {
    if s == "*" {
        return Ok(CronField::Any);
    }
    if let Some(step_str) = s.strip_prefix("*/") {
        let step = step_str.parse::<u32>().map_err(|_| "invalid cron step")?;
        if step == 0 || step > max.max(1) {
            return Err("cron step out of range");
        }
        return Ok(CronField::Step(step));
    }
    if s.contains(',') {
        let mut vals = Vec::new();
        for part in s.split(',') {
            vals.push(parse_cron_atom(part, min, max, is_month, is_dow)?);
        }
        if vals.is_empty() {
            return Err("empty cron list");
        }
        return Ok(CronField::List(vals));
    }
    if let Some((range_part, step_str)) = s.split_once('/') {
        let step = step_str.parse::<u32>().map_err(|_| "invalid cron step")?;
        if step == 0 {
            return Err("zero cron step");
        }
        let (a, b) = range_part.split_once('-').ok_or("invalid cron range/step")?;
        let lo = parse_cron_atom(a, min, max, is_month, is_dow)?;
        let hi = parse_cron_atom(b, min, max, is_month, is_dow)?;
        if lo > hi {
            return Err("inverted cron range");
        }
        return Ok(CronField::RangeStep(lo, hi, step));
    }
    if let Some((a, b)) = s.split_once('-') {
        let lo = parse_cron_atom(a, min, max, is_month, is_dow)?;
        let hi = parse_cron_atom(b, min, max, is_month, is_dow)?;
        if lo > hi {
            return Err("inverted cron range");
        }
        return Ok(CronField::Range(lo, hi));
    }
    let v = parse_cron_atom(s, min, max, is_month, is_dow)?;
    Ok(CronField::Value(v))
}

/// Humanize a standard 5-field cron expression or `@alias`.
pub fn eval_cron(input: &str) -> Result<String, &'static str> {
    let trimmed = input.trim().trim_matches('"').trim_matches('\'').trim();
    if eq_icase_any(trimmed, &["@yearly", "@annually"]) {
        return Ok("At 00:00, on day 1 of the month, in January".to_string());
    }
    if eq_icase_any(trimmed, &["@monthly"]) {
        return Ok("At 00:00, on day 1 of the month".to_string());
    }
    if eq_icase_any(trimmed, &["@weekly"]) {
        return Ok("At 00:00, on Sunday".to_string());
    }
    if eq_icase_any(trimmed, &["@daily", "@midnight"]) {
        return Ok("At 00:00".to_string());
    }
    if eq_icase_any(trimmed, &["@hourly"]) {
        return Ok("Every hour at minute 0".to_string());
    }

    let fields: Vec<&str> = trimmed.split_whitespace().collect();
    if fields.len() != 5 {
        return Err("cron expression must have 5 fields");
    }

    let min = parse_cron_field(fields[0], 0, 59, false, false)?;
    let hour = parse_cron_field(fields[1], 0, 23, false, false)?;
    let dom = parse_cron_field(fields[2], 1, 31, false, false)?;
    let month = parse_cron_field(fields[3], 1, 12, true, false)?;
    let dow = parse_cron_field(fields[4], 0, 7, false, true)?;

    let mut out = String::with_capacity(64);

    // Time portion (minute + hour)
    match (&min, &hour) {
        (CronField::Any, CronField::Any) => out.push_str("Every minute"),
        (CronField::Step(m), CronField::Any) => {
            out.push_str(&format!("Every {m} minutes"));
        }
        (CronField::Value(m), CronField::Any) => {
            out.push_str(&format!("Every hour at minute {m}"));
        }
        (CronField::Value(m), CronField::Step(h)) => {
            out.push_str(&format!("Every {h} hours at minute {m}"));
        }
        (CronField::Value(m), CronField::Value(h)) => {
            out.push_str(&format!("At {h:02}:{m:02}"));
        }
        (CronField::Step(m), CronField::Value(h)) => {
            out.push_str(&format!("Every {m} minutes during hour {h:02}"));
        }
        (CronField::Range(m1, m2), CronField::Value(h)) => {
            out.push_str(&format!("Minutes {m1} through {m2} past hour {h:02}"));
        }
        _ => {
            out.push_str(&format!(
                "Minute {} of hour {}",
                describe_numeric(&min),
                describe_numeric(&hour)
            ));
        }
    }

    // Day of month
    match &dom {
        CronField::Any => {}
        CronField::Value(d) => out.push_str(&format!(", on day {d} of the month")),
        CronField::Step(s) => out.push_str(&format!(", every {s} days")),
        CronField::Range(a, b) => out.push_str(&format!(", on days {a} through {b} of the month")),
        CronField::RangeStep(a, b, s) => {
            out.push_str(&format!(", every {s} days from day {a} through {b}"))
        }
        CronField::List(v) => {
            out.push_str(", on days ");
            join_u32(&mut out, v);
            out.push_str(" of the month");
        }
    }

    // Month
    match &month {
        CronField::Any => {}
        CronField::Value(m) => out.push_str(&format!(", in {}", MONTHS[(*m - 1) as usize])),
        CronField::Step(s) => out.push_str(&format!(", every {s} months")),
        CronField::Range(a, b) => out.push_str(&format!(
            ", {} through {}",
            MONTHS[(*a - 1) as usize],
            MONTHS[(*b - 1) as usize]
        )),
        CronField::RangeStep(a, b, s) => out.push_str(&format!(
            ", every {s} months from {} through {}",
            MONTHS[(*a - 1) as usize],
            MONTHS[(*b - 1) as usize]
        )),
        CronField::List(v) => {
            out.push_str(", in ");
            for (i, m) in v.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(MONTHS[(*m - 1) as usize]);
            }
        }
    }

    // Day of week
    match &dow {
        CronField::Any => {}
        CronField::Value(d) => out.push_str(&format!(", on {}", WEEKDAYS[*d as usize])),
        CronField::Step(s) => out.push_str(&format!(", every {s} days of the week")),
        CronField::Range(a, b) => out.push_str(&format!(
            ", {} through {}",
            WEEKDAYS[*a as usize], WEEKDAYS[*b as usize]
        )),
        CronField::RangeStep(a, b, s) => out.push_str(&format!(
            ", every {s} days from {} through {}",
            WEEKDAYS[*a as usize], WEEKDAYS[*b as usize]
        )),
        CronField::List(v) => {
            out.push_str(", on ");
            for (i, d) in v.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(WEEKDAYS[*d as usize]);
            }
        }
    }

    Ok(out)
}

fn describe_numeric(f: &CronField) -> String {
    match f {
        CronField::Any => "every".to_string(),
        CronField::Step(s) => format!("every {s}"),
        CronField::Range(a, b) => format!("{a}-{b}"),
        CronField::RangeStep(a, b, s) => format!("{a}-{b}/{s}"),
        CronField::Value(v) => v.to_string(),
        CronField::List(v) => {
            let mut s = String::new();
            join_u32(&mut s, v);
            s
        }
    }
}

fn join_u32(out: &mut String, vals: &[u32]) {
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&v.to_string());
    }
}

fn looks_like_cron(s: &str) -> bool {
    let mut count = 0usize;
    let mut has_cron_char = false;
    for part in s.split_whitespace() {
        count += 1;
        if count > 5 {
            return false;
        }
        if part.contains('*') || part.contains('/') {
            has_cron_char = true;
        }
        if !part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'*' | b'/' | b'-' | b','))
        {
            return false;
        }
    }
    count == 5 && (has_cron_char || s.bytes().all(|b| b.is_ascii_digit() || b == b' ' || b == b'-' || b == b','))
}

// ===========================================================================
// 5. Unit Conversions (ms/s/KiB/MiB/GiB/C/F + friends)
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    // Time (base: seconds)
    Ns,
    Us,
    Ms,
    Sec,
    Min,
    Hour,
    // Bytes (base: bytes)
    Byte,
    KiB,
    MiB,
    GiB,
    TiB,
    KB,
    MB,
    GB,
    TB,
    // Temperature
    Celsius,
    Fahrenheit,
    Kelvin,
}

impl Unit {
    fn parse(raw: &str) -> Option<Self> {
        // Case-sensitive checks for exact canonical binary/SI symbols first
        match raw {
            "B" => return Some(Self::Byte),
            "KiB" => return Some(Self::KiB),
            "MiB" => return Some(Self::MiB),
            "GiB" => return Some(Self::GiB),
            "TiB" => return Some(Self::TiB),
            "KB" => return Some(Self::KB),
            "MB" => return Some(Self::MB),
            "GB" => return Some(Self::GB),
            "TB" => return Some(Self::TB),
            "C" => return Some(Self::Celsius),
            "F" => return Some(Self::Fahrenheit),
            "K" => return Some(Self::Kelvin),
            _ => {}
        }
        // ASCII byte-compare against lowercase candidates (handles mixed case without alloc).
        let rb = raw.as_bytes();
        if rb.eq_ignore_ascii_case(b"ns") || rb.eq_ignore_ascii_case(b"nanosecond") || rb.eq_ignore_ascii_case(b"nanoseconds") {
            Some(Self::Ns)
        } else if rb.eq_ignore_ascii_case(b"us") || raw == "µs" || rb.eq_ignore_ascii_case(b"microsecond") || rb.eq_ignore_ascii_case(b"microseconds") {
            Some(Self::Us)
        } else if rb.eq_ignore_ascii_case(b"ms") || rb.eq_ignore_ascii_case(b"millisecond") || rb.eq_ignore_ascii_case(b"milliseconds") {
            Some(Self::Ms)
        } else if rb.eq_ignore_ascii_case(b"s") || rb.eq_ignore_ascii_case(b"sec") || rb.eq_ignore_ascii_case(b"secs") || rb.eq_ignore_ascii_case(b"second") || rb.eq_ignore_ascii_case(b"seconds") {
            Some(Self::Sec)
        } else if rb.eq_ignore_ascii_case(b"min") || rb.eq_ignore_ascii_case(b"mins") || rb.eq_ignore_ascii_case(b"minute") || rb.eq_ignore_ascii_case(b"minutes") {
            Some(Self::Min)
        } else if rb.eq_ignore_ascii_case(b"h") || rb.eq_ignore_ascii_case(b"hr") || rb.eq_ignore_ascii_case(b"hrs") || rb.eq_ignore_ascii_case(b"hour") || rb.eq_ignore_ascii_case(b"hours") {
            Some(Self::Hour)
        } else if rb.eq_ignore_ascii_case(b"b") || rb.eq_ignore_ascii_case(b"byte") || rb.eq_ignore_ascii_case(b"bytes") {
            Some(Self::Byte)
        } else if rb.eq_ignore_ascii_case(b"kib") { Some(Self::KiB) }
        else if rb.eq_ignore_ascii_case(b"mib") { Some(Self::MiB) }
        else if rb.eq_ignore_ascii_case(b"gib") { Some(Self::GiB) }
        else if rb.eq_ignore_ascii_case(b"tib") { Some(Self::TiB) }
        else if rb.eq_ignore_ascii_case(b"kb") { Some(Self::KB) }
        else if rb.eq_ignore_ascii_case(b"mb") { Some(Self::MB) }
        else if rb.eq_ignore_ascii_case(b"gb") { Some(Self::GB) }
        else if rb.eq_ignore_ascii_case(b"tb") { Some(Self::TB) }
        else if rb.eq_ignore_ascii_case(b"c") || rb.eq_ignore_ascii_case(b"degc") || raw == "°c" || rb.eq_ignore_ascii_case(b"celsius") { Some(Self::Celsius) }
        else if rb.eq_ignore_ascii_case(b"f") || rb.eq_ignore_ascii_case(b"degf") || raw == "°f" || rb.eq_ignore_ascii_case(b"fahrenheit") { Some(Self::Fahrenheit) }
        else if rb.eq_ignore_ascii_case(b"k") || rb.eq_ignore_ascii_case(b"kelvin") { Some(Self::Kelvin) }
        else { None }
    }

    const fn canonical_label(self) -> &'static str {
        match self {
            Self::Ns => "ns",
            Self::Us => "us",
            Self::Ms => "ms",
            Self::Sec => "s",
            Self::Min => "min",
            Self::Hour => "h",
            Self::Byte => "B",
            Self::KiB => "KiB",
            Self::MiB => "MiB",
            Self::GiB => "GiB",
            Self::TiB => "TiB",
            Self::KB => "KB",
            Self::MB => "MB",
            Self::GB => "GB",
            Self::TB => "TB",
            Self::Celsius => "C",
            Self::Fahrenheit => "F",
            Self::Kelvin => "K",
        }
    }

    fn time_scale_secs(self) -> Option<f64> {
        match self {
            Self::Ns => Some(1e-9),
            Self::Us => Some(1e-6),
            Self::Ms => Some(1e-3),
            Self::Sec => Some(1.0),
            Self::Min => Some(60.0),
            Self::Hour => Some(3600.0),
            _ => None,
        }
    }

    fn byte_scale(self) -> Option<f64> {
        match self {
            Self::Byte => Some(1.0),
            Self::KiB => Some(1024.0),
            Self::MiB => Some(1024.0 * 1024.0),
            Self::GiB => Some(1024.0 * 1024.0 * 1024.0),
            Self::TiB => Some(1024.0 * 1024.0 * 1024.0 * 1024.0),
            Self::KB => Some(1e3),
            Self::MB => Some(1e6),
            Self::GB => Some(1e9),
            Self::TB => Some(1e12),
            _ => None,
        }
    }
}

fn convert_units(val: f64, from: Unit, to: Unit) -> Result<f64, &'static str> {
    if let (Some(a), Some(b)) = (from.time_scale_secs(), to.time_scale_secs()) {
        return Ok(val * a / b);
    }
    if let (Some(a), Some(b)) = (from.byte_scale(), to.byte_scale()) {
        return Ok(val * a / b);
    }
    let celsius = match from {
        Unit::Celsius => val,
        Unit::Fahrenheit => (val - 32.0) * 5.0 / 9.0,
        Unit::Kelvin => val - 273.15,
        _ => return Err("incompatible units"),
    };
    match to {
        Unit::Celsius => Ok(celsius),
        Unit::Fahrenheit => Ok(celsius * 9.0 / 5.0 + 32.0),
        Unit::Kelvin => Ok(celsius + 273.15),
        _ => Err("incompatible units"),
    }
}

fn format_clean_f64(v: f64) -> String {
    let rounded = (v * 1_000_000.0).round() / 1_000_000.0;
    if (rounded - rounded.round()).abs() < 1e-9 && rounded.abs() < 1e15 {
        return format!("{}", rounded.round() as i64);
    }
    let s = format!("{rounded:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

/// Evaluate unit conversion queries like `1024 KiB to MiB`, `2500ms in s`, `100 C -> F`.
pub fn eval_unit(input: &str) -> Result<String, &'static str> {
    let tokens: Vec<&str> = input.split_whitespace().collect();
    let (val_str, from_str, to_str) = match tokens.as_slice() {
        // `<val> <from> to|in|-> <to>`
        [v, from, sep, to]
            if sep.eq_ignore_ascii_case("to")
                || sep.eq_ignore_ascii_case("in")
                || *sep == "->" =>
        {
            (*v, *from, *to)
        }
        // `<val><from> to|in|-> <to>`
        [vf, sep, to]
            if sep.eq_ignore_ascii_case("to")
                || sep.eq_ignore_ascii_case("in")
                || *sep == "->" =>
        {
            let split = vf
                .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
                .ok_or("missing source unit")?;
            (&vf[..split], &vf[split..], *to)
        }
        // `<val> <from> <to>`
        [v, from, to] => (*v, *from, *to),
        _ => return Err("usage: <value> <from_unit> to <to_unit>"),
    };

    let val: f64 = val_str.parse().map_err(|_| "invalid numeric value")?;
    let from = Unit::parse(from_str).ok_or("unknown source unit")?;
    let to = Unit::parse(to_str).ok_or("unknown target unit")?;
    let res = convert_units(val, from, to)?;
    Ok(format!("{} {}", format_clean_f64(res), to.canonical_label()))
}

fn looks_like_unit_conversion(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_digit() || b[0] == b'-' || b[0] == b'+') {
        return false;
    }
    s.contains(" to ") || s.contains(" in ") || s.contains(" -> ")
        || s.contains(" TO ") || s.contains(" IN ")
}

// ===========================================================================
// 6. Single-Pass RFC 8259 JSON Validator & Minifier (No DOM Allocation)
// ===========================================================================

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    out: Option<Vec<u8>>,
}

impl<'a> JsonScanner<'a> {
    fn new(input: &'a str, emit: bool) -> Self {
        let out = if emit {
            Some(Vec::with_capacity(input.len()))
        } else {
            None
        };
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            out,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn emit_byte(&mut self, b: u8) {
        if let Some(ref mut out) = self.out {
            out.push(b);
        }
    }

    #[inline]
    fn emit_slice(&mut self, s: &[u8]) {
        if let Some(ref mut out) = self.out {
            out.extend_from_slice(s);
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<(), (usize, &'static str)> {
        if depth > 128 {
            return Err((self.pos, "nesting depth exceeded"));
        }
        self.skip_ws();
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or((self.pos, "unexpected end of input"))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string(),
            b't' => self.parse_literal(b"true"),
            b'f' => self.parse_literal(b"false"),
            b'n' => self.parse_literal(b"null"),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err((self.pos, "unexpected character")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8]) -> Result<(), (usize, &'static str)> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.emit_slice(lit);
            self.pos += lit.len();
            Ok(())
        } else {
            Err((self.pos, "invalid literal"))
        }
    }

    fn parse_string(&mut self) -> Result<(), (usize, &'static str)> {
        let start = self.pos;
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err((self.pos, "expected '\"'"));
        }
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    self.emit_slice(&self.bytes[start..self.pos]);
                    return Ok(());
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or((self.pos, "unterminated escape"))?;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.pos += 1;
                        }
                        b'u' => {
                            self.pos += 1;
                            if self.pos + 4 > self.bytes.len()
                                || !self.bytes[self.pos..self.pos + 4]
                                    .iter()
                                    .all(|c| c.is_ascii_hexdigit())
                            {
                                return Err((self.pos, "invalid unicode escape"));
                            }
                            self.pos += 4;
                        }
                        _ => return Err((self.pos, "invalid escape sequence")),
                    }
                }
                0x00..=0x1F => return Err((self.pos, "unescaped control character in string")),
                _ => self.pos += 1,
            }
        }
        Err((self.pos, "unterminated string"))
    }

    fn parse_number(&mut self) -> Result<(), (usize, &'static str)> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return Err((self.pos, "leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err((self.pos, "invalid number")),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err((self.pos, "missing fractional digits"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err((self.pos, "missing exponent digits"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        self.emit_slice(&self.bytes[start..self.pos]);
        Ok(())
    }

    fn parse_array(&mut self, depth: usize) -> Result<(), (usize, &'static str)> {
        self.pos += 1; // '['
        self.emit_byte(b'[');
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            self.emit_byte(b']');
            return Ok(());
        }
        loop {
            self.parse_value(depth)?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                    self.emit_byte(b',');
                }
                Some(b']') => {
                    self.pos += 1;
                    self.emit_byte(b']');
                    return Ok(());
                }
                _ => return Err((self.pos, "expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<(), (usize, &'static str)> {
        self.pos += 1; // '{'
        self.emit_byte(b'{');
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            self.emit_byte(b'}');
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err((self.pos, "expected ':' after object key"));
            }
            self.pos += 1;
            self.emit_byte(b':');
            self.parse_value(depth)?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                    self.emit_byte(b',');
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.emit_byte(b'}');
                    return Ok(());
                }
                _ => return Err((self.pos, "expected ',' or '}' in object")),
            }
        }
    }
}

/// Validate and minify RFC 8259 JSON in a single pass with zero AST allocation.
pub fn eval_json_minify(input: &str) -> Result<String, String> {
    let mut sc = JsonScanner::new(input, true);
    sc.parse_value(0)
        .map_err(|(pos, msg)| format!("invalid JSON: {msg} at byte {pos}"))?;
    sc.skip_ws();
    if sc.pos != sc.bytes.len() {
        return Err(format!(
            "invalid JSON: trailing content at byte {}",
            sc.pos
        ));
    }
    let bytes = sc.out.unwrap_or_default();
    // Safe because input was valid UTF-8 and we only copied verbatim slices & ASCII tokens.
    Ok(String::from_utf8(bytes).expect("JSON output is valid UTF-8"))
}

/// Validate RFC 8259 JSON in a single pass with zero heap allocations on valid input.
pub fn eval_json_validate(input: &str) -> String {
    let mut sc = JsonScanner::new(input, false);
    match sc.parse_value(0) {
        Ok(()) => {
            sc.skip_ws();
            if sc.pos != sc.bytes.len() {
                format!("invalid: trailing content at byte {}", sc.pos)
            } else {
                "valid".to_string()
            }
        }
        Err((pos, msg)) => format!("invalid: {msg} at byte {pos}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_lock_trie_prefix_and_exact_lookup() {
        let engine = Tier0Engine::new();
        let trie = engine.trie();
        assert!(trie.node_count() > 20);
        assert_eq!(
            trie.longest_prefix_match(b"JSON MINIFY {\"a\": 1}"),
            Some((Tier0Kind::JsonMinify, 11))
        );
        assert_eq!(
            trie.longest_prefix_match(b"semver compare 1.0.0 2.0.0"),
            Some((Tier0Kind::Semver, 6))
        );
        assert_eq!(trie.lookup_exact(b"CRON"), Some(Tier0Kind::CronHumanize));
        assert_eq!(trie.lookup_exact(b"nonexistent"), None);
    }

    #[test]
    fn rational_arithmetic_exact_reduction() {
        assert_eq!(eval_rational("(3/4) + (5/6)").unwrap(), "19/12");
        assert_eq!(eval_rational("(7/12) * (4/9)").unwrap(), "7/27");
        assert_eq!(eval_rational("(2/3) / (4/5)").unwrap(), "5/6");
        assert_eq!(eval_rational("-3/8 - 1/4").unwrap(), "-5/8");
        assert_eq!(eval_rational("(1/2) + (1/2)").unwrap(), "1");
        assert!(eval_rational("1 / 0").is_err());
    }

    #[test]
    fn semver_compare_and_bump() {
        assert_eq!(eval_semver("compare 1.2.3 1.3.0").unwrap(), "1.2.3 < 1.3.0");
        assert_eq!(
            eval_semver("compare 2.0.0-alpha.2 2.0.0-alpha.10").unwrap(),
            "2.0.0-alpha.2 < 2.0.0-alpha.10"
        );
        assert_eq!(
            eval_semver("compare 1.0.0-rc.1 1.0.0").unwrap(),
            "1.0.0-rc.1 < 1.0.0"
        );
        assert_eq!(
            eval_semver("compare 1.0.0+build.1 1.0.0+build.2").unwrap(),
            "1.0.0+build.1 = 1.0.0+build.2"
        );
        assert_eq!(eval_semver("bump major 1.2.3-rc.1").unwrap(), "2.0.0");
        assert_eq!(eval_semver("bump minor v1.2.3").unwrap(), "1.3.0");
        assert_eq!(eval_semver("bump patch 1.2.3").unwrap(), "1.2.4");
    }

    #[test]
    fn bitmask_hex_binary_math() {
        assert_eq!(
            eval_bitmask("(0xff & 0x0f) | (1 << 4)").unwrap(),
            "31 (0x1f, 0b11111)"
        );
        assert_eq!(
            eval_bitmask("0b1010_1100 ^ 0b1111_0000").unwrap(),
            "92 (0x5c, 0b1011100)"
        );
        assert_eq!(eval_bitmask("popcount 0xdeadbeef").unwrap(), "24");
        assert_eq!(eval_bitmask("hex 255").unwrap(), "0xff");
        assert_eq!(eval_bitmask("bin 42").unwrap(), "0b101010");
        assert_eq!(eval_bitmask("ctz 0x100").unwrap(), "8");
    }

    #[test]
    fn cron_humanizer_patterns() {
        assert_eq!(eval_cron("*/5 * * * *").unwrap(), "Every 5 minutes");
        assert_eq!(
            eval_cron("0 9 * * 1-5").unwrap(),
            "At 09:00, Monday through Friday"
        );
        assert_eq!(
            eval_cron("30 14 1 * *").unwrap(),
            "At 14:30, on day 1 of the month"
        );
        assert_eq!(eval_cron("@daily").unwrap(), "At 00:00");
        assert!(eval_cron("99 * * * *").is_err());
    }

    #[test]
    fn unit_conversions_time_bytes_temp() {
        assert_eq!(eval_unit("2500 ms to s").unwrap(), "2.5 s");
        assert_eq!(eval_unit("1024 KiB to MiB").unwrap(), "1 MiB");
        assert_eq!(eval_unit("2 GiB in MiB").unwrap(), "2048 MiB");
        assert_eq!(eval_unit("100 C to F").unwrap(), "212 F");
        assert_eq!(eval_unit("32 F -> C").unwrap(), "0 C");
        assert!(eval_unit("10 ms to MiB").is_err());
    }

    #[test]
    fn json_minify_and_validate() {
        let pretty = "{\n  \"a\": [1, 2, true, null],\n  \"b\": \"hello \\\"world\\\"\"\n}";
        assert_eq!(
            eval_json_minify(pretty).unwrap(),
            "{\"a\":[1,2,true,null],\"b\":\"hello \\\"world\\\"\"}"
        );
        assert_eq!(eval_json_validate(pretty), "valid");
        assert!(eval_json_validate("{\"a\": 01}").starts_with("invalid:"));
        assert!(eval_json_validate("{\"a\": 1,}").starts_with("invalid:"));
        assert!(eval_json_validate("{\"a\": 1} trailing").starts_with("invalid:"));
    }

    #[test]
    fn engine_intercept_end_to_end() {
        let engine = Tier0Engine::new();
        assert_eq!(
            engine.intercept("(3/4) + (5/6)").unwrap().output,
            "19/12"
        );
        assert_eq!(
            engine.intercept("semver bump minor 1.4.9").unwrap().output,
            "1.5.0"
        );
        assert_eq!(
            engine.intercept("0xdead & 0x00ff").unwrap().output,
            "173 (0xad, 0b10101101)"
        );
        assert_eq!(
            engine.intercept("cron 0 9 * * 1-5").unwrap().output,
            "At 09:00, Monday through Friday"
        );
        assert_eq!(
            engine.intercept("1024 KiB to MiB").unwrap().output,
            "1 MiB"
        );
        assert_eq!(
            engine.intercept("json minify { \"x\" : 42 }").unwrap().output,
            "{\"x\":42}"
        );
        assert!(engine
            .intercept("Write a poem about distributed consensus")
            .is_none());
    }

    #[test]
    fn edge_cases_across_all_tier0_evaluators() {
        // Chained rational precedence & negative denominators
        assert_eq!(eval_rational("1/2 + 1/3 * 3/4").unwrap(), "3/4");
        assert_eq!(eval_rational("(-2/3) / (-4/9)").unwrap(), "3/2");
        assert_eq!(eval_rational("0 / 7").unwrap(), "0");

        // Cron named months/weekdays, step ranges, and invalid range rejections
        assert_eq!(
            eval_cron("0 8 15 JAN,JUN MON-FRI").unwrap(),
            "At 08:00, on day 15 of the month, in January, June, Monday through Friday"
        );
        assert_eq!(eval_cron("@hourly").unwrap(), "Every hour at minute 0");
        assert!(eval_cron("0 25 * * *").is_err());
        assert!(eval_cron("*/0 * * * *").is_err());

        // Unit conversion compact form, Kelvin, SI vs binary bytes
        assert_eq!(eval_unit("0 C to K").unwrap(), "273.15 K");
        assert_eq!(eval_unit("1500ms in s").unwrap(), "1.5 s");
        assert_eq!(eval_unit("1 GiB to KiB").unwrap(), "1048576 KiB");

        // Bitmask shifts, unary NOT masked, octal, overflow & div-by-zero
        assert_eq!(eval_bitmask("(~0) & 0xff").unwrap(), "255 (0xff, 0b11111111)");
        assert_eq!(eval_bitmask("0o755 & 0o070").unwrap(), "40 (0x28, 0b101000)");
        assert_eq!(eval_bitmask("clz 1").unwrap(), "63");
        assert!(eval_bitmask("10 / 0").is_err());

        // JSON unicode escape validation & deeply nested rejection
        assert_eq!(eval_json_validate("{\"u\":\"\\u0041\"}"), "valid");
        assert!(eval_json_validate("{\"u\":\"\\u00G1\"}").starts_with("invalid:"));
        assert!(eval_json_validate("\"raw\nnewline\"").starts_with("invalid:"));
    }
}

#[cfg(test)]
mod perf_equivalence_tests {
    use super::*;

    #[test]
    fn routing_decisions_are_case_insensitive() {
        let eng = Tier0Engine::new();
        let cases = [
            "semver bump major 2.3.4",
            "SemVer Bump major 2.3.4",
            "SEMVER BUMP MAJOR 2.3.4",
        ];
        for c in cases {
            let r = eng.intercept(c);
            assert!(r.is_some(), "case: {c}");
            assert_eq!(r.unwrap().output, "3.0.0");
        }
    }

    #[test]
    fn bitmask_and_units_stay_bit_exact() {
        let eng = Tier0Engine::new();
        assert_eq!(eng.intercept("popcount 255").unwrap().output, "8");
        assert_eq!(eng.intercept("POPCOUNT 255").unwrap().output, "8");
        assert_eq!(eng.intercept("hex 255").unwrap().output, "0xff");
        assert_eq!(eng.intercept("HEX 255").unwrap().output, "0xff");
        let a = eng.intercept("1.5 KB to B");
        let b = eng.intercept("1.5 kb to B");
        let c = eng.intercept("1.5 KB TO B");
        assert!(a.is_some() && b.is_some() && c.is_some());
        let out = a.unwrap().output;
        assert_eq!(out, b.unwrap().output);
        assert_eq!(out, c.unwrap().output);
    }
}
