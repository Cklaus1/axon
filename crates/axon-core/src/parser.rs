use crate::ast::*;
use crate::span::Span;
use crate::token::Token;

/// `(param_names, bounds)` parsed from a generic parameter list, where each
/// bound is `(param_name, trait_names)`.
type GenericParams = (Vec<String>, Vec<(String, Vec<String>)>);

// ── Format-string helpers ─────────────────────────────────────────────────────

/// Parse a raw string that may contain `{...}` interpolation markers.
///
/// Escape sequences:
///   `{{`  →  literal `{`
///   `}}`  →  literal `}`
///
/// If the string contains no unescaped `{`, return a plain `Expr::Literal(Literal::Str)`.
/// Otherwise, split into alternating literal and expression segments and return
/// `Expr::FmtStr { parts }`.
/// Push a parsed statement into `stmts`, splicing tuple-destructure desugar
/// blocks into the enclosing scope so their `let` bindings outlive the
/// inner Block. Heuristic: an `Expr::Block` whose first stmt is a `Let`
/// whose name starts with `__tup_` is the destructure desugar from
/// `parse_let` — splice; anything else passes through as a normal stmt.
///
/// Must be used by every site that builds a `Vec<Stmt>` from parsed
/// `parse_expr` results (parse_block, parse_while, parse_for, parse_if,
/// parse_while_let body, etc.) — otherwise `let (a, b) = ...` inside that
/// body would bind into the inner block and the names wouldn't reach the
/// surrounding statements.
fn push_stmt_or_splice_destructure(stmts: &mut Vec<Stmt>, expr: Expr, span: Span) {
    if let Expr::Block(inner) = &expr {
        if inner.first().is_some_and(|s| {
            matches!(
                &s.expr,
                Expr::Let { name, .. } if name.starts_with("__tup_")
            )
        }) {
            for s in inner.iter().cloned() {
                stmts.push(s);
            }
            return;
        }
    }
    stmts.push(Stmt { expr, span });
}

/// LF-3: one element of a `for (a, (b, _)) in xs` pattern.
enum ForPat {
    Name(String),
    Wild,
    Tuple(Vec<ForPat>),
}

/// The synthetic name of a tuple level of a `for` pattern: `<stem>_n<arity>`.
/// The arity is part of the name because `_` binds no `let`, so without it
/// fmt could not print a trailing `_` slot back (`for (a, _) in xs`).
fn for_pat_name(stem: &str, arity: usize) -> String {
    format!("{stem}_n{arity}")
}

/// One `let` per name of the tuple level bound to `base`: `let a = base.0`;
/// a nested tuple at slot k binds `base_k_n<arity>` first, then its names
/// (field access, not `.1.0`, which would lex as a float). `_` binds nothing.
/// Every statement carries `span`, the `for` keyword's.
fn for_pat_lets(base: &str, elems: &[ForPat], span: Span, out: &mut Vec<Stmt>) {
    for (k, elem) in elems.iter().enumerate() {
        let name = match elem {
            ForPat::Wild => continue,
            ForPat::Name(n) => n.clone(),
            ForPat::Tuple(sub) => for_pat_name(&format!("{base}_{k}"), sub.len()),
        };
        out.push(Stmt {
            expr: Expr::Let {
                name: name.clone(),
                ty: None,
                value: Box::new(Expr::FieldAccess {
                    receiver: Box::new(Expr::Ident(base.to_string())),
                    field: k.to_string(),
                }),
            },
            span,
        });
        if let ForPat::Tuple(sub) = elem {
            for_pat_lets(&name, sub, span, out);
        }
    }
}

thread_local! {
    /// Byte offsets where a foreign `mut` was accepted and skipped (M5).
    ///
    /// A thread-local rather than a field on `Program`, which has 48 construction
    /// sites — this matches the pattern the interpreter's provenance and the
    /// audit ledger already use. Drained by the check pipeline, which turns each
    /// into an I-code so a human still learns even though the compiler no longer
    /// refuses.
    static ACCEPTED_MUT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Record that a foreign `mut` was accepted at `offset`.
fn note_accepted_mut(offset: usize) {
    ACCEPTED_MUT.with(|v| v.borrow_mut().push(offset));
}

/// Drain the accepted-`mut` offsets recorded by the most recent parse.
pub fn take_accepted_mut() -> Vec<usize> {
    ACCEPTED_MUT.with(|v| std::mem::take(&mut *v.borrow_mut()))
}

/// Clear the sink before a parse, so a previous parse's notes cannot leak into
/// this one's diagnostics.
pub fn clear_accepted_mut() {
    ACCEPTED_MUT.with(|v| v.borrow_mut().clear());
}

/// The refusal of a [`Token::SlotStr`] in a pattern (CS4-2).
const SLOT_STR_IN_PATTERN: &str = "this string has an interpolation slot holding a string \
     (`{` ... `\"`), and a pattern cannot hold one. To match text that starts with a brace, \
     use a guard: `s if s == \"{{...}\"`";

/// A string literal's parts. `expr_depth` is the outer parser's
/// [`MAX_EXPR_DEPTH`] depth at the literal, under which each `{...}` slot is
/// parsed (AX-60); `too_deep` is set when a slot is refused for nesting, so
/// the outer root reports it like its own refusal, and `tall` when a slot's
/// chain was cut down, so the outer root settles it when it ends.
fn parse_fmt_str_raw(
    raw: &str,
    expr_depth: usize,
    too_deep: &mut bool,
    tall: &mut bool,
) -> Result<Expr> {
    // Fast path: no braces at all.
    if !raw.contains('{') && !raw.contains('}') {
        return Ok(Expr::Literal(Literal::Str(raw.to_string())));
    }

    let mut parts: Vec<FmtPart> = Vec::new();
    let mut remaining = raw;

    while !remaining.is_empty() {
        let next_open = remaining.find('{');
        let next_close = remaining.find('}');

        // Determine which brace comes first (or if there are none).
        let next_brace = match (next_open, next_close) {
            (None, None) => break,
            (Some(o), None) => ('o', o),
            (None, Some(c)) => ('c', c),
            (Some(o), Some(c)) => {
                if o <= c {
                    ('o', o)
                } else {
                    ('c', c)
                }
            }
        };

        match next_brace {
            ('c', c) => {
                // `}}` → literal `}`, lone `}` → treated as literal `}`.
                if c > 0 {
                    parts.push(FmtPart::Lit(remaining[..c].to_string()));
                }
                if remaining[c..].starts_with("}}") {
                    parts.push(FmtPart::Lit("}".to_string()));
                    remaining = &remaining[c + 2..];
                } else {
                    // Lone `}` — treat as literal.
                    parts.push(FmtPart::Lit("}".to_string()));
                    remaining = &remaining[c + 1..];
                }
            }
            _ => {
                let open = next_brace.1;
                // Literal text before the `{`.
                if open > 0 {
                    parts.push(FmtPart::Lit(remaining[..open].to_string()));
                }
                // `{{` → literal `{`.
                if remaining[open..].starts_with("{{") {
                    parts.push(FmtPart::Lit("{".to_string()));
                    remaining = &remaining[open + 2..];
                    continue;
                }
                // Regular interpolation `{expr}`. Find the *matching* close `}`,
                // honoring nested braces so the expression may itself contain
                // `{ }` — e.g. `{to_str(if c { 1 } else { 0 })}` or a struct
                // literal `{f(Pt { x: 1 })}` — and skipping string literals in
                // the slot, so `{id("}")}` closes after the `)` (CS4-2).
                let after_open = &remaining[open + 1..];
                let close_opt = crate::token::slot_close(after_open);
                let close = close_opt.ok_or_else(|| {
                    ParseError::Other("unclosed `{` in interpolated string".into())
                })?;
                let inner = after_open[..close].trim();
                let expr = parse_fmt_inner_expr(inner, expr_depth, too_deep, tall)?;
                parts.push(FmtPart::Expr(Box::new(expr)));
                remaining = &after_open[close + 1..];
            }
        }
    }

    // Any trailing literal text.
    if !remaining.is_empty() {
        parts.push(FmtPart::Lit(remaining.to_string()));
    }

    // Optimise: single literal segment (no actual interpolation).
    if parts.len() == 1 {
        if let FmtPart::Lit(s) = &parts[0] {
            return Ok(Expr::Literal(Literal::Str(s.clone())));
        }
    }

    // Empty format string.
    if parts.is_empty() {
        return Ok(Expr::Literal(Literal::Str(String::new())));
    }

    Ok(Expr::FmtStr { parts })
}

/// Parse the expression inside `{...}` in a format string using the real lexer and parser.
/// This supports arbitrary expressions, e.g. `{to_str(x + 1)}`.
///
/// AX-60: the sub-parser starts at the outer parser's `expr_depth`, so
/// nested interpolations (`"{ \"{ (((…))) }\" }"`) share one
/// [`MAX_EXPR_DEPTH`] budget with the expression around them instead of each
/// slot getting a fresh one. A nesting refusal passes through unwrapped, with
/// `too_deep` set: it is the outer statement's error, not a malformed slot.
/// A chain cut down in the slot is returned with `tall` set, for the outer
/// root to settle at its end like any other cut, so a syntax error later in
/// the slot or the root is still reported.
fn parse_fmt_inner_expr(
    inner: &str,
    expr_depth: usize,
    too_deep: &mut bool,
    tall: &mut bool,
) -> Result<Expr> {
    // A slot whose contents don't even TOKENIZE is the same caller error as one
    // with leftover tokens (`"\d{2,4}"` reaches here as the slot `\d,4`), so it
    // gets the same hint. The bare lexer error — `UnexpectedChar { src: "\\" }` —
    // never mentions that a `{` opened an interpolation, which is the one fact
    // the caller is missing.
    let tokens = crate::lexer::Lexer::tokenize(inner).map_err(|e| {
        ParseError::Other(format!(
            "`{{{inner}}}`: not an expression ({e:?}) — a `{{...}}` slot holds exactly \
             ONE expression. For a literal brace, double it: `{{{{{inner}}}}}`."
        ))
    })?;
    let token_vals: Vec<Token> = tokens.into_iter().map(|(t, _)| t).collect();
    let mut sub = Parser::new(token_vals);
    sub.expr_depth = expr_depth;
    // Same reasoning as the tokenize arm: a slot that runs out mid-expression
    // (`"{x + }"`) reports a bare `Eof` that names neither the string nor the
    // brace that opened the slot.
    // AX-60: the slot's depth starts at the literal's and never returns to
    // 0, where `nested` settles a cut-down sub-expression; the slot's `tall`
    // passes to the outer parser once the slot is known well-formed.
    let expr = match sub.parse_expr() {
        Ok(e) => e,
        Err(e) if sub.too_deep => {
            *too_deep = true;
            return Err(e);
        }
        Err(e) => {
            return Err(ParseError::Other(format!(
                "`{{{inner}}}`: incomplete expression ({e:?}) — a `{{...}}` slot holds \
                 exactly ONE expression. For a literal brace, double it: `{{{{{inner}}}}}`."
            )))
        }
    };
    // The slot must be consumed IN FULL. `parse_expr` happily stops at the first
    // token it cannot continue with, and for a decade of format-string
    // implementations that has meant the tail is discarded in silence — so
    // `"a{2,3}"` became the string `a2` with no diagnostic anywhere.
    //
    // That is not a style question. A counted regex repetition (`\d{2,4}`) is
    // exactly this shape, so the pattern a caller wrote and the pattern the
    // engine searched for were different strings, and nothing said so. Refuse,
    // and name `{{` — because a caller who meant a literal brace has a spelling
    // and needs to be told it, not left to guess.
    if sub.pos < sub.tokens.len() {
        let leftover = &sub.tokens[sub.pos];
        return Err(ParseError::Other(format!(
            "`{{{inner}}}`: unexpected {leftover:?} after the interpolated expression \
             — a `{{...}}` slot holds exactly ONE expression. For a literal brace, \
             double it: `{{{{{inner}}}}}`."
        )));
    }
    *tall |= sub.tall;
    Ok(expr)
}

pub struct Parser {
    tokens: Vec<Token>,
    /// Byte-offset spans parallel to `tokens` (from the lexer).
    spans: Vec<Span>,
    /// Which FILE `spans` index into, carried over from the lexer's spans.
    ///
    /// The parser re-derives spans all over the place (`self.sp(start,
    /// self.current_span().end)` and friends, ~17 sites), and every one of
    /// those used to drop the file identity the lexer had already stamped —
    /// producing a span that says where but not in what. Caching the id once
    /// per parse lets `Parser::sp` restamp it for free.
    source: crate::span::SourceId,
    /// `true` for token[i] when at least one `\n` preceded it in the source.
    newlines: Vec<bool>,
    pos: usize,
    /// Non-zero while inside a speculative parse that may rewind `self.pos`.
    /// When 0, owned `String` payloads inside `self.tokens` can be moved out
    /// via `std::mem::take` instead of cloning.
    backtrack_depth: u32,
    /// Number of currently open `(` or `[` delimiters.  When >0, ASI newline
    /// guards on binary operators are suppressed so that multi-line expressions
    /// inside parentheses / brackets parse correctly.
    paren_depth: usize,
    /// When parsing nested generic types like `Result<Option<i64>>`, the lexer
    /// emits `Token::Shr` (`>>`) as a single token.  `expect_gt` splits it by
    /// consuming the `Shr` token and setting this flag; the *next* `expect_gt`
    /// call then succeeds without advancing the token stream.
    shr_pending: bool,
    /// Current expression-nesting depth, bounded by `MAX_EXPR_DEPTH` so deeply
    /// nested input (e.g. `((((…))))`) fails with a clean parse error instead of
    /// overflowing the parser's recursion and aborting the process.
    expr_depth: usize,
    /// Set when a nesting refusal (`expression nesting too deep`) is raised,
    /// so the root `parse_expr` on wasm32 can report it at the root
    /// expression's start rather than wherever the refusal happened (AX-60).
    too_deep: bool,
    /// AX-60 (wasm32): the AST height of the expression the last operator
    /// layer (`parse_logical` down to `parse_postfix`) returned, so the
    /// layer above knows its operands' heights without walking them.
    expr_h: usize,
    /// AX-60 (wasm32): set when a layer has cut down a sub-expression taller
    /// than [`MAX_EXPR_DEPTH`] while its root is still being parsed (see
    /// [`Parser::bound_height`]); the root is refused when it ends.
    tall: bool,
    /// Phase 5: inline anonymous refinements (`d: i64 where _ != 0`) are
    /// desugared at parse time into fresh synthetic named refinements collected
    /// here; `parse_program` appends them to the program's items. This reuses the
    /// entire named-refinement machinery (transparency + obligations) with no new
    /// `AxonType` variant.
    synthetic_refinements: Vec<RefineDef>,
    /// Counter for unique synthetic refinement names.
    synthetic_refine_count: usize,
    /// Phase 6: set when the file opens with the `surface` marker. In a surface
    /// file, raw effect-row syntax `| {…}` is rejected (E1306) — product code
    /// declares effects through annotations, not substrate plumbing. Default
    /// `false` (substrate) preserves all Phase 1–5 behavior.
    surface_mode: bool,
    /// Phase 6: top-level `handler NAME = handler { … }` definitions, collected
    /// at parse time. A `with NAME { body }` reference is desugared in place to
    /// the defined inline handler (its arms cloned), so the rest of the compiler
    /// only ever sees `HandlerExpr::Inline` — named handlers are pure syntactic
    /// sugar and need no new `Item`/`Program` variant. Maps name → (arms,
    /// return_arm). Same parser-side-table idiom as `synthetic_refinements`.
    handler_defs: std::collections::HashMap<
        String,
        (
            Vec<crate::ast::HandlerArm>,
            Option<Box<crate::ast::HandlerArm>>,
        ),
    >,
}

/// Max nested-expression depth before a graceful parse error. Far beyond any
/// realistic (even generated) code, but below where the parser would overflow
/// the large interpreter/CLI thread stack.
#[cfg(not(target_arch = "wasm32"))]
const MAX_EXPR_DEPTH: usize = 4_000;

/// AX-60: wasm32 runs the front end on wasmtime's default 512 KiB native
/// stack, inside the same 448 KiB budget as the interpreter, so there the
/// limit is that budget over the worst frame chain between two charges
/// (`scripts/wasm_stack_budget.py` checks it on each build), and
/// [`NEST_ALL`] also bounds what native leaves unbounded: statement-level
/// nesting, patterns, types and the height of an operator chain the parser
/// builds in a loop. (An `else if` chain is charged on every target.)
#[cfg(target_arch = "wasm32")]
const MAX_EXPR_DEPTH: usize = 224;

/// AX-60: whether every recursive descent (`parse_expr`, `parse_primary`,
/// `parse_pattern`, `parse_type_atom`, `parse_attr_atom`, a match subject or
/// guard; an `else if` link is charged on every target) charges
/// [`MAX_EXPR_DEPTH`], and every
/// root expression's AST height is checked against it (wasm32 only; native
/// keeps its limits).
const NEST_ALL: bool = cfg!(target_arch = "wasm32");

#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("unexpected end of input")]
    Eof,
    #[error("unexpected token: {0:?}, expected {1}")]
    Unexpected(Token, String),
    // Bug #7: no "parse error:" prefix here — the outer `AxonError::Parse`
    // wrapper (`#[error("parse error: {0}")]` in lib.rs) adds it, so a prefix
    // on this variant too produced "parse error: parse error: ...".
    #[error("{0}")]
    Other(String),
}

type Result<T> = std::result::Result<T, ParseError>;

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        let len = tokens.len();
        let src_id = crate::span::SourceId::UNKNOWN;
        Self {
            tokens,
            spans: vec![Span::dummy(); len],
            newlines: vec![false; len],
            pos: 0,
            backtrack_depth: 0,
            paren_depth: 0,
            shr_pending: false,
            expr_depth: 0,
            too_deep: false,
            expr_h: 0,
            tall: false,
            synthetic_refinements: Vec::new(),
            synthetic_refine_count: 0,
            surface_mode: false,
            handler_defs: std::collections::HashMap::new(),
            source: src_id,
        }
    }

    pub fn with_spans(tokens: Vec<Token>, spans: Vec<Span>) -> Self {
        let len = tokens.len();
        let src_id = Self::derive_source(&spans);
        Self {
            tokens,
            spans,
            newlines: vec![false; len],
            pos: 0,
            backtrack_depth: 0,
            paren_depth: 0,
            shr_pending: false,
            expr_depth: 0,
            too_deep: false,
            expr_h: 0,
            tall: false,
            synthetic_refinements: Vec::new(),
            synthetic_refine_count: 0,
            surface_mode: false,
            handler_defs: std::collections::HashMap::new(),
            source: src_id,
        }
    }

    pub fn with_newlines(tokens: Vec<Token>, spans: Vec<Span>, newlines: Vec<bool>) -> Self {
        let src_id = Self::derive_source(&spans);
        Self {
            tokens,
            spans,
            newlines,
            pos: 0,
            backtrack_depth: 0,
            paren_depth: 0,
            shr_pending: false,
            expr_depth: 0,
            too_deep: false,
            expr_h: 0,
            tall: false,
            synthetic_refinements: Vec::new(),
            synthetic_refine_count: 0,
            surface_mode: false,
            handler_defs: std::collections::HashMap::new(),
            source: src_id,
        }
    }

    /// The file identity the lexer stamped on this token stream, if any.
    fn derive_source(spans: &[Span]) -> crate::span::SourceId {
        spans
            .iter()
            .find(|s| !s.source.is_unknown())
            .map(|s| s.source)
            .unwrap_or(crate::span::SourceId::UNKNOWN)
    }

    /// Build a span over `[start, end)` IN THE FILE BEING PARSED.
    ///
    /// Use this instead of `Span::new` anywhere the offsets came from this
    /// token stream: `Span::new` yields `SourceId::UNKNOWN`, which makes the
    /// resulting diagnostic resolve against whatever file happens to be
    /// ambient at render time — the entry file, even for an imported module.
    #[inline]
    fn sp(&self, start: usize, end: usize) -> Span {
        Span::with_source(start, end, self.source)
    }

    #[inline]
    fn current_span(&self) -> Span {
        self.spans
            .get(self.pos)
            .copied()
            .unwrap_or_else(|| self.eof_span())
    }

    /// The span "at" the end of input: zero-width, at the end of the last token,
    /// in this file. It used to be `Span::dummy()` (0..0), so an item that ends
    /// at end of file took `end = 0`, and one that ALSO starts at byte 0 (a bare
    /// `fn` as the file's only or first-and-last item) was a DUMMY span: every
    /// diagnostic about it was filed under the operator's entry file at line 0
    /// (C9 round 15, amendment 121 -- the sealed/operator split in
    /// `run_check_pipeline_located` reads the file off the span).
    fn eof_span(&self) -> Span {
        match self.spans.iter().rev().find(|s| !s.is_dummy()) {
            Some(last) => Span::with_source(last.end, last.end, self.source),
            None => Span::dummy(),
        }
    }

    #[allow(dead_code)]
    fn span_at(&self, pos: usize) -> Span {
        self.spans
            .get(pos)
            .copied()
            .unwrap_or_else(|| self.eof_span())
    }

    /// Returns `true` if the token at the current position was preceded by a
    /// newline in the source AND we are not inside an open parenthesis/bracket
    /// context (where ASI is suppressed).
    #[inline]
    fn preceded_by_newline(&self) -> bool {
        if self.paren_depth > 0 {
            return false;
        }
        self.newlines.get(self.pos).copied().unwrap_or(false)
    }

    // ── Primitives ───────────────────────────────────────────────────────────

    #[inline]
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    /// True at the `mut` of `&mut T` / `&mut place` (the `&` already eaten).
    /// `mut` is not a keyword, so it only counts when a type / place follows —
    /// a binding literally named `mut` (`&mut` at end of an expression) still
    /// parses as itself.
    #[inline]
    fn at_mut_borrow(&self) -> bool {
        matches!(self.tokens.get(self.pos), Some(Token::Ident(s)) if s == "mut")
            && matches!(
                self.tokens.get(self.pos + 1),
                Some(Token::Ident(_) | Token::LBracket | Token::LParen)
            )
    }

    #[inline]
    fn advance(&mut self) -> Result<&Token> {
        let tok = self.tokens.get(self.pos).ok_or(ParseError::Eof)?;
        self.pos += 1;
        Ok(tok)
    }

    #[inline]
    fn expect(&mut self, expected: &Token) -> Result<()> {
        let tok = self.advance()?;
        if std::mem::discriminant(tok) == std::mem::discriminant(expected) {
            Ok(())
        } else {
            Err(ParseError::Unexpected(tok.clone(), format!("{expected:?}")))
        }
    }

    /// Expect a `>` token in a type context.  Handles the case where the lexer
    /// has already consumed `>>` as a single `Token::Shr` (common in nested
    /// generics like `Result<Option<i64>>`): the first call consumes `Shr` and
    /// records that a second `>` is still owed; the next call consumes that
    /// virtual `>` without advancing.
    fn expect_gt(&mut self) -> Result<()> {
        if self.shr_pending {
            self.shr_pending = false;
            return Ok(());
        }
        match self.peek() {
            Some(Token::Gt) => {
                self.pos += 1;
                Ok(())
            }
            Some(Token::Shr) => {
                self.pos += 1;
                self.shr_pending = true;
                Ok(())
            }
            Some(tok) => Err(ParseError::Unexpected(tok.clone(), "Gt".into())),
            None => Err(ParseError::Eof),
        }
    }

    /// Returns `true` if the next token closes a generic argument list (`>` or
    /// a pending half of a previously-split `>>` token).
    #[inline]
    fn at_gt(&self) -> bool {
        self.shr_pending || matches!(self.peek(), Some(Token::Gt) | Some(Token::Shr))
    }

    #[inline]
    fn eat(&mut self, tok: &Token) -> bool {
        if self
            .peek()
            .map(|t| std::mem::discriminant(t) == std::mem::discriminant(tok))
            .unwrap_or(false)
        {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn expect_ident(&mut self) -> Result<String> {
        let pos = self.pos;
        let tok = self.tokens.get_mut(pos).ok_or(ParseError::Eof)?;
        self.pos += 1;
        match tok {
            Token::Ident(s) => {
                if self.backtrack_depth == 0 {
                    Ok(std::mem::take(s))
                } else {
                    Ok(s.clone())
                }
            }
            other => Err(ParseError::Unexpected(other.clone(), "identifier".into())),
        }
    }

    #[inline]
    fn take_string_from_current(&mut self) -> String {
        let pos = self.pos;
        self.pos += 1;
        let tok = &mut self.tokens[pos];
        match tok {
            Token::Ident(s) | Token::Str(s) | Token::SlotStr(s) | Token::RawStr(s) | Token::Decimal(s) => {
                if self.backtrack_depth == 0 {
                    std::mem::take(s)
                } else {
                    s.clone()
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn at(&self, tok: &Token) -> bool {
        self.peek()
            .map(|t| std::mem::discriminant(t) == std::mem::discriminant(tok))
            .unwrap_or(false)
    }

    /// Returns true if the current position looks like the start of a paren-style
    /// lambda: `(` ... `)` `=>`.  Uses lookahead only; does not consume tokens.
    fn is_paren_lambda(&self) -> bool {
        if !matches!(self.tokens.get(self.pos), Some(Token::LParen)) {
            return false;
        }
        let mut depth: usize = 0;
        let mut i = self.pos;
        while i < self.tokens.len() {
            match &self.tokens[i] {
                Token::LParen => depth += 1,
                Token::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        return matches!(self.tokens.get(i + 1), Some(Token::FatArrow));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Parse `(params) => body` arrow-style lambda.
    fn parse_paren_lambda(&mut self) -> Result<Expr> {
        self.expect(&Token::LParen)?;
        let mut params = Vec::new();
        while !self.at(&Token::RParen) {
            let name = self.expect_ident()?;
            let ty = if self.eat(&Token::Colon) {
                Some(self.parse_type()?)
            } else {
                None
            };
            params.push(LambdaParam { name, ty });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RParen)?;
        self.expect(&Token::FatArrow)?;
        let body = self.parse_logical()?;
        Ok(Expr::Lambda {
            params,
            body: Box::new(body),
            captures: Vec::new(),
        })
    }

    // ── Program ──────────────────────────────────────────────────────────────

    pub fn parse_program(&mut self) -> Result<Program> {
        // Phase 6 §1: an optional `substrate` / `surface` marker as the first
        // token tunes which constructs the file admits. Absent ⇒ substrate (the
        // Phase 1–5 default). `surface` rejects raw effect-row syntax (E1306).
        // The marker is a bare identifier (not a reserved keyword); only the
        // leading position is special — `surface` elsewhere is an ordinary name.
        // It must be on its own (the next token starts an item), so a program
        // that happens to begin with a bare `surface` expression is unaffected:
        // top-level positions only ever start items here.
        if let Some(Token::Ident(name)) = self.peek() {
            let mode = name.clone();
            if mode == "surface" || mode == "substrate" {
                self.surface_mode = mode == "surface";
                let _ = self.advance();
            }
        }
        let mut items = Vec::new();
        while self.peek().is_some() {
            // Phase 6: a top-level `handler NAME = handler { … }` definition is
            // collected into a parser side-table and emits NO item — a `with
            // NAME { body }` reference is desugared to this inline handler later
            // (see `parse_handler`). `handler` is not a keyword, so detect it by
            // the `Ident("handler") Ident(name) Eq` shape.
            if self.try_parse_handler_def()? {
                continue;
            }
            items.push(self.parse_item()?);
        }
        // Phase 5: append the synthetic refinements desugared from inline
        // `T where P` annotations so they register like top-level RefineDefs.
        for r in std::mem::take(&mut self.synthetic_refinements) {
            items.push(Item::RefineDef(r));
        }
        Ok(Program { items })
    }

    /// R8: like [`parse_program`] but on error also returns the byte-offset
    /// `Span` of the token the parser was at when it failed (`current_span`),
    /// so the CLI can resolve a parse error to a `line:col` instead of emitting
    /// it span-less. The span is `dummy` when the failure is at EOF.
    pub fn parse_program_located(mut self) -> std::result::Result<Program, (ParseError, Span)> {
        match self.parse_program() {
            Ok(p) => Ok(p),
            Err(e) => {
                let span = self.current_span();
                Err((e, span))
            }
        }
    }

    /// Parse a leading run of attributes, pulling `@[contained(...)]` and
    /// `@[verify(...)]` out into their structured specs (the rest stay generic
    /// `Attr`s). Shared by `parse_item` (free fns) and `parse_impl_block` (impl
    /// methods) so an impl method can declare `@[contained]`/`@[verify]` exactly
    /// like a free fn — without this, `@[contained]` on an impl method was parsed
    /// as a generic attr and dropped (the capability checker then saw no spec, so
    /// the method silently escaped its declared sandbox).
    fn parse_attrs_with_specs(
        &mut self,
    ) -> Result<(Vec<Attr>, Option<ContainedSpec>, Option<VerifySpec>)> {
        let mut attrs = Vec::new();
        let mut contained_spec: Option<ContainedSpec> = None;
        let mut verify_spec: Option<VerifySpec> = None;
        while self.at(&Token::At) || self.at(&Token::Hash) {
            // Peek ahead: @[ contained ( ... ) ] — parse specially.
            if self.is_contained_attr() {
                // Consume @[ or #[
                if !self.eat(&Token::At) {
                    self.eat(&Token::Hash);
                }
                self.expect(&Token::LBracket)?;
                let _name = self.expect_ident()?; // "contained"
                let spec = self.parse_contained_spec()?;
                self.expect(&Token::RBracket)?;
                contained_spec = Some(spec);
            } else if self.is_verify_attr() {
                // Consume @[ or #[
                let span_start = self.current_span().start;
                if !self.eat(&Token::At) {
                    self.eat(&Token::Hash);
                }
                self.expect(&Token::LBracket)?;
                let _name = self.expect_ident()?; // "verify"
                self.expect(&Token::LParen)?;
                let predicate = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                self.expect(&Token::RBracket)?;
                let span_end = self.current_span().end;
                verify_spec = Some(VerifySpec {
                    predicate: Box::new(predicate),
                    span: self.sp(span_start, span_end),
                });
            } else {
                attrs.push(self.parse_attr()?);
            }
        }
        Ok((attrs, contained_spec, verify_spec))
    }

    fn parse_item(&mut self) -> Result<Item> {
        let (attrs, contained_spec, verify_spec) = self.parse_attrs_with_specs()?;
        let public = self.eat(&Token::Pub);
        match self.peek() {
            Some(Token::Fn) => {
                let mut fndef = self.parse_fn(public, attrs)?;
                fndef.contained = contained_spec;
                fndef.verify = verify_spec;
                Ok(Item::FnDef(fndef))
            }
            Some(Token::Type) => self.parse_type_def(attrs),
            Some(Token::Enum) => Ok(Item::EnumDef(self.parse_enum_def()?)),
            Some(Token::Mod) => Ok(Item::ModDecl(self.parse_mod()?)),
            Some(Token::Use) => Ok(Item::UseDecl(self.parse_use()?)),
            Some(Token::Trait) => Ok(Item::TraitDef(self.parse_trait_def()?)),
            Some(Token::Impl) => Ok(Item::ImplBlock(self.parse_impl_block()?)),
            Some(Token::Let) => {
                let start = self.current_span().start;
                let _ = self.advance();
                let name = self.expect_ident()?;
                self.expect(&Token::Eq)?;
                let value = self.parse_expr()?;
                let span = self.sp(start, self.current_span().end);
                Ok(Item::LetDef {
                    name,
                    value: Box::new(value),
                    span,
                })
            }
            Some(tok) => Err(ParseError::Unexpected(
                tok.clone(),
                "item (fn/type/enum/mod/use/trait/impl/let)".into(),
            )),
            None => Err(ParseError::Eof),
        }
    }

    /// Peek ahead to detect `@[contained` or `#[contained`.
    /// Returns true if the next tokens form the start of a contained attribute.
    fn is_contained_attr(&self) -> bool {
        let sigil_pos = self.pos;
        // Token at sigil_pos should be `@` or `#`
        match self.tokens.get(sigil_pos) {
            Some(Token::At) | Some(Token::Hash) => {}
            _ => return false,
        }
        // Token at sigil_pos+1 should be `[`
        if !matches!(self.tokens.get(sigil_pos + 1), Some(Token::LBracket)) {
            return false;
        }
        // Token at sigil_pos+2 should be `Ident("contained")`
        matches!(self.tokens.get(sigil_pos + 2), Some(Token::Ident(s)) if s == "contained")
    }

    /// Peek ahead to detect `@[verify(` or `#[verify(`.
    /// Returns true only when `verify` is followed by `(` so that the bare
    /// `@[verify]` deferred-attr form (no expression) still falls through to the
    /// generic `parse_attr` path.
    fn is_verify_attr(&self) -> bool {
        let sigil_pos = self.pos;
        match self.tokens.get(sigil_pos) {
            Some(Token::At) | Some(Token::Hash) => {}
            _ => return false,
        }
        if !matches!(self.tokens.get(sigil_pos + 1), Some(Token::LBracket)) {
            return false;
        }
        if !matches!(self.tokens.get(sigil_pos + 2), Some(Token::Ident(s)) if s == "verify") {
            return false;
        }
        matches!(self.tokens.get(sigil_pos + 3), Some(Token::LParen))
    }

    /// Parse the body of `@[contained(...)]` starting after the `contained` identifier
    /// has been consumed. Reads `( clauses )` and builds a `ContainedSpec`.
    ///
    /// Grammar (from PRD §1629–1634):
    ///   contained = "(" clause* ")"
    ///   clause    = "fs"   ":" "[" fs_item* "]"
    ///             | "net"  ":" "[" net_item* "]"
    ///             | "exec" ":" "none"
    ///             | "never" ":" "[" never_item* "]"
    ///   fs_item   = ("read" | "write") "(" str_lit ")" ","?
    ///   net_item  = str_lit ","?
    ///   never_item = ("read" | "write" | "net") "(" str_lit ")" ","?
    ///              | ("exec" | "spawn") ","?
    fn parse_contained_spec(&mut self) -> Result<ContainedSpec> {
        use crate::ast::{ContainedSpec, NeverClause};
        let span_start = self.current_span().start;
        let mut spec = ContainedSpec {
            fs_read: Vec::new(),
            fs_write: Vec::new(),
            net_allow: Vec::new(),
            exec_allowed: false,
            never: Vec::new(),
            native_grants: Vec::new(),
            span: crate::span::Span::dummy(),
        };

        if !self.at(&Token::LParen) {
            // No args — @[contained] with no clauses: allow nothing.
            let span = self.sp(span_start, self.current_span().end);
            spec.span = span;
            return Ok(spec);
        }
        self.expect(&Token::LParen)?;

        // Parse comma-separated clauses until `)`
        while !self.at(&Token::RParen) {
            // Each clause starts with a keyword ident
            let key = self.expect_ident()?;
            match key.as_str() {
                "fs" => {
                    self.expect(&Token::Colon)?;
                    self.expect(&Token::LBracket)?;
                    while !self.at(&Token::RBracket) {
                        let op = self.expect_ident()?;
                        self.expect(&Token::LParen)?;
                        let path = self.expect_str()?;
                        self.expect(&Token::RParen)?;
                        match op.as_str() {
                            "read" => spec.fs_read.push(path),
                            "write" => spec.fs_write.push(path),
                            _ => {
                                return Err(ParseError::Other(format!(
                                    "unknown fs clause `{op}`, expected `read` or `write`"
                                )))
                            }
                        }
                        self.eat(&Token::Comma);
                    }
                    self.expect(&Token::RBracket)?;
                }
                "net" => {
                    self.expect(&Token::Colon)?;
                    self.expect(&Token::LBracket)?;
                    while !self.at(&Token::RBracket) {
                        let host = self.expect_str()?;
                        spec.net_allow.push(host);
                        self.eat(&Token::Comma);
                    }
                    self.expect(&Token::RBracket)?;
                }
                "exec" => {
                    self.expect(&Token::Colon)?;
                    let val = self.expect_ident()?;
                    if val != "none" {
                        spec.exec_allowed = true;
                    }
                }
                "never" => {
                    self.expect(&Token::Colon)?;
                    self.expect(&Token::LBracket)?;
                    while !self.at(&Token::RBracket) {
                        let op = self.expect_ident()?;
                        match op.as_str() {
                            "exec" => spec.never.push(NeverClause::Exec),
                            "spawn" => spec.never.push(NeverClause::Spawn),
                            "read" | "write" | "net" => {
                                self.expect(&Token::LParen)?;
                                let path = self.expect_str()?;
                                self.expect(&Token::RParen)?;
                                match op.as_str() {
                                    "read" => spec.never.push(NeverClause::Read(path)),
                                    "write" => spec.never.push(NeverClause::Write(path)),
                                    "net" => spec.never.push(NeverClause::Net(path)),
                                    _ => unreachable!(),
                                }
                            }
                            _ => {
                                return Err(ParseError::Other(format!(
                                    "unknown never clause `{op}`"
                                )))
                            }
                        }
                        self.eat(&Token::Comma);
                    }
                    self.expect(&Token::RBracket)?;
                }
                // R13 native FFI: a native-module grant — `gfx: any` or
                // `gfx: [present, clear]` (subcap list; v1 records the module
                // name only, sub-cap attenuation is deferred per spec §5). Any
                // other key is an unknown clause.
                _ if crate::native::module(&key).is_some() => {
                    self.expect(&Token::Colon)?;
                    if self.at(&Token::LBracket) {
                        // Subcap list: consume idents but only record the module.
                        self.expect(&Token::LBracket)?;
                        while !self.at(&Token::RBracket) {
                            let _subcap = self.expect_ident()?;
                            self.eat(&Token::Comma);
                        }
                        self.expect(&Token::RBracket)?;
                    } else {
                        // `gfx: any` (or any bare ident shorthand).
                        let _grant = self.expect_ident()?;
                    }
                    spec.native_grants.push(key.clone());
                }
                _ => {
                    return Err(ParseError::Other(format!(
                        "@[contained] unknown clause `{key}`, expected fs/net/exec/never \
                         or a registered native module (e.g. gfx)"
                    )));
                }
            }
            self.eat(&Token::Comma);
        }
        self.expect(&Token::RParen)?;
        let span = self.sp(span_start, self.current_span().end);
        spec.span = span;
        Ok(spec)
    }

    /// Consume a string literal token, returning the string value.
    fn expect_str(&mut self) -> Result<String> {
        match self.advance()? {
            Token::Str(s) => Ok(s.clone()),
            tok => Err(ParseError::Unexpected(tok.clone(), "string literal".into())),
        }
    }

    fn parse_attr(&mut self) -> Result<Attr> {
        // Accept both `@[attr]` (Axon-native) and `#[attr]` (Rust-style) syntax.
        if !self.eat(&Token::At) {
            self.expect(&Token::Hash)?;
        }
        self.expect(&Token::LBracket)?;
        let name = self.expect_ident()?;
        let mut args = Vec::new();
        if self.eat(&Token::LParen) {
            while !self.at(&Token::RParen) {
                // A nested group `ident(...)` — e.g. `@[ai(policy(fallback: …))]`
                // — flattens its inner key:value pairs into the parent attr's
                // args, so `@[ai(policy(fallback: "x"))]` and the flat form
                // `@[ai(fallback: "x")]` produce the SAME `args` (["fallback: x"]).
                // Lets a grouping keyword (`policy`) read naturally without a
                // bespoke AST node.
                if matches!(self.peek(), Some(Token::Ident(_)))
                    && matches!(self.tokens.get(self.pos + 1), Some(Token::LParen))
                {
                    let _group = self.expect_ident()?; // the group name (e.g. "policy")
                    self.expect(&Token::LParen)?;
                    while !self.at(&Token::RParen) {
                        args.push(self.parse_attr_arg()?);
                        self.eat(&Token::Comma);
                    }
                    self.expect(&Token::RParen)?;
                } else {
                    args.push(self.parse_attr_arg()?);
                }
                self.eat(&Token::Comma);
            }
            self.expect(&Token::RParen)?;
        }
        self.expect(&Token::RBracket)?;
        Ok(Attr { name, args })
    }

    /// One attribute argument.  We accept any of:
    ///   - bare identifier:  `maximize_throughput`
    ///   - integer literal:  `42`
    ///   - float literal:    `0.9`
    ///   - string literal:   `"hello"`
    ///   - key:value pair:   `metric: quality`, `target: 0.9`, `mode: "fast"`
    ///
    /// Each is serialised back to a `String` so the AST's
    /// `Attr.args: Vec<String>` field stays unchanged.
    fn parse_attr_arg(&mut self) -> Result<String> {
        let key = self.parse_attr_atom()?;
        if self.eat(&Token::Colon) {
            let val = self.parse_attr_atom()?;
            Ok(format!("{key}: {val}"))
        } else {
            Ok(key)
        }
    }

    /// One attribute argument atom. A `-` or `[` atom nests another, so on
    /// wasm32 each level charges [`MAX_EXPR_DEPTH`] (AX-60), as a type
    /// atom does; out of line there for `scripts/wasm_stack_budget.py`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_attr_atom(&mut self) -> Result<String> {
        if NEST_ALL {
            self.nested(Self::parse_attr_atom_inner)
        } else {
            self.parse_attr_atom_inner()
        }
    }

    fn parse_attr_atom_inner(&mut self) -> Result<String> {
        match self.peek() {
            Some(Token::Ident(_)) => self.expect_ident(),
            Some(Token::Int(n)) => {
                let v = *n;
                let _ = self.advance();
                Ok(v.to_string())
            }
            Some(Token::Float(f)) => {
                let v = *f;
                let _ = self.advance();
                Ok(format!("{v}"))
            }
            Some(Token::Str(s)) => {
                let v = s.clone();
                let _ = self.advance();
                Ok(v)
            }
            Some(Token::Minus) => {
                // Allow `-1` / `-0.25` as a single atom.
                let _ = self.advance();
                let inner = self.parse_attr_atom()?;
                Ok(format!("-{inner}"))
            }
            Some(Token::LBracket) => {
                // List-literal attr value `[a, b, c]` (R5 `test_set: [...]`).
                // Rendered as a flat comma-joined string (`"a,b,c"`) the existing
                // key:value arg machinery carries; the consumer splits on `,`.
                let _ = self.advance(); // [
                let mut elems: Vec<String> = Vec::new();
                while !self.at(&Token::RBracket) {
                    elems.push(self.parse_attr_atom()?);
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::RBracket)?;
                Ok(elems.join(","))
            }
            Some(other) => Err(ParseError::Unexpected(
                other.clone(),
                "attribute argument (ident, number, string, list, or key:value)".into(),
            )),
            None => Err(ParseError::Eof),
        }
    }

    // ── Functions ────────────────────────────────────────────────────────────

    fn parse_fn(&mut self, public: bool, attrs: Vec<Attr>) -> Result<FnDef> {
        let start = self.current_span().start;
        self.expect(&Token::Fn)?;
        let name = self.expect_ident()?;
        let (generic_params, generic_bounds) = self.parse_generic_params()?;
        self.expect(&Token::LParen)?;
        let params = self.parse_params()?;
        self.expect(&Token::RParen)?;
        let return_type = if self.eat(&Token::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        // Phase 6: an optional effect-row clause `| {IO, Net, ...e}` between the
        // return type and the body. Absent ⇒ pure (empty row), so every Phase
        // 1–5 source parses unchanged.
        let effect_row = if self.at(&Token::Pipe) {
            Some(self.parse_effect_row()?)
        } else {
            None
        };
        // Wave R3B (Rattle-inspired): optional contextual `requires [name] { expr }`
        // and `ensures [name] { expr }` contract clauses before the function body.
        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        while let Some(Token::Ident(kw)) = self.peek() {
            let is_req = kw == "requires";
            let is_ens = kw == "ensures";
            if !is_req && !is_ens {
                break;
            }
            let c_start = self.current_span().start;
            let _ = self.advance();
            let clause_name = if matches!(self.peek(), Some(Token::Ident(_))) {
                Some(self.expect_ident()?)
            } else {
                None
            };
            self.expect(&Token::LBrace)?;
            let raw_expr = self.parse_expr()?;
            self.expect(&Token::RBrace)?;
            let c_end = self.current_span().end;
            let expr = if is_ens {
                rewrite_old_prophecy_expr(raw_expr)
            } else {
                raw_expr
            };
            let clause = crate::ast::FnContract {
                name: clause_name,
                expr: Box::new(expr),
                span: self.sp(c_start, c_end),
            };
            if is_req {
                requires.push(clause);
            } else {
                ensures.push(clause);
            }
        }
        let body = self.parse_block()?;
        let end = self.current_span().end;
        Ok(FnDef {
            public,
            name,
            generic_params,
            generic_bounds,
            params,
            return_type,
            body,
            attrs,
            contained: None,
            verify: None,
            effect_row,
            requires,
            ensures,
            span: self.sp(start, end),
        })
    }

    /// Phase 6: parse an effect-row clause `| { eff (, eff)* }`, where each `eff`
    /// is a concrete effect name or a row-extension `...e` (the trailing row
    /// variable). The leading `|` is at the cursor. Surface enforcement of the
    /// rows (E1300–E1308) is a later slice; this only captures the structure.
    fn parse_effect_row(&mut self) -> Result<crate::ast::EffectRow> {
        // §1: surface files reject raw effect-row syntax (E1306) — they declare
        // effects via annotations, not substrate plumbing.
        if self.surface_mode {
            return Err(ParseError::Other(
                "[E1306] effect-row syntax `| {…}` is not allowed in a `surface` file; \
                 declare effects via annotations, or mark the file `substrate`"
                    .into(),
            ));
        }
        let start = self.current_span().start;
        self.expect(&Token::Pipe)?;
        self.expect(&Token::LBrace)?;
        let mut effects = Vec::new();
        let mut row_var = None;
        while !self.at(&Token::RBrace) {
            // A row-extension `...e` (lexed as `..` then optional `.`) closes the
            // row with a trailing variable; it must be the last term.
            if self.eat(&Token::DotDot) {
                let _ = self.eat(&Token::Dot); // the third dot of `...`
                row_var = Some(self.expect_ident()?);
                break;
            }
            effects.push(self.expect_ident()?);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RBrace)?;
        let end = self.current_span().end;
        Ok(crate::ast::EffectRow {
            effects,
            row_var,
            span: self.sp(start, end),
        })
    }

    /// Lookahead: is the `with` at the cursor a Phase-6 handler block? True when
    /// it is followed by `handler` (inline) or by an identifier (the named
    /// handler) — both forms then have a `{ … } { body }` shape. A bare variable
    /// `with` used as a value is not followed by either in a way that forms a
    /// handler head, so this stays conservative.
    fn peek_is_with_handler(&self) -> bool {
        match self.tokens.get(self.pos + 1) {
            // `with handler { … } { body }`
            Some(Token::Ident(s)) if s == "handler" => true,
            // `with <name> { body }` — a named handler reference.
            Some(Token::Ident(_)) => matches!(self.tokens.get(self.pos + 2), Some(Token::LBrace)),
            _ => false,
        }
    }

    /// Phase 6: parse `with <handler> { body }`. The handler is either the
    /// inline `handler { on E(p) => e … return(p) => e }` form or a bare name.
    fn parse_with_handler(&mut self) -> Result<Expr> {
        // consume `with`
        let _ = self.advance();
        let handler = self.parse_handler()?;
        let body = self.parse_block()?;
        Ok(Expr::WithHandler {
            handler: Box::new(handler),
            body: Box::new(body),
        })
    }

    /// Phase 6: if the cursor is at a top-level `handler NAME = handler { … }`
    /// definition, consume it, store its arms in `handler_defs`, and return
    /// `true` (the def emits no AST item — it desugars at each `with NAME` use).
    /// Returns `false` (consuming nothing) when the cursor is not a handler def,
    /// so the caller falls through to `parse_item`. Detected by the
    /// `Ident("handler") Ident(name) Eq` shape — `handler` is not a keyword, and
    /// the trailing `=` distinguishes a definition from a `with handler { … }`
    /// inline use or any other `handler`-named construct.
    fn try_parse_handler_def(&mut self) -> Result<bool> {
        let is_def = matches!(self.peek(), Some(Token::Ident(s)) if s == "handler")
            && matches!(self.tokens.get(self.pos + 1), Some(Token::Ident(_)))
            && matches!(self.tokens.get(self.pos + 2), Some(Token::Eq));
        if !is_def {
            return Ok(false);
        }
        let _ = self.advance(); // `handler`
        let name = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        // RHS is the inline-handler grammar `handler { <arms> }`, parsed by the
        // existing `parse_handler` (it requires the leading `handler` keyword).
        match self.parse_handler()? {
            crate::ast::HandlerExpr::Inline { arms, return_arm } => {
                self.handler_defs.insert(name, (arms, return_arm));
                Ok(true)
            }
            // `handler NAME = <other-name>` (an alias to another named handler)
            // is not supported in this slice; treat the RHS name as the arms of
            // the aliased handler if known, else store nothing (the use site
            // then keeps `Named`, discharging nothing — sound).
            crate::ast::HandlerExpr::Named(rhs) => {
                if let Some(def) = self.handler_defs.get(&rhs).cloned() {
                    self.handler_defs.insert(name, def);
                }
                Ok(true)
            }
        }
    }

    /// Parse the handler head: `handler { <arms> }` (inline) or `<name>` (named).
    fn parse_handler(&mut self) -> Result<crate::ast::HandlerExpr> {
        if matches!(self.peek(), Some(Token::Ident(s)) if s == "handler") {
            let _ = self.advance(); // `handler`
            self.expect(&Token::LBrace)?;
            let mut arms = Vec::new();
            let mut return_arm = None;
            while !self.at(&Token::RBrace) {
                // `return ( pat ) => body`  or  `on Eff ( pat ) => body`.
                let is_return = matches!(self.peek(), Some(Token::Return))
                    || matches!(self.peek(), Some(Token::Ident(s)) if s == "return");
                let effect = if is_return {
                    let _ = self.advance();
                    String::new()
                } else {
                    // `on`
                    if matches!(self.peek(), Some(Token::Ident(s)) if s == "on") {
                        let _ = self.advance();
                    }
                    self.expect_ident()?
                };
                self.expect(&Token::LParen)?;
                let binding = self.parse_pattern()?;
                self.expect(&Token::RParen)?;
                self.expect(&Token::FatArrow)?;
                let body = self.parse_expr()?;
                let arm = crate::ast::HandlerArm {
                    effect,
                    binding,
                    body,
                };
                if is_return {
                    return_arm = Some(Box::new(arm));
                } else {
                    arms.push(arm);
                }
            }
            self.expect(&Token::RBrace)?;
            Ok(crate::ast::HandlerExpr::Inline { arms, return_arm })
        } else {
            // Named handler reference. If the name resolves to a previously-seen
            // `handler NAME = …` definition, DESUGAR it to that inline handler
            // (clone its arms) so the rest of the compiler — effect discharge,
            // resolver, codegen — sees only `Inline` and a named handler behaves
            // exactly like writing the handler inline. An UNKNOWN name (forward
            // reference, or no definition) stays `Named` and discharges nothing,
            // which is sound (it never falsely handles an effect).
            let name = self.expect_ident()?;
            if let Some((arms, return_arm)) = self.handler_defs.get(&name).cloned() {
                Ok(crate::ast::HandlerExpr::Inline { arms, return_arm })
            } else {
                Ok(crate::ast::HandlerExpr::Named(name))
            }
        }
    }

    fn parse_params(&mut self) -> Result<Vec<Param>> {
        let mut params = Vec::new();
        while !self.at(&Token::RParen) {
            // Allow `self` as a parameter name (for trait impls).
            let pspan = self.current_span();
            let name = if self.eat(&Token::SelfKw) {
                "self".to_string()
            } else {
                self.expect_ident()?
            };
            // Bare `self` without `: Type` annotation (e.g. `fn greet(self)`) uses `Self`.
            if name == "self" && !self.at(&Token::Colon) {
                let end = self.current_span().end;
                params.push(Param {
                    name,
                    ty: AxonType::Named("Self".into()),
                    span: self.sp(pspan.start, end),
                });
                if !self.eat(&Token::Comma) {
                    break;
                }
                continue;
            }
            self.expect(&Token::Colon)?;
            let ty = self.parse_type()?;
            // Phase 5: inline anonymous refinement `T where <pred>` on a param.
            let ty = self.maybe_desugar_inline_refinement(ty)?;
            let end = self.current_span().end;
            params.push(Param {
                name,
                ty,
                span: self.sp(pspan.start, end),
            });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        Ok(params)
    }

    /// Phase 5: if the next token is `where`, the just-parsed type `base` carries
    /// an INLINE anonymous refinement (`i64 where _ != 0`). Desugar it into a
    /// fresh synthetic named refinement (`__refine_N`) collected for the program,
    /// returning `Named("__refine_N")` so the named-refinement machinery
    /// (transparency + obligations) applies unchanged. No `where` → type as-is.
    fn maybe_desugar_inline_refinement(&mut self, base: AxonType) -> Result<AxonType> {
        if !self.at(&Token::Where) {
            return Ok(base);
        }
        let start = self.current_span().start;
        self.expect(&Token::Where)?;
        // AX-60: the predicate is kept outside the statement's tree, where
        // no root's height check sees it, so it is checked here.
        let predicate = self.height_checked(Self::parse_expr)?;
        let end = self.current_span().end;
        // Qualified by the file's source id: numbered per file alone, the
        // suite's and a candidate's first inline refinement were both
        // `__refine_0`, and the merged program refused an honest candidate
        // (E0002) — or, had it not, one predicate would have replaced the other.
        let name = if self.source.is_unknown() {
            format!("__refine_{}", self.synthetic_refine_count)
        } else {
            format!("__refine_{}_{}", self.source.0, self.synthetic_refine_count)
        };
        self.synthetic_refine_count += 1;
        self.synthetic_refinements.push(RefineDef {
            name: name.clone(),
            base,
            predicate: Box::new(predicate),
            attrs: Vec::new(),
            span: self.sp(start, end),
        });
        Ok(AxonType::Named(name))
    }

    /// Parse optional generic type parameter list: `<A, B: Trait1 + Trait2, C>` after an item name.
    /// Returns `(param_names, bounds)` where `bounds` is `Vec<(param_name, trait_names)>`.
    /// Bounds are only stored for entries that actually have a `:` clause.
    fn parse_generic_params(&mut self) -> Result<GenericParams> {
        // Lookahead: `<` followed by an ident (type param) or `>` (empty list).
        // Distinguish from `<` as a comparison operator.
        let is_generic_start = self.at(&Token::Lt)
            && matches!(
                self.tokens.get(self.pos + 1),
                Some(Token::Ident(_)) | Some(Token::Gt)
            );
        if !is_generic_start {
            return Ok((Vec::new(), Vec::new()));
        }
        self.advance()?; // consume `<`
        let mut params = Vec::new();
        let mut bounds: Vec<(String, Vec<String>)> = Vec::new();
        while !self.at_gt() {
            let name = self.expect_ident()?;
            if self.eat(&Token::Colon) {
                let mut traits = vec![self.expect_ident()?];
                while self.eat(&Token::Plus) {
                    traits.push(self.expect_ident()?);
                }
                bounds.push((name.clone(), traits));
            }
            params.push(name);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect_gt()?;
        Ok((params, bounds))
    }

    // ── Types ────────────────────────────────────────────────────────────────

    fn parse_type(&mut self) -> Result<AxonType> {
        let first = self.parse_type_atom()?;
        // TypeScript-style union: `A|B|C`. Collect successive `| T` atoms — but a
        // `|` immediately followed by `{` is a Phase-6 effect-row clause on the
        // enclosing fn signature (`-> T | {IO}`), NOT a union member, so leave it
        // for parse_fn to consume.
        if self.at(&Token::Pipe) && !self.peek_is_effect_row() {
            let mut members = vec![first];
            // Consume `| T` members, but stop before a `| {…}` effect row.
            while !self.peek_is_effect_row() && self.eat(&Token::Pipe) {
                members.push(self.parse_type_atom()?);
            }
            return Ok(AxonType::Union(members));
        }
        Ok(first)
    }

    /// True when the cursor is at a `|` that begins a Phase-6 effect row (`| {`),
    /// rather than a type union (`| T`). Used to keep the row clause out of the
    /// return type so `parse_fn` can attach it to the signature.
    fn peek_is_effect_row(&self) -> bool {
        matches!(self.tokens.get(self.pos), Some(Token::Pipe))
            && matches!(self.tokens.get(self.pos + 1), Some(Token::LBrace))
    }

    // Out of line on wasm32 so `scripts/wasm_stack_budget.py` can find each
    // function that charges `MAX_EXPR_DEPTH` (likewise on the other three).
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_type_atom(&mut self) -> Result<AxonType> {
        if NEST_ALL {
            self.nested(Self::parse_type_atom_inner)
        } else {
            self.parse_type_atom_inner()
        }
    }

    fn parse_type_atom_inner(&mut self) -> Result<AxonType> {
        // `dyn Trait` — trait object type
        if self.eat(&Token::Dyn) {
            let name = self.expect_ident()?;
            return Ok(AxonType::DynTrait(name));
        }
        if self.eat(&Token::Ampersand) {
            if self.at_mut_borrow() {
                self.advance()?;
                return Ok(AxonType::RefMut(Box::new(self.parse_type_atom()?)));
            }
            return Ok(AxonType::Ref(Box::new(self.parse_type_atom()?)));
        }
        // R17 HAL: `*T` — raw pointer type, substrate-only.
        if self.eat(&Token::Star) {
            if self.surface_mode {
                return Err(ParseError::Other(
                    "[E1700] raw pointer `*T` is not allowed in a `surface` file; \
                     move to a `substrate` file"
                        .into(),
                ));
            }
            return Ok(AxonType::RawPtr(Box::new(self.parse_type_atom()?)));
        }
        // Tuple type: `(T1, T2, ...)` or unit `()`.
        // Disambiguation: `(` followed by `)` → unit type `()`.
        //                 `(` followed by a type → tuple (must have ≥1 comma).
        if self.at(&Token::LParen) {
            // `()` — unit type, or `() -> R` zero-arg function type.
            if matches!(self.tokens.get(self.pos + 1), Some(Token::RParen)) {
                self.advance()?; // consume `(`
                self.advance()?; // consume `)`
                if self.eat(&Token::Arrow) {
                    let ret = self.parse_type()?;
                    return Ok(AxonType::Fn {
                        params: Vec::new(),
                        ret: Box::new(ret),
                    });
                }
                return Ok(AxonType::Named("()".to_string()));
            }
            self.advance()?; // consume `(`
                             // Phase 5: a parenthesised inline refinement `(T where <pred>)` — the
                             // unambiguous form for a refinement in a position (e.g. a return type)
                             // where a bare `where` would clash with a generic where-clause.
            let inner_ty = self.parse_type()?;
            let first_elem = self.maybe_desugar_inline_refinement(inner_ty)?;
            let mut elems = vec![first_elem];
            let mut had_comma = false;
            while self.eat(&Token::Comma) {
                had_comma = true;
                if self.at(&Token::RParen) {
                    break;
                }
                elems.push(self.parse_type()?);
            }
            self.expect(&Token::RParen)?;
            // `(P0, P1, ...) -> R` — parenthesised function type (no `fn` keyword),
            // e.g. `f: (i64) -> i64`. This shape is used by higher-order params and
            // closure-returning functions.
            if self.eat(&Token::Arrow) {
                let ret = self.parse_type()?;
                return Ok(AxonType::Fn {
                    params: elems,
                    ret: Box::new(ret),
                });
            }
            // A comma means a real tuple `(T1, T2)`; otherwise a grouping `(T)`.
            if had_comma {
                return Ok(AxonType::Tuple(elems));
            }
            return Ok(elems.into_iter().next().unwrap());
        }
        if self.eat(&Token::LBracket) {
            let inner = self.parse_type()?;
            // Optional fixed-size suffix `[T; N]`. The length is not yet tracked
            // in the type system, so a sized array is modelled as a slice.
            if self.eat(&Token::Semi) {
                self.advance()?; // consume the length literal
            }
            self.expect(&Token::RBracket)?;
            return Ok(AxonType::Slice(Box::new(inner)));
        }
        // `chan<T>` — channel type (the lexer makes `chan` a keyword, so it never
        // reaches the named-type match below where `"chan"` is also handled).
        if self.eat(&Token::Chan) {
            self.expect(&Token::Lt)?;
            let inner = self.parse_type()?;
            self.expect_gt()?;
            return Ok(AxonType::Chan(Box::new(inner)));
        }
        // `fn(P0, P1) -> R` — function type
        if self.eat(&Token::Fn) {
            self.expect(&Token::LParen)?;
            let mut params = Vec::new();
            while !self.at(&Token::RParen) {
                params.push(self.parse_type()?);
                if !self.eat(&Token::Comma) {
                    break;
                }
            }
            self.expect(&Token::RParen)?;
            let ret = if self.eat(&Token::Arrow) {
                self.parse_type()?
            } else {
                AxonType::Named("()".to_string())
            };
            return Ok(AxonType::Fn {
                params,
                ret: Box::new(ret),
            });
        }
        let name = self.expect_ident()?;
        match name.as_str() {
            "Result" => {
                self.expect(&Token::Lt)?;
                let ok = self.parse_type()?;
                self.expect(&Token::Comma)?;
                let err = self.parse_type()?;
                self.expect_gt()?;
                Ok(AxonType::Result {
                    ok: Box::new(ok),
                    err: Box::new(err),
                })
            }
            "Option" => {
                self.expect(&Token::Lt)?;
                let inner = self.parse_type()?;
                self.expect_gt()?;
                Ok(AxonType::Option(Box::new(inner)))
            }
            "Chan" | "chan" => {
                self.expect(&Token::Lt)?;
                let inner = self.parse_type()?;
                self.expect_gt()?;
                Ok(AxonType::Chan(Box::new(inner)))
            }
            _ if self.at(&Token::Lt) => {
                self.advance()?;
                let mut args = Vec::new();
                while !self.at_gt() {
                    args.push(self.parse_type()?);
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect_gt()?;
                Ok(AxonType::Generic { base: name, args })
            }
            // R17: `never` (diverging return type — fn does not return)
            "never" | "Never" => Ok(AxonType::Named("never".to_string())),
            _ => Ok(AxonType::Named(name)),
        }
    }

    // ── Struct / Enum / Mod / Use ─────────────────────────────────────────────

    /// `type Name = { fields }` (struct) OR the sum-type sugar
    /// `type Name = Variant { fields }? ( | Variant ... )*`, which produces the
    /// same `EnumDef` as `enum Name { ... }`. Returns the appropriate `Item`.
    fn parse_type_def(&mut self, attrs: Vec<Attr>) -> Result<Item> {
        let start = self.current_span().start;
        self.expect(&Token::Type)?;
        let name = self.expect_ident()?;
        let (generic_params, _) = self.parse_generic_params()?;
        self.expect(&Token::Eq)?;

        // Sum-type form: the RHS starts with a variant name, not `{`.
        if !self.at(&Token::LBrace) {
            // Phase 5 named refinement: `type Name = BaseType where <pred>`. A
            // refinement RHS is a single base TYPE followed by `where`; an enum
            // RHS is a variant name optionally followed by `{ … }` fields and/or
            // `| more`. Disambiguate by parsing a type first and peeking for
            // `where` — but only when the RHS can't be a multi-variant enum. We
            // detect the refinement by: a bare type name with NO variant fields,
            // immediately followed by `where`.
            // A nesting refusal (AX-60, wasm32) is the program's error, not a
            // sign the RHS is an enum: pass it through, where it happened, as
            // a too-deep type anywhere else outside an expression is. Native
            // keeps its rewind (a refusal in a tuple element's `where`
            // predicate still falls back to the enum parse there).
            let checkpoint = self.pos;
            self.too_deep = false;
            self.backtrack_depth += 1;
            let parsed_base = self.parse_type();
            self.backtrack_depth -= 1;
            match parsed_base {
                Err(e) if NEST_ALL && self.too_deep => return Err(e),
                Ok(base) if self.at(&Token::Where) => {
                    self.expect(&Token::Where)?;
                    let predicate = self.parse_expr()?;
                    let end = self.current_span().end;
                    return Ok(Item::RefineDef(RefineDef {
                        name,
                        base,
                        predicate: Box::new(predicate),
                        attrs,
                        span: self.sp(start, end),
                    }));
                }
                _ => {}
            }
            // Not a refinement — rewind and parse as an enum.
            self.pos = checkpoint;

            let mut variants = Vec::new();
            loop {
                let vname = self.expect_ident()?;
                let fields = self.parse_variant_fields()?;
                variants.push(EnumVariant {
                    name: vname,
                    fields,
                });
                if !self.eat(&Token::Pipe) {
                    break;
                }
            }
            let end = self.current_span().end;
            return Ok(Item::EnumDef(EnumDef {
                name,
                generic_params,
                variants,
                span: self.sp(start, end),
            }));
        }

        // Struct form: `type Name = { field: Type, ..., ghost inv: <expr> }`.
        self.expect(&Token::LBrace)?;
        let mut fields = Vec::new();
        let mut ghost_invariants: Vec<Expr> = Vec::new();
        while !self.at(&Token::RBrace) {
            // Wave R3B (Rattle-inspired): zero-cost erased `ghost <inv_name>: <expr>` (or
            // `ghost <inv_name>: { <expr> }`). Disambiguated from an ordinary field named
            // `ghost: Type` by requiring an identifier immediately after `ghost`.
            if matches!(self.peek(), Some(Token::Ident(s)) if s == "ghost")
                && matches!(self.tokens.get(self.pos + 1), Some(Token::Ident(_)))
            {
                let _ = self.advance(); // consume `ghost`
                let _inv_name = self.expect_ident()?;
                self.expect(&Token::Colon)?;
                let inv_expr = if self.eat(&Token::LBrace) {
                    let e = self.parse_expr()?;
                    self.expect(&Token::RBrace)?;
                    e
                } else {
                    self.parse_expr()?
                };
                ghost_invariants.push(inv_expr);
                self.eat(&Token::Comma);
                continue;
            }
            let fname = self.expect_ident()?;
            self.expect(&Token::Colon)?;
            let ty = self.parse_type()?;
            // Phase 5: inline anonymous refinement on a struct field type
            // (`{ v: i64 where _ > 0 }`).
            let ty = self.maybe_desugar_inline_refinement(ty)?;
            fields.push(TypeField { name: fname, ty });
            self.eat(&Token::Comma);
        }
        self.expect(&Token::RBrace)?;
        // Phase 5 + Wave R3B: combine zero-cost `ghost` struct invariants with any
        // trailing `where <pred>` refinement via logical AND.
        let mut refinement = if self.eat(&Token::Where) {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        for ginv in ghost_invariants.into_iter().rev() {
            refinement = match refinement {
                None => Some(Box::new(ginv)),
                Some(prev) => Some(Box::new(Expr::BinOp {
                    op: BinOp::And,
                    left: Box::new(ginv),
                    right: prev,
                })),
            };
        }
        let end = self.current_span().end;
        Ok(Item::TypeDef(TypeDef {
            name,
            generic_params,
            fields,
            attrs,
            refinement,
            span: self.sp(start, end),
        }))
    }

    /// Parse an enum variant's optional `{ field: Type, ... }` payload (shared by
    /// the `enum` and `type = | ` forms). No braces → a unit variant.
    fn parse_variant_fields(&mut self) -> Result<Vec<TypeField>> {
        if !self.eat(&Token::LBrace) {
            return Ok(Vec::new());
        }
        let mut fs = Vec::new();
        while !self.at(&Token::RBrace) {
            let fname = self.expect_ident()?;
            self.expect(&Token::Colon)?;
            let ty = self.parse_type()?;
            fs.push(TypeField { name: fname, ty });
            self.eat(&Token::Comma);
        }
        self.expect(&Token::RBrace)?;
        Ok(fs)
    }

    fn parse_enum_def(&mut self) -> Result<EnumDef> {
        let start = self.current_span().start;
        self.expect(&Token::Enum)?;
        let name = self.expect_ident()?;
        let (generic_params, _) = self.parse_generic_params()?;
        self.expect(&Token::LBrace)?;
        let mut variants = Vec::new();
        while !self.at(&Token::RBrace) {
            let vname = self.expect_ident()?;
            let fields = self.parse_variant_fields()?;
            variants.push(EnumVariant {
                name: vname,
                fields,
            });
            self.eat(&Token::Comma);
        }
        self.expect(&Token::RBrace)?;
        let end = self.current_span().end;
        Ok(EnumDef {
            name,
            generic_params,
            variants,
            span: self.sp(start, end),
        })
    }

    // ── Phase 3: Trait and impl block parsers ────────────────────────────────

    fn parse_trait_def(&mut self) -> Result<TraitDef> {
        let start = self.current_span().start;
        self.expect(&Token::Trait)?;
        let name = self.expect_ident()?;
        let (generic_params, _) = self.parse_generic_params()?;
        self.expect(&Token::LBrace)?;
        let mut methods = Vec::new();
        while !self.at(&Token::RBrace) {
            let mspan = self.current_span();
            self.expect(&Token::Fn)?;
            let mname = self.expect_ident()?;
            self.expect(&Token::LParen)?;
            // First param may be bare `self` or `self: TraitName`.
            let params = if self.at(&Token::SelfKw) {
                self.advance()?;
                // Check for explicit type annotation: `self: SomeType`
                let self_ty = if self.eat(&Token::Colon) {
                    // Explicit annotation — parse the type but normalize to Self.
                    let _ = self.parse_type()?;
                    AxonType::Named("Self".to_string())
                } else {
                    AxonType::Named("Self".to_string())
                };
                let mut ps = vec![Param {
                    name: "self".into(),
                    ty: self_ty,
                    span: mspan,
                }];
                while self.eat(&Token::Comma) {
                    let pspan = self.current_span();
                    let pname = self.expect_ident()?;
                    self.expect(&Token::Colon)?;
                    let pty = self.parse_type()?;
                    let pend = self.current_span().end;
                    ps.push(Param {
                        name: pname,
                        ty: pty,
                        span: self.sp(pspan.start, pend),
                    });
                }
                ps
            } else {
                self.parse_params()?
            };
            self.expect(&Token::RParen)?;
            let return_type = if self.eat(&Token::Arrow) {
                Some(self.parse_type()?)
            } else {
                None
            };
            let mend = self.current_span().end;
            methods.push(TraitMethod {
                name: mname,
                params,
                return_type,
                span: self.sp(mspan.start, mend),
            });
            self.eat(&Token::Semi);
        }
        self.expect(&Token::RBrace)?;
        let end = self.current_span().end;
        Ok(TraitDef {
            name,
            generic_params,
            methods,
            span: self.sp(start, end),
        })
    }

    fn parse_impl_block(&mut self) -> Result<ImplBlock> {
        let start = self.current_span().start;
        self.expect(&Token::Impl)?;
        // `impl<T: Bound> Trait for Type<T>` — type parameters introduced by
        // the impl come before the trait name (Rust-style). They are bound
        // in both `Trait` and `Type`.
        let (impl_params_pre, impl_bounds_pre) = self.parse_generic_params()?;
        let trait_name = self.expect_ident()?;
        // Legacy syntax: `impl Trait<T> for Type` — generic args after the
        // trait name. We treat these the same as pre-name params for now.
        let (impl_params_post, impl_bounds_post) = self.parse_generic_params()?;
        let mut generic_params = impl_params_pre;
        generic_params.extend(impl_params_post);
        let mut generic_bounds = impl_bounds_pre;
        generic_bounds.extend(impl_bounds_post);
        self.expect(&Token::For)?;
        let for_type = self.parse_type()?;
        self.expect(&Token::LBrace)?;
        let mut methods = Vec::new();
        while !self.at(&Token::RBrace) {
            // Use the same attr parser as free fns so an impl method can carry
            // structured `@[contained]`/`@[verify]` specs (not just generic
            // attrs) — otherwise its declared sandbox would be silently dropped.
            let (attrs, contained_spec, verify_spec) = self.parse_attrs_with_specs()?;
            let public = self.eat(&Token::Pub);
            let mut m = self.parse_fn(public, attrs)?;
            m.contained = contained_spec;
            m.verify = verify_spec;
            // CS3-4: a bare `self` param is typed `Self` by `parse_params`;
            // inside an impl that IS the impl's type. Rewrite it here so the
            // checker, infer, interpreter and codegen all see the AST that
            // `self: Dog` produces (the checker binds `Self` only in a trait).
            for p in &mut m.params {
                if p.name == "self" && matches!(&p.ty, AxonType::Named(n) if n == "Self") {
                    p.ty = for_type.clone();
                }
            }
            methods.push(m);
        }
        self.expect(&Token::RBrace)?;
        let end = self.current_span().end;
        Ok(ImplBlock {
            trait_name,
            for_type,
            methods,
            generic_params,
            generic_bounds,
            span: self.sp(start, end),
        })
    }

    fn parse_mod(&mut self) -> Result<ModDecl> {
        let start = self.current_span().start;
        self.expect(&Token::Mod)?;
        let name = self.expect_ident()?;
        let end = self.spans.get(self.pos - 1).map_or(start, |s| s.end);
        Ok(ModDecl {
            name,
            span: self.sp(start, end),
        })
    }

    fn parse_use(&mut self) -> Result<UseDecl> {
        let start = self.current_span().start;
        self.expect(&Token::Use)?;
        let mut path = vec![self.expect_ident()?];
        while self.eat(&Token::Dot) || self.eat(&Token::ColonColon) {
            match self.peek() {
                Some(Token::LBrace) => break,
                _ => path.push(self.expect_ident()?),
            }
        }
        let mut items = Vec::new();
        if self.eat(&Token::LBrace) {
            while !self.at(&Token::RBrace) {
                items.push(self.expect_ident()?);
                self.eat(&Token::Comma);
            }
            self.expect(&Token::RBrace)?;
        }
        let end = self.spans.get(self.pos - 1).map_or(start, |s| s.end);
        Ok(UseDecl {
            path,
            items,
            span: self.sp(start, end),
        })
    }

    // ── Blocks & Statements ──────────────────────────────────────────────────

    fn parse_block(&mut self) -> Result<Expr> {
        self.expect(&Token::LBrace)?;
        // A brace block's statements are newline-separated NO MATTER what
        // encloses it. `paren_depth` disables the ASI guards, and a lambda body
        // inside a call's argument list is still "inside parens" -- so without
        // this reset, a block whose statements are
        //
        //     let region = f[1]
        //     [id, region]
        //
        // parses the array literal as an INDEX of the previous line and dies at
        // `expected RBracket`. That is the ordinary shape of a record-building
        // `arr_map` lambda, so the ambiguity was reachable from the first thing
        // a reader writes rather than from a corner.
        let saved_depth = self.paren_depth;
        self.paren_depth = 0;
        let mut stmts = Vec::with_capacity(8);
        while !self.at(&Token::RBrace) {
            let span = self.current_span();
            let expr = self.parse_expr()?;
            self.eat(&Token::Semi);
            push_stmt_or_splice_destructure(&mut stmts, expr, span);
        }
        self.expect(&Token::RBrace)?;
        self.paren_depth = saved_depth;
        Ok(Expr::Block(stmts))
    }

    // ── Expressions ──────────────────────────────────────────────────────────

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_expr(&mut self) -> Result<Expr> {
        if !NEST_ALL {
            return self.parse_expr_inner();
        }
        // AX-60: a root expression (a statement of a fn body, a contract, a
        // constant) is checked for AST height, which bounds the later
        // recursive walks over its AST (resolution, compilation, evaluation),
        // including over the operator chains the parser builds in a loop. It
        // does not bound the depth of a type the checker infers from flat
        // source. A refusal anywhere under a root is reported at the root's
        // first token, the start of the statement (the `let` of `let x =
        // ...`): the error span is the parser's position, and the token where
        // the limit tripped (or the one after an over-tall chain) says
        // nothing about which expression to split.
        let root = self.expr_depth == 0;
        if root {
            self.too_deep = false;
        }
        let start = self.pos;
        self.backtrack_depth += 1;
        let r = self.nested(Self::parse_expr_inner).and_then(|e| {
            if root && crate::ast::expr_height_exceeds(&e, MAX_EXPR_DEPTH) {
                Err(self.refuse_tall(e))
            } else {
                Ok(e)
            }
        });
        self.backtrack_depth -= 1;
        if root && r.is_err() && self.too_deep {
            self.pos = start;
        }
        r
    }

    fn parse_expr_inner(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Token::Let) => self.parse_let(),
            Some(Token::Own) => self.parse_own(),
            Some(Token::Ref) => self.parse_ref_bind(),
            Some(Token::Return) => self.parse_return(),
            Some(Token::Match) => self.parse_match(),
            Some(Token::If) => self.parse_if(),
            Some(Token::While) => self.parse_while(),
            Some(Token::For) => self.parse_for(),
            Some(Token::Break) => {
                self.advance()?;
                Ok(Expr::Break)
            }
            Some(Token::Continue) => {
                self.advance()?;
                Ok(Expr::Continue)
            }
            Some(Token::Spawn) => self.parse_spawn(),
            Some(Token::Select) => self.parse_select(),
            Some(Token::Chan) => self.parse_chan_new(),
            // Phase 6: `with <handler> { body }`. `with` is a bare identifier, so
            // only treat it as a handler block when it's followed by a handler
            // head (`handler {` or `<name> {`); a plain variable named `with` is
            // unaffected because that is never followed by `{` in expr position.
            Some(Token::Ident(s)) if s == "with" && self.peek_is_with_handler() => {
                self.parse_with_handler()
            }
            // Phase 8 surface: `goal { metric: "m", target: <f64>, budget: <i64>,
            // subject_to?: "constraint", choices?: <i64> }` — the declarative
            // optimization bundle (ROADMAP §8 exit criterion); `subject_to` makes
            // the search constrained, `choices` makes it categorical (exclusive).
            // `goal` is a bare identifier, so only treat it as the block form when
            // it is immediately followed by `{`; a plain variable named `goal` in
            // expr position is never followed by `{`, so it is unaffected.
            Some(Token::Ident(s))
                if s == "goal" && matches!(self.tokens.get(self.pos + 1), Some(Token::LBrace)) =>
            {
                self.parse_goal_block()
            }
            // Assignment: Ident = expr (but NOT == which is a comparison)
            // ASI: if `=` is on a new line it starts a new statement, not an assignment.
            Some(Token::Ident(_))
                if matches!(self.tokens.get(self.pos + 1), Some(Token::Eq))
                    && !matches!(self.tokens.get(self.pos + 2), Some(Token::Eq))
                    && !self.newlines.get(self.pos + 1).copied().unwrap_or(false) =>
            {
                self.parse_assign()
            }
            _ => {
                let expr = self.parse_logical()?;
                // Place assignment: `<place> = <value>` where the place is an
                // index or field access (bare `ident = …` is handled above, and
                // `==` / a newline-led `=` are not assignments).
                if matches!(expr, Expr::Index { .. } | Expr::FieldAccess { .. })
                    && matches!(self.peek(), Some(Token::Eq))
                    && !matches!(self.tokens.get(self.pos + 1), Some(Token::Eq))
                    && !self.newlines.get(self.pos).copied().unwrap_or(false)
                {
                    self.advance()?; // consume `=`
                    let value = self.parse_logical()?;
                    Ok(Expr::AssignTo {
                        place: Box::new(expr),
                        value: Box::new(value),
                    })
                } else {
                    Ok(expr)
                }
            }
        }
    }

    fn parse_while(&mut self) -> Result<Expr> {
        self.expect(&Token::While)?;
        // `while let <pattern> = <expr> { body }`
        if self.eat(&Token::Let) {
            let pattern = self.parse_pattern()?;
            self.expect(&Token::Eq)?;
            let expr = self.parse_logical()?;
            self.expect(&Token::LBrace)?;
            let mut body = Vec::new();
            while !self.at(&Token::RBrace) {
                let span = self.current_span();
                let e = self.parse_expr()?;
                self.eat(&Token::Semi);
                push_stmt_or_splice_destructure(&mut body, e, span);
            }
            self.expect(&Token::RBrace)?;
            return Ok(Expr::WhileLet {
                pattern,
                expr: Box::new(expr),
                body,
            });
        }
        // `while <cond> { body }`
        let cond = self.parse_logical()?;
        self.expect(&Token::LBrace)?;
        let mut body = Vec::new();
        while !self.at(&Token::RBrace) {
            let span = self.current_span();
            let expr = self.parse_expr()?;
            self.eat(&Token::Semi);
            push_stmt_or_splice_destructure(&mut body, expr, span);
        }
        self.expect(&Token::RBrace)?;
        Ok(Expr::While {
            cond: Box::new(cond),
            body,
        })
    }

    /// Parse `for <ident> in <start>..<end> { body }` or
    /// `for <ident> in <start>..=<end> { body }` (inclusive range).
    fn parse_for(&mut self) -> Result<Expr> {
        let uid = self.pos; // unique per for-loop in this parse (for desugar names)
                            // Every generated statement of the desugaring carries the `for`
                            // keyword's span (user text), so a diagnostic raised on one points at
                            // the loop, not at the token after its closing `}` (LF-3, LF-3b).
        let span = self.current_span();
        self.expect(&Token::For)?;
        // Phase 8 surface: `for!<Strategy> maximize|minimize "metric" to <target>
        // in <budget>` — "search as control flow", the irreducible Axon move
        // (ROADMAP §1.3). A `!` immediately after `for` selects the search form;
        // it DESUGARS (no new AST node) to a `goal_run*` call on the existing
        // optimizer, so it type-checks/runs through the shipped machinery.
        if self.eat(&Token::Bang) {
            return self.parse_for_search();
        }
        // LF-3: `for (a, (b, _)) in xs` - a tuple pattern of names and `_`,
        // desugared below to the collection loop over `__forpat_N_nK` (K is
        // the tuple's arity, which fmt needs to print trailing `_` slots back)
        // plus one field-access `let` per bound name.
        let pat = if self.at(&Token::LParen) {
            Some(self.parse_for_pat_tuple()?)
        } else {
            None
        };
        let var = match &pat {
            Some(elems) => for_pat_name(&format!("__forpat_{uid}"), elems.len()),
            None => self.expect_ident()?,
        };
        self.expect(&Token::In)?;
        let first = self.parse_logical()?;
        if pat.is_some() && (self.at(&Token::DotDotEq) || self.at(&Token::DotDot)) {
            return Err(ParseError::Other(
                "a `for` over a range binds one integer name - write `for i in a..b`".to_string(),
            ));
        }

        // Range form: `for i in a..b` / `a..=b`.
        let range = if self.eat(&Token::DotDotEq) {
            Some(true)
        } else if self.eat(&Token::DotDot) {
            Some(false)
        } else {
            None
        };
        if let Some(inclusive) = range {
            let end = self.parse_logical()?;
            let body = self.parse_for_body()?;
            return Ok(Expr::For {
                var,
                start: Box::new(first),
                end: Box::new(end),
                inclusive,
                body,
            });
        }

        // Collection form: `for x in <coll> { body }`. Desugar (no new AST node)
        // into the index-range loop the interpreter already supports:
        //   { let __forarr_N = <coll>
        //     for __fori_N in 0..len(__forarr_N) {
        //         let x = __forarr_N[__fori_N]
        //         body
        //     } }
        let arr_name = format!("__forarr_{uid}");
        let idx_name = format!("__fori_{uid}");
        let mut body = self.parse_for_body()?;
        if let Some(elems) = &pat {
            let mut lets = Vec::new();
            for_pat_lets(&var, elems, span, &mut lets);
            body.splice(0..0, lets);
        }
        body.insert(
            0,
            Stmt {
                expr: Expr::Let {
                    name: var,
                    ty: None,
                    value: Box::new(Expr::Index {
                        receiver: Box::new(Expr::Ident(arr_name.clone())),
                        index: Box::new(Expr::Ident(idx_name.clone())),
                    }),
                },
                span,
            },
        );
        let len_call = Expr::Call {
            callee: Box::new(Expr::Ident("len".to_string())),
            args: vec![Expr::Ident(arr_name.clone())],
            tier: None,
        };
        let inner_for = Expr::For {
            var: idx_name,
            start: Box::new(Expr::Literal(Literal::Int(0))),
            end: Box::new(len_call),
            inclusive: false,
            body,
        };
        // Bind the collection with `ref` (borrow), not `let` (move), so iterating
        // doesn't consume it — this is what lets the collection be iterated again,
        // or nested-iterated over itself (e.g. all-pairs), without a move error.
        Ok(Expr::Block(vec![
            Stmt {
                expr: Expr::RefBind {
                    name: arr_name,
                    ty: None,
                    value: Box::new(first),
                },
                span,
            },
            Stmt {
                expr: inner_for,
                span,
            },
        ]))
    }

    /// LF-3: parse a `for` tuple pattern, `(` already current:
    /// `'(' elem (',' elem)+ ','? ')'`, `elem ::= IDENT | '_' | <tuple>`.
    /// Every error names "in a `for` pattern", which the three-clause-`for`
    /// help (`parse_help.rs`) keys on as it did on "expected identifier".
    fn parse_for_pat_tuple(&mut self) -> Result<Vec<ForPat>> {
        self.expect(&Token::LParen)?;
        let mut elems = Vec::new();
        loop {
            let elem = match self.peek() {
                Some(Token::Ident(s)) if s == "_" => {
                    self.advance()?;
                    ForPat::Wild
                }
                Some(Token::Ident(s)) => {
                    let name = s.clone();
                    self.advance()?;
                    ForPat::Name(name)
                }
                Some(Token::LParen) => ForPat::Tuple(self.nested(Self::parse_for_pat_tuple)?),
                Some(tok) => {
                    return Err(ParseError::Other(format!(
                        "unexpected token: {tok:?} in a `for` pattern, expected a name, `_` or `(`"
                    )))
                }
                None => return Err(ParseError::Eof),
            };
            elems.push(elem);
            if self.eat(&Token::Comma) {
                if self.eat(&Token::RParen) {
                    break;
                }
            } else if self.eat(&Token::RParen) {
                break;
            } else {
                return Err(match self.peek() {
                    Some(tok) => ParseError::Other(format!(
                        "unexpected token: {tok:?} in a `for` pattern, expected `,` or `)`"
                    )),
                    None => ParseError::Eof,
                });
            }
        }
        if elems.len() < 2 {
            return Err(ParseError::Other(
                "a one-name pattern needs no parentheses in a `for` pattern - write `for a in xs`"
                    .to_string(),
            ));
        }
        Ok(elems)
    }

    /// Phase 8 surface: parse the `for!` search form (the `for` + `!` already
    /// consumed) and DESUGAR it to a call on the existing `goal_run*` optimizer —
    /// "search as control flow" without a new AST node, so it type-checks and runs
    /// through the shipped machinery (ROADMAP §1.3 / the Phase-8 exit criterion).
    ///
    /// Surface:
    ///   for!<Strategy> maximize|minimize "metric" to <target> in <budget>
    ///
    /// `<Strategy>` is OPTIONAL (default `HillClimb`); `random`/`Random` selects
    /// the random-search baseline (`goal_run_random`), anything else maps to the
    /// default hill climb (`goal_run`). `maximize`/`minimize` is required and
    /// recorded for readability — the @[adaptive] metric defines the direction, so
    /// both lower to the same target-directed `goal_run` (a future slice can negate
    /// for a true minimize). `"metric"` is the @[adaptive] fn name; `<target>` is
    /// the f64 goal; `<budget>` is the i64 eval budget.
    ///
    ///   for!<HillClimb> maximize "score" to 100.0 in 50
    ///     ⇒  goal_run("score", 100.0, 50)
    fn parse_for_search(&mut self) -> Result<Expr> {
        // Optional `<Strategy>`.
        let mut strategy = "HillClimb".to_string();
        if self.eat(&Token::Lt) {
            strategy = self.expect_ident()?;
            self.expect_gt()?;
        }
        // `maximize` | `minimize` (required direction keyword, as a bare ident).
        let dir = self.expect_ident()?;
        if dir != "maximize" && dir != "minimize" {
            return Err(ParseError::Unexpected(
                Token::Ident(dir),
                "`maximize` or `minimize` after `for!`".into(),
            ));
        }
        // The metric: a string literal naming the @[adaptive] fn.
        let metric = self.parse_primary()?;
        // `to <target>` — the f64 goal (the `to` connector is a bare ident).
        let to_kw = self.expect_ident()?;
        if to_kw != "to" {
            return Err(ParseError::Unexpected(
                Token::Ident(to_kw),
                "`to <target>` in a `for!` search".into(),
            ));
        }
        let target = self.parse_logical()?;
        // `in <budget>` — the i64 eval budget (`in` is already a keyword token).
        self.expect(&Token::In)?;
        let budget = self.parse_logical()?;

        // Select the optimizer builtin by strategy.
        let callee = if strategy.eq_ignore_ascii_case("random") {
            // Random search needs lo/hi bounds; the surface form doesn't carry
            // them, so default to a wide symmetric search window. (A later slice
            // can add `over [lo, hi]`.) Falls back to goal_run if unavailable.
            "goal_run_random"
        } else {
            "goal_run"
        };

        if callee == "goal_run_random" {
            // goal_run_random(name, target, n_samples, lo, hi)
            Ok(Expr::Call {
                callee: Box::new(Expr::Ident("goal_run_random".to_string())),
                args: vec![
                    metric,
                    target,
                    budget,
                    Expr::Literal(Literal::Int(-1000)),
                    Expr::Literal(Literal::Int(1000)),
                ],
                tier: None,
            })
        } else {
            // goal_run(name, target, max_evals)
            Ok(Expr::Call {
                callee: Box::new(Expr::Ident("goal_run".to_string())),
                args: vec![metric, target, budget],
                tier: None,
            })
        }
    }

    /// Phase 8 surface: parse `goal { metric: "m", target: <f64>, budget: <i64>
    /// [, principal: <handle>] }` — the declarative optimization bundle (ROADMAP
    /// §8 exit criterion). DESUGARS (no new AST node) to a `goal_run` call on the
    /// shipped optimizer, so it type-checks and runs through existing machinery.
    /// `metric`/`target`/`budget` are required; `principal` is accepted (the
    /// budget-scoping hook from Phase-7 Slice 5) and currently informational —
    /// it parses and is discarded, reserved for wiring `goal_run` spend to a
    /// principal in a later slice.
    ///
    ///   goal { metric: "score", target: 100.0, budget: 50 }
    ///     ⇒  goal_run("score", 100.0, 50)
    fn parse_goal_block(&mut self) -> Result<Expr> {
        // `goal` ident + `{`.
        let _ = self.advance()?; // consume `goal`
        self.expect(&Token::LBrace)?;
        let mut metric: Option<Expr> = None;
        let mut target: Option<Expr> = None;
        let mut budget: Option<Expr> = None;
        let mut principal: Option<Expr> = None;
        let mut subject_to: Option<Expr> = None;
        let mut choices: Option<Expr> = None;
        while !self.at(&Token::RBrace) {
            let field = self.expect_ident()?;
            self.expect(&Token::Colon)?;
            let value = self.parse_logical()?;
            match field.as_str() {
                "metric" => metric = Some(value),
                "target" => target = Some(value),
                "budget" => budget = Some(value),
                "principal" => principal = Some(value),
                "subject_to" => subject_to = Some(value),
                "choices" => choices = Some(value),
                other => return Err(ParseError::Unexpected(
                    Token::Ident(other.to_string()),
                    "a `goal` field: metric / target / budget / subject_to / choices / principal"
                        .into(),
                )),
            }
            self.eat(&Token::Comma);
        }
        self.expect(&Token::RBrace)?;
        let (Some(metric), Some(target), Some(budget)) = (metric, target, budget) else {
            return Err(ParseError::Unexpected(
                Token::Ident("goal".to_string()),
                "`goal { metric:, target:, budget: }` (all three are required)".into(),
            ));
        };
        // `principal` is reserved (budget-scoping hook); discard for now so the
        // field is accepted without yet binding goal_run spend to a principal.
        let _ = principal;
        // The optimizer kind is picked by which optional field is present:
        //   `choices: N`        → goal_run_categorical (unordered N-way choice)
        //   `subject_to: "fn"`  → goal_run_constrained  (hard feasibility gate)
        //   neither             → goal_run              (plain hill-climb)
        // `choices` and `subject_to` are mutually exclusive — a categorical search
        // restricts its own domain, so combining the two is a spec error, not a
        // silent precedence.
        match (choices, subject_to) {
            (Some(_), Some(_)) => Err(ParseError::Unexpected(
                Token::Ident("goal".to_string()),
                "`goal { … }` cannot combine `choices:` and `subject_to:` (pick one search kind)"
                    .into(),
            )),
            (Some(n), None) => Ok(Expr::Call {
                callee: Box::new(Expr::Ident("goal_run_categorical".to_string())),
                args: vec![metric, n, target, budget],
                tier: None,
            }),
            (None, Some(constraint)) => Ok(Expr::Call {
                callee: Box::new(Expr::Ident("goal_run_constrained".to_string())),
                args: vec![metric, constraint, target, budget],
                tier: None,
            }),
            (None, None) => Ok(Expr::Call {
                callee: Box::new(Expr::Ident("goal_run".to_string())),
                args: vec![metric, target, budget],
                tier: None,
            }),
        }
    }

    /// Parse a `{ … }` loop body into a statement list.
    fn parse_for_body(&mut self) -> Result<Vec<Stmt>> {
        self.expect(&Token::LBrace)?;
        let mut body = Vec::new();
        while !self.at(&Token::RBrace) {
            let span = self.current_span();
            let expr = self.parse_expr()?;
            self.eat(&Token::Semi);
            push_stmt_or_splice_destructure(&mut body, expr, span);
        }
        self.expect(&Token::RBrace)?;
        Ok(body)
    }

    fn parse_assign(&mut self) -> Result<Expr> {
        let name = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Expr::Assign {
            name,
            value: Box::new(value),
        })
    }

    /// Parse an optional `: Type` annotation following a binding name.
    fn parse_opt_binding_type(&mut self) -> Result<Option<AxonType>> {
        if self.eat(&Token::Colon) {
            let ty = self.parse_type()?;
            // Phase 5 / R21: a `let`/`own`/`ref` binding may carry an inline
            // refinement — `let p: T where <pred>` — enforced at runtime at the
            // binding site (the spec's LET obligation). Desugar it the same way
            // parameter/field refinements are.
            let ty = self.maybe_desugar_inline_refinement(ty)?;
            Ok(Some(ty))
        } else {
            Ok(None)
        }
    }

    fn parse_let(&mut self) -> Result<Expr> {
        // The `let` keyword's span: every statement of the tuple desugar
        // carries it, so a destructure error points at the `let` (LF-3).
        let span = self.current_span();
        self.expect(&Token::Let)?;
        // Tuple destructuring: `let (a, b, ...) = expr` desugars to
        // `{ let __tup_N = expr   let a = __tup_N.0   let b = __tup_N.1   ... }`.
        if self.at(&Token::LParen) {
            self.advance()?;
            let mut names = Vec::new();
            while !self.at(&Token::RParen) {
                names.push(self.expect_ident()?);
                if !self.eat(&Token::Comma) {
                    break;
                }
            }
            self.expect(&Token::RParen)?;
            self.expect(&Token::Eq)?;
            let value = self.parse_expr()?;
            let tmp = format!("__tup_{}", self.pos);
            let mut stmts: Vec<Stmt> = Vec::with_capacity(names.len() + 1);
            stmts.push(Stmt {
                expr: Expr::Let {
                    name: tmp.clone(),
                    ty: None,
                    value: Box::new(value),
                },
                span,
            });
            for (i, n) in names.into_iter().enumerate() {
                stmts.push(Stmt {
                    expr: Expr::Let {
                        name: n,
                        ty: None,
                        value: Box::new(Expr::FieldAccess {
                            receiver: Box::new(Expr::Ident(tmp.clone())),
                            field: i.to_string(),
                        }),
                    },
                    span,
                });
            }
            return Ok(Expr::Block(stmts));
        }
        // M5: accept `let mut x` as a no-op.
        //
        // Rust's `mut` claims "this binding is reassignable". Every Axon local
        // ALREADY is, with no marker — so accepting it asserts nothing false
        // about Axon, unlike `def` or `const`, which name things Axon does not
        // have. `AXON_FOR_RLM.md` §3 rejected this on the grounds that accepting
        // a foreign keyword teaches the wrong model of the language; that was
        // decided before three other channels were MEASURED to fail on this same
        // defect (a perfect diagnostic not applied in either repair arm; a card
        // naming `mut` numerically that did not generalise to a string
        // accumulator). The parser is the only channel left that needs zero
        // cooperation from the writer.
        //
        // Guarded on a following identifier, so a binding legitimately NAMED
        // `mut` (`let mut = 5`) still parses as itself rather than being eaten.
        let mut name = self.expect_ident()?;
        if name == "mut" {
            if let Some(Token::Ident(_)) = self.peek() {
                note_accepted_mut(self.span_at(self.pos).start);
                name = self.expect_ident()?;
            }
        }
        let ty = self.parse_opt_binding_type()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Expr::Let {
            name,
            ty,
            value: Box::new(value),
        })
    }

    fn parse_own(&mut self) -> Result<Expr> {
        self.expect(&Token::Own)?;
        let name = self.expect_ident()?;
        let ty = self.parse_opt_binding_type()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Expr::Own {
            name,
            ty,
            value: Box::new(value),
        })
    }

    fn parse_ref_bind(&mut self) -> Result<Expr> {
        self.expect(&Token::Ref)?;
        let name = self.expect_ident()?;
        let ty = self.parse_opt_binding_type()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Expr::RefBind {
            name,
            ty,
            value: Box::new(value),
        })
    }

    fn parse_return(&mut self) -> Result<Expr> {
        self.expect(&Token::Return)?;
        // ASI: a newline between `return` and the next token ends the return value.
        // This prevents `return\nexpr` from greedily consuming `expr` as the value.
        if self.at(&Token::RBrace) || self.at(&Token::Semi) || self.preceded_by_newline() {
            Ok(Expr::Return(None))
        } else {
            Ok(Expr::Return(Some(Box::new(self.parse_expr()?))))
        }
    }

    fn parse_match(&mut self) -> Result<Expr> {
        self.expect(&Token::Match)?;
        let subject = self.parse_match_operand()?;
        self.expect(&Token::LBrace)?;
        let mut arms = Vec::new();
        while !self.at(&Token::RBrace) {
            // Or-patterns: `pat | pat | ... ( if guard )? => body`. Desugared to
            // one MatchArm per alternative sharing the guard and body (cloned
            // for all but the last), so no Pattern AST node / downstream
            // changes are needed. First match still wins, matching standard
            // semantics.
            let mut last = self.parse_pattern()?;
            let mut patterns = Vec::new();
            while self.eat(&Token::Pipe) {
                let p = self.parse_pattern()?;
                patterns.push(std::mem::replace(&mut last, p));
            }
            // AX-60: the guard and body are height-checked here, before
            // they are cloned (a recursion per level) and before the
            // enclosing root's check.
            let guard = if self.eat(&Token::If) {
                Some(self.height_checked(Self::parse_match_operand)?)
            } else {
                None
            };
            self.expect(&Token::FatArrow)?;
            let body = self.height_checked(Self::parse_expr)?;
            self.eat(&Token::Comma);
            for pattern in patterns {
                arms.push(MatchArm {
                    pattern,
                    guard: guard.clone(),
                    body: body.clone(),
                });
            }
            arms.push(MatchArm {
                pattern: last,
                guard,
                body,
            });
        }
        self.expect(&Token::RBrace)?;
        Ok(Expr::Match {
            subject: Box::new(subject),
            arms,
        })
    }

    /// A match subject or guard. AX-60: on wasm32 it is charged one
    /// `MAX_EXPR_DEPTH` unit, so the `parse_match` frame between it and the
    /// enclosing charge does not widen the worst frame chain per unit
    /// (`scripts/wasm_stack_budget.py`).
    fn parse_match_operand(&mut self) -> Result<Expr> {
        if NEST_ALL {
            self.nested(Self::parse_logical)
        } else {
            self.parse_logical()
        }
    }

    fn parse_if(&mut self) -> Result<Expr> {
        let uid = self.pos; // unique per `if` in this parse (the `if let` catch-all name)
        self.expect(&Token::If)?;
        // LF-2: `if let PAT = EXPR { A } else B` desugars to
        // `match EXPR { PAT => { A }, __iflet_N => B }` (B is `{}` without an
        // `else`). The catch-all binds a name, not `_`, so fmt can tell an
        // `if let` from a user's `match ... _ =>`; the leading `_` keeps
        // W0006 quiet. EXPR is `parse_logical`, as for `while let`.
        enum Head {
            Cond(Expr),
            Let(Pattern, Expr),
        }
        let head = if self.eat(&Token::Let) {
            let pattern = self.parse_pattern()?;
            self.expect(&Token::Eq)?;
            Head::Let(pattern, self.parse_logical()?)
        } else {
            Head::Cond(self.parse_logical()?)
        };
        let then = self.parse_block()?;
        let else_ = if self.eat(&Token::Else) {
            Some(Box::new(if self.at(&Token::If) {
                // An `else if` chain recurses here once per link, and so does
                // every later pass over the `If` it builds, so each link is a
                // nesting level on every target (AX-60 on wasm32; AX-67 on
                // native, where an uncharged chain overflowed the stack at
                // 30,000 links in a debug build).
                self.nested(Self::parse_if)?
            } else {
                self.parse_block()?
            }))
        } else {
            None
        };
        Ok(match head {
            Head::Cond(cond) => Expr::If {
                cond: Box::new(cond),
                then: Box::new(then),
                else_,
            },
            Head::Let(pattern, subject) => Expr::Match {
                subject: Box::new(subject),
                arms: vec![
                    MatchArm {
                        pattern,
                        guard: None,
                        body: then,
                    },
                    MatchArm {
                        pattern: Pattern::Ident(format!("{IF_LET_CATCH_ALL}{uid}")),
                        guard: None,
                        body: else_.map_or_else(|| Expr::Block(Vec::new()), |e| *e),
                    },
                ],
            },
        })
    }

    fn parse_spawn(&mut self) -> Result<Expr> {
        self.expect(&Token::Spawn)?;
        let body = self.parse_block()?;
        Ok(Expr::Spawn(Box::new(body)))
    }

    fn parse_select(&mut self) -> Result<Expr> {
        self.expect(&Token::Select)?;
        self.expect(&Token::LBrace)?;
        let mut arms = Vec::new();
        while !self.at(&Token::RBrace) {
            let recv = self.parse_comparison()?;
            self.expect(&Token::FatArrow)?;
            let body = self.parse_expr()?;
            self.eat(&Token::Comma);
            arms.push(SelectArm { recv, body });
        }
        self.expect(&Token::RBrace)?;
        Ok(Expr::Select(arms))
    }

    fn parse_comptime(&mut self) -> Result<Expr> {
        self.expect(&Token::Comptime)?;
        let body = self.parse_block()?;
        Ok(Expr::Comptime(Box::new(body)))
    }

    /// Parse R17 Slice 1 inline asm: `asm("template" ::: "clobbers")`.
    /// Full syntax: `asm("template" : "output_constraints" : "input_constraints" : "clobbers")`
    /// Any trailing section may be omitted (defaults to empty string).
    /// Example: `asm("hlt" ::: "memory")`  — halt; clobbers memory
    ///          `asm("cli")`               — disable interrupts, no explicit clobbers
    fn parse_inline_asm(&mut self) -> Result<Expr> {
        self.expect(&Token::Asm)?;
        self.expect(&Token::LParen)?;
        // template string (required)
        let template = match self.advance()? {
            Token::Str(s) => s.clone(),
            other => {
                return Err(ParseError::Other(format!(
                    "asm: expected a string literal as the template, found `{other}`"
                )))
            }
        };
        // Optional sections separated by `:`.
        //
        // Logos greedily produces `::` as `ColonColon`, so the AT&T shorthand
        // `:::` arrives as `ColonColon` + `Colon` (not `Colon` + `ColonColon`).
        // We handle all three patterns:
        //   `:::` → ColonColon + Colon  (outputs="" inputs="" clobbers)
        //   `::` → ColonColon           (outputs="" then inputs/clobbers)
        //   `:` → Colon                 (full explicit outputs : inputs : clobbers)
        let mut outputs = String::new();
        let mut inputs = String::new();
        let mut clobbers = String::new();
        if self.eat(&Token::ColonColon) {
            // `::…` — outputs is empty; now inputs then optional `:` clobbers.
            if let Some(Token::Str(_)) = self.peek() {
                if let Token::Str(s) = self.advance()? {
                    inputs = s.clone();
                }
            }
            if self.eat(&Token::Colon) {
                if let Some(Token::Str(_)) = self.peek() {
                    if let Token::Str(s) = self.advance()? {
                        clobbers = s.clone();
                    }
                }
            }
        } else if self.eat(&Token::Colon) {
            // `:…` — outputs section.
            if let Some(Token::Str(_)) = self.peek() {
                if let Token::Str(s) = self.advance()? {
                    outputs = s.clone();
                }
            }
            // `::` after outputs = skip inputs section.
            if self.eat(&Token::ColonColon) {
                if let Some(Token::Str(_)) = self.peek() {
                    if let Token::Str(s) = self.advance()? {
                        clobbers = s.clone();
                    }
                }
            } else if self.eat(&Token::Colon) {
                if let Some(Token::Str(_)) = self.peek() {
                    if let Token::Str(s) = self.advance()? {
                        inputs = s.clone();
                    }
                }
                if self.eat(&Token::Colon) {
                    if let Some(Token::Str(_)) = self.peek() {
                        if let Token::Str(s) = self.advance()? {
                            clobbers = s.clone();
                        }
                    }
                }
            }
        }
        self.expect(&Token::RParen)?;
        Ok(Expr::InlineAsm {
            template,
            outputs,
            inputs,
            clobbers,
        })
    }

    /// Parse `chan<T>()` — channel creation expression.
    ///
    /// Lowers to a `Call { callee: StructLit { "Chan::new" }, args: [Literal(16)] }`
    /// with capacity 16. The element type T is recorded for the resolver/infer pass
    /// via the special name `"chan::<T>"` encoded in the callee so infer can produce
    /// `Chan<T>` rather than `Chan<i64>` from the generic builtin.
    fn parse_chan_new(&mut self) -> Result<Expr> {
        self.expect(&Token::Chan)?;
        self.expect(&Token::Lt)?;
        let elem_ty = self.parse_type()?;
        self.expect_gt()?;
        self.expect(&Token::LParen)?;
        self.expect(&Token::RParen)?;
        // Encode the elem type in the callee name so infer can extract it.
        let callee_name = format!("chan::<{}>", axon_type_to_str(&elem_ty));
        Ok(Expr::Call {
            callee: Box::new(Expr::StructLit {
                name: callee_name,
                fields: Vec::new(),
            }),
            args: vec![Expr::Literal(crate::ast::Literal::Int(16))],
            tier: None,
        })
    }

    /// Parse `ai_extract::<T>(prompt)` — Layer-3 ASI generic AI extraction.
    ///
    /// Mirrors `parse_chan_new`: the type parameter T is encoded into a
    /// synthetic callee name `"ai_extract::<T>"` so infer can decode it back
    /// into `Result<T, str>` and the interpreter and codegen can dispatch to
    /// the right runtime target.  Caller has already consumed the
    /// `ai_extract` Ident; this expects the cursor at `::` `<`.
    ///
    /// T ∈ { i64, f64, bool, Uncertain<i64>, Uncertain<f64> }
    /// (`builtins::ai_extract_target`). Other Ts parse and are E1304 at check.
    fn parse_ai_extract_turbofish(&mut self) -> Result<Expr> {
        self.expect(&Token::ColonColon)?;
        self.expect(&Token::Lt)?;
        let elem_ty = self.parse_type()?;
        self.expect_gt()?;
        self.expect(&Token::LParen)?;
        self.paren_depth += 1;
        let prompt = self.parse_expr()?;
        self.paren_depth -= 1;
        self.expect(&Token::RParen)?;
        let callee_name = format!("ai_extract::<{}>", axon_type_to_str(&elem_ty));
        Ok(Expr::Call {
            callee: Box::new(Expr::StructLit {
                name: callee_name,
                fields: Vec::new(),
            }),
            args: vec![prompt],
            tier: None,
        })
    }

    // ── Binary ops with precedence climbing ─────────────────────────────────

    /// Lowest-precedence binary layer: Pratt / precedence-climbing parser
    /// covering all 9 binary precedence levels (`||` through `*`/`/`/`%`) in a
    /// single loop instead of 9 nested recursive-descent calls per operand.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_logical(&mut self) -> Result<Expr> {
        self.parse_binop_prec(1)
    }

    #[inline]
    fn parse_comparison(&mut self) -> Result<Expr> {
        self.parse_binop_prec(6)
    }

    #[inline]
    fn is_comparison_op(tok: &Token) -> bool {
        matches!(
            tok,
            Token::EqEq | Token::NotEq | Token::Lt | Token::Gt | Token::LtEq | Token::GtEq
        )
    }

    #[inline]
    fn infix_op(tok: &Token) -> Option<(u8, BinOp)> {
        match tok {
            Token::Or => Some((1, BinOp::Or)),
            Token::And => Some((2, BinOp::And)),
            Token::Pipe => Some((3, BinOp::BitOr)),
            Token::Caret => Some((4, BinOp::BitXor)),
            Token::Ampersand => Some((5, BinOp::BitAnd)),
            Token::EqEq => Some((6, BinOp::Eq)),
            Token::NotEq => Some((6, BinOp::NotEq)),
            Token::Lt => Some((6, BinOp::Lt)),
            Token::Gt => Some((6, BinOp::Gt)),
            Token::LtEq => Some((6, BinOp::LtEq)),
            Token::GtEq => Some((6, BinOp::GtEq)),
            Token::Shl => Some((7, BinOp::Shl)),
            Token::Shr => Some((7, BinOp::Shr)),
            Token::Plus => Some((8, BinOp::Add)),
            Token::Minus => Some((8, BinOp::Sub)),
            Token::Star => Some((9, BinOp::Mul)),
            Token::Slash => Some((9, BinOp::Div)),
            Token::Percent => Some((9, BinOp::Rem)),
            _ => None,
        }
    }

    fn parse_binop_prec(&mut self, min_prec: u8) -> Result<Expr> {
        let mut left = self.parse_postfix()?;
        let mut h = self.expr_h;
        loop {
            if self.preceded_by_newline() {
                break;
            }
            let Some((prec, op)) = self.peek().and_then(Self::infix_op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.pos += 1;
            let right = self.parse_binop_prec(prec + 1)?;
            // Reject chained comparisons: `1 < 2 < 3` is almost certainly a bug.
            if prec == 6 && self.peek().is_some_and(Self::is_comparison_op) {
                return Err(ParseError::Other(
                    "chained comparisons are not supported; use parentheses".into(),
                ));
            }
            left = Expr::BinOp {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
            self.joined(&mut left, &mut h)?;
        }
        self.layer_h(h);
        Ok(left)
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        // AX-60: a primary's height comes from no layer, so it is measured;
        // each postfix node raises it, and the node is bounded below.
        let mut h = Self::height_of(&expr);
        self.bound_height(&mut expr, &mut h)?;
        loop {
            match self.peek() {
                Some(Token::Question) => {
                    self.advance()?;
                    self.rise(&mut h, &[]);
                    expr = Expr::Question(Box::new(expr));
                }
                Some(Token::Dot) => {
                    self.advance()?;
                    // Nested tuple access `t.0.1` lexes as `t` `.` `Float(0.1)`
                    // (the lexer's float rule greedily eats `0.1`). Split such
                    // a token into two integer field accesses here.
                    if let Some(Token::Float(f)) = self.peek().cloned() {
                        // `{f:?}` keeps the `0.0` form (`{f}` would print `0`).
                        let s = format!("{f:?}");
                        if let Some((lhs, rhs)) = s.split_once('.') {
                            if !lhs.is_empty()
                                && !rhs.is_empty()
                                && lhs.chars().all(|c| c.is_ascii_digit())
                                && rhs.chars().all(|c| c.is_ascii_digit())
                            {
                                self.advance()?;
                                self.rise(&mut h, &[]);
                                expr = Expr::FieldAccess {
                                    receiver: Box::new(expr),
                                    field: lhs.to_string(),
                                };
                                self.rise(&mut h, &[]);
                                expr = Expr::FieldAccess {
                                    receiver: Box::new(expr),
                                    field: rhs.to_string(),
                                };
                                self.bound_height(&mut expr, &mut h)?;
                                continue;
                            }
                        }
                    }
                    // `t.0` / `t.1` — tuple-index access: read the int as the
                    // field name (the interpreter parses it back as the index).
                    let field = match self.peek() {
                        Some(Token::Int(n)) => {
                            let s = n.to_string();
                            self.advance()?;
                            s
                        }
                        _ => self.expect_ident()?,
                    };
                    // ASI (CS-10): a `(` on a new line after `.field` starts a
                    // new statement, exactly as in the postfix call arm below.
                    if !self.preceded_by_newline() && self.eat(&Token::LParen) {
                        self.paren_depth += 1;
                        let args = self.parse_args()?;
                        self.paren_depth -= 1;
                        self.expect(&Token::RParen)?;
                        self.rise(&mut h, &args);
                        expr = Expr::MethodCall {
                            receiver: Box::new(expr),
                            method: field,
                            args,
                        };
                    } else {
                        self.rise(&mut h, &[]);
                        expr = Expr::FieldAccess {
                            receiver: Box::new(expr),
                            field,
                        };
                    }
                }
                // ASI: `(` on a new line is NOT a continuation of a call — it's a
                // new statement (parenthesized expression).  This prevents
                // `foo()\n(bar)` from being mis-parsed as `foo()(bar)`.
                Some(Token::LParen) if !self.preceded_by_newline() => {
                    self.advance()?;
                    self.paren_depth += 1;
                    let (args, tier) = self.parse_args_with_tier()?;
                    self.paren_depth -= 1;
                    self.expect(&Token::RParen)?;
                    self.rise(&mut h, &args);
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        tier,
                    };
                }
                // ASI: `[` on a new line is NOT an index operation.
                Some(Token::LBracket) if !self.preceded_by_newline() => {
                    self.advance()?;
                    self.paren_depth += 1;
                    let index = self.parse_expr()?;
                    self.paren_depth -= 1;
                    self.expect(&Token::RBracket)?;
                    self.rise(&mut h, std::slice::from_ref(&index));
                    expr = Expr::Index {
                        receiver: Box::new(expr),
                        index: Box::new(index),
                    };
                }
                // `expr as Type` — postfix numeric cast. Desugars to a call to
                // the polymorphic `as_<type>` builtin (`as_f64`, `as_i64`,
                // `as_str`, …); the interpreter dispatches on the runtime
                // source type. Higher-precedence than arithmetic (matches
                // Rust), so `x + y as f64` parses as `x + (y as f64)`.
                Some(Token::As) => {
                    self.advance()?;
                    // Parse a single type atom — `Type::Result<…>` and other
                    // composite type forms aren't valid as cast targets, only
                    // bare names like `f64`, `i64`, `str`, `bool`.
                    let ty = self.parse_type_atom()?;
                    let name = match ty {
                        AxonType::Named(n) => n,
                        other => {
                            return Err(ParseError::Other(format!(
                            "`as` expects a primitive type name (f64, i64, str, bool, …), got {:?}",
                            other,
                        )))
                        }
                    };
                    let callee = format!("as_{name}");
                    self.rise(&mut h, &[]);
                    expr = Expr::Call {
                        callee: Box::new(Expr::Ident(callee)),
                        args: vec![expr],
                        tier: None,
                    };
                }
                _ => break,
            }
            self.bound_height(&mut expr, &mut h)?;
        }
        self.layer_h(h);
        Ok(expr)
    }

    fn parse_args(&mut self) -> Result<Vec<Expr>> {
        let mut args = Vec::new();
        while !self.at(&Token::RParen) {
            args.push(self.parse_expr()?);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        Ok(args)
    }

    /// Like [`parse_args`] but also recognizes a single TRAILING `tier: <ident>`
    /// named argument (R3b) — the per-call AI routing tier. Returns the
    /// positional args plus `Some(tier_name)` if present. Only `tier:` is
    /// special-cased, and only as the last argument; anything else parses as a
    /// normal expression (unchanged). A `tier:` arg followed by more args is a
    /// parse error.
    fn parse_args_with_tier(&mut self) -> Result<(Vec<Expr>, Option<String>)> {
        let mut args = Vec::new();
        let mut tier: Option<String> = None;
        while !self.at(&Token::RParen) {
            // Peek for `tier :` — the trailing named arg.
            if matches!(self.peek(), Some(Token::Ident(s)) if s == "tier")
                && matches!(self.tokens.get(self.pos + 1), Some(Token::Colon))
            {
                self.advance()?; // `tier`
                self.advance()?; // `:`
                                 // The tier value (cheap|balanced|strong) — accept it as a bare
                                 // identifier (`tier: strong`) OR a string literal (`tier:
                                 // "strong"`), the form a user naturally reaches for. Both yield
                                 // the same tier name; an unknown name is rejected downstream
                                 // (E1302) with the configured-tiers list.
                let name = match self.peek() {
                    Some(Token::Str(s)) => {
                        let s = s.clone();
                        self.advance()?;
                        s
                    }
                    _ => self.expect_ident()?,
                };
                tier = Some(name);
                // `tier:` must be the last argument.
                if self.eat(&Token::Comma) && !self.at(&Token::RParen) {
                    return Err(ParseError::Other(
                        "`tier:` must be the last argument".to_string(),
                    ));
                }
                break;
            }
            args.push(self.parse_expr()?);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        Ok((args, tier))
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_primary(&mut self) -> Result<Expr> {
        // Bound expression nesting so adversarially deep input fails gracefully
        // rather than overflowing the parser's recursion.
        self.nested(Self::parse_primary_inner)
    }

    /// Run `f` one nesting level deeper, refusing past [`MAX_EXPR_DEPTH`].
    /// The decrement runs on every path (`f`'s `?`s return into `r`). Back
    /// at depth 0, the end of a root, a sub-expression cut down by
    /// [`Parser::bound_height`] is settled.
    #[inline(always)]
    fn nested<T>(&mut self, f: fn(&mut Self) -> Result<T>) -> Result<T> {
        self.expr_depth += 1;
        if self.expr_depth > MAX_EXPR_DEPTH {
            self.expr_depth -= 1;
            return Err(self.too_deep());
        }
        let r = f(self);
        self.expr_depth -= 1;
        if NEST_ALL && self.tall && self.expr_depth == 0 {
            return self.settle_tall(r);
        }
        r
    }

    /// AX-60: `r`, the result of parsing a root under which
    /// [`Parser::bound_height`] cut down a sub-expression, refused as too
    /// deep: the root is at least as tall as that sub-expression. A parse
    /// error found after the cut is kept, as it would be without one.
    #[cold]
    #[inline(never)]
    fn settle_tall<T>(&mut self, r: Result<T>) -> Result<T> {
        if !std::mem::take(&mut self.tall) {
            return r;
        }
        r.and_then(|_| Err(self.too_deep()))
    }

    /// AX-60 (wasm32): bounds `e`, of height `*h`, a node an operator layer
    /// just built. Past [`MAX_EXPR_DEPTH`] its sub-expressions are dropped
    /// (flat) and `tall` is set, so the root is refused when it ends, as
    /// its own height check would refuse it; until then the parse goes on,
    /// so a syntax error later in the root is still reported, and no AST
    /// the parser holds is ever much taller than the limit. A chain the
    /// parser builds in a loop is otherwise as tall as the source makes it,
    /// and the clone or drop of one recurses once per level. At depth 0 no
    /// `nested` would settle it, so the node is refused at once.
    #[inline(always)]
    fn bound_height(&mut self, e: &mut Expr, h: &mut usize) -> Result<()> {
        if NEST_ALL && *h > MAX_EXPR_DEPTH {
            self.cut_tall(e, h)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn cut_tall(&mut self, e: &mut Expr, h: &mut usize) -> Result<()> {
        crate::ast::clear_children(e);
        *h = 1;
        if self.expr_depth == 0 {
            return Err(self.too_deep());
        }
        self.tall = true;
        Ok(())
    }

    /// AX-60 (wasm32): `e`'s height, capped just past [`MAX_EXPR_DEPTH`].
    #[inline(always)]
    fn height_of(e: &Expr) -> usize {
        if NEST_ALL {
            crate::ast::expr_height(e, MAX_EXPR_DEPTH)
        } else {
            0
        }
    }

    /// AX-60 (wasm32): `*h`, a postfix operand's height, raised to that of
    /// the node wrapping it with `side`, the node's other sub-expressions.
    #[inline(always)]
    fn rise(&self, h: &mut usize, side: &[Expr]) {
        if NEST_ALL {
            *h = 1 + side.iter().map(Self::height_of).fold(*h, usize::max);
        }
    }

    /// AX-60 (wasm32): `*h`, the height of the left operand of `e`, a
    /// `BinOp` an operator layer just built, raised to `e`'s (the right
    /// operand's is the layer's `expr_h`), and `e` bounded by
    /// [`Parser::bound_height`].
    #[inline(always)]
    fn joined(&mut self, e: &mut Expr, h: &mut usize) -> Result<()> {
        if NEST_ALL {
            *h = 1 + (*h).max(self.expr_h);
            self.bound_height(e, h)?;
        }
        Ok(())
    }

    /// Records `h` as the height of the expression an operator layer
    /// returns (AX-60, wasm32).
    #[inline(always)]
    fn layer_h(&mut self, h: usize) {
        if NEST_ALL {
            self.expr_h = h;
        }
    }

    #[cold]
    fn too_deep(&mut self) -> ParseError {
        self.too_deep = true;
        ParseError::Other(format!(
            "expression nesting too deep (limit {MAX_EXPR_DEPTH})"
        ))
    }

    /// `f`'s expression, refused on wasm32 when taller than
    /// [`MAX_EXPR_DEPTH`] (AX-60): for one that is cloned or kept outside
    /// its root's tree before that root's own height check.
    #[inline(always)]
    fn height_checked(&mut self, f: fn(&mut Self) -> Result<Expr>) -> Result<Expr> {
        let e = f(self)?;
        if NEST_ALL && crate::ast::expr_height_exceeds(&e, MAX_EXPR_DEPTH) {
            return Err(self.refuse_tall(e));
        }
        Ok(e)
    }

    /// The nesting refusal of `e`, an AST taller than [`MAX_EXPR_DEPTH`]
    /// (AX-60). `Expr`'s drop glue recurses once per level, so `e` is
    /// dropped flat.
    #[cold]
    #[inline(never)]
    fn refuse_tall(&mut self, mut e: Expr) -> ParseError {
        crate::ast::clear_children(&mut e);
        self.too_deep()
    }

    /// CS3-6: refuse a string literal (just consumed, its span `lit`) that is
    /// followed with NO gap by an identifier, another string or a number.
    ///
    /// The lexer ends a string at the next `"`, so `r"say "hi" now"` lexes as
    /// `r"say "`, `hi`, `" now"`, and statement juxtaposition then runs the
    /// tail as separate statements: check 0 and a silently wrong value. The
    /// same holds for a glued keyword or bool (`"flag is "true" now"`, `"a"if`)
    /// and a glued `!` (`"a"!b`, where `!=` is one token and stays legal); a
    /// glued `(` makes the string a callee, which panics at run time. None of
    /// these byte pairs occurs in the tracked `.ax` files or the frozen
    /// corpora. A zero-gap `{` is NOT refused: `if s == "bob"{ … }` is a valid
    /// head. Spaced adjacency (`r"{" a "}"`) is legal juxtaposition and stays legal.
    fn refuse_adjacent_after_string(&self, lit: Span) -> Result<()> {
        // A zero-width literal span means the stream carries no real spans
        // (`Parser::new`), so adjacency cannot be decided: accept.
        if lit.end <= lit.start {
            return Ok(());
        }
        let Some(next) = self.tokens.get(self.pos) else {
            return Ok(());
        };
        let zero_gap = self.current_span().start == lit.end;
        if !zero_gap {
            return Ok(());
        }
        let shown = match next {
            Token::Ident(_)
            | Token::Int(_)
            | Token::Float(_)
            | Token::Str(_)
            | Token::SlotStr(_) => next.to_string(),
            Token::RawStr(s) => format!("r\"{s}\""),
            Token::Bang => "!".to_string(),
            Token::LParen => "(".to_string(),
            _ => match letter_keyword(next) {
                Some(kw) => kw.to_string(),
                None => return Ok(()),
            },
        };
        Err(ParseError::Other(format!(
            "this string ends at the `\"` before `{shown}` — write a `\"` inside a string \
             as `\\\"`; a raw string `r\"...\"` cannot contain `\"`"
        )))
    }

    fn parse_primary_inner(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Token::Asm) => self.parse_inline_asm(),
            Some(Token::Comptime) => self.parse_comptime(),
            Some(Token::LBrace) => self.parse_block(),
            // Block-form expressions are valid operands too (e.g. `1 + if c {..}
            // else {..}`, `n * match k { .. }`), not just `let`-RHS / call args.
            Some(Token::Match) => self.parse_match(),
            Some(Token::If) => self.parse_if(),
            Some(Token::LParen) => {
                if self.is_paren_lambda() {
                    self.parse_paren_lambda()
                } else if matches!(self.tokens.get(self.pos + 1), Some(Token::RParen)) {
                    // LF-1: `()` is the unit value, the same node `{}` builds
                    // (checked after the lambda test, so `() => 7` stays a lambda).
                    self.advance()?;
                    self.advance()?;
                    Ok(Expr::Block(Vec::new()))
                } else {
                    self.advance()?;
                    self.paren_depth += 1;
                    let first = self.parse_expr()?;
                    // `(a, b, …)` — tuple literal (≥2 elems); `(e)` — grouping.
                    if self.eat(&Token::Comma) {
                        let mut elems = vec![first];
                        while !self.at(&Token::RParen) {
                            elems.push(self.parse_expr()?);
                            if !self.eat(&Token::Comma) {
                                break;
                            }
                        }
                        self.paren_depth -= 1;
                        self.expect(&Token::RParen)?;
                        Ok(Expr::Tuple(elems))
                    } else {
                        self.paren_depth -= 1;
                        self.expect(&Token::RParen)?;
                        Ok(first)
                    }
                }
            }
            Some(&Token::Int(n)) => {
                self.pos += 1;
                Ok(Expr::Literal(Literal::Int(n)))
            }
            Some(&Token::Float(n)) => {
                self.pos += 1;
                Ok(Expr::Literal(Literal::Float(n)))
            }
            // R21 — exact decimal literal `Nd`. Parse the captured digit string
            // into an i128 mantissa here so excess-precision/overflow is a clean
            // compile error, not a runtime surprise.
            Some(Token::Decimal(_)) => {
                let s = self.take_string_from_current();
                match crate::decimal::parse_decimal(&s) {
                    Ok(m) => Ok(Expr::Literal(Literal::Decimal(m))),
                    Err(e) => Err(ParseError::Other(format!("invalid decimal literal: {e}"))),
                }
            }
            // `SlotStr`: a string whose slot holds a string literal (CS4-2);
            // an expression reads it exactly like `Str`.
            Some(Token::Str(_) | Token::SlotStr(_)) => {
                let lit = self.current_span();
                let s = self.take_string_from_current();
                self.refuse_adjacent_after_string(lit)?;
                parse_fmt_str_raw(&s, self.expr_depth, &mut self.too_deep, &mut self.tall)
            }
            // Raw strings skip interpolation entirely — the body lands as a
            // plain string literal. `{` / `}` / `\` pass through untouched.
            Some(Token::RawStr(_)) => {
                let lit = self.current_span();
                let s = self.take_string_from_current();
                self.refuse_adjacent_after_string(lit)?;
                Ok(Expr::Literal(Literal::Str(s)))
            }
            Some(Token::True) => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Bool(true)))
            }
            Some(Token::False) => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Bool(false)))
            }
            Some(Token::None) => {
                self.advance()?;
                Ok(Expr::None)
            }
            Some(Token::Ok) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                self.paren_depth += 1;
                let inner = self.parse_expr()?;
                self.paren_depth -= 1;
                self.expect(&Token::RParen)?;
                Ok(Expr::Ok(Box::new(inner)))
            }
            Some(Token::Err) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                self.paren_depth += 1;
                let inner = self.parse_expr()?;
                self.paren_depth -= 1;
                self.expect(&Token::RParen)?;
                Ok(Expr::Err(Box::new(inner)))
            }
            Some(Token::Some) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                self.paren_depth += 1;
                let inner = self.parse_expr()?;
                self.paren_depth -= 1;
                self.expect(&Token::RParen)?;
                Ok(Expr::Some(Box::new(inner)))
            }
            Some(Token::LBracket) => {
                self.advance()?;
                self.paren_depth += 1;
                let mut elems = Vec::new();
                while !self.at(&Token::RBracket) {
                    elems.push(self.parse_expr()?);
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.paren_depth -= 1;
                self.expect(&Token::RBracket)?;
                Ok(Expr::Array(elems))
            }
            Some(Token::Or) => {
                // Empty-parameter lambda: `|| body` (tokenized as Or, not Pipe+Pipe).
                self.advance()?;
                let body = self.parse_logical()?;
                Ok(Expr::Lambda {
                    params: Vec::new(),
                    body: Box::new(body),
                    captures: Vec::new(),
                })
            }
            Some(Token::Pipe) => {
                // Lambda expression: `|params| body`
                self.advance()?; // consume first `|`
                let mut params = Vec::new();
                while !self.at(&Token::Pipe) {
                    let pname = self.expect_ident()?;
                    // Use `parse_type_atom` (not `parse_type`) so the closing
                    // `|` is not mis-parsed as a union-type continuation.
                    let ty = if self.eat(&Token::Colon) {
                        Some(self.parse_type_atom()?)
                    } else {
                        None
                    };
                    params.push(LambdaParam { name: pname, ty });
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::Pipe)?; // consume closing `|`
                                            // Optional explicit return type: `|...| -> Type body`. The
                                            // type is parsed for forward-compat / readability and then
                                            // discarded — Lambda::ret_ty is inferred during HM, and the
                                            // ast::Expr::Lambda variant doesn't carry an explicit
                                            // return-type slot. Matches the Rust/TypeScript ergonomics
                                            // people expect when migrating example code.
                if self.eat(&Token::Arrow) {
                    let _ret_ty = self.parse_type_atom()?;
                }
                let body = self.parse_logical()?;
                Ok(Expr::Lambda {
                    params,
                    body: Box::new(body),
                    captures: Vec::new(),
                })
            }
            Some(Token::Ident(_)) => {
                let name = self.take_string_from_current();
                {
                    // ── Generic builtin: `ai_extract::<T>(prompt)` ──
                    // Mirrors the chan<T>() lowering: encode the type parameter
                    // in the callee name so infer/codegen can decode it.  The
                    // turbofish form (`::<T>`) is the only generic syntax v1
                    // supports, and only for the `ai_extract` builtin.
                    if name == "ai_extract"
                        && self.at(&Token::ColonColon)
                        && matches!(self.tokens.get(self.pos + 1), Some(Token::Lt))
                    {
                        return self.parse_ai_extract_turbofish();
                    }
                    // Check for enum variant: Name :: Variant { ... }
                    // Now uses the dedicated `ColonColon` token.
                    let is_enum_variant = self.at(&Token::ColonColon);
                    if is_enum_variant {
                        self.advance()?; // consume `::`
                        let variant = self.expect_ident()?;
                        let full_name = format!("{name}::{variant}");
                        // Guard against Foo::Bar::Baz — nested paths are not supported.
                        if self.at(&Token::ColonColon) {
                            return Err(ParseError::Other(
                                "nested enum paths like 'A::B::C' are not supported".into(),
                            ));
                        }
                        // Optionally parse `{ field: expr, ... }` (with or without `:` for shorthand).
                        // A brace is a variant body if:
                        //  - next is `{` followed by an Ident (field name)
                        //  - after that is `:`, `,`, or `}` (not `=>` or some expression start)
                        let is_variant_body = self.at(&Token::LBrace)
                            && matches!(self.tokens.get(self.pos + 1), Some(Token::Ident(_)));
                        if is_variant_body {
                            self.advance()?; // consume `{`
                            let mut fields = Vec::new();
                            while !self.at(&Token::RBrace) {
                                let fname = self.expect_ident()?;
                                // Support `field: expr` or shorthand `field`.
                                let fval = if self.eat(&Token::Colon) {
                                    self.parse_expr()?
                                } else {
                                    // Shorthand: field name is also the variable being bound.
                                    Expr::Ident(fname.clone())
                                };
                                fields.push((fname, fval));
                                if !self.eat(&Token::Comma) {
                                    break;
                                }
                            }
                            self.expect(&Token::RBrace)?;
                            Ok(Expr::StructLit {
                                name: full_name,
                                fields,
                            })
                        } else {
                            // Unit variant: no fields → empty struct lit
                            Ok(Expr::StructLit {
                                name: full_name,
                                fields: Vec::new(),
                            })
                        }
                    } else {
                        // Struct literal: Name { field: expr, ... }
                        // Disambiguate from a block by requiring `ident :` after `{`.
                        // Also check that the colon is NOT followed by another colon
                        // (which would indicate `Enum::Variant` inside a block, not a field).
                        // `Foo { field: expr }` or `Foo {}` (empty struct).
                        let is_struct_lit = self.at(&Token::LBrace)
                            && (
                                // Non-empty: next tokens are Ident Colon (not ::)
                                (matches!(self.tokens.get(self.pos + 1), Some(Token::Ident(_)))
                                    && matches!(self.tokens.get(self.pos + 2), Some(Token::Colon))
                                    && !matches!(self.tokens.get(self.pos + 3), Some(Token::Colon)))
                                // Empty: `{ }`
                                || matches!(self.tokens.get(self.pos + 1), Some(Token::RBrace))
                            );
                        if is_struct_lit {
                            self.advance()?; // consume `{`
                            let mut fields = Vec::new();
                            while !self.at(&Token::RBrace) {
                                let fname = self.expect_ident()?;
                                self.expect(&Token::Colon)?;
                                let fval = self.parse_expr()?;
                                fields.push((fname, fval));
                                if !self.eat(&Token::Comma) {
                                    break;
                                }
                            }
                            self.expect(&Token::RBrace)?;
                            Ok(Expr::StructLit { name, fields })
                        } else {
                            Ok(Expr::Ident(name))
                        }
                    }
                }
            }
            Some(Token::Ampersand) => {
                self.advance()?;
                let op = if self.at_mut_borrow() {
                    self.advance()?;
                    UnaryOp::RefMut
                } else {
                    UnaryOp::Ref
                };
                let operand = self.parse_postfix()?;
                Ok(Expr::UnaryOp {
                    op,
                    operand: Box::new(operand),
                })
            }
            Some(Token::Minus) => {
                self.advance()?;
                let operand = self.parse_postfix()?;
                Ok(Expr::UnaryOp {
                    op: UnaryOp::Neg,
                    operand: Box::new(operand),
                })
            }
            Some(Token::Bang) => {
                self.advance()?;
                let operand = self.parse_postfix()?;
                Ok(Expr::UnaryOp {
                    op: UnaryOp::Not,
                    operand: Box::new(operand),
                })
            }
            Some(Token::Tilde) => {
                self.advance()?;
                let operand = self.parse_postfix()?;
                Ok(Expr::UnaryOp {
                    op: UnaryOp::BitNot,
                    operand: Box::new(operand),
                })
            }
            Some(Token::SelfKw) => {
                self.advance()?;
                Ok(Expr::Ident("self".to_string()))
            }
            Some(tok) => Err(ParseError::Unexpected(tok.clone(), "expression".into())),
            None => Err(ParseError::Eof),
        }
    }

    // ── Patterns ─────────────────────────────────────────────────────────────

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn parse_pattern(&mut self) -> Result<Pattern> {
        if NEST_ALL {
            self.nested(Self::parse_pattern_inner)
        } else {
            self.parse_pattern_inner()
        }
    }

    fn parse_pattern_inner(&mut self) -> Result<Pattern> {
        match self.peek() {
            Some(Token::Ident(s)) if s == "_" => {
                self.advance()?;
                Ok(Pattern::Wildcard)
            }
            // Tuple pattern: `(p1, p2, ...)` or unit pattern `()`.
            Some(Token::LParen) => {
                self.advance()?; // consume `(`
                                 // `()` — unit / empty tuple pattern.
                if self.eat(&Token::RParen) {
                    return Ok(Pattern::Tuple(Vec::new()));
                }
                let first = self.parse_pattern()?;
                if self.eat(&Token::Comma) {
                    let mut pats = vec![first];
                    while !self.at(&Token::RParen) {
                        pats.push(self.parse_pattern()?);
                        if !self.eat(&Token::Comma) {
                            break;
                        }
                    }
                    self.expect(&Token::RParen)?;
                    Ok(Pattern::Tuple(pats))
                } else {
                    // Parenthesised pattern — just grouping, no tuple.
                    self.expect(&Token::RParen)?;
                    Ok(first)
                }
            }
            Some(Token::True) => {
                self.advance()?;
                Ok(Pattern::Literal(Literal::Bool(true)))
            }
            Some(Token::False) => {
                self.advance()?;
                Ok(Pattern::Literal(Literal::Bool(false)))
            }
            // Negative integer literal pattern: `-` INT_LIT
            Some(Token::Minus) => {
                self.advance()?; // consume `-`
                let tok = self.advance()?.clone();
                if let Token::Int(n) = tok {
                    Ok(Pattern::Literal(Literal::Int(-n)))
                } else {
                    Err(ParseError::Unexpected(
                        tok,
                        "integer literal after `-` in pattern".into(),
                    ))
                }
            }
            Some(Token::None) => {
                self.advance()?;
                Ok(Pattern::None)
            }
            Some(Token::Some) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                let inner = self.parse_pattern()?;
                self.expect(&Token::RParen)?;
                Ok(Pattern::Some(Box::new(inner)))
            }
            Some(Token::Ok) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                let inner = self.parse_pattern()?;
                self.expect(&Token::RParen)?;
                Ok(Pattern::Ok(Box::new(inner)))
            }
            Some(Token::Err) => {
                self.advance()?;
                self.expect(&Token::LParen)?;
                let inner = self.parse_pattern()?;
                self.expect(&Token::RParen)?;
                Ok(Pattern::Err(Box::new(inner)))
            }
            Some(Token::Int(_)) => {
                if let Token::Int(n) = self.advance()?.clone() {
                    Ok(Pattern::Literal(Literal::Int(n)))
                } else {
                    unreachable!()
                }
            }
            Some(Token::Str(_)) => {
                if let Token::Str(s) = self.advance()?.clone() {
                    Ok(Pattern::Literal(Literal::Str(s)))
                } else {
                    unreachable!()
                }
            }
            // A string whose slot holds a string literal lexes as a SHORTER
            // plain string without the nested reading (`"{(" => 1, "x"` is
            // the pattern `"{("` today), and a pattern gets no brace
            // processing, so it cannot be one: refuse, never re-read (CS4-2).
            Some(Token::SlotStr(_)) => Err(ParseError::Other(SLOT_STR_IN_PATTERN.into())),
            Some(Token::Ident(_)) => {
                let name = self.take_string_from_current();
                {
                    // Check for enum variant pattern: Enum :: Variant { fields }
                    let is_enum_variant = self.at(&Token::ColonColon);
                    if is_enum_variant {
                        self.advance()?; // consume `::`
                        let variant = self.expect_ident()?;
                        let full_name = format!("{name}::{variant}");
                        // Guard against Foo::Bar::Baz — nested paths are not supported.
                        if self.at(&Token::ColonColon) {
                            return Err(ParseError::Other(
                                "nested enum paths like 'A::B::C' are not supported".into(),
                            ));
                        }
                        // Optionally parse `{ field: pattern, ... }` or shorthand `{ field }`.
                        if self.eat(&Token::LBrace) {
                            let mut fields = Vec::new();
                            while !self.at(&Token::RBrace) {
                                let fname = self.expect_ident()?;
                                // Support shorthand `{ field }` (no colon) as `{ field: Ident(field) }`.
                                let fpat = if self.eat(&Token::Colon) {
                                    self.parse_pattern()?
                                } else {
                                    Pattern::Ident(fname.clone())
                                };
                                fields.push((fname, fpat));
                                if !self.eat(&Token::Comma) {
                                    break;
                                }
                            }
                            self.expect(&Token::RBrace)?;
                            Ok(Pattern::Struct {
                                name: full_name,
                                fields,
                            })
                        } else {
                            // Unit variant pattern
                            Ok(Pattern::Struct {
                                name: full_name,
                                fields: Vec::new(),
                            })
                        }
                    } else {
                        Ok(Pattern::Ident(name))
                    }
                }
            }
            Some(tok) => Err(ParseError::Unexpected(tok.clone(), "pattern".into())),
            None => Err(ParseError::Eof),
        }
    }
}

/// Read back a type rendered by [`axon_type_to_str`] (the element type a
/// `chan<T>()` call carries in its callee name). `None` when the text is not
/// exactly one type. R51 S3, from v0.22 parser.rs:3405 (amendment 72).
pub(crate) fn parse_type_text(s: &str) -> Option<AxonType> {
    let tokens: Vec<Token> = crate::lexer::Lexer::tokenize(s)
        .ok()?
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    let n = tokens.len();
    let mut p = Parser::new(tokens);
    let ty = p.parse_type().ok()?;
    (p.pos == n).then_some(ty)
}

/// Convert an `AxonType` to its canonical string form for encoding in synthetic names.
fn axon_type_to_str(ty: &AxonType) -> String {
    match ty {
        AxonType::Named(n) => n.clone(),
        AxonType::Chan(inner) => format!("Chan<{}>", axon_type_to_str(inner)),
        AxonType::Slice(inner) => format!("[{}]", axon_type_to_str(inner)),
        AxonType::Option(inner) => format!("Option<{}>", axon_type_to_str(inner)),
        AxonType::Result { ok, err } => {
            format!("Result<{},{}>", axon_type_to_str(ok), axon_type_to_str(err))
        }
        AxonType::Ref(inner) => format!("&{}", axon_type_to_str(inner)),
        AxonType::RefMut(inner) => format!("&mut {}", axon_type_to_str(inner)),
        AxonType::RawPtr(inner) => format!("*{}", axon_type_to_str(inner)),
        AxonType::Fn { params, ret } => {
            let ps: Vec<String> = params.iter().map(axon_type_to_str).collect();
            format!("fn({}) -> {}", ps.join(", "), axon_type_to_str(ret))
        }
        AxonType::Generic { base, args } => {
            let as_: Vec<String> = args.iter().map(axon_type_to_str).collect();
            format!("{}<{}>", base, as_.join(", "))
        }
        AxonType::DynTrait(name) => format!("dyn {name}"),
        AxonType::TypeParam(name) => name.clone(),
        AxonType::Tuple(elems) => {
            let inner: Vec<String> = elems.iter().map(axon_type_to_str).collect();
            format!("({})", inner.join(", "))
        }
        AxonType::Union(members) => {
            let inner: Vec<String> = members.iter().map(axon_type_to_str).collect();
            inner.join("|")
        }
    }
}

/// The source text of a keyword token that begins with a letter (`true`,
/// `if`, `Some`, ...), or `None`. CS3-6: such a token glued to a closing `"`
/// is the tail of a string the lexer split, like an identifier there.
fn letter_keyword(t: &Token) -> Option<&'static str> {
    Some(match t {
        Token::Fn => "fn",
        Token::Let => "let",
        Token::Own => "own",
        Token::Ref => "ref",
        Token::Type => "type",
        Token::Enum => "enum",
        Token::Mod => "mod",
        Token::Use => "use",
        Token::Match => "match",
        Token::Spawn => "spawn",
        Token::Select => "select",
        Token::Comptime => "comptime",
        Token::If => "if",
        Token::Else => "else",
        Token::While => "while",
        Token::Break => "break",
        Token::Continue => "continue",
        Token::Return => "return",
        Token::Ok => "Ok",
        Token::Err => "Err",
        Token::Some => "Some",
        Token::None => "None",
        Token::True => "true",
        Token::False => "false",
        Token::Pub => "pub",
        Token::Trait => "trait",
        Token::Impl => "impl",
        Token::Dyn => "dyn",
        Token::For => "for",
        Token::In => "in",
        Token::SelfKw => "self",
        Token::Where => "where",
        Token::Chan => "chan",
        Token::As => "as",
        Token::Asm => "asm",
        _ => return None,
    })
}

/// Wave R3B: rewrite `old(param)` prophecy calls inside `ensures { ... }` into
/// `__old_<param>` identifiers so entry-value snapshots work in both checker and interp.
fn rewrite_old_prophecy_expr(expr: Expr) -> Expr {
    match expr {
        Expr::Call { callee, args, tier } => {
            if let Expr::Ident(ref cname) = *callee {
                if cname == "old" && args.len() == 1 {
                    if let Expr::Ident(ref pname) = args[0] {
                        return Expr::Ident(format!("__old_{pname}"));
                    }
                }
            }
            Expr::Call {
                callee: Box::new(rewrite_old_prophecy_expr(*callee)),
                args: args.into_iter().map(rewrite_old_prophecy_expr).collect(),
                tier,
            }
        }
        Expr::BinOp { op, left, right } => Expr::BinOp {
            op,
            left: Box::new(rewrite_old_prophecy_expr(*left)),
            right: Box::new(rewrite_old_prophecy_expr(*right)),
        },
        Expr::UnaryOp { op, operand } => Expr::UnaryOp {
            op,
            operand: Box::new(rewrite_old_prophecy_expr(*operand)),
        },
        Expr::FieldAccess { receiver, field } => Expr::FieldAccess {
            receiver: Box::new(rewrite_old_prophecy_expr(*receiver)),
            field,
        },
        Expr::MethodCall {
            receiver,
            method,
            args,
        } => Expr::MethodCall {
            receiver: Box::new(rewrite_old_prophecy_expr(*receiver)),
            method,
            args: args.into_iter().map(rewrite_old_prophecy_expr).collect(),
        },
        Expr::Index { receiver, index } => Expr::Index {
            receiver: Box::new(rewrite_old_prophecy_expr(*receiver)),
            index: Box::new(rewrite_old_prophecy_expr(*index)),
        },
        Expr::Block(stmts) => Expr::Block(
            stmts
                .into_iter()
                .map(|s| Stmt {
                    expr: rewrite_old_prophecy_expr(s.expr),
                    span: s.span,
                })
                .collect(),
        ),
        Expr::If { cond, then, else_ } => Expr::If {
            cond: Box::new(rewrite_old_prophecy_expr(*cond)),
            then: Box::new(rewrite_old_prophecy_expr(*then)),
            else_: else_.map(|eb| Box::new(rewrite_old_prophecy_expr(*eb))),
        },
        Expr::Match { subject, arms } => Expr::Match {
            subject: Box::new(rewrite_old_prophecy_expr(*subject)),
            arms: arms
                .into_iter()
                .map(|mut arm| {
                    arm.guard = arm.guard.map(rewrite_old_prophecy_expr);
                    arm.body = rewrite_old_prophecy_expr(arm.body);
                    arm
                })
                .collect(),
        },
        Expr::Tuple(items) => Expr::Tuple(items.into_iter().map(rewrite_old_prophecy_expr).collect()),
        Expr::Array(items) => Expr::Array(items.into_iter().map(rewrite_old_prophecy_expr).collect()),
        Expr::StructLit { name, fields } => Expr::StructLit {
            name,
            fields: fields
                .into_iter()
                .map(|(k, v)| (k, rewrite_old_prophecy_expr(v)))
                .collect(),
        },
        Expr::Let { name, ty, value } => Expr::Let {
            name,
            ty,
            value: Box::new(rewrite_old_prophecy_expr(*value)),
        },
        Expr::Own { name, ty, value } => Expr::Own {
            name,
            ty,
            value: Box::new(rewrite_old_prophecy_expr(*value)),
        },
        Expr::RefBind { name, ty, value } => Expr::RefBind {
            name,
            ty,
            value: Box::new(rewrite_old_prophecy_expr(*value)),
        },
        Expr::Return(e) => Expr::Return(e.map(|v| Box::new(rewrite_old_prophecy_expr(*v)))),
        Expr::Ok(e) => Expr::Ok(Box::new(rewrite_old_prophecy_expr(*e))),
        Expr::Err(e) => Expr::Err(Box::new(rewrite_old_prophecy_expr(*e))),
        Expr::Some(e) => Expr::Some(Box::new(rewrite_old_prophecy_expr(*e))),
        Expr::Question(e) => Expr::Question(Box::new(rewrite_old_prophecy_expr(*e))),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;

    fn parse(src: &str) -> Program {
        let tokens: Vec<Token> = Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        Parser::new(tokens).parse_program().expect("parse failed")
    }

    /// A brace block separates its statements by NEWLINE regardless of what
    /// encloses it. The ASI guards that implement this are switched off while
    /// `paren_depth > 0`, and a lambda body inside a call's argument list is
    /// still inside parens -- so an array literal on its own line was absorbed
    /// as an INDEX of the line above and died at `expected RBracket`.
    ///
    /// Not a corner: this is the shape of every record-building `arr_map`
    /// lambda, and it failed step 1 of the RLM chain benchmark in all four arms
    /// at once, which is what surfaced it.
    #[test]
    fn a_block_tail_array_literal_is_not_an_index_of_the_line_above() {
        // Inside a call's argument list -- the case that was broken.
        parse_nl(
            "fn main() -> i64 {\n\
             let xs = [\"a\"]\n\
             let r = arr_map(xs, |line| {\n\
                 let region = line\n\
                 [1, 2]\n\
             })\n\
             0\n\
             }",
        );
        // And a `(` continuation in the same position, the sibling guard.
        parse_nl(
            "fn main() -> i64 {\n\
             let r = arr_map([1], |x| {\n\
                 let y = x\n\
                 (y)\n\
             })\n\
             0\n\
             }",
        );
        // The genuine index must still parse as an index when it is NOT
        // newline-separated -- the fix must not buy the block case by breaking
        // ordinary subscripting inside a lambda.
        let p = parse_nl(
            "fn main() -> i64 {\n\
             let r = arr_map([[1, 2]], |row| {\n\
                 let first = row[0]\n\
                 first\n\
             })\n\
             0\n\
             }",
        );
        let src = format!("{p:?}");
        assert!(
            src.contains("Index"),
            "subscript inside a lambda must stay an Index"
        );
    }

    /// `{...}` in a string is an INTERPOLATION SLOT, and the whole of it must be
    /// one expression. Before this check the sub-parser parsed a prefix and threw
    /// the rest away without a word, so `"a{2,3}"` was silently the string `a2`.
    ///
    /// That is a silent-wrong-answer bug, and it bit for real: every counted
    /// regex repetition a model writes (`\d{2,4}`, `a{1,3}`) is this shape, and
    /// the resulting pattern searched for something else entirely with no error.
    /// The escape for a literal brace is `{{`, so the fix is to REFUSE the
    /// ambiguous form and name that escape in the message.
    #[test]
    fn leftover_tokens_in_an_interpolation_slot_are_refused_not_dropped() {
        // Each of these parsed as a silently-truncated prefix before the fix.
        for src in [
            r#"fn main(){println("a{2,3}")}"#,
            r#"fn main(){println("d{\d,4}")}"#,
            r#"fn main(){let x=1 println("{x x}")}"#,
            r#"fn main(){let x=1 println("{x + }")}"#,
        ] {
            let tokens: Vec<Token> = Lexer::tokenize(src)
                .unwrap()
                .into_iter()
                .map(|(t, _)| t)
                .collect();
            let err = Parser::new(tokens)
                .parse_program()
                .expect_err(&format!("must not silently truncate: {src}"));
            let msg = format!("{err:?}");
            assert!(
                msg.contains("{{"),
                "the error must name the `{{{{` escape, got: {msg}"
            );
        }

        // And the forms that were ALWAYS fine stay fine — the check must not
        // reject an expression that legitimately contains braces or commas.
        parse(r#"fn main(){println("a{{2,3}}")}"#);
        parse(r#"fn main(){let c=true println("{to_str(if c { 1 } else { 0 })}")}"#);
        parse(r#"fn main(){println("{to_str(max_i64(1, 2))}")}"#);
        // Commas inside the slot are fine when they belong to the expression —
        // it is only a comma the expression does not CLAIM that is now refused.
        // (Written with a variable rather than an inline `["a","b"]`: a nested
        // double quote inside an interpolation ends the string literal early, a
        // separate and pre-existing lexer limit.)
        parse(r#"fn main(){let xs=[1,2] println("{to_str(arr_sum_i64(xs))}")}"#);
    }

    #[test]
    fn test_fn_def() {
        let prog = parse("fn add(a:i32,b:i32)->i32{a+b}");
        assert_eq!(prog.items.len(), 1);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.name, "add");
        assert_eq!(f.params.len(), 2);
    }

    #[test]
    fn test_let_binding() {
        let prog = parse("fn main(){let x=42}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[0].expr, Expr::Let { name, .. } if name == "x"));
    }

    /// C9 round 15 (amendment 121): an item that ENDS the file has a real span in its
    /// own file. The end-of-input span used to be the dummy `0..0`, so a bare `fn` at
    /// byte 0 that is the file's only item was a dummy span, and a diagnostic located
    /// by it was filed under whichever file was the entry file, at no line.
    #[test]
    fn an_item_that_ends_the_file_has_a_real_span_in_its_own_file() {
        use crate::span::intern_source;
        let src = "fn only() -> i64 { 1 }";
        let id = intern_source("/eof-span/f.ax", src);
        let prog = crate::parse_source_in(src, id).expect("parses");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert!(
            !f.span.is_dummy() && !f.span.source.is_unknown(),
            "ATTACK: an item that ends the file got a dummy span: {:?}",
            f.span
        );
        assert_eq!(f.span.source, id, "the span names another file");
        assert_eq!(f.span.start, 0);
        assert_eq!(f.span.end, src.len(), "the item ends where the file does");
    }

    #[test]
    fn test_ownership_modes() {
        let prog = parse("fn main(){own x=Vec.new();ref y=&x}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[0].expr, Expr::Own { name, .. } if name == "x"));
        assert!(matches!(&stmts[1].expr, Expr::RefBind { name, .. } if name == "y"));
    }

    #[test]
    fn test_result_type() {
        let prog = parse("fn fetch(url:str)->Result<Response,Error>{Ok(resp)}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert!(matches!(&f.return_type, Some(AxonType::Result { .. })));
    }

    #[test]
    fn test_match_expr() {
        let prog = parse("fn check(x:Option<i32>){match x{Some(v)=>v,None=>0}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[0].expr, Expr::Match { .. }));
    }

    #[test]
    fn test_enum_def() {
        let prog = parse("enum Shape{Circle{radius:f64},Rect{w:f64,h:f64},Point}");
        let Item::EnumDef(e) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(e.name, "Shape");
        assert_eq!(e.variants.len(), 3);
    }

    #[test]
    fn test_question_operator() {
        let prog = parse("fn process(data:Bytes)->Result<Output,Error>{let parsed=parse(data)?}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::Question(_)));
    }

    #[test]
    fn test_mod_and_use() {
        let prog = parse("mod server\nuse server.{listen,Router}");
        assert_eq!(prog.items.len(), 2);
        assert!(matches!(&prog.items[0], Item::ModDecl(_)));
        assert!(matches!(&prog.items[1], Item::UseDecl(_)));
    }

    // ── New operator tests ────────────────────────────────────────────────────

    #[test]
    fn test_modulo_operator() {
        let prog = parse("fn f(){let r=10%3}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::BinOp { op: BinOp::Rem, .. }));
    }

    #[test]
    fn test_logical_and() {
        let prog = parse("fn f(){let r=true&&false}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::BinOp { op: BinOp::And, .. }));
    }

    #[test]
    fn test_logical_or() {
        let prog = parse("fn f(){let r=true||false}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::BinOp { op: BinOp::Or, .. }));
    }

    #[test]
    fn test_chained_comparison_errors() {
        let src = "fn f(){let x=1<2<3}";
        let tokens: Vec<Token> = Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        let result = Parser::new(tokens).parse_program();
        assert!(
            result.is_err(),
            "chained comparisons should produce a parse error"
        );
    }

    #[test]
    fn test_nested_path_errors() {
        let src = "fn f(){let x=Foo::Bar::Baz}";
        let tokens: Vec<Token> = Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        let result = Parser::new(tokens).parse_program();
        assert!(
            result.is_err(),
            "Foo::Bar::Baz should produce a parse error"
        );
    }

    #[test]
    fn test_empty_struct_literal() {
        let prog = parse("fn f(){let x=Point{}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(
            matches!(value.as_ref(), Expr::StructLit { name, fields } if name == "Point" && fields.is_empty())
        );
    }

    #[test]
    fn test_fmt_str_double_brace_escapes() {
        // {{ → literal {, }} → literal }
        let prog = parse(r#"fn f(){println("{{hello}}")}"#);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        // Should parse without error; the string contains literal braces
        assert!(matches!(&stmts[0].expr, Expr::Call { .. }));
    }

    #[test]
    fn test_fmt_str_unclosed_brace_errors() {
        let src = r#"fn f(){println("hello {name")}"#;
        let tokens: Vec<Token> = Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        let result = Parser::new(tokens).parse_program();
        assert!(result.is_err(), "unclosed {{ in fmt string should error");
    }

    #[test]
    fn test_while_loop() {
        let prog = parse("fn f(){let i=0\nwhile i<10{i=i+1}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[1].expr, Expr::While { .. }));
    }

    #[test]
    fn test_while_let_some() {
        let prog = parse("fn f(){while let Some(x) = next() {x}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(
            matches!(
                &stmts[0].expr,
                Expr::WhileLet {
                    pattern: Pattern::Some(_),
                    ..
                }
            ),
            "expected WhileLet with Some pattern, got {:?}",
            stmts[0].expr
        );
    }

    #[test]
    fn test_assign_rebind() {
        let prog = parse("fn f(){let x=1\nx=2}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[1].expr, Expr::Assign { name, .. } if name == "x"));
    }

    #[test]
    fn test_unary_not() {
        let prog = parse("fn f(){let r=!true}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(
            value.as_ref(),
            Expr::UnaryOp {
                op: UnaryOp::Not,
                ..
            }
        ));
    }

    #[test]
    fn test_lambda() {
        let prog = parse("fn f(){let add=|a,b|a+b}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::Lambda { params, .. } if params.len() == 2));
    }

    #[test]
    fn test_arrow_lambda_one_param() {
        let prog = parse("fn f(){let add=(x)=>x+1}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        let Expr::Lambda { params, .. } = value.as_ref() else {
            panic!("not a lambda")
        };
        assert_eq!(params.len(), 1);
        assert_eq!(params[0].name, "x");
    }

    #[test]
    fn test_arrow_lambda_zero_params() {
        let prog = parse("fn f(){let g=()=>42}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        let Expr::Lambda { params, .. } = value.as_ref() else {
            panic!("not a lambda")
        };
        assert_eq!(params.len(), 0);
    }

    #[test]
    fn test_arrow_lambda_with_block_body() {
        let prog = parse("fn f(){let g=()=>{42}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        let Expr::Lambda { params, body, .. } = value.as_ref() else {
            panic!("not a lambda")
        };
        assert_eq!(params.len(), 0);
        assert!(matches!(body.as_ref(), Expr::Block(_)));
    }

    #[test]
    fn test_paren_expr_not_lambda() {
        // (x + y) * 2 should NOT be parsed as a lambda
        let prog = parse("fn f(){let r=(a+b)*2}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        // Should be a binary Mul, not a Lambda
        assert!(matches!(value.as_ref(), Expr::BinOp { op: BinOp::Mul, .. }));
    }

    #[test]
    fn test_enum_variant_with_fields() {
        let prog = parse("fn f(){let s=Shape::Circle{radius:1.0}}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::StructLit { name, .. } if name == "Shape::Circle"));
    }

    #[test]
    fn test_precedence_logical_vs_comparison() {
        // x > 3 && y < 20 should parse as (x > 3) && (y < 20)
        let prog = parse("fn f(){let r=x>3&&y<20}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        // Top-level should be And
        assert!(matches!(value.as_ref(), Expr::BinOp { op: BinOp::And, .. }));
    }

    // ── ASI tests ────────────────────────────────────────────────────────────

    fn parse_nl(src: &str) -> Program {
        crate::parse_source(src).expect("parse failed")
    }

    #[test]
    fn asi_return_newline_no_value() {
        // `return` followed by a newline should produce Return(None), not consume `42`.
        let prog = parse_nl("fn f()->i64{\nreturn\n42\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        // First stmt: return with no value
        assert!(matches!(&stmts[0].expr, Expr::Return(None)));
        // Second stmt: the literal 42 (dead code, but parsed as a separate statement)
        assert!(matches!(
            &stmts[1].expr,
            Expr::Literal(crate::ast::Literal::Int(42))
        ));
    }

    #[test]
    fn asi_return_same_line_has_value() {
        // `return expr` on the same line should still carry the value.
        let prog = parse_nl("fn f()->i64{return 42}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert!(matches!(&stmts[0].expr, Expr::Return(Some(_))));
    }

    #[test]
    fn asi_call_newline_not_continuation() {
        // `foo()\n(bar)` — the `(` on the next line is a new statement (paren expr),
        // NOT a chained call `foo()(bar)`.
        let prog = parse_nl("fn f(){\nfoo()\n(bar)\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(
            stmts.len(),
            2,
            "should be two statements, not a chained call"
        );
        // First: call to foo()
        assert!(matches!(&stmts[0].expr, Expr::Call { .. }));
        // Second: parenthesized ident (bar)
        assert!(matches!(&stmts[1].expr, Expr::Ident(_)));
    }

    #[test]
    fn asi_index_newline_not_continuation() {
        // `foo()\n[0]` — `[` on next line is a separate array literal, not an index.
        // (We just check it doesn't parse as Index on the call result.)
        let prog = parse_nl("fn f(){\nfoo()\n[1,2]\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(stmts.len(), 2, "should be two statements, not foo()[1,2]");
    }

    #[test]
    fn asi_dot_chain_same_effective_line_ok() {
        // `.method()` on the next line IS allowed as a continuation (common style).
        // The dot is still consumed greedily regardless of newline — this is intentional.
        let prog = parse_nl("fn f(){\nlet x=foo()\n.bar()\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        // Should be ONE let-binding whose value is a method call chain.
        assert_eq!(stmts.len(), 1);
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(matches!(value.as_ref(), Expr::MethodCall { .. }));
    }

    // ── Binary operator ASI guards ────────────────────────────────────────────

    #[test]
    fn asi_binary_op_newline_is_not_continuation() {
        // `+` at the start of a new line must NOT continue the previous expression.
        // `1\n+2` is NOT `1 + 2` — the `+` starts an invalid new statement.
        let src = "fn f(){\n1\n+2\n}";
        let result = crate::parse_source(src);
        assert!(
            result.is_err(),
            "operator at start of new line should not continue the expression"
        );
    }

    #[test]
    fn asi_binary_op_end_of_line_is_continuation() {
        // Operator at the END of a line (before the newline) must still continue.
        // `return 1 +\n2` — the `+` is on the same line as `1`, so `1 + 2` is the return value.
        let prog = parse_nl("fn f()->i64{\nreturn 1 +\n2\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(stmts.len(), 1);
        let Expr::Return(Some(v)) = &stmts[0].expr else {
            panic!("expected return with value")
        };
        assert!(
            matches!(v.as_ref(), Expr::BinOp { op: BinOp::Add, .. }),
            "return value should be 1 + 2"
        );
    }

    #[test]
    fn asi_comparison_newline_is_not_continuation() {
        // `>` at the start of a new line ends the previous expression.
        let src = "fn f()->i64{\nreturn 1\n>2\n}";
        let result = crate::parse_source(src);
        assert!(
            result.is_err(),
            "comparison op at start of new line should not continue"
        );
    }

    #[test]
    fn asi_logical_and_newline_is_not_continuation() {
        // `&&` at the start of a new line ends the previous expression.
        let src = "fn f()->i64{\nreturn true\n&&false\n}";
        let result = crate::parse_source(src);
        assert!(
            result.is_err(),
            "&& at start of new line should not continue the expression"
        );
    }

    // ── Assignment `=` ASI guard ──────────────────────────────────────────────

    #[test]
    fn asi_assign_eq_newline_not_assignment() {
        // `foo\n= bar` — the `=` is on a new line and must NOT be parsed as assignment.
        // Instead, `foo` is a standalone expression and `= bar` is a parse error.
        let src = "fn f(){\nlet foo=1\nfoo\n=2\n}";
        let result = crate::parse_source(src);
        assert!(
            result.is_err(),
            "= on a new line must not be treated as assignment"
        );
    }

    #[test]
    fn asi_assign_same_line_is_assignment() {
        // `foo = bar` on the same line is still a valid assignment.
        let prog = parse_nl("fn f(){\nlet x=1\nx=2\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(stmts.len(), 2);
        assert!(matches!(&stmts[1].expr, Expr::Assign { name, .. } if name == "x"));
    }

    // ── Block comment newline propagation ─────────────────────────────────────

    #[test]
    fn asi_block_comment_newline_prevents_call() {
        // `foo /* multi\nline */ (bar)` — the newline inside the comment means `(`
        // is considered newline-preceded, so it is NOT a call on `foo`.
        let prog = parse_nl("fn f(){\nfoo /* comment\ncontinued */ (bar)\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(
            stmts.len(),
            2,
            "newline inside block comment must prevent call chaining"
        );
        assert!(
            matches!(&stmts[0].expr, Expr::Ident(_)),
            "first stmt is `foo`"
        );
        assert!(
            matches!(&stmts[1].expr, Expr::Ident(_)),
            "second stmt is the parenthesised `bar`"
        );
    }

    #[test]
    fn asi_inline_block_comment_does_not_prevent_call() {
        // `foo /* no newline */ (bar)` — single-line block comment must NOT set the
        // newline flag, so `foo(bar)` parses as a call.
        let prog = parse_nl("fn f(){\nfoo /* inline */ (bar)\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(stmts.len(), 1, "inline block comment must not prevent call");
        assert!(
            matches!(&stmts[0].expr, Expr::Call { .. }),
            "should be a call expression"
        );
    }

    // ── Paren depth suppression ───────────────────────────────────────────────

    #[test]
    fn asi_paren_suppresses_newline_guard_on_binop() {
        // Inside `(...)`, a binary operator on the next line IS a continuation.
        // `(1\n+ 2)` must parse as `1 + 2`, not error.
        let prog = parse_nl("fn f()->i64{\nreturn (1\n+2)\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        assert_eq!(stmts.len(), 1);
        let Expr::Return(Some(v)) = &stmts[0].expr else {
            panic!("expected return")
        };
        assert!(
            matches!(v.as_ref(), Expr::BinOp { op: BinOp::Add, .. }),
            "operator inside parens must still be a continuation"
        );
    }

    #[test]
    fn asi_bracket_suppresses_newline_guard() {
        // Inside `[...]`, operators on the next line are continuations.
        let prog = parse_nl("fn f()->i64{\nlet a=[1\n+2]\na[0]\n}");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        // The array literal `[1+2]` should parse as a single element.
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!()
        };
        let Expr::Array(elems) = value.as_ref() else {
            panic!("expected array")
        };
        assert_eq!(elems.len(), 1, "array should have one element (1+2)");
        assert!(matches!(&elems[0], Expr::BinOp { op: BinOp::Add, .. }));
    }

    // ── New grammar additions ─────────────────────────────────────────────────

    /// `for i in 0..=10 { ... }` — inclusive range
    ///
    /// Axon snippet:
    /// ```axon
    /// fn sum_to(n: i64) -> i64 {
    ///     let acc = 0
    ///     for i in 0..=n { acc = acc + i }
    ///     acc
    /// }
    /// ```
    #[test]
    fn parse_inclusive_range_for() {
        let src = "fn f() { for i in 0..=10 { let x = i } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::For { inclusive, .. } = &stmts[0].expr else {
            panic!("expected For, got {:?}", stmts[0].expr)
        };
        assert!(*inclusive, "..= should set inclusive=true");
    }

    /// `for i in 0..10 { ... }` — exclusive range (existing, still works)
    #[test]
    fn parse_exclusive_range_for() {
        let src = "fn f() { for i in 0..10 { let x = i } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::For { inclusive, .. } = &stmts[0].expr else {
            panic!()
        };
        assert!(!inclusive, ".. should set inclusive=false");
    }

    /// Boolean patterns in match arms.
    ///
    /// Axon snippet:
    /// ```axon
    /// fn describe(b: bool) -> str {
    ///     match b {
    ///         true  => "yes",
    ///         false => "no",
    ///     }
    /// }
    /// ```
    #[test]
    fn parse_bool_pattern_in_match() {
        let src = r#"fn f(b: bool) -> str { match b { true => "yes", false => "no" } }"#;
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Match { arms, .. } = &stmts[0].expr else {
            panic!()
        };
        assert_eq!(arms.len(), 2);
        assert!(
            matches!(&arms[0].pattern, Pattern::Literal(Literal::Bool(true))),
            "first arm should be true pattern"
        );
        assert!(
            matches!(&arms[1].pattern, Pattern::Literal(Literal::Bool(false))),
            "second arm should be false pattern"
        );
    }

    /// Negative integer literal patterns in match arms.
    ///
    /// Axon snippet:
    /// ```axon
    /// fn sign(n: i64) -> i64 {
    ///     match n {
    ///         -1 => -1,
    ///         0  =>  0,
    ///         1  =>  1,
    ///         _  =>  2,
    ///     }
    /// }
    /// ```
    #[test]
    fn parse_negative_int_pattern_in_match() {
        let src = "fn f(n: i64) -> i64 { match n { -1 => 0, 0 => 1, _ => 2 } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Match { arms, .. } = &stmts[0].expr else {
            panic!()
        };
        assert_eq!(arms.len(), 3);
        assert!(
            matches!(&arms[0].pattern, Pattern::Literal(Literal::Int(-1))),
            "first arm should be -1 pattern"
        );
        assert!(
            matches!(&arms[1].pattern, Pattern::Literal(Literal::Int(0))),
            "second arm should be 0 pattern"
        );
        assert!(matches!(&arms[2].pattern, Pattern::Wildcard));
    }

    // ── Tuple patterns ────────────────────────────────────────────────────────

    /// Tuple pattern `(a, b)` in a match arm.
    ///
    /// Axon snippet:
    /// ```axon
    /// fn swap(pair: (i64, i64)) -> (i64, i64) {
    ///     match pair {
    ///         (x, y) => (y, x),
    ///     }
    /// }
    /// ```
    #[test]
    fn parse_tuple_pattern_two_elems() {
        let src = "fn f(p: (i64, i64)) { match p { (a, b) => a } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Match { arms, .. } = &stmts[0].expr else {
            panic!()
        };
        assert_eq!(arms.len(), 1);
        let Pattern::Tuple(pats) = &arms[0].pattern else {
            panic!("expected Tuple pattern, got {:?}", arms[0].pattern)
        };
        assert_eq!(pats.len(), 2);
        assert!(matches!(&pats[0], Pattern::Ident(n) if n == "a"));
        assert!(matches!(&pats[1], Pattern::Ident(n) if n == "b"));
    }

    /// Nested tuple pattern `(a, (b, c))` — verifies recursion.
    #[test]
    fn parse_tuple_pattern_nested() {
        let src = "fn f() { match p { (a, (b, c)) => a } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Match { arms, .. } = &stmts[0].expr else {
            panic!()
        };
        let Pattern::Tuple(pats) = &arms[0].pattern else {
            panic!("expected outer Tuple")
        };
        assert_eq!(pats.len(), 2);
        // Second element should be an inner tuple (b, c).
        assert!(matches!(&pats[1], Pattern::Tuple(inner) if inner.len() == 2));
    }

    /// Parenthesised pattern (single element, no comma) is NOT a tuple.
    #[test]
    fn parse_paren_pattern_not_tuple() {
        let src = "fn f() { match x { (v) => v } }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Expr::Block(stmts) = &f.body else {
            panic!()
        };
        let Expr::Match { arms, .. } = &stmts[0].expr else {
            panic!()
        };
        // A single-element paren group should lower to the inner pattern, not a Tuple.
        assert!(
            matches!(&arms[0].pattern, Pattern::Ident(_)),
            "single-element paren group should not be a Tuple, got {:?}",
            arms[0].pattern
        );
    }

    // ── Tuple type syntax ─────────────────────────────────────────────────────

    /// `(i64, bool)` as a return-type annotation produces `AxonType::Tuple`.
    ///
    /// Axon snippet:
    /// ```axon
    /// fn divide(a: i64, b: i64) -> (i64, i64) {
    ///     (a / b, a % b)
    /// }
    /// ```
    #[test]
    fn parse_tuple_type_return() {
        let src = "fn f(a: i64, b: i64) -> (i64, bool) { a }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Some(ret) = &f.return_type else {
            panic!("no return type")
        };
        let AxonType::Tuple(elems) = ret else {
            panic!("expected Tuple return type, got {ret:?}")
        };
        assert_eq!(elems.len(), 2);
        assert!(matches!(&elems[0], AxonType::Named(n) if n == "i64"));
        assert!(matches!(&elems[1], AxonType::Named(n) if n == "bool"));
    }

    /// `(i64, i64, str)` — three-element tuple type in a param annotation.
    #[test]
    fn parse_tuple_type_three_elems() {
        let src = "fn f(t: (i64, i64, str)) { t }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let AxonType::Tuple(elems) = &f.params[0].ty else {
            panic!("expected Tuple param type, got {:?}", f.params[0].ty)
        };
        assert_eq!(elems.len(), 3);
    }

    /// `()` unit type is still parsed as `AxonType::Named("()")`, not a `Tuple`.
    #[test]
    fn parse_unit_type_not_tuple() {
        let src = "fn f() -> () { 0 }";
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        let Some(ret) = &f.return_type else {
            panic!("no return type")
        };
        assert!(
            matches!(ret, AxonType::Named(n) if n == "()"),
            "unit type should be Named(\"()\"), got {ret:?}"
        );
    }

    // ── Attribute annotation tests ────────────────────────────────────────────

    /// `@[test]` produces one attr with name "test" and no args.
    #[test]
    fn parse_attr_at_test() {
        let prog = parse("@[test] fn test_ok() { 1 }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.attrs.len(), 1, "expected one attribute");
        assert_eq!(f.attrs[0].name, "test");
        assert!(f.attrs[0].args.is_empty(), "test attr has no args");
    }

    /// `#[test]` (Rust-style hash sigil) produces the same attr as `@[test]`.
    #[test]
    fn parse_attr_hash_test() {
        let prog = parse("#[test] fn test_hash() { 1 }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.attrs.len(), 1, "expected one attribute");
        assert_eq!(f.attrs[0].name, "test");
        assert!(f.attrs[0].args.is_empty(), "test attr has no args");
    }

    /// `#[adaptive]` parses correctly with no args.
    #[test]
    fn parse_attr_hash_adaptive() {
        let prog = parse("#[adaptive] fn smart_fn(x: i64) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.attrs.len(), 1);
        assert_eq!(f.attrs[0].name, "adaptive");
        assert!(f.attrs[0].args.is_empty());
    }

    /// Multiple attributes on the same function — mix of `@[...]` and `#[...]`.
    #[test]
    fn parse_multiple_attrs_mixed_sigils() {
        let prog = parse("@[goal] #[adaptive] fn mixed(x: i64) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.attrs.len(), 2, "expected two attributes");
        assert_eq!(f.attrs[0].name, "goal");
        assert_eq!(f.attrs[1].name, "adaptive");
    }

    /// `#[goal(maximize_throughput)]` — attr with a single argument.
    #[test]
    fn parse_attr_hash_with_arg() {
        let prog = parse("#[goal(maximize_throughput)] fn optimize(x: i64) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!()
        };
        assert_eq!(f.attrs.len(), 1);
        assert_eq!(f.attrs[0].name, "goal");
        assert_eq!(f.attrs[0].args, vec!["maximize_throughput"]);
    }

    // ── Union types (TypeScript-style `A|B|C`) ────────────────────────────────

    /// Simple two-arm union as a parameter type.
    #[test]
    fn parse_union_param_two_members() {
        let prog = parse("fn foo(x: i64|str) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("expected FnDef")
        };
        let AxonType::Union(members) = &f.params[0].ty else {
            panic!("expected Union, got {:?}", f.params[0].ty);
        };
        assert_eq!(members.len(), 2);
        assert!(matches!(&members[0], AxonType::Named(n) if n == "i64"));
        assert!(matches!(&members[1], AxonType::Named(n) if n == "str"));
    }

    /// Three-arm union as a parameter type.
    #[test]
    fn parse_union_param_three_members() {
        let prog = parse("fn foo(x: i64|str|bool) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("expected FnDef")
        };
        let AxonType::Union(members) = &f.params[0].ty else {
            panic!("expected Union, got {:?}", f.params[0].ty);
        };
        assert_eq!(members.len(), 3);
        assert!(matches!(&members[2], AxonType::Named(n) if n == "bool"));
    }

    /// Union nested as the `ok` branch of a `Result<...>` return type.
    #[test]
    fn parse_union_in_result_ok_branch() {
        let prog = parse("fn foo(x: i64) -> Result<i64|str, Error> { Ok(x) }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("expected FnDef")
        };
        let Some(AxonType::Result { ok, err }) = &f.return_type else {
            panic!("expected Result return type");
        };
        let AxonType::Union(members) = ok.as_ref() else {
            panic!("expected Union in ok branch, got {:?}", ok);
        };
        assert_eq!(members.len(), 2);
        assert!(matches!(&members[0], AxonType::Named(n) if n == "i64"));
        assert!(matches!(&members[1], AxonType::Named(n) if n == "str"));
        assert!(matches!(err.as_ref(), AxonType::Named(n) if n == "Error"));
    }

    /// A bare type with no `|` should NOT be wrapped in a Union.
    #[test]
    fn parse_single_type_is_not_a_union() {
        let prog = parse("fn foo(x: i64) -> i64 { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("expected FnDef")
        };
        assert!(matches!(&f.params[0].ty, AxonType::Named(n) if n == "i64"));
        assert!(matches!(f.return_type.as_ref(), Some(AxonType::Named(n)) if n == "i64"));
    }

    /// Round-trip through the canonical formatter: `i64|str|bool`.
    #[test]
    fn parse_union_round_trip_via_fmt() {
        let src = "fn foo(x: i64|str|bool) -> i64 { x }";
        let prog = parse(src);
        let formatted = crate::fmt::format_program(&prog);
        assert!(
            formatted.contains("i64|str|bool"),
            "expected canonical form to contain `i64|str|bool`, got:\n{formatted}"
        );
        // Re-parse the formatted source and verify the Union shape survives.
        let prog2 = parse(&formatted);
        let Item::FnDef(f2) = &prog2.items[0] else {
            panic!("re-parse failed")
        };
        let AxonType::Union(members) = &f2.params[0].ty else {
            panic!("expected Union after round-trip, got {:?}", f2.params[0].ty);
        };
        assert_eq!(members.len(), 3);
    }

    // ── String escape sequence tests ──────────────────────────────────────────

    fn parse_str_literal(src: &str) -> String {
        // Wrap in a fn so the parser is happy, then extract the Literal::Str value.
        let wrapped = format!("fn f(){{ let x = {src} }}");
        let prog = parse(&wrapped);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let Expr::Block(stmts) = &f.body else {
            panic!("not a Block")
        };
        let Expr::Let { value, .. } = &stmts[0].expr else {
            panic!("not a Let")
        };
        match value.as_ref() {
            Expr::Literal(Literal::Str(s)) => s.clone(),
            other => panic!("expected Literal::Str, got {:?}", other),
        }
    }

    #[test]
    fn parse_string_escape_newline() {
        // "hello\nworld" in source becomes a string with a real embedded newline.
        let s = parse_str_literal(r#""hello\nworld""#);
        assert_eq!(s, "hello\nworld", r"\n should become a real newline");
        assert_eq!(s.len(), 11);
    }

    #[test]
    fn parse_string_escape_tab() {
        let s = parse_str_literal(r#""a\tb""#);
        assert_eq!(s, "a\tb", r"\t should become a real tab");
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn parse_string_escape_quote() {
        let s = parse_str_literal(r#""say \"hi\"""#);
        assert_eq!(s, r#"say "hi""#, r#"\" should become a double quote"#);
    }

    #[test]
    fn parse_string_escape_backslash() {
        let s = parse_str_literal(r#""path\\to\\file""#);
        assert_eq!(s, r"path\to\file", r"\\ should become a single backslash");
        // "path\to\file" = 4 + 1 + 2 + 1 + 4 = 12 bytes
        assert_eq!(s.len(), 12);
    }

    #[test]
    fn parse_string_no_escape() {
        let s = parse_str_literal(r#""plain string""#);
        assert_eq!(s, "plain string", "plain strings should be unchanged");
    }

    // ── Phase 4: trait bounds on generic parameters ──────────────────────────

    /// `fn f<T: Display>(x: T) -> str` — single bound is recorded on the FnDef.
    #[test]
    fn parse_generic_fn_with_single_bound() {
        let prog = parse("fn f<T: Display>(x: T) -> str { \"ok\" }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        assert_eq!(f.generic_params, vec!["T".to_string()]);
        assert_eq!(
            f.generic_bounds,
            vec![("T".to_string(), vec!["Display".to_string()])],
            "expected a single Display bound on T, got {:?}",
            f.generic_bounds
        );
    }

    /// `fn f<T: Display + Clone>(x: T) -> T` — `+` separates multiple bounds.
    #[test]
    fn parse_generic_fn_with_multiple_bounds() {
        let prog = parse("fn f<T: Display + Clone>(x: T) -> T { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        assert_eq!(f.generic_params, vec!["T".to_string()]);
        assert_eq!(
            f.generic_bounds,
            vec![(
                "T".to_string(),
                vec!["Display".to_string(), "Clone".to_string()]
            )],
            "expected Display + Clone bounds on T, got {:?}",
            f.generic_bounds
        );
    }

    /// `type Wrapper<T: Clone> = { val: T }` — the parser accepts bounds on
    /// generic struct definitions even though the AST currently discards them.
    /// (We assert the param name parses; the bound is silently dropped today.)
    #[test]
    fn parse_generic_struct_with_bound() {
        let prog = parse("type Wrapper<T: Clone> = { val: T }");
        let Item::TypeDef(t) = &prog.items[0] else {
            panic!("not a TypeDef")
        };
        assert_eq!(t.name, "Wrapper");
        assert_eq!(t.generic_params, vec!["T".to_string()]);
    }

    /// `impl<T: Display> MyTrait for Wrapper` — type parameters and bounds on
    /// the impl are now preserved on the AST (previously discarded).
    #[test]
    fn parse_impl_with_bound() {
        let prog = parse("impl<T: Display> MyTrait for Wrapper { fn x(self) -> i64 { 0 } }");
        let Item::ImplBlock(b) = &prog.items[0] else {
            panic!("not an ImplBlock")
        };
        assert_eq!(b.trait_name, "MyTrait");
        assert_eq!(b.generic_params, vec!["T".to_string()]);
        assert_eq!(
            b.generic_bounds,
            vec![("T".to_string(), vec!["Display".to_string()])],
            "expected Display bound on impl parameter T, got {:?}",
            b.generic_bounds
        );
    }

    /// Two parameters, only one of which has a bound:
    /// `fn f<T: Display, U>(x: T, y: U) -> T` — the bound is recorded only
    /// for `T`. (`where`-clause grammar is not supported by the parser yet,
    /// so this test exercises the closest analog of selectively-bounded
    /// parameters.)
    #[test]
    fn parse_where_clause_if_applicable() {
        let prog = parse("fn f<T: Display, U>(x: T, y: U) -> T { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        assert_eq!(f.generic_params, vec!["T".to_string(), "U".to_string()]);
        assert_eq!(
            f.generic_bounds,
            vec![("T".to_string(), vec!["Display".to_string()])],
            "only T should carry a bound, got {:?}",
            f.generic_bounds
        );
    }

    #[test]
    fn parse_phase6_with_handler() {
        // Named handler: `with retry { body }`.
        let prog = parse("fn f() -> i64 { with retry { 1 } }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let Expr::Block(stmts) = &f.body else {
            panic!("not a block")
        };
        match &stmts[0].expr {
            Expr::WithHandler { handler, .. } => {
                assert!(
                    matches!(handler.as_ref(), crate::ast::HandlerExpr::Named(n) if n == "retry")
                );
            }
            other => panic!("expected WithHandler, got {other:?}"),
        }

        // Inline handler with an `on` arm and a `return` arm.
        let prog = parse("fn f() -> i64 { with handler { on IO(p) => p  return(v) => v } { 7 } }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let Expr::Block(stmts) = &f.body else {
            panic!("not a block")
        };
        match &stmts[0].expr {
            Expr::WithHandler { handler, body } => {
                let crate::ast::HandlerExpr::Inline { arms, return_arm } = handler.as_ref() else {
                    panic!("expected an inline handler");
                };
                assert_eq!(arms.len(), 1);
                assert_eq!(arms[0].effect, "IO");
                assert!(return_arm.is_some(), "return arm must be parsed");
                assert!(matches!(body.as_ref(), Expr::Block(_)));
            }
            other => panic!("expected WithHandler, got {other:?}"),
        }

        // A bare variable named `with` is unaffected (not followed by a handler head).
        let prog = parse("fn f() -> i64 { let with = 3\n with }");
        assert_eq!(prog.items.len(), 1);
    }

    #[test]
    fn parse_phase6_named_handler_def_desugars_to_inline() {
        // A top-level `handler NAME = handler { … }` definition emits NO item
        // (it goes into the parser side-table) and a later `with NAME { body }`
        // is desugared in place to the defined inline handler.
        let prog = parse(
            "handler retry = handler { on Net(e) => 0 }\n\
             fn f() -> i64 { with retry { 1 } }",
        );
        // Only the fn is an item — the handler def produced none.
        assert_eq!(prog.items.len(), 1, "handler def must not emit an item");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let Expr::Block(stmts) = &f.body else {
            panic!("not a block")
        };
        match &stmts[0].expr {
            Expr::WithHandler { handler, .. } => {
                // `retry` is DEFINED, so it desugared to Inline (not Named).
                let crate::ast::HandlerExpr::Inline { arms, .. } = handler.as_ref() else {
                    panic!("defined named handler should desugar to Inline, got {handler:?}");
                };
                assert_eq!(arms.len(), 1);
                assert_eq!(arms[0].effect, "Net");
            }
            other => panic!("expected WithHandler, got {other:?}"),
        }

        // An UNDEFINED named handler stays Named (sound — discharges nothing).
        let prog = parse("fn f() -> i64 { with undefined_h { 1 } }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let Expr::Block(stmts) = &f.body else {
            panic!("not a block")
        };
        let Expr::WithHandler { handler, .. } = &stmts[0].expr else {
            panic!("no with")
        };
        assert!(
            matches!(handler.as_ref(), crate::ast::HandlerExpr::Named(n) if n == "undefined_h"),
            "undefined named handler must stay Named"
        );
    }

    #[test]
    fn parse_phase6_surface_marker_gates_rows() {
        // A `surface` file rejects raw effect-row syntax (E1306).
        let src = "surface\nfn f(x: i64) -> i64 | {IO} { x }";
        let err = crate::parse_source(src).expect_err("surface + row must fail");
        assert!(
            format!("{err}").contains("E1306"),
            "expected E1306, got {err}"
        );

        // A `substrate` file (and the default) admits rows.
        let prog = parse("substrate\nfn f(x: i64) -> i64 | {IO} { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        assert!(f.effect_row.is_some(), "substrate file should keep the row");

        // A `surface` file with no rows parses fine, and the marker is consumed
        // (not treated as an item).
        let prog = parse("surface\nfn add(a: i64, b: i64) -> i64 { a + b }");
        assert_eq!(
            prog.items.len(),
            1,
            "marker must not become an item: {:?}",
            prog.items.len()
        );

        // `surface` / `substrate` as an ordinary identifier elsewhere is fine.
        let prog = parse("fn f() -> i64 { let surface = 5\n surface }");
        assert_eq!(prog.items.len(), 1);
    }

    #[test]
    fn parse_phase6_effect_row_clause() {
        // No clause ⇒ pure (None).
        let prog = parse("fn add(a: i64, b: i64) -> i64 { a + b }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        assert!(f.effect_row.is_none(), "no clause means the empty/pure row");

        // Concrete effects in declaration order.
        let prog = parse("fn save(p: str) -> i64 | {IO, Net} { 0 }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let row = f.effect_row.as_ref().expect("a row clause");
        assert_eq!(row.effects, vec!["IO".to_string(), "Net".to_string()]);
        assert!(row.row_var.is_none());

        // Row-extension `...e` closes an open row.
        let prog = parse("fn with_log(x: i64) -> i64 | {IO, ...e} { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let row = f.effect_row.as_ref().expect("a row clause");
        assert_eq!(row.effects, vec!["IO".to_string()]);
        assert_eq!(row.row_var.as_deref(), Some("e"));

        // A bare row variable with no concrete effects.
        let prog = parse("fn forward(x: i64) -> i64 | {...e} { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let row = f.effect_row.as_ref().expect("a row clause");
        assert!(row.effects.is_empty());
        assert_eq!(row.row_var.as_deref(), Some("e"));

        // An explicitly empty row `| {}` parses to an empty, closed row.
        let prog = parse("fn pure_x(x: i64) -> i64 | {} { x }");
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef")
        };
        let row = f.effect_row.as_ref().expect("an (empty) row clause");
        assert!(row.effects.is_empty() && row.row_var.is_none());
    }

    #[test]
    fn test_wave_a4_old_prophecy_in_if_match_and_tuple() {
        let src = r#"
fn step(x: i64, inc: bool) -> i64
    ensures monotone {
        if inc { result > old(x) } else { result == old(x) }
    }
    ensures matched {
        match inc {
            true => result == old(x) + 1,
            false => result == old(x),
        }
    }
{
    if inc { x + 1 } else { x }
}
"#;
        let prog = parse(src);
        let Item::FnDef(f) = &prog.items[0] else {
            panic!("not a FnDef");
        };
        assert_eq!(f.ensures.len(), 2);
        let s0 = format!("{:?}", f.ensures[0].expr);
        let s1 = format!("{:?}", f.ensures[1].expr);
        assert!(s0.contains("__old_x"), "if ensures must rewrite old(x): {s0}");
        assert!(!s0.contains("\"old\""), "no raw old() calls left in if ensures: {s0}");
        assert!(s1.contains("__old_x"), "match ensures must rewrite old(x): {s1}");
        assert!(!s1.contains("\"old\""), "no raw old() calls left in match ensures: {s1}");
    }
}
