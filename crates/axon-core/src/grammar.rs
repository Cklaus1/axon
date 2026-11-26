//! LV-1: the GBNF grammar (xgrammar dialect, character level) of the card-taught
//! Axon subset, served verbatim by `axon grammar` for constrained decoding.
//!
//! The grammar is an UNDER-approximation of `parser.rs`: every text it accepts
//! must lex and parse (soundness), and every card example and every in-subset
//! `examples/**/*.ax` must be accepted (completeness). The served text carries no
//! comments; this doc is its commentary. Line numbers are `parser.rs` unless
//! another file is named.
//!
//! # Whitespace and newlines
//!
//! - Same-line space is `[ \t\r]` (`s`, `sp`); a line break is `\n` or a
//!   `// ...\n` comment (`nl`); `w` is any mix. Block comments are NOT in the
//!   subset (no example uses one; a `/* ... */` with a newline counts as a line
//!   break, `lexer.rs:30-36`, and `**/` does not close, `token.rs:634-655`).
//! - `paren_depth` (`preceded_by_newline`, :518-525) is raised by `(` (grouping,
//!   tuple, call args, `Ok(`/`Err(`/`Some(`) and `[` (array literal, index),
//!   :3160, :3183, :3197, :3504, :3589-3615; the `ai_extract` turbofish (:2839) is
//!   outside the subset. Every `{` block resets it to 0 (`parse_block`,
//!   :1916-1942); a record literal's `{ ... }` neither raises nor resets it
//!   (:3747-3760); a `match` body's `{` does not reset it (`parse_match`,
//!   :2573-2617). Innermost delimiter decides.
//! - Line context (`ex`/`cx`/`ax`): a binary operator must start on the operand's
//!   line (:2864-3082); after it, any whitespace (`wa`) may follow. `.`, `?` and
//!   `as` continue across a newline (:3109-3117, :3213); a call `(` and an index
//!   `[` must touch their callee (:3159, :3181, :3195). `return` takes a value only
//!   on its own line (:2562-2571).
//! - Paren context (`pe`/`pc`/`pa`, the direct contents of `(`/`[`): whitespace
//!   with newlines is free before and after binary operators. Sub-expressions
//!   that may sit at depth 0 (record-literal fields, `if`/`match` heads, closure
//!   bodies, arm bodies) always use the stricter line rules, which the parser also
//!   accepts at depth > 0.
//! - Statements in a block are separated by a line break, by same-line space
//!   when the next statement cannot continue the previous one (it does not start
//!   with `(`, `[`, `-`, `&`, `|` or `{`; N1, :1932-1937), or by one `;` (eaten
//!   once after each statement, :1936, :2063, :2080, :2428; `;;` and a `;` after
//!   a match arm are errors). A trailing `;` may end the block. A value-less
//!   `return` (also `return;`, :2566) is the last statement of its block. Match
//!   arms are separated by `,`, a line break or same-line space; an arm after a
//!   line break or space does not start with `(` or `-` (inside call parens the
//!   arm list is at depth > 0).
//! - After every binary operator the whitespace is empty or starts with a blank
//!   or newline, so `/` is never followed by `/` (a comment).
//!
//! # Lexical rules encoded
//!
//! - Identifiers `[a-zA-Z_][a-zA-Z0-9_]*` minus every keyword (`token.rs:14-89`)
//!   and minus `mut`, encoded as a keyword trie: after a keyword prefix the next
//!   character either leaves the trie or the identifier continues past a full
//!   keyword. `mut` is reserved here because `&mut`/`let mut` (:537, :2504) give
//!   it a contextual role.
//! - Integer literals: decimal at most 18 digits (single `_` between digits), or
//!   19 digits without `_` up to 9223372036854775807 (digit-wise bound), and hex
//!   `0x` up to `0x7FFFFFFFFFFFFFFF`, so no literal overflows i64
//!   (`token.rs:766-772`). Under-approximation: 19-digit decimals with `_` and
//!   hex with `_` are valid Axon but rejected here.
//!   Floats `[0-9]+ "." [0-9]+` (no `_`, no exponent). Literals take no postfix
//!   operators (`1_0.5` is a lex error, `token.rs:708-735`), only `as T`.
//! - Strings: `\` takes any next character except a newline, `{` or `}`
//!   (`escape_len`, `token.rs:565-570`; `\{` would hide a slot from the lexer but
//!   not from `parse_fmt_str_raw`, which reads the unescaped value). `{{` is a
//!   literal brace, a lone `}` is literal text, `{ expr }` is an interpolation
//!   slot (`token.rs:303-310`). A slot holds a same-line, brace-free expression;
//!   a string inside it is only a whole call argument or array element (after
//!   `(`, `[` or `,`), never the slot's first token, and holds no `{`, `}`, `\`
//!   or newline: either nested (`"a"`, `token.rs:430-441`, `opens_operand`) or
//!   with escaped quotes (`\"a\"`, unescaped into the slot text, :190-196).
//! - Comparison is non-associative (:3009-3012): one comparison per operand of
//!   `||`/`&&`.
//!
//! # Subset (card-taught) and parser traps encoded
//!
//! Items `fn` (no generics, no effect row), `type` record `{ f: T }` (field commas
//! optional) and sum `A { .. } | B`, `enum` (unit and named-field variants).
//! Statements `let` (`let mut` accepted, typed, tuple destructure), `ref`,
//! assignment to `x`, `x.f`, `x[i]`, `return`, `break`, `continue`, `while`,
//! `for x in a..b` / `a..=b` / collection. Expressions: `|| && == != < > <= >=
//! + - * / %`, unary `- ! & &mut`, postfix `? .f .0 [i] as T`, calls on a name,
//! record and enum-variant literals, `Some`/`Ok`/`Err`, tuples, arrays, `if`/`else`,
//! `if let P = e`, `match` (or-patterns, tuple/variant/literal patterns; an arm
//! body may be an assignment, `break` or `continue`, :2002-2047), closures
//! `|a: T, b| e` and `|a: T| -> R { .. }` (:3662-3665), blocks, interpolated
//! strings. Traps: `&mut` borrows only before an identifier, `[` or `(` (:537);
//! `IDENT {` is always a record literal (:3737-3746), so a record literal needs a
//! field, and the body after an `if`/`while`/`for` head may be empty (or
//! comment-only) only when the head's last operand ends in a literal, `)`, `]`,
//! `?`, `.0` or the `}` of an `if`/`match` (a `match` body always has an arm);
//! `A::B {` followed by an identifier is always a variant literal (:3700-3703),
//! so a head never ends in a bare `A::B` path and a `{ }` block is never a
//! statement or a first operand (it is a `let`/arm value, a paren element, or a
//! right operand). `if`/`match` (and a closure) are whole expressions where
//! `parse_expr` starts (statement, `let` value, arm body, call argument, array
//! element, paren group: :1985-1986 returns there), and plain operands where
//! `parse_logical`/`parse_unary` reach `parse_primary_inner` (:3491-3492): every
//! right operand, `-`/`!`/`&` operands, and every operand of an `if`/`while`/
//! `for`/`match` head or a closure body; they take no postfix or `as` here.
//! `else` is followed only by `if` or a block (:2633); a closure body takes
//! everything after it (:3637-3680); a typed `let`/`ref` type never ends in `>`
//! touching `=` (`>=` lexes as one token); a closure parameter type never ends in
//! `>>`, and `>>` never closes two generic lists before `,` (:565-589); `x as T`
//! is never followed by `<` (:3212-3230).
//!
//! # Excluded constructs (parser accepts them; the grammar does not)
//!
//! - Attributes `@[...]` / `#[...]`: the card forbids capability attributes.
//! - `mod`, `use`, `pub`: the card says there are no imports (one file).
//! - `trait`, `impl`, `dyn`, `self`, method calls `x.m()`: never taught; with no
//!   `impl` a method call is always an error (E0403).
//! - Generics `<T>` on items and effect rows `| {IO}`: the card shows none.
//! - Refinements `where`, union types `A | B`: not taught.
//! - Agents/concurrency/meta: `spawn`, `select`, `chan<T>`, `comptime`, `asm`,
//!   handlers, `goal`, `for!`, `surface`/`substrate` markers, `own` bindings,
//!   uncertainty literals, `ai_extract::<T>` turbofish, the call `tier:` argument.
//! - Paren lambdas `(a) => e` and `|| e` closures: the card teaches `|a: T| e`.
//! - Match guards `pat if c =>`: not taught, and `if (c) =>` parses as a paren
//!   lambda (`is_paren_lambda`, :617-640).
//! - Bitwise `| ^ & ~ << >>`: not taught; they collide with closures and borrows.
//! - `while let`, `for (a, b) in`, and a closure body after `-> R` that is not a
//!   block, or a return type split across lines: not taught.
//! - Decimal `1.50d`, octal, binary, float exponents, raw `r"..."` strings: not
//!   taught.
//! - Top-level `let`: the card's items are `fn` and `type`.
//! - Calls on anything but a name (`f(x)(y)`), record literals, blocks, closures
//!   and `if`/`match` inside interpolation slots, and empty record literals `P {}`.
//! - Empty or comment-only `if`/`while`/`for` bodies after a head ending in an
//!   identifier, a path, a field `.f` or a cast (the X3 trap makes the first two
//!   unsound), bare `{ }` blocks as statements, `if`/`match` followed by an
//!   operator where `parse_expr` starts, and string literals at a slot's start.
//! - Block comments (see above).

/// The served grammar text (`axon grammar` prints it verbatim).
pub const GRAMMAR: &str = include_str!("../grammar/axon.gbnf");

/// Hard cap on the served grammar size, in bytes (CERE `MAX_GRAMMAR_BYTES`).
pub const MAX_GRAMMAR_BYTES: usize = 16_384;

/// `Err` with the measured size when `g` exceeds [`MAX_GRAMMAR_BYTES`].
pub fn check_grammar_size(g: &str) -> Result<(), String> {
    if g.len() > MAX_GRAMMAR_BYTES {
        return Err(format!(
            "ATTACK: grammar over MAX_GRAMMAR_BYTES ({} > {} bytes)",
            g.len(),
            MAX_GRAMMAR_BYTES
        ));
    }
    Ok(())
}
