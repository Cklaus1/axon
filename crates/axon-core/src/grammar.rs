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
//! - Same-line space is `[ \t\r]` or a single-line block comment (`s`); `sp`
//!   (after keywords) is blanks only. A line break is `\n`, a `// ...\n`
//!   comment, or a block comment containing a newline (it counts as a line
//!   break, `lexer.rs:30-36`) (`nl`); `w` is any mix. Block comments do not nest
//!   and `*` consumes the next character, so `**/` does not close and `/***/` is
//!   an error (`token.rs:634-655`): `"/*" ([^*] | "*" [^/])* "*/"`. Interpolation
//!   slots use their own blank-only space `z` (a comment there would hide braces
//!   from the slot scanner).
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
//!   arms are separated by `,`, a line break or same-line space. An arm after
//!   same-line space does not start with `(` or `-` (it would continue the
//!   previous body). After a line break it may, but only in a `match` that sits
//!   at depth 0 (`fm0`: statement, `let` value, arm body of an `fm0`,
//!   :2573-2617); a `match` inside parens, a record-literal field or an operand
//!   (`fm`) keeps the restriction because its arm list is at depth > 0 there.
//! - After every binary operator the whitespace is empty or starts with a blank
//!   or newline, so `/` is never followed by `/` or `/*` (a comment); binary `&`
//!   is always followed by whitespace (`&&` lexes as one token).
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
//!   Floats `[0-9]+ ("." [0-9]+ exp? | exp)` with `exp = [eE] [+-]? [0-9]+`, no
//!   `_` (`1e18`, `2.5e-3`, `1E9`; the float scan, `token.rs:714-727`; `1e` and
//!   `1.e5` lex as an integer followed by a name or field). Literals take no
//!   postfix operators (`1_0.5` is a lex error, `token.rs:733-752`), only `as T`.
//! - Strings: `\` takes any next character except a newline, `{` or `}`
//!   (`escape_len`, `token.rs:565-570`; `\{` would hide a slot from the lexer but
//!   not from `parse_fmt_str_raw`, which reads the unescaped value). `{{` is a
//!   literal brace, a lone `}` is literal text, `{ expr }` is an interpolation
//!   slot (`token.rs:303-310`). A slot holds a same-line, brace-free expression;
//!   a string inside it is only a whole call argument or array element (after
//!   `(`, `[` or `,`), never the slot's first token, and holds no `{`, `}` or
//!   raw newline. Either nested (`"a"`, `token.rs:430-441`, `opens_operand`;
//!   any escape) or with escaped quotes (`\"a\"`): the outer string is
//!   unescaped first (`lex_str`) and the slot is re-lexed from that value
//!   (:190-196), so the body takes `\n`, `\t`, `\r` (raw control characters in
//!   the inner string) and `\\` followed by a plain character, `\\` or `\"`
//!   (one inner escape); `\\` before `\n` (an inner `\` + newline) and a lone
//!   `\\` before the closing `\"` are lex errors.
//! - Precedence (:2859-3060): `||` < `&&` < `|` < `^` < `&` < comparison < `<<`
//!   `>>` < `+ -` < `* / %`. All but comparison are left-associative, so the
//!   grammar flattens them into one chain per level group; comparison is
//!   non-associative (:3009-3012): one per operand of `|| && | ^ &`.
//!
//! # Subset (card-taught) and parser traps encoded
//!
//! Items `fn` (optional generic parameters `<T, U>`, no bounds, :1387; no effect
//! row), `type` record `{ f: T }` (field commas optional) and sum `A { .. } | B`
//! (the variants may start on the next line, a `|` may end or start a line; no
//! leading `|`), `enum` (unit and named-field variants).
//! Statements `let` (`let mut` accepted, typed, tuple destructure), `ref`,
//! assignment to `x`, `x.f`, `x.0`, `x[i]` chains, `return` (value or block),
//! `break`, `continue`, `while`, `for x in a..b` / `a..=b` / collection, `for
//! (a, b, ..) in` collection (:2106-2140; not over a range, not one name).
//! Expressions: `|| && | ^ & == != < > <= >= << >> + - * / %`, unary
//! `- ! & &mut`, postfix `? .f .0 [i] as T`, calls on a name, record and
//! enum-variant literals, `Some`/`Ok`/`Err`, tuples, arrays, `if`/`else`,
//! `if let P = e`, `match` (or-patterns, tuple/variant/literal patterns; an arm
//! body may be an assignment, `break` or `continue`, :2002-2047), closures
//! `|a: T, b| e` and `|a: T| -> R { .. }` (:3662-3665), blocks, interpolated
//! strings. Traps: `&mut` borrows only before an identifier, `[` or `(` (:537);
//! `IDENT {` is always a record literal (:3737-3746), so a record literal needs a
//! field, and the body after an `if`/`while`/`for` head may be empty (or
//! comment-only) only when the head's last operand ends in a literal, `)`, `]`,
//! `?`, a field `.f` or `.0`, a cast `as T`, or the `}` of an `if`/`match` (a
//! `match` body always has an arm; after `.f` and `as T` the parser never
//! looks for a record literal).
//! `A::B {` followed by an identifier is always a variant literal (:3700-3703),
//! so after a head ending in a bare `A::B` path the body is empty, comment-only,
//! or starts with a keyword statement (`let`, `return`, `break`, `continue`,
//! `while`, `for`, `if`, `match`) or an expression whose first token is not an
//! identifier (literal, `None`, `Some(`/`Ok(`/`Err(`, `(`, `[`, `-`, `!`), as in
//! `if p.0 == K::A { "a" } else { "b" }`; a `{ }` block is never a statement or
//! a first operand (it is a `let`/`return`/arm value, a paren element, or a
//! right operand). `if`/`match` (and a closure) are whole expressions where
//! `parse_expr` starts (statement, `let` value, arm body, call argument, array
//! element, paren group: :1985-1986 returns there), and plain operands where
//! `parse_logical`/`parse_unary` reach `parse_primary_inner` (:3491-3492): every
//! right operand, `-`/`!`/`&` operands, and every operand of an `if`/`while`/
//! `for`/`match` head or a closure body; they take no postfix or `as` here.
//! `else` is followed only by `if` or a block (:2633); a closure body takes
//! everything after it (:3637-3680); a closure parameter type never ends in
//! `>>`; `x as T` is never followed by `<` (:3212-3230).
//! Generic closings: a run of `>` lexes as `>>` pairs from the left (`Shr`,
//! split by `expect_gt`, :555-589), so a type ending in an odd run (`ox`) ends
//! in a real `>` and never touches `=` (`>=` is one token), and one ending in
//! an even run (`ee`) may (`>>` then `=`). A named generic `G<..>` whose
//! closing `>` is the second half of a `>>` peeks past it for a `,` and eats
//! it (:1594-1605): such a type never precedes `,` except where a comma is
//! optional (record and variant fields, a trailing comma after the last fn
//! parameter). `tS` (before `,`) excludes it; `tA` (let/ref annotation, return
//! type, last parameter, fields) allows it, e.g.
//! `let d: Dict<Option<str>>= mk()` and `fn f(d: Dict<Option<i64>>) -> i64`,
//! but not `Result<Dict<Option<i64>>, str>` or `Dict<Dict<Option<i64>>>=`.
//! Interpolation slots additionally hold a whole `if c { v } else { v }` chain.
//! A branch is any slot expression or nested string when the head's last
//! operand is a name, a call, a postfix chain, a literal or a nested string
//! (`{ to_str(n) }` is a block: a record literal needs `IDENT :` or `}` after
//! `{`, :3739-3747); after a head ending in a bare path `K::A` or a cast, the
//! first branch is a literal (`K::A { n }` is an enum-variant literal,
//! `reject/slot_if_path_head_ident_branch.ax`). Closures `|x: T| e` are call
//! arguments there; nested strings take any escape but a newline or a brace.
//!
//! # Excluded constructs (parser accepts them; the grammar does not)
//!
//! - Attributes `@[...]` / `#[...]`: the card forbids capability attributes.
//! - `mod`, `use`, `pub`: the card says there are no imports (one file).
//! - `trait`, `impl`, `dyn`, `self`, method calls `x.m()`: never taught; with no
//!   `impl` a method call is always an error (E0403: `s.len()`, fixture
//!   `reject/method_call.ax`).
//! - Generic bounds `<T: Eq>`, empty `<>`, generic `type`s, turbofish calls and
//!   effect rows `| {IO}`: the card shows none.
//! - Refinements `where`, union types `A | B`: not taught.
//! - Agents/concurrency/meta: `spawn`, `select`, `chan<T>`, `comptime`, `asm`,
//!   handlers, `goal`, `for!`, `surface`/`substrate` markers, `own` bindings,
//!   uncertainty literals, `ai_extract::<T>` turbofish, the call `tier:` argument.
//! - Paren lambdas `(a) => e` and `|| e` closures: the card teaches `|a: T| e`.
//!   A `||` that starts a line at depth 0 is such a closure, i.e. a NEW statement
//!   (:2863, :3627): `let ok = a == 0\n    || a == 5` parses, but `ok` is
//!   `false` for `a = 5` because `|| a == 5` is a discarded closure statement
//!   (`reject/line_led_or_continuation.ax`), so the grammar keeps `||` at the
//!   end of the line instead.
//! - A `let` value that is only a comment: `let p = /* c */` followed on a later
//!   line by `let q = 2` parses as `let p = let q = 2` (a nested `let`, so
//!   `p = ()`; `reject/let_value_comment_then_let.ax`). A `let` value is an
//!   expression or block, never a statement.
//! - Interpolated strings as match patterns: `Err("bad {to_str(x + 1)}") =>`
//!   parses but is compared as the literal text, so it never matches `"bad 1"`
//!   (`reject/interpolated_string_pattern.ax`); pattern strings take no `{`
//!   except `{{`.
//! - Match guards `pat if c =>`: not taught, and `if (c) =>` parses as a paren
//!   lambda (`is_paren_lambda`, :617-640).
//! - Unary `~`, and binary `&` without following whitespace.
//! - `while let`, nested tuple patterns in `for`, and a closure body after
//!   `-> R` that is not a block, or a return type split across lines: not taught.
//! - Decimal `1.50d`, octal, binary, raw `r"..."` strings: not taught.
//! - Top-level `let` (a program without `fn main`, `reject/top_level_let.ax`):
//!   `axon check` passes but `axon run` fails, and the card's items are `fn` and
//!   `type`.
//! - Calls on anything but a name (`f(x)(y)`), record literals, blocks, `match`
//!   inside interpolation slots, `if` there other than as the whole slot (a
//!   head ending in a path or cast takes a literal first branch), and empty
//!   record literals `P {}`.
//! - Empty or comment-only `if`/`while`/`for` bodies after a head ending in an
//!   identifier (the X3 trap makes it unsound: `if n == n {}` is E0000),
//!   bare `{ }` blocks as statements, `if`/`match` followed by an operator where
//!   `parse_expr` starts, string literals at a slot's start, and comments inside
//!   slots.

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
