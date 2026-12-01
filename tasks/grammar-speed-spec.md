# grammar-speed - spec (GS-0..GS-4): a faster LV-1 grammar so LV-4 can run

**Status: AUTHORIZED 2026-11-30 for GS-0 and GS-1 only (human, §7 NHG-6); GS-2..GS-4 are NOT authorized.**
DRAFT after Step 1 review otherwise. Drafted 2026-11-30. Step 1 review 2026-11-30:
`AuditGS` (conformance, GSA-1..GSA-10) and `DevloopGS` (dev-loop/cost, GSD-1..GSD-10). Every change is marked inline
as `[REVISED: GSA-n/GSD-n ...]`.

**Step 1 review (2026-11-30):** 20 findings. 18 accepted, 2 accepted in part; the rejected parts and their reasons are
below. Each finding was re-checked against its cited lines, a re-run scan or the re-measurement in §0.3b before it was
applied.

| finding | severity | disposition |
|---|---|---|
| GSA-1 | blocker | Accepted in part. Accepted: inlining keeps each site's exact language (unary `&` not followed by `&`, binary `&` followed by a blank or newline, newline-free and comment-free slots); §0.3 is marked as measured on a wider toy, and the corrected skeleton is re-measured (§0.3b). Rejected: "the bracket/argument class carries no newline". A `(`/`[` raises `paren_depth` (`grammar.rs:20-22`), `preceded_by_newline` is false at depth > 0 (`parser.rs:520-525`), and today's paren context already allows newlines there and passes `t3_soundness` (`axon.gbnf:72-75`, `grammar.rs:31-35`). The depth > 0 hazard is the opposite one (a newline is not a break inside parens: `reject/neg_arm_newline_in_call.ax`), handled by `fm0` (GS-2 item 7) |
| GSA-2 | blocker | Accepted: `id`/`tn` stay named; only the trie tail is inlined (GS-2 item 4, GS-2 fail-first 3, M5381) |
| GSA-3 | blocker | Accepted: comments also right after `{` and before `}` (GS-2 item 3). The fixture is `r2_empty_bodies.ax`, not `r3_` |
| GSA-4 | blocker | Accepted: `asi/llm_cache.ax:45, 47-49` verified; `//` comments in bracket separators are kept, priced at ~0 (§0.3b C5), so no file leaves the GS-0 set |
| GSA-5 | major | Accepted: re-counted, 11 in-subset files; literal spacing is not admissible (GS-1 whitespace rule) |
| GSA-6 | major | Accepted: kill thresholds = GS-2's gate |
| GSA-7 | major | Accepted, with a reconciliation: LV-1's counts are DISTINCT sources (3,798 / 3,477, re-counted); staging moves to GS-0 |
| GSA-8 | minor | Accepted (T3b/T3c split by `id`/`tn`) |
| GSA-9 | minor | Accepted (two baseline invocations; same as GSD-6) |
| GSA-10 | minor | Accepted (132 excluded; 94 reject fixtures after GS-2; `dump_samples` invocation; 12 g01 rows, M5384 redefined) |
| GSD-1 | blocker | Accepted: GS-4 is three calls and fits C and F |
| GSD-2 | major | Accepted: GS-4 only between CERE runs |
| GSD-3 | major | Accepted in part. Accepted: pooled p99 over all repeats and a fixed program set. Rejected: STOP only when mean AND p99 fail. GS-2 gates on mean, p99 and max separately, so an AND would pass a skeleton that GS-2 must refuse; pooling ≥ 1,600 samples is the noise fix |
| GSD-4 | major | Accepted: the wall model has a per-call C and the measured cand mean t̄ |
| GSD-5 | minor | Accepted (base-token tail check before LV-4, GS-3 item 6) |
| GSD-6 | minor | Accepted (same as GSA-9) |
| GSD-7 | minor | Accepted (5.72 s measured; GS-3 ~2 h) |
| GSD-8 | minor | Accepted (load sampled per repeat; §0.3b saw 18 -> 70 within 2 min) |
| GSD-9 | minor | Accepted; the scan is done (§0.5): 0 / 0 private programs use either form, so the line-led drop stays |
| GSD-10 | minor | Accepted: NHG-3, NHG-4, NHG-5 are decided in spec |

**Source:** human decision 2026-11-30 after the LV-4 attempt (`PREREG-ae.md` "LV-4 attempt (recorded 2026-11-30)",
`tasks/opportunities.md` O-LV-05): "spec a grammar redesign (DRAFT + Step 1 review): one expression ladder, simpler
line/paren rules; sound, may accept fewer examples; target < 20 ms/token; LV-4 reruns after it lands".

**Base commit:** `main` = `17169da1` (drafting time). Grammar `crates/axon-core/grammar/axon.gbnf`: 138 lines, 10,412
bytes, sha256 `f56ecf29e79a3131` (`CHANGELOG.md:93`, `PREREG-ae.md:278`). Card 4 (`card-versions.txt` line 4,
`b17f46c270de5568`). Served xgrammar 0.2.1 (printed by the pilot container, §6).

**Out of scope:**
- Any language, parser, checker or card change. The grammar stays an under-approximation of `parser.rs`
  (`grammar.rs:4-8`); a grammar the parser refuses is a grammar bug.
- Any CERE or xgrammar change. It appears only as a needs-human alternative (NHG-1).
- `ae.py`, the http driver and the `ebnf` lever: unchanged; they serve whatever `axon grammar` prints (LV-2).
- Raising `TIMEOUT_S` (`drivers/http-program.py:69`): needs-human NHG-1.

## 0. Evidence

### 0.1 Why LV-4 stopped (recorded)

- Run `20261130-080006-gl-ebnf`: every cand call, 53/53, hit the driver's 170 s timeout (`TIMEOUT_S = 170`,
  `drivers/http-program.py:69`, "under genviab's AXON_INTENT_TIMEOUT_MS (180 s)"); base calls finished with mean 1,706
  output tokens (`PREREG-ae.md:311-314`).
- Live single calls (`PREREG-ae.md:315-318`): no grammar, 1,318 tokens in 3.6 s (2.7 ms/token). Grammar: `max_tokens`
  100 in 27.7 s (277 ms/token), 300 in 110.5 s (368 ms/token), 51 tokens in 38.5 s and 40.3 s (a repeat call is not
  faster). A tiny grammar on live CERE: 228 tokens in 0.94 s (O-LV-05).

### 0.2 Offline measurements before this draft (O-LV-05; host load 11-23, noisy)

Harness: the served image `lovedheart/qwen38-flash-next@sha256:6af86bea...a8c69`, `--entrypoint /opt/sglang/bin/python3`,
`--network none`, tokenizer `/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4` mounted at `/m`; per-token time of
`GrammarMatcher.fill_next_token_bitmask` (`/var/tmp/r51-tmp/gbnf-prof/hot.py`, scratch).

| measurement | result |
|---|---|
| `axon.gbnf` on `examples/traits_demo.ax` (912 tokens) | mean 220 ms, p50 13, p90 753, max 1.5 s |
| where the cost falls | statement and expression starts: after indentation (17%), `{\n`, `}`, `=>`, `=` |
| toy string loop `(A \| [^"{])*` | 64 ms/token |
| same loop chunked `[^"{]+` | 0.1 ms/token |
| toy `"=" w ex`, `w ::= [ \t\n]*` | ~60 ms at the expression start |
| same, `w` inlined | max still 72 ms |
| same, literal `" "` instead of `w` | max 9.4 ms |
| full inline + chunk rewrite (`fast.py`) | 46 KB (over the 16,384 cap, `grammar.rs:197`), compile 17 s, traits_demo mean 243 ms (no gain) |
| flat ladder `un (s bop wa un)*` on `interpolation.ax` | p50 455 -> 185 ms, unsound (§0.4) |

### 0.3 GS-1 pilot run for this draft (2026-11-30, 3 containers, load 5.4-8.5, `--cpus 2`), on a toy WIDER than the current grammar

Scratch: `/var/tmp/r51-tmp/gspec/` (`toys.py` `c7887f2d4d606d1b`, `toys3.py` `b38460f69eba701d`, `toys4.py`
`e7cc7601ff320f2e`; logs `run2.log`..`run4.log`). Programs: `p.ax` (55 lines, 544 tokens, `b147756023238d1f`; records,
sum types, `match`, `while`, `for`, `if`/`else`, interpolation, calls, arrays; `axon run` rc 0) and `p2.ax` (`p.ax` plus 6
`//` comments: 3 whole-line, 3 at line end; 574 tokens, `8d5d0076b0ef884f`; `axon check` rc 0 with one W0007 warning).
Toy grammar `SK` (`toys.py:24-51`) is a small statement/expression grammar that covers `p.ax`; it is NOT the language and
NOT proven sound. It varies one construct at a time. ms per token, `fill_next_token_bitmask` only:

| # | variant (on `p.ax` unless noted) | bytes | compile s | mean | p50 | p99 | max |
|---|---|---|---|---|---|---|---|
| a | `SK`: whitespace as named rules (`S1 ::= [ \t]*` ...), 3-level ladder L3, plain identifier | 1,895 | 0.27 | 38.1 | 8.3 | 172 | 365 |
| b | a, whitespace classes inlined at every use | 2,584 | 2.6 | 4.6 / 4.8 (2 runs) | 5.0 | 9.8 / 12.2 | 130 |
| c | a, literal single space (canonical format) | 1,989 | 0.93 | 1.15 | 0.62 | 4.95 | 44 |
| d | a, lookahead `(= [^a-zA-Z0-9_])` on identifiers | 1,931 | 0.25 | 38.3 | 8.3 | 172 | 360 |
| e | a, flat L1 `un (S1 (lo\|cg\|ao) A un)*` (unsound) | 1,859 | 0.19 | 28.6 | 6.1 | 131 | 162 |
| f | a, 9-level ladder L9 (one rule per parser layer) | 2,062 | 0.61 | 134 (capped 449/544) | 7.4 | 837 | 983 |
| g | b, L9 | 2,841 | 8.5 | 8.3 | 3.1 | 18.7 | 401 |
| h | a, a second (paren-context) ladder copy | 1,970 | 0.26 | 38.1 | 8.3 | 173 | 367 |
| i | a, newline-led `.` and `else` | 1,895 | 0.29 | 39.1 | 8.6 | 174 | 374 |
| j | a, the current cast-before-`<` split (`axon.gbnf:53,65`) | 2,011 | 0.30 | 55.9 | 10.7 | 370 | 424 |
| k | a, the current keyword trie for identifiers (`axon.gbnf:133-138`) | 5,346 | 0.67 | 52.9 | 10.4 | 269 | 409 |
| l | a, the current comment-carrying whitespace (`axon.gbnf:3-9`) | 1,998 | 0.21 | 69.4 | 12.6 | 216 | 412 |
| m | "proposal": trie + split + comments, one copy, rules | 5,566 | 0.47 | 165 (capped 364/544) | 26 | 641 | 713 |
| n | m, literal whitespace | 5,564 | 2.0 | 6.9 | 0.99 | 106 | 126 |
| o | m, inline whitespace, NO comments | 6,188 | 5.1 | 16.5 / 16.6 (2 runs) | 6.8 | 213 / 216 | 423 |
| p | o, line comments in every newline-carrying slot (after operators, inside parens, line ends) | 7,287 | 3.9 | 92.0 | 11.7 | 449 | 826 |
| q | p, plain identifier | 3,836 | 3.2 | 48.1 | 8.7 | 216 | 226 |
| r | o, comments only in the line separator `N`: at line end (N1) | 6,293 | 5.1 | 18.4 | 7.0 | 234 | 453 |
| s | o, `N` with line-end and whole-line comments (N2) | 6,489 | 5.1 | 18.3 | 7.0 | 233 | 438 |
| t | o, `N` with whole-line comments only (N3) | 6,384 | 4.9 | 16.6 | 6.9 | 215 | 419 |
| u | s on `p2.ax` | 6,489 | 5.1 | 18.2 | 6.1 | 237 | 447 |
| v | u, cast guard by lookahead `cst ::= K "as" K tn (= [ \t]* [^< \t])` instead of the split | 6,365 | 6.3 | 15.5 | 6.1 | 222 | 423 |
| w | o, lookahead cast guard (on `p.ax`) | 6,064 | 4.1 | 11.2 | 6.5 | 112 | 372 |
| x | v, plain identifier (unsound: admits keywords) | 2,914 | 3.1 | 5.1 | 4.7 | 11.6 | 157 |
| y | o, plain identifier | 2,737 | 3.3 | 5.4 | 5.2 | 11.6 | 161 |
| z1 | current `axon.gbnf` on `p.ax` | 10,412 | 0.89 | 310 (capped 483/544) | 110 | 1,089 | 1,131 |
| z2 | current, block comments removed, whitespace inlined | 18,439 | 16.2 | 232 (capped 324/544) | 32 | 683 | 979 |
| z3 | current on `traits_demo.ax` (first 646 of 912 tokens, capped) | 10,412 | 0.90 | 117 | 0.8 | 705 | 1,146 |

"capped": the variant stopped at 60 s of matcher wall; its statistics cover the prefix. The heaviest contexts (share of
total mask time) were the indentation run `'   '` and `' {\n'` for rule whitespace (a, h-l), and the keyword tokens
`let`, `return` (`'urn'`), ` if`, `match` (`'tch'`) for the trie variants (o-w: `let` 18-24%).

`[REVISED: GSA-1]` Every row of this table was measured on a toy that accepts MORE than `axon.gbnf` at three sites, so
its numbers price a wider grammar: (1) interpolation slots used the expression ladder, so `{1 +\n 2}` was accepted
(`toys.py:51`; today's slots use the blank-only `z`, `axon.gbnf:111-117`); (2) unary `&` took any operand, so `&&a`
(one `&&` token, refused by the parser, `reject/double_borrow.ax`) was accepted (`toys.py:41`); (3) binary `&` needed
nothing after it (`toys.py:38`; today `"&" [ \t\r\n]`, `axon.gbnf:76`). `[REVISED: GSA-8]` "plain identifier" (rows x, y,
q) drops the trie for type names `tn` too (`toys.py:64`). §0.3b re-measures the corrected skeleton.

**What the pilot shows** (toy only; one run each unless noted; the full language will cost more `[INFERENCE]`):
1. Whitespace as named rules is the largest single cost: 38 ms -> 4.6-4.8 ms mean when the same classes are inlined (a vs
   b), 1.15 ms with literal single spaces (c). Inlining raises compile time (0.27 -> 2.6 s).
2. Comments in every newline-carrying slot cost 5x (o 16.5 -> p 92.0; y 5.4 -> q 48.1). Comments only in the line
   separator cost +11% (o -> s), on a program with comments too (u).
3. The keyword trie is the remaining blocker: with inline whitespace it takes the mean from 5.4 to 16.5 ms and p99 from
   12 to 213 ms (y vs o), at keyword tokens. The trie's tail `t ::= c*`, `c ::= [a-zA-Z0-9_]` (`axon.gbnf:137-138`) is a
   named-rule loop, the shape finding 1 says is slow. `[REVISED: GSA-1]` Measured since on the corrected toy: inlining the
   tail (T3a, same language) takes the mean from 15.7 to ~5.9 ms and p99 from 223 to 21 ms (§0.3b C3 vs C4).
4. Ladder depth costs little once whitespace is inlined: L3 4.6 ms, L9 8.3 ms (b vs g). A second ladder copy (h) and
   newline-led `.`/`else` (i) cost nothing measurable here. One ladder is still needed for SIZE: inlining the current
   grammar's whitespace without block comments gives 18,439 bytes (z2), over the 16,384 cap, and does not help (232 ms).
5. The cast split costs +47% under named rules (j); the lookahead guard is cheaper than the split (o 16.5 -> w 11.2;
   u 18.2 -> v 15.5). `[REVISED: GSA-1]` Verified since: xgrammar 0.2.1 does NOT enforce `(= ...)` (§0.3b probes), so
   the lookahead guard is unsound and v, w are not sound variants.
6. No sound variant met mean < 20 ms AND p99 < 100 ms. The best sound-by-construction toy (v: L3, trie, lookahead
   cast, line-end comments, inline whitespace) has mean 15.5, p99 222 ms. The unsound plain-identifier twin (x) has mean
   5.1, p99 11.6. `[REVISED: GSA-1]` Superseded by §0.3b: v is unsound (lookahead) and wider (three sites); the sound
   corrected skeleton C6 has mean 12.3, p99 31, max 394 ms.

### 0.3b `[REVISED: GSA-1, GSA-4, GSD-3]` Corrected skeleton, re-measured (2026-11-30 13:34, 1 container, load 18 -> 70)

`toys5.py` (`/var/tmp/r51-tmp/gspec/`, log `run5.log`) applies the three GSA-1 corrections to the toy: `un` lets `&`
take `mut`, a `-`/`!` operand or a postfix chain, never another `&`; `lo` has `"&" [ \t\n]`; slots hold a newline-free
3-level slot ladder with blank-only space, as `axon.gbnf:111-117`. Brackets keep `[ \t\n]*` (depth > 0, GSA-1 row
above). Two repeats per variant; p99 and max over the pooled tokens of both. ms per token, `fill_next_token_bitmask`:

| # | variant | program | bytes | compile s | mean (rep 1 / 2) | pooled p99 | max | load (1 min) |
|---|---|---|---|---|---|---|---|---|
| C3 | v corrected: trie, lookahead cast guard, N2 comments | p2 | 6,654 | 6.0 | 15.7 / 15.7 | 223 | 403 | 18 |
| C4 | C3, trie tail `t`/`c` inlined (T3a) | p2 | 8,735 | 5.4 | 6.5 / 5.3 | 20.9 | 319 | 27 |
| C5 | C4 + `//` comments after a bracket `,` (GSA-4) | p2 | 8,849 | 4.4 | 5.4 / 5.8 | 20.0 | 169 | 26 |
| C6 | C4 with the cast split instead of the lookahead (sound) | p2 | 8,859 | 8.0 | 12.2 / 12.4 | 30.7 | 394 | 39 |
| C1 | b corrected (plain identifier, no comments, split) | p | 3,026 | 6.7 | 10.5 / 9.9 | 23.0 | 319 | 50 |
| C2 | o corrected (trie, no comments, split) | p | 6,477 | 8.9 | 22.4 / 17.2 | 312 | 675 | 70 |

Probes (`xgrammar.testing._is_grammar_accept_string`, each inside a `fn main` body): C3 and C4 ACCEPT
`let b = a as i64 < 2`, so xgrammar 0.2.1 does not enforce the lookahead `(= [ \t]* [^< \t])`. Both reject `&&a`, a
newline inside a slot, `let match = 1`, `a < 1 < 2` and a `//` after an operator; both accept `a + 1` and `a & a`. C1
rejects the cast probe (split) and accepts `let match = 1` (plain identifier, unsound as expected).

Reading:
1. T3a is the decisive change: the same language, mean 15.7 -> ~5.9 ms, p99 223 -> 21 ms (C3 vs C4, loads 18 and 27).
2. The lookahead cast guard is a hint, not a constraint, so it is unsound. Only the split is sound; here it doubles the
   mean (C6 vs C4), at a higher load.
3. Bracket-comma comments cost nothing measurable (C5 vs C4).
4. The 1-minute load rose from 18 to 70 during the run (local XL grading), so C6, C1 and C2 are inflated by an unknown
   amount. C1 and C2 are not comparable with b and o.
5. The sound corrected skeleton C6 (no head-tail copy yet) meets the gate on the toy: mean 12.3, p99 31, max 394 ms.

### 0.4 What the parser accepts (for the ladder's soundness)

- Layers, loosest first (`parser.rs`): `parse_logical` `||` :2859, `parse_logical_and` :2884, `parse_bitwise_or` :2908,
  `parse_bitwise_xor` :2935, `parse_bitwise_and` :2959, `parse_comparison` :2991, `parse_shift` :3026,
  `parse_additive` :3051, `parse_multiplicative` :3077 (operands: `parse_postfix` :3104). All but comparison loop
  (left-associative).
- Comparison is non-associative: after one comparison, a second comparison operator is an error, "chained comparisons
  are not supported; use parentheses" (`parser.rs:3009-3014`), including through tighter operators (`a < b + c < d`: the
  right side is one `parse_shift`). Reject fixtures `chained_comparison.ax`, `chained_equality.ax` pin it.
- So a flat ladder `un (op un)*` is UNSOUND (it admits `a < b < c`). The minimal sound ladder is the 3-level one the
  grammar already uses (`grammar.rs:83-86`): `ex ::= cs (lo cs)*`, `cs ::= ar (cg ar)?`, `ar ::= un (ao un)*`, with `lo` =
  `|| && | ^ &`, `cg` = comparisons, `ao` = `<< >> + - * / %`. Precedence inside each group does not change acceptance
  (every group is left-associative and binary) `[INFERENCE from the layer code above]`.
- ASI: every layer breaks when the operator token is preceded by a newline outside parens (`preceded_by_newline`,
  `parser.rs:520-525`; checks at :2864, :2888, :2912, :2939, :2963, :2995, :3030, :3056, :3082). Nothing checks a
  newline after the operator, so "operator on its left operand's line, anything after it" is sound at every depth
  (`grammar.rs:27-36`).
- Cast: `as` takes one type atom, a named type only (`parser.rs:3212-3230`); `x as T <` is excluded (`grammar.rs:126`,
  fixture `cast_then_less.ax`).

### 0.5 Corpus facts (scratch scans, counts only)

- `EXAMPLES_IN_SUBSET` (`grammar_conformance.rs:1698`) has 50 files. `EXAMPLES_EXCLUDED` (:1754) has 132 of the 182 `.ax`
  files in `examples/` `[REVISED: GSA-10, was 119]`. Of the 50: whole-line `//` in 36, line-end `//` in 11, block
  comments in 0. A `//` comment inside an open `(`/`[` list: 1 file, 4 lines (`asi/llm_cache.ax:45, 47, 48, 49`)
  `[REVISED: GSA-4, was 0]`. A line ending in a binary operator in 0, a line starting with a binary operator in 0, `;`
  in 0, tabs in 0. `[REVISED: GSA-5]` Two or more inner spaces in code (strings blanked, comments cut): 11 files,
  `anthropic_stream`, `asi/kernel_orchestrator`, `asi/word_freq`, `calculator`, `error_handling`, `file_roundtrip`,
  `goals/brief-gate`, `http_sse`, `interactive/guess`, `trainloop_stream`, `traits_demo` (regex scan, §6).
- Private corpus (AG-4 `20261125-080201-ag-card2`, AG-5 `20261125-211816-ag-card4`, both arms, every round with
  `check_ok`; all rounds are 0..3): 3,978 and 3,572 round programs, of which 3,798 and 3,477 are DISTINCT texts, exactly
  LV-1's counts (`generation-levers-spec.md:396-397`) `[REVISED: GSA-7: reconciled. The frozen set is LV-1's: the
  distinct check_ok sources, both arms, fences stripped]`. Over round programs: whole-line `//` 870 / 773, line-end `//`
  212 / 192, block comment 4 / 4, a line ending in a binary operator 68 / 67, a `//` line right after such a line 1 / 0,
  tab 0 / 0, CR 0 / 0, mid-line `;` 233 / 278 (scan of the earlier session, same runs). Two or more inner spaces in code
  0 / 0 (re-counted over distinct texts with the GSA-5 regex). `[REVISED: GSD-9]` With the innermost delimiter `(`/`[`
  (a `{` resets, as `parse_block`), over distinct texts: a line starting with a binary operator after a line that does not
  end in `,`, `(`, `[` or an operator 0 / 0; a `//` comment 0 / 0. A count that ignored `{` gave 44 / 28 line-led
  operators, 21 / 15 whole-line and 11 / 16 line-end `//`: those lines sit in blocks inside parens, where ASI applies.
- Current grammar on the private corpus: AG-4 3,793/3,798, AG-5 3,475/3,477 (`generation-levers-spec.md:396-397`).
- Card 4's four ```` ```axon ```` blocks (`card.rs`, text from :25): block 0 has 5 whole-line and 3 line-end `//`
  comments. No block has a block comment, a `;` outside a comment, a line ending or starting with a binary operator, or
  two inner spaces outside comments. Block 0 lines 17-21 use several spaces to align their trailing `//`
  `[REVISED: GSA-5]`.

### 0.6 Budget arithmetic

- A call must finish in 170 s. `[REVISED: GSD-1, GSD-4]` Wall ≈ C + tokens × (2.7 ms decode + F × m), where m = offline
  mean mask ms, F = live/offline factor, C = a per-call fixed cost. The live points do not fit a line without C: 100
  tokens in 27.7 s and 300 in 110.5 s give a negative intercept and predict ~7 s for 51 tokens, but 38.5-40.3 s was
  observed (`PREREG-ae.md:316-318`). So C, or a nonlinearity, is ~17-33 s with today's grammar `[INFERENCE]`; GS-4
  measures it. F ≈ 1.3-1.7 from 277-368 ms live vs 220 ms offline `[INFERENCE: different texts and host load]`; use
  F = 1.7 until GS-4.
- At the mean length 1,706 tokens: m = 20 ms gives 1,706 × 36.7 ms ≈ 63 s + C. At C = 0 the longest call that fits is
  170 / 36.7 ms ≈ 4,600 tokens. The timeout alone allows m ≈ 57 ms at the mean length, so 20 ms leaves room for calls
  ~2.7× the mean.
- Wall is a sum, so the tail matters only through its share: a p99 of 250 ms adds at most 2.5 ms to the mean (1% of
  tokens), a p99 of 100 ms at most 1 ms. Gate: mean < 20 ms (human target) and p99 < 250 ms; p99 < 100 ms is a
  stretch target, not a gate. Decided in spec (was NHG-5) `[REVISED: GSD-10]`. Max < 1 s (no single token near a stall).
- `[REVISED: GSD-4]` LV-4's wall = 8.5-10 h + n_cand × (t̄ × F × m + C) / 2. Here n_cand ≈ 2,900-3,250 (half of the
  5,800-6,500 calls, `generation-levers-spec.md:328`), the divisor 2 is `--parallel 2` (`ae.py:1913`), and t̄ = mean cand
  output tokens. t̄ is unobserved: all 53 cand calls of the attempt timed out (`PREREG-ae.md:312`), and 1,706 is the BASE
  mean. With m = 20, t̄ = 1,706 and C = 0, the grammar adds +14-26 h, ~22-36 h in total; each 20 s of C adds ~8.5 h
  (3,075 × 20 s / 2) `[INFERENCE]`. m = 5: +3.4-6.5 h `[INFERENCE: assumes the two parallel requests' masks do not
  serialize]`. See NHG-2.
- `[REVISED: GSD-5]` At m = 20 ms the 170 s timeout still kills cand calls above ~4,600 output tokens (`max_tokens`
  default 8,192, `drivers/http-program.py:65`), and a repetition stall runs to that cap. Over 5% cand infra voids a run
  (`PREREG-ae.md:313-314`), so GS-3 item 6 checks the base tail before LV-4.

## 1. Priority tiers

| item | tier | what | cost |
|---|---|---|---|
| GS-0 | P0 | `scripts/grammar_cost.py`: pinned benchmark, per-token mask cost, noise control; private corpus staged | CPU, ~2 h baseline (two invocations) `[REVISED: GSA-9/GSD-6]` |
| GS-1 | P0 | construct pilot on toys before any redesign; kill rule | CPU, ≤ 8 containers × ≤ 10 min |
| GS-2 | P1 | the redesigned `axon.gbnf` (one ladder, comments at line and bracket separators, inline whitespace, trie tail inlined, chunked loops) | CPU |
| GS-3 | P1 | re-verify LV-1's contracts; g01; new sha in PREREG; LV-4 re-planned | CPU, gates ~2 h `[REVISED: GSD-7]` |
| GS-4 | P1 | three live timing calls on CERE after merge (C, F, grammar cache) `[REVISED: GSD-1]` | 3 calls, $0 |

GS-2 starts only if GS-1 passes its kill rule. GS-3 and GS-4 follow GS-2. LV-4 itself is not an item here; its rerun is
re-planned in GS-3 and appended to `PREREG-ae.md` before it starts.

## 2. Items

### GS-0 (P0) Cost harness `scripts/grammar_cost.py`

**Change:** a new script with the container discipline of `scripts/grammar_xcheck.py` (`:24-27` image pin, `:72-98` one
throwaway container, mounted read-only scratch dir, never `prod-cere-t4`, `cere-dev-g0` or a CERE port):

```
scripts/grammar_cost.py --grammar G [--repeat N] [--private] [--json OUT] [--force-load]
scripts/grammar_cost.py --selftest
```

- Container: `docker run --rm --cpus 2 --network none --name gcost-<pid> --entrypoint /opt/sglang/bin/python3`, the
  served image, the grammar dir at `/g:ro`, the tokenizer dir `/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4`
  at `/m:ro`. It kills only its own `--name` on timeout (never by image or filter: the XL-R2 attempt `092926` was voided by
  an image-filtered `docker kill`, `PREREG-ae.md:342-343`).
- Inside: `xgrammar.TokenizerInfo.from_huggingface` with the config's `vocab_size`, `GrammarCompiler(info,
  cache_enabled=False)`, compile time; per program: `tok.encode(text, add_special_tokens=False)`, then per token time
  `fill_next_token_bitmask` and `accept_token` (as `gbnf-prof/hot.py`). A rejected token stops that program and is reported
  as `REJECT@i` (public files: also the preceding 40 characters; private: index only).
- Output: per program and over all tokens: tokens, mean, p50, p90, p99, max (ms), per run and pooled over all repeats
  `[REVISED: GSD-3]`, total mask seconds; compile seconds; the top 10 preceding contexts by share of mask time (the
  decoded last 3 characters of the previous 2 tokens, public files only; private contributions are counted in the totals
  but never printed); xgrammar version; `os.getloadavg()` before each repeat and at the end; `nproc`; the benchmark-set
  sha. `--json` writes the same numbers.
- **Benchmark set (fixed):**
  - Public, 10 files, listed in the script with their sha256: `examples/traits_demo.ax` and `examples/interpolation.ax`
    (the O-LV-05 programs), plus the `EXAMPLES_IN_SUBSET` files at size ranks 1, 3, 5, 10, 15, 20, 25, 30 (bytes,
    descending, ties by path): `goals/brief-gate.ax` (4,262 B), `asi/llm_cache.ax` (3,046), `error_handling.ax` (2,467),
    `interactive/guess.ax` (1,600), `interactive/approval_agent.ax` (1,242), `parse_int.ax` (1,071),
    `uncertain_propagation.ax` (875), `jobs/summarize.ax` (545). 18,181 bytes, ~5,600 tokens `[INFERENCE: 3.2 bytes per
    token as traits_demo]`.
  - Private (`--private`), 5 programs from the frozen private corpus (below): AG-5 (`20261125-211816-ag-card4`) cand arm,
    round 0, sorted by the sha256 of their text, the first 5 whose token count is 1,000-2,500. The 5 shas live in a
    root-only file under `$AE_PRIVATE` (default `/root/axon-ae`, `ae.py:89`); the script prints only that file's sha.
  - `[REVISED: GSA-7]` Prerequisite: the integrator stages the frozen private corpus once, before the baseline. It is
    LV-1's definition: the DISTINCT fence-stripped sources of every round that passed `axon check`, both arms, AG-4 and
    AG-5 (3,798 / 3,477 texts, §0.5), in a root-only dir. GS-0 records the file counts and the digest of the sorted
    sha256 list in §6, and every later private number in this spec is quoted against them.
  - The redesign must accept all 15 (GS-2). Replacing a file needs a reason in §6, new shas, and a new baseline.
- **Noise control:** `--cpus 2`; `--repeat N` (default 3; report the median of the per-run means, the min-max spread and
  the pooled percentiles); load recorded; exit 3 before starting if the 1-minute load is above `nproc / 2` (16 on this
  host) unless `--force-load` (then the output says so). `[REVISED: GSD-8]` The load is also sampled before each repeat. A
  repeat whose sample is above `nproc / 2` is discarded and rerun, and acceptance numbers need 3 valid repeats (§0.3b saw
  the load go from 18 to 70 within 2 minutes). One harness container at a time (a `docker ps --filter name=gcost-` check
  at start, exit 3). The acceptance measurement for GS-2 runs with no locally graded run active (§3).
- **Baseline:** `[REVISED: GSA-9/GSD-6]` two invocations of the current grammar `f56ecf29` on the full set, `--repeat 1`
  each (it is ~10x over budget, so precision does not matter beyond the agreement check), recorded in §6 with their loads.

**Fail-first tests:** `--selftest` (runs the container) on a 3-rule toy grammar and 3 inline texts: one accepted text
reports its token count and all statistics keys; a text the toy grammar rejects reports `REJECT@i` with the right `i`; a
grammar that does not compile exits 2 with the compiler message. Written first, it fails before the measurement code
exists. A sha mismatch in the public list exits 2 naming the file.

**Acceptance:** `--selftest` passes; two baseline runs of the current grammar on the public set agree within 20% on the
mean `[INFERENCE: noise band to be confirmed by the two runs]`; the output never contains private text (a test feeds a
private file containing a marker string and asserts it is absent from stdout and the JSON).

**g01 rows:** none (Python harness; g01 covers Rust tests).

**Cost:** writing ~1-2 h agent time. `[REVISED: GSD-6]` Baseline: two invocations, ~52-70 min each (~13,600 tokens ×
0.20-0.31 s, §0.2-§0.3), so ~2 h CPU `[INFERENCE]`.

### GS-1 (P0) Construct pilot before any redesign

**Change:** toy grammars in a scratch dir (never committed; the GS-0 harness runs them with `--grammar` on the toy
programs plus `examples/traits_demo.ax` where the toy covers it). Each toy changes ONE construct from a fixed skeleton.
The pilot in §0.3 already measured T1, T2, T4, T5 (partly), T6 (partly), on a wider toy `[REVISED: GSA-1]`; §0.3b
re-measured T3a and T6 on the corrected toy. GS-1 reruns those under GS-0 on the corrected toy (pinned programs,
`--repeat 3`) and adds the missing ones, in this order:

| toy | question | measured so far |
|---|---|---|
| T3a | keyword trie with `t`/`c` inlined as `[a-zA-Z0-9_]*` (same language as `axon.gbnf:133-138`); `id`/`tn` stay named rules (GSA-2) | yes, §0.3b C3 -> C4: mean 15.7 -> ~5.9, p99 223 -> 21 `[REVISED: GSA-1]` |
| T3b | trie restricted to the keywords that start a statement or expression in the subset, others by a second smaller trie. `[REVISED: GSA-8]` States which rule carries which set: `id` sites (statement/expression heads, record fields, arms) vs `tn` sites (`axon.gbnf:19, 22, 26, 28, 59, 62, 83, 127`) | no; only if T3a misses under GS-0 |
| T3c | `[REVISED: GSA-8]` plain identifier for `id` only, `tn` keeps the trie (unsound floor for names); a separate variant drops `tn`'s trie too and is reported apart | y, x, C1 drop both |
| T1 | whitespace: named rule / inline class / literal at statement and expression starts | yes, a/b/c |
| T1b | the line separator `N` as a named rule vs inlined (size: `N` is ~70 bytes per use) | no |
| T2 | comments: none / line ends only (`N1`, `N2`, `N3`) / every newline slot | yes, o/r/s/t/p |
| T4 | ladder depth L1 (unsound) / L3 / L9 | yes, a/e/f, b/g |
| T5 | context copies: one ladder / + paren copy / + head-tail copy (`hd`/`he`/`hp`, `axon.gbnf:54-56`) / + slot copy (`sy`/`sz`/`su`, :115-117) | paren only, h; the slot copy is in §0.3b's toy but not varied |
| T6 | cast guard: none / split / lookahead; and whether xgrammar enforces the lookahead | cost yes (j, v, w, C6); enforcement yes: NOT enforced (§0.3b) `[REVISED]` |
| T7 | chunked loops (strings, comments) vs per-character alternation | O-LV-05: 64 -> 0.1 ms |

For T6 the enforcement check is an accept probe through `grammar_xcheck.py --expect-reject` (or GS-0's `REJECT@i`) on
`x as i64 < y`: if the lookahead grammar accepts it, the lookahead is a hint, not a constraint, and only the split is
sound. `[REVISED: §0.3b]` Done: the lookahead grammar accepts `a as i64 < 2`, so the guard is the split. Decided in spec.

**Kill rule** `[REVISED: GSA-6, GSD-3]`: build the sound skeleton = L3 + a keyword exclusion that refuses every keyword
(`token.rs:14-89`) and `mut`, with the trie tail inlined + the split cast guard (the lookahead is not enforced, §0.3b) +
the head-tail copy + the slot copy + the comment placement of GS-2 item 3 + inline whitespace classes that keep each
site's current language (GS-2 item 3). Programs: `p.ax`, `p2.ax`, and `examples/traits_demo.ax` if the skeleton accepts
it (else §6 records why). Statistics: the median of the 3 repeat means, and p99 and max over the pooled tokens of all 3
GS-0 repeats (≥ 1,600 samples). STOP if the mean is ≥ 20 ms, the pooled p99 is ≥ 250 ms, or the max is ≥ 1 s (the
thresholds equal GS-2's gate): record the table in §6 and go to NHG-1. No toy-to-full inflation factor is measured, so
none is assumed. If GS-1 measures one (the same toy with constructs added), a proportional tightening is recorded before
GS-2. (Was: STOP at mean ≥ 10 ms or p99 ≥ 250 ms; the draft's v at 15.5 / 222 ms would have stopped.)

**Provisional verdict (scratch harness, not GS-0):** PASS. The corrected sound skeleton without the head-tail copy
(§0.3b C6) has mean 12.3, pooled p99 31, max 394 ms at load 39. GS-1 confirms it under GS-0 with the head-tail copy.

**Whitespace rule** `[REVISED: GSA-5, GSD-10]` (decided in spec, was NHG-4): inline classes are the only admissible
form. Literal single-space formatting would refuse 11 of the 50 in-subset examples (39/50, below the 45 floor), so it is
not used.

**Fail-first tests:** each toy first runs on a program it must reject (a keyword as a name, `a < b < c`, `x as i64 <
y`, a line-led `+`, and `[REVISED: GSA-1]` `&&a` and a newline inside an interpolation slot) and must report
`REJECT@i`; a toy that accepts its probe is unsound and its numbers are void (§0.3b's probes are this check).

**Acceptance:** the T-table above filled under GS-0 (median of 3, spread, load), the kill-rule verdict, and the chosen
form per construct, in §6.

**g01 rows:** none (scratch grammars).

**Cost:** ≤ 8 containers × ≤ 10 min, `--cpus 2`, one at a time; no CERE.

### GS-2 (P1) The redesigned grammar

**Change** (`crates/axon-core/grammar/axon.gbnf`; commentary in the `grammar.rs` doc header :1-191; a rule list is the
starting proposal, GS-1's measurements decide each form):

1. **One expression ladder** `ex ::= cs (S lo A cs)*`, `cs ::= ar (S cg A ar)?` (or the cast-guarded form T6 picks),
   `ar ::= un (S ao A un)*`, used at every depth. Removed: the line-context family `ex`/`ef`/`ch`/`cx`/`ax` merges into it
   (`axon.gbnf:51-53,65-66`), `c1`/`a1`/`v1` (:68-70), and the paren-context copy `pe`/`ph`/`pc`/`pa` (:72-75). Kept only
   if GS-1 T5 prices them under budget: the head tail (`hd`/`he`/`hp`, :54-56; it carries the record-literal and `A::B {`
   traps, `grammar.rs:104-118`, so it cannot be dropped for soundness, only re-expressed as a tail of the one ladder) and
   the slot ladder (`sy`/`sz`/`su`, :115-117; alternative: slots hold one postfix chain, no binary operators).
2. **Simpler line/paren rules:** a binary operator always sits on its left operand's line, inside parens too (sound at
   every depth, §0.4); after it any blanks or newlines, no comments. Paren-context newline freedom before operators is
   dropped (0 in-subset examples use it, §0.5). `[REVISED: GSD-9]` 0 / 0 private programs use it either (§0.5); it
   would be kept only if a later private count exceeded 10 per run. `.`, `?`, `as` across a newline and `else` on a new
   line stay unless GS-1 prices them (pilot i: no cost).
3. **Whitespace** `[REVISED: GSA-1, GSA-3, GSA-4]`: inline character classes at every use. Inlining is notation only:
   each site keeps exactly the language of the `axon.gbnf` rule it replaces, minus the listed comment drops. The sites:
   - same line: `[ \t\r]*` (`s` without block comments);
   - keyword gap: `[ \t\r]+` (`sp`);
   - after a binary operator: `[ \t\r\n]*` (`wa` without comments; the text after an operator may not start with `//`
     or `/*`);
   - inside a bracket, after `(`/`[`, around `,` and before `)`/`]`: `[ \t\r\n]*` plus `//` comments (today's paren
     context `w`, `axon.gbnf:72-75`, without block comments; `asi/llm_cache.ax:45-49` needs the comments, priced at ~0
     in §0.3b C5);
   - interpolation slots: `[ \t\r]*` (`z`, `axon.gbnf:113`, newline-free and comment-free, `grammar.rs:18-19`);
   - the line separator `N`: blanks, an optional `// ...` comment, `\n`, then any mix of blank lines and whole-line
     comments.

   Binary `&` is followed by a blank or a newline (`axon.gbnf:76`; else `&&` lexes as one token), and unary `&` never
   takes a `&` operand (`axon.gbnf:79`, `reject/double_borrow.ax`). Named whitespace rules only where GS-1 T1b shows a
   named `N` is needed for size. Comments appear in `N` and in bracket separators, as whole-line and line-end `//`. `N`
   covers program start and end; between items, statements and block statements, and before the optional `return`;
   right after `{` and right before `}` of any block, today's `w` at `axon.gbnf:33, 35` (it carries the comment-only
   bodies of accept fixtures `r2_empty_bodies.ax` and `r3_comment_bodies.ax`); and between fields, variants and match
   arms. Block comments are dropped (4 + 4 private programs, 0 examples, 0 card uses).
4. **Identifiers** `[REVISED: GSA-2]`: `id` and `tn` stay NAMED rules whose alternatives spell the keyword exclusions
   explicitly (keywords and `mut` absent), so `t3_soundness`'s targeted-word substitution still finds them
   (`grammar_conformance.rs:808-809, 946-950, 2187-2190, 2266-2269`). Only the trie tail is inlined (`t`, `c`,
   `axon.gbnf:137-138`), as in T3a (§0.3b C4). Decided in spec.
5. **Chunked loops** in strings and comments (`[^"\\{\n]+`-style runs), as the current string rule partly does.
6. **Size** ≤ 16,384 bytes (`MAX_GRAMMAR_BYTES`, `grammar.rs:197`; `t4_size` :2273).
7. Everything else (types, generics `>>` rules, literals, `match` arm lists `fm`/`fm0` :100-101, closures, `if let`,
   `;`) keeps its current language unless GS-1/GS-0 shows it is the cost; each such change is listed in the exclusion doc.

**Soundness (kept, no relaxation):** `t3_soundness` (:2132; 2,000 samples, `SOUND_SAMPLES` :1591) passes. Every reject
fixture stays rejected (`t2_completeness` :2017-2025): 89 today, 94 after GS-2 `[REVISED: GSA-10]` (4 new: the three
`dropped_*` fixtures below and `slot_newline.ax`; 1 moved from `accept/`: `r3_block_comments.ax`). They include
`chained_comparison.ax`, `chained_equality.ax`, `cast_then_less.ax`, `and_line_start.ax`, `bitor_line_start.ax`,
`double_borrow.ax`, `keyword_as_ident.ax`, `neg_arm_newline_in_call.ax`. `grammar_xcheck.py --expect-reject
crates/axon-core/tests/grammar_fixtures/reject` gives 94/94. `[REVISED: §0.3b]` No lookahead `(= ...)` is used:
xgrammar 0.2.1 does not enforce it, and the test recognizer does not model it.

**Completeness (may shrink, floors):**
- Card blocks 4/4 (the card teaches nothing the proposal drops, §0.5; the card's prose snippets were not scanned,
  re-check in GS-2). No card change, `CARD_VERSION` stays 4.
- `EXAMPLES_IN_SUBSET` ≥ 45 of 50, and all 10 GS-0 public files among them. Each file that leaves moves to
  `EXAMPLES_EXCLUDED` with the construct as its reason; `examples_lists_are_complete` (:1931) enforces the move.
  `[REVISED: GSA-4]` Feasible: `asi/llm_cache.ax` keeps its bracket comments (item 3).
- Accept fixtures (33): each one the new grammar refuses moves to `reject/` with the construct added to the exclusion
  doc (`grammar.rs:147-191`), so widening later is a deliberate change. Expected: `r3_block_comments.ax` only;
  `r3_comment_bodies.ax` and `r2_empty_bodies.ax` stay accepted (line comments right after `{`, `[REVISED: GSA-3]`).
- **Private corpus: relaxed from LV-1's 100% target (`generation-levers-spec.md:204-207`, already 99.87% / 99.94% with
  documented exclusions, :396-397) to ≥ 99.0% per run** of the staged corpus `[REVISED: GSA-7]`. The denominator is the
  staged count (GS-0 prerequisite), with its digest in §6; with LV-1's 3,798 / 3,477 the floors are ≥ 3,761 and
  ≥ 3,443. Every rejection is classified by construct (counts only), and no class may stay unclassified. Why: chasing
  the last forms is what grew the comment-carrying whitespace and the context copies that §0.3 prices `[INFERENCE]`.
  Under constrained decoding a dropped form is not a failure but a forced rewrite, and every form the proposal drops
  (block comments, a comment after an operator, a line-led operator inside parens) has an accepted equivalent
  `[INFERENCE: true for the listed forms; GS-2 checks each new class]`. Expected extra loss from §0.5: ~5 programs per
  run (block comments 4, a comment after an operator-ended line 1, line-led operators in parens 0 `[REVISED: GSD-9]`),
  on top of today's 5 / 2, plus whatever T3/T5 choices cost. Decided in spec (was NHG-3) `[REVISED: GSD-10]`: the
  human's "may accept fewer examples" covers it, and the classification rule is the safety rail.
- `t5` strictness record (:2306) reported, not asserted, as today.

**Fail-first tests:** before editing the grammar, add to `grammar_conformance.rs`:
1. A reject fixture per new exclusion (`dropped_block_comment.ax`, `dropped_paren_line_led_op.ax`,
   `dropped_comment_after_operator.ax`). They fail with the current grammar, which accepts them.
2. `[REVISED: GSA-1]` Reject fixtures that pin the site languages the inlining must keep. They pass today and must
   still pass after the rewrite: `slot_newline.ax` (`println("v {1 +\n 2}")`; slots stay newline-free) plus the
   existing `double_borrow.ax` (`&&a`) and `block_comment_in_slot.ax`.
3. `[REVISED: GSA-2, §0.3b]` A `t4_size`-style assertion that the grammar has no named WHITESPACE rule: `s`, `w`, `n`,
   `wa`, `nl`, `bs`, `sp`, `z` and any rule that accepts only blanks, newlines or comments are absent. `id`/`tn` must
   remain named and word-substituted (`ident_rules` non-empty). The same assertion refuses `(=` in the grammar. It fails
   on the current file.
4. A cost assertion is NOT a cargo test (it needs the container): GS-0's run is the cost gate.

**Acceptance:** GS-0 on the full set (public + private, 3 valid repeats): mean < 20 ms, pooled p99 < 250 ms, max < 1 s,
compile < 10 s. Compile is a one-time cost per request if CERE does not cache it; GS-4 measures caching. Also: all 15
benchmark programs accepted; the floors above; `cargo test -p axon-core --no-default-features --test
grammar_conformance` passes. If three grammar rounds miss the cost gate, STOP and go to NHG-1 with the numbers.

**g01 rows:** in GS-3.

**Cost:** authoring with `grammar_xcheck.py` (seconds to a minute per corpus pass). GS-0: ~15-25 min per candidate
(13,600-18,100 tokens × 20 ms × 3, plus compile and tokenizer load) `[INFERENCE; REVISED: GSD cost table]`. Cargo
conformance: measured 5.72 s wall on the cold test binary (`generation-levers-spec.md:406-407`), ≤ 2 min with a rebuild
`[REVISED: GSD-7]`.

### GS-3 (P1) Re-verify LV-1's contracts on the new grammar

**Change / checks:**
1. Conformance: `t1` recognizer units, `t2_completeness` (:1988), `t3_soundness` (:2132), `t4_size` (:2273), `t5`,
   `examples_lists_are_complete` (:1931), `cli_axon_grammar_prints_grammar_and_sha256` (:2370). `t3`'s coverage slots
   (`generation-levers-spec.md:188-191`) that the new grammar cannot generate - "a newline before a binary operator
   inside parens" and "a block comment containing a `*`" - are removed with that reason; the rest stay asserted > 0.
2. xgrammar cross-check: `grammar_xcheck.py --grammar crates/axon-core/grammar/axon.gbnf` on card blocks, accept
   fixtures and `examples/` (counts), and `--expect-reject` on `reject/`. Also 200 soundness samples, dumped by the
   ignored test `[REVISED: GSA-10]`: `AXON_GRAMMAR_SAMPLES_DIR=<dir> AXON_GRAMMAR_SAMPLES_N=200 cargo test -p axon-core
   --no-default-features --test grammar_conformance -- --ignored dump_samples` (:2416). 0 disagreements with the
   Earley recognizer.
3. Private corpus: the corpus staged in GS-0 (prerequisite, `[REVISED: GSA-7]`), checked against the same digest with
   positional paths (`grammar_xcheck.py` has no `--private` flag, `:64-67`); counts and classes only.
4. g01 (`scripts/v022_g01_mutations.py:16327-16361`): M5300 (`main.rs` print), M5301 (recognizer `?`), M5304
   (`check_grammar_size`) unchanged and still killed. M5302 (`{{` escape, anchor `"{" ("{" | z`) re-anchored if the string
   rule's text changes. M5303 (`ax ::= un (s ao wa un)*`), M5309 (`a1 ::= v1 (s ao wa un)*`) and M5310 (`ef ::= cl | fm | ch
   (s lo wa cx)*`) lose their anchor text: M5303 moves to `ar` (same-line class before `ao` -> newline class), M5309 to the
   head tail's arithmetic chain, M5310 to the `lo` level of `ex`; all still `t3_soundness`.
5. New rows, block M5380-M5399, each one (crate, target, test) = (`axon-core`, `--no-default-features --test
   grammar_conformance`, ...):
   - M5380 comparison chaining: `cs`'s `(... cg ... ar)?` -> `*` -> `t3_soundness` (and `chained_comparison.ax`);
   - M5381 keyword exclusion removed (identifier rule -> `[a-zA-Z_] [a-zA-Z0-9_]*`) -> `t3_soundness` (targeted keyword
     identifiers, `generation-levers-spec.md:186-188`). `[REVISED: GSA-2]` With `id` named (GS-2 item 4) the targeted
     words exist, so the row is killed; guard: `keyword_as_ident.ax` stays rejected (`t2_completeness`);
   - M5382 cast guard removed -> `t2_completeness` via `cast_then_less.ax`;
   - M5383 `A` (after a binary operator) gains a `//` comment alternative -> `t2_completeness` via the reject fixture
     `dropped_comment_after_operator.ax` (pins the exclusion; the parser accepts the form);
   - M5384 `[REVISED: §0.3b]` a lookahead `(= [^<])` appended to the cast rule -> the no-lookahead assertion (GS-2
     fail-first 3). Was "recognizer ignores `(= ...)`"; no lookahead is used now.
6. `axon grammar --sha256` changes: `CHANGELOG.md` batch entry (bytes, sha, what changed, the exclusions added). A
   `PREREG-ae.md` "LV-4 planned run (amended)" entry is appended BEFORE any LV-4 start. It holds: new binaries B' for
   BOTH arms (so the lever stays the only difference; the old B `main-77a0318c` cannot serve the new grammar) and their
   shas; card 4; the new grammar sha and bytes; the GS-0 numbers; the GS-4 C and F; the same headline and prediction;
   and the re-planned wall (below). `[REVISED: GSD-5]` It also records the base arm's output-token p99 and max (from the
   attempt's completed base rows, private). LV-4 starts only if ≤ 3% of base calls exceed the token count that fits
   170 s at the measured C, F and m. Otherwise NHG-1 with the number.
7. LV-4 re-plan `[REVISED: GSD-4]`: wall = 8.5-10 h (no-grammar part, `generation-levers-spec.md:328`) + n_cand × (t̄ ×
   F × m + C) / 2 (§0.6), with m from GS-0 and C and F from GS-4. t̄ is the mean cand output tokens, from GS-4's
   constrained calls (1,706 until then). At m = 20 ms, C = 0 that is ~22-36 h, i.e. 2-3 windows with the 01:30-08:00
   blackout and resume via the reply cache (as LV-5's plan, `PREREG-ae.md:353`); each 20 s of C adds ~8.5 h.
8. PCI note (`tasks/r51-pci-regen.py`, `pci_delta.py --check`) on the final commit, as LV-1 lane B.

**Fail-first tests:** each new g01 row is run once against the unmutated tree (passes) and the mutated tree (killed)
before it is committed; M5380-M5383 are written against the fixtures added in GS-2, which failed first there.

**Acceptance:** all conformance tests pass; xcheck 0 disagreements, reject 94/94; private floors met; g01 M5300-M5304,
M5309, M5310 and the new rows killed; lane gate rc 0; strict gate rc 0 on the merge; PREREG amendment committed before
LV-4.

**Cost** `[REVISED: GSD-7]`: g01 ≤ 3 min per row × 12 rows (LV-1 measured 5 rows in 68 s,
`generation-levers-spec.md:400`); `gate.sh --lane` ~46 min; `gate.sh --strict` 45-51 min
(`generation-levers-spec.md:369-371`); ~2 h in all.

### GS-4 (P1) Live timing calls after merge (three) `[REVISED: GSD-1]`

**Change:** none (a measurement). `[REVISED: GSD-1]` Three requests through `drivers/http-program.py`, all with the
`ebnf` lever on, the merged binary's `axon grammar` and the LV-4 series. They use one frozen task whose base reply was
~1,000 output tokens (picked from the LV-4 attempt's base rows, private):
- (i) seed s;
- (ii) the same prompt at seed s + 1. An identical repeat would be a reply-cache hit and measure nothing: the key holds
  the seed and `max_tokens` (`http-program.py:115`);
- (iii) the same prompt at seed s + 2 with `max_tokens` 256.

Each call records wall (`duration_api_ms`; the driver has no separate prompt time, `:291`), output tokens,
`finish_reason` and `grammar_sha256`. Fit `wall ≈ C + tokens × (2.7 + F × m)` over the three points (m from GS-0) to
get C and F. Comparing (i) with (ii) at similar token counts shows whether CERE caches the compiled grammar across calls.
Offline compile is 4-9 s for the §0.3b toys, so a cache shows as a smaller fixed part on the second call
`[INFERENCE]`.

**Budget:** the fitted ~1,000-token wall C + 1,000 × (2.7 + F × m) ms must be < 60 s, and no call may exceed 170 s.
Over 60 s: LV-4 is re-priced with the measured C and F (GS-3 item 7) before NHG-2 is answered. Any call over 170 s:
LV-4 does not start; back to GS-2 with the numbers.

**Fail-first test:** none possible (live). Replies (i) and (ii) are checked with `grammar_xcheck.py` (accepted 2/2), as
LV-2's live request was; (iii) is truncated by design.

**Cost:** 3 CERE calls, $0, only between CERE runs (§3 item 5).

## 3. Sequencing

1. Now: XL-R2 (started ~09:40) then XL-R3 on CERE (`PREREG-ae.md` "XL-R2 / XL-R3 planned runs"), then LV-5 (starts after
   XL-R3 exits, `PREREG-ae.md:353`). One CERE run at a time. The SIGSEGV diagnosis (no repo anchor found: `grep -rln
   SIGSEGV tasks/` gives only `native-parity-spec.md` and `todo.md`, both about rustc) is scheduled by the main agent;
   if it needs CERE it takes a slot like a run, if it is CPU-heavy it counts as a local graded run below.
2. GS-0 and GS-1 (CPU only, no CERE) may run while CERE runs, but: one bench container at a time, `--cpus 2`, and not while
   a run is grading locally on this host (XL grading); acceptance numbers only at load ≤ 16 (GS-0 refuses above).
3. GS-1 kill rule. STOP -> NHG-1. PASS -> GS-2 (one lane, `axon-core` files only).
4. GS-2 acceptance (GS-0 on the full set), then GS-3 (gates, g01, CHANGELOG, PCI), merge.
5. GS-4: the three live calls after the merge, only between CERE runs: after XL-R3 exits and after LV-5 exits; never
   while a CERE run is active or a run is grading locally `[REVISED: GSD-2]`.
6. PREREG LV-4 amendment (GS-3 item 6), then LV-4 after LV-5; the 01:30-08:00 window applies unless the human says
   `--ignore-blackout`.

## 4. Gates and cost budget

| gate | when | cost | resource |
|---|---|---|---|
| `grammar_cost.py --selftest` | GS-0 commit | ~1-2 min (container start + tokenizer load) `[INFERENCE]` | CPU, 2 cores |
| `grammar_cost.py` baseline (current grammar) | once, GS-0, two invocations `[REVISED: GSA-9/GSD-6]` | ~52-70 min each, ~2 h `[INFERENCE]` | CPU, 2 cores |
| GS-1 toys | per toy | ≤ 10 min, ≤ 8 containers | CPU, 2 cores |
| `grammar_xcheck.py` | each GS-2 draft | seconds to ~1 min per corpus pass | CPU |
| `grammar_cost.py` on a candidate | each GS-2 draft that passes xcheck | ~15-25 min (`--repeat 3`) `[INFERENCE; REVISED: GSD cost table]` | CPU, 2 cores |
| `cargo test -p axon-core --no-default-features --test grammar_conformance` | each GS-2/GS-3 commit | 5.72 s measured on the cold test binary (`generation-levers-spec.md:406-407`); ≤ 2 min with a rebuild `[REVISED: GSD-7]` | CPU |
| g01 `--only` M5300-M5304,M5309,M5310,M5380-M5384 | GS-3 | ≤ 3 min/row, 12 rows (LV-1: 5 rows in 68 s) `[REVISED: GSD-7]` | CPU |
| PCI note | GS-3 final commit | < 1 min | CPU |
| `gate.sh --lane` | GS-3 | ~46 min (LV-1 lane B) | CPU |
| `gate.sh --strict` | merge | 45-51 min | CPU |
| GS-4 live calls | after merge, between CERE runs | 3 calls, $0 `[REVISED: GSD-1/GSD-2]` | CERE |
| LV-4 (not this spec's item) | after LV-5 | ~22-36 h at m = 20 ms only if C ≈ 0 and t̄ ≈ 1,706; +~8.5 h per 20 s of C (§0.6) `[REVISED: GSD-4]` | CERE GPU |

A step above 2x its budget is reviewed before it repeats.

## 5. g01 block

Reserved M5380-M5399. Planned M5380-M5384 (GS-3 item 5; M5384 now pins "no lookahead", `[REVISED: §0.3b]`).
Re-anchored: M5302 (if the string rule changes), M5303, M5309, M5310. Unchanged: M5300, M5301, M5304.

## 6. Verification log

- 2026-11-30 (drafting): §0.3 pilot, `docker run --rm --cpus 2 --name gspec-<n> --network none --entrypoint
  /opt/sglang/bin/python3 -v /var/tmp/r51-tmp/gspec:/g:ro -v
  /root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4:/m:ro <served image> /g/toys{,3,4}.py ...`. `gspec-1` failed at
  start (`xgrammar.__version__` does not exist; fixed with `importlib.metadata`), `gspec-2` 545 s, `gspec-3` 454 s,
  `gspec-4` 112 s. Load average 5.4-8.5 (32 cores). Toy grammars were checked for undefined rules before each run.
- §0.5 counts: scratch regex scans (strings blanked, `//` stripped) over `examples/` (the 50 in-subset files), the two
  AG runs' transcripts (`rounds[].report.source` where `check_ok`, counts only) and the card's ```` ```axon ```` blocks.
  Heuristic, not parser-based.
- `[REVISED: Step 1]` Verified since the draft: xgrammar 0.2.1 does not enforce the lookahead (§0.3b), and T3a is
  measured (§0.3b).
- 2026-11-30 (Step 1 review): `toys5.py` (`/var/tmp/r51-tmp/gspec/`, log `run5.log`), run as `docker run --rm --cpus 2
  --name gspec-5 --network none --entrypoint /opt/sglang/bin/python3 -v /var/tmp/r51-tmp/gspec:/g:ro -v
  <tokenizer>:/m:ro <served image> /g/toys5.py /g/axon.gbnf /m /g/p.ax /g/p2.ax 250`. 120 s in the container; load 18 at
  the start and 70 at the end. One container of the two allowed. Grammars were checked for undefined rules first.
- Step 1 scans (scratch, counts only, over `/root/axon-ae/runs/<run>/*/s*/transcripts/*.json`): distinct `check_ok`
  sources 3,798 / 3,477 (LV-1's numbers); innermost-`(`/`[` line-led operators and comments 0 / 0; two inner spaces 0
  / 0. In-subset files with two inner spaces: 11, GSA-5's list reproduced. `EXAMPLES_EXCLUDED`: 132 entries.
- Not verified: the head-tail copy's cost (T5); the toy-to-full scaling; live F and C, and whether CERE caches
  compiled grammars (GS-4); whether the serving matcher treats `(= ...)` differently from
  `_is_grammar_accept_string` `[INFERENCE: same engine]`.

## 7. needs-human (excluded from the build)

| Q | Question | Recommendation |
|---|---|---|
| NHG-1 | If GS-1's kill rule fires under GS-0 (it passes provisionally on the scratch harness, §0.3b), or GS-2 misses after 3 rounds: (a) raise `TIMEOUT_S`/`AXON_INTENT_TIMEOUT_MS`, (b) drop LV-4, or (c) a CERE/xgrammar change (newer xgrammar, mask cache; CERE repo, its own spec)? | (b), unless (c) is already planned on the CERE side. (a) does not work: at today's ~0.4 s/token a 1,706-token cand call takes ~11-12 min (`PREREG-ae.md:318`), so ~3,000 cand calls at `--parallel 2` need ~280 h `[INFERENCE]` |
| NHG-2 | `[REVISED: GSD-4]` LV-4 occupies the shared CERE slot for 8.5-10 h + n_cand × (t̄ × F × m + C) / 2: ~22-36 h at m = 20 ms if C ≈ 0 and t̄ ≈ 1,706, +~8.5 h per 20 s of C; GS-4 measures C and F. Accept a multi-night run, push for a lower m, or cut seeds? | Keep k = 6 (power, `generation-levers-spec.md:324-326`). Accept a resumed multi-night run if GS-4's priced wall is ≤ ~45 h (3 windows). Otherwise spend at most one extra GS-2 round on a lower m (the corrected toys reach ~6-12 ms, §0.3b) before cutting seeds |
| NHG-3 | Private corpus ≥ 99.0% | Decided in spec (GS-2 completeness) `[REVISED: GSD-10]` |
| NHG-4 | Comment placement; literal spacing | Decided in spec (GS-2 item 3; GS-1 whitespace rule: literal spacing not used, GSA-5) `[REVISED: GSD-10]` |
| NHG-5 | Gate on p99 < 250 ms | Decided in spec (§0.6, GS-2 acceptance) `[REVISED: GSD-10]` |
| NHG-6 | Authorize the build (GS-0..GS-4) now that Step 1 is applied? | Yes, in order: GS-0 and GS-1 first, GS-2 only on a kill-rule PASS under GS-0, GS-4 and LV-4 only in CERE gaps |

`[DECIDED by human 2026-11-30: NHG-6 - GS-0 and GS-1 authorized; GS-2..GS-4 are not, and GS-2 starts only on a
kill-rule PASS under the committed GS-0 harness. NHG-2 - accept a resumed multi-night LV-4 up to ~45 h at k = 6; at
most one extra GS-2 round on a lower m before cutting seeds. NHG-1 - (b) drop LV-4 and record "not runnable on
xgrammar 0.2.1" unless a CERE/xgrammar change is already planned. GS-0/GS-1 bench containers run only between locally
graded runs (the Step 1 re-measurement pushed host load to 70 during XL-R2).]`
