//! `axon card` - the language card a model reads before writing Axon (IG2).
//!
//! Three parts: a curated syntax section (condensed from
//! `spec/axon-for-llms.md`), the program rules a generated program must follow,
//! and every builtin's signature from `BUILTINS`, rendered by the same
//! [`BuiltinFn::signature`] `axon reference` prints. The core groups add each
//! builtin's first doc sentence. `BUILTINS` has no module field, so the groups
//! are the name lists in [`GROUPS`]; a test holds them to cover every builtin
//! exactly once, and another type-checks every fenced example below.
//!
//! The card is a pure function of this binary's tables: no clock, no
//! environment, no version string, so its sha256 changes only when its text
//! does. Its version, [`CARD_VERSION`], lives beside the text, not in it.

use crate::builtins::{BuiltinFn, BUILTINS};

/// The card version `axon card --card-version` prints (`spec/stability.md`
/// rule 4). It increases by 1 whenever [`card`]'s text changes, and
/// `crates/axon-core/card-versions.txt` gets one appended line
/// `<N> <sha256 of the card>`; a test holds the last line to this card.
pub const CARD_VERSION: u32 = 6;

/// Sections 1 and 2: syntax and program rules. Every ```` ```axon ```` block
/// is a whole program that `axon check` accepts (tested).
const CURATED: &str = r#"# Axon language card

Axon is statically typed, with no null and no exceptions. A program is ONE `.ax` file whose entry point is
`fn main() -> i64`. Every builtin is in global scope: there are no imports. Write plain Axon only - no
Markdown around it, no explanation.

## 1. Syntax

```axon
// Items (`fn`, `type`) live at the top level; statements live inside a fn body.
// No semicolons: one statement per line.
type Point = { x: i64, y: i64 }
type Shape = Circle { r: f64 } | Square { side: f64 }

// The last expression of a block is its value; `return` is only for an early exit.
fn add(a: i64, b: i64) -> i64 { a + b }

fn area(s: Shape) -> f64 {
    // `match` is an expression and must be exhaustive (or end with `_ =>`).
    match s {
        Shape::Circle { r } => 3.14159 * r * r
        Shape::Square { side } => side * side
    }
}

fn main() -> i64 {
    let x = 1                     // variables are mutable by default
    x = x + 1                     // reassign WITHOUT `let`
    let label = if x > 1 { "big" } else { "small" }
    let total = 0
    for i in 0..3 { total = total + i }        // i = 0, 1, 2
    while total < 10 { total = total + 1 }
    let xs: [i64] = []
    if len(xs) > 0 || !(x > 1) { return 1 }
    let p = Point { x: 1, y: 2 }
    // `{expr}` inside a string literal is interpolated; `{{` and `}}` are literal braces.
    println("{label} {to_str(p.x + p.y)} {to_str(add(total, 1))}")
    println(to_str_f64(area(Shape::Circle { r: 1.0 })))
    0
}
```

`Option` and `Result` replace null and exceptions. `?` returns an `Err` early, only inside a fn that returns
`Result`:

```axon
fn find(xs: &[i64], target: i64) -> Option<i64> {
    for i in 0..len(xs) {
        if xs[i] == target { return Some(i) }
    }
    None
}

fn doubled(s: str) -> Result<i64, str> {
    let n = parse_int(s)?
    Ok(n * 2)
}

fn main() -> i64 {
    let xs = [3, 5, 7]
    match find(&xs, 5) {
        Some(i) => println("found at {to_str(i)}")
        None => println("absent")
    }
    match doubled("21") {
        Ok(n) => {
            println(to_str(n))
            0
        }
        Err(e) => {
            eprintln("bad number: {e}")
            1
        }
    }
}
```

Arrays are values. Pass one to a fn as a read-only borrow `&[T]` (call with `&a`); to change the caller's array
in place declare `&mut [T]` and call with `&mut a`. A `str` or struct is MOVED by `let t = s`: using `s` again is
an error, so borrow with `ref t = s` instead.

```axon
fn bump(xs: &mut [i64]) {
    for i in 0..len(xs) { xs[i] = xs[i] + 1 }
}

fn sum(xs: &[i64]) -> i64 {
    let s = 0
    for i in 0..len(xs) { s = s + xs[i] }
    s
}

fn main() -> i64 {
    let a = [1, 2, 3]
    bump(&mut a)
    let parts = str_split("x,y,z", ",")
    let joined = str_join(parts, "+")
    println("{to_str(sum(&a))} {joined}")
    0
}
```

Rules the checker enforces:
- Keep an expression on one line, or END the line with the operator: a line that STARTS with `+`, `&&`, ... does
  not continue the previous one.
- `i64` and `f64` never mix silently: convert with `i64_to_f64` / `f64_to_i64` (or `x as f64`). `/` and `%` on
  `i64` are integer division and remainder. `+` concatenates two `str`; build text with `to_str(..)` or
  interpolation.
- Strings are immutable UTF-8. `str_slice(s, a, b)` takes BYTE indices; use `str_char_slice` for characters.
- There are NO character literals: `'a'` does not parse. `char_at(s, i)` returns the BYTE VALUE as `i64` (compare
  `char_at(s, i) == 32` for a space); for a one-character `str` use `str_slice(s, i, i + 1)` and compare with
  `== " "`. The `char_is_*` builtins take that one-character `str`.
- `len(x)`: the table below lists `len(s: str) -> i64`, but the checker also accepts an array (`[T]` or `&[T]`):
  on a `str` it is the BYTE count, on an array the element count.
- `mut` is not a keyword (it is ignored); `&mut` is.
- A generic fn or a builtin is not a value: wrap it in a lambda, `|n| abs_i64(n)`.

### Habits from other languages

- logic: you may write `a or b`, `a and b`, `not a` -> Axon writes `a || b`, `a && b`, `!a`
- result: you may write `if r is Err { return 1 }`, `r.unwrap()` -> Axon writes `let v = match r { Ok(v) => v, Err(_) => return 1 }`
- option: you may write `o.unwrap_or(d)`, `if o is Some` -> Axon writes `match o { Some(v) => .., None => .. }`
- empty: you may write `arr_new()`, `Vec::new()` -> Axon writes `let xs: [i64] = []`
- push: you may write `xs.push(v)` -> Axon writes `xs = arr_push(xs, v)` (a new array)
- pop: you may write `xs.pop()`, `arr_pop(xs)` -> Axon writes `let last = xs[len(xs) - 1]` then `xs = arr_take(xs, len(xs) - 1)`
- remove: you may write `arr_remove(xs, i)` -> Axon writes `xs = arr_concat(arr_take(xs, i), arr_drop(xs, i + 1))`
- copy: you may write `arr_copy(xs)` -> Axon writes `let ys = xs`
- repeat: you may write `[0; n]` -> Axon writes `arr_repeat(0, n)`
- suffix: you may write `0i64` -> Axon writes `0`
- record: you may write `{ name: n }` (unnamed) -> Axon writes `type Item = { name: str }` at the top level, then `Item { name: n }`
- lambda: you may write `fn(a: i64) -> i64 { a + 1 }` as a value -> Axon writes `|a: i64| a + 1`
- question: you may write `?` in a fn not returning `Result` -> Axon writes `match`, or make the fn return `Result`
- type: you may write `type T = ...` inside a fn -> Axon writes `type` at the top level only
- brace: you may write `"{"` for a brace character -> Axon writes `"{{"`
- order: you may write `c >= "a" && c <= "z"` on `str` -> Axon writes `str_cmp(c, "a") >= 0 && str_cmp(c, "z") <= 0`

## 2. Program rules

- `main` returns the process exit code: `0` for success, non-zero for failure. Never call `exit()`.
- File builtins return `Result`: match every one, and return a non-zero code on `Err`.
- Print what the task says to print with `println` (stdout), including error messages it names; `eprintln` only
  for a message the task does not specify.
- Write each path with EXACTLY the prefix spelling the task gives: allowed `./out/` means `"./out/result.txt"`.
  A write prefix ending in `/` already exists: write files into it; never call `dir_create` on it (refused).
- The capability ceiling is imposed from outside. Declare no `@[contained]` or other capability attribute, and
  touch only what the task allows: no network, no processes, no environment variables unless it says so.

```axon
fn main() -> i64 {
    match read_file("./data/input.txt") {
        Ok(text) => {
            let lines = str_split(text, "\n")
            if len(lines) > 0 && lines[len(lines) - 1] == "" { lines = arr_take(lines, len(lines) - 1) }
            let out = ""
            for i in 0..len(lines) {
                out = out + str_to_upper(lines[i]) + "\n"
            }
            match write_file("./out/result.txt", out) {
                Ok(_) => 0
                Err(e) => {
                    eprintln("cannot write: {e}")
                    1
                }
            }
        }
        Err(e) => {
            eprintln("cannot read: {e}")
            2
        }
    }
}
```
"#;

/// The builtin groups: (heading, core, names). A core group prints each
/// builtin's first doc sentence after its signature; the rest print the
/// signature only. Every `BUILTINS` entry is in exactly one group (tested).
pub const GROUPS: &[(&str, bool, &[&str])] = &[
    (
        "file",
        true,
        &[
            "append_file",
            "dir_create",
            "dir_list",
            "file_copy",
            "file_exists",
            "file_rename",
            "file_size",
            "read_file",
            "read_line",
            "write_file",
        ],
    ),
    (
        "string",
        true,
        &[
            "axon_concat",
            "char_at",
            "char_code",
            "char_is_alpha",
            "char_is_digit",
            "char_is_space",
            "chr",
            "format",
            "len",
            "re_captures",
            "re_find",
            "re_find_all",
            "re_is_match",
            "re_replace_all",
            "re_split",
            "str_char_at",
            "str_chars",
            "str_char_slice",
            "str_cmp",
            "str_contains",
            "str_count",
            "str_digits_only",
            "str_ends_with",
            "str_eq",
            "str_index_of",
            "str_join",
            "str_len",
            "str_len_chars",
            "str_pad_end",
            "str_pad_start",
            "str_repeat",
            "str_replace",
            "str_reverse",
            "str_slice",
            "str_split",
            "str_starts_with",
            "str_to_lower",
            "str_to_upper",
            "str_trim",
            "str_trim_end",
            "str_trim_start",
        ],
    ),
    (
        "collection",
        true,
        &[
            "arr_all",
            "arr_any",
            "arr_argmax_f64",
            "arr_argmax_i64",
            "arr_argmin_f64",
            "arr_argmin_i64",
            "arr_chunk",
            "arr_concat",
            "arr_contains",
            "arr_count_if",
            "arr_drop",
            "arr_drop_while",
            "arr_enumerate",
            "arr_filter",
            "arr_find",
            "arr_flatten",
            "arr_fold",
            "arr_group_by",
            "arr_index_of",
            "arr_map",
            "arr_max_by",
            "arr_max_f64",
            "arr_max_i64",
            "arr_mean_f64",
            "arr_mean_i64",
            "arr_min_by",
            "arr_min_f64",
            "arr_min_i64",
            "arr_partition",
            "arr_push",
            "arr_range",
            "arr_repeat",
            "arr_reverse",
            "arr_sort_by",
            "arr_std_f64",
            "arr_sum_by",
            "arr_sum_by_f64",
            "arr_sum_f64",
            "arr_sum_i64",
            "arr_take",
            "arr_take_while",
            "arr_unique",
            "arr_zip",
            "arr_zip_with",
            "dict_each",
            "dict_filter",
            "dict_from_pairs",
            "dict_from_str",
            "dict_get",
            "dict_get_or",
            "dict_has",
            "dict_inc",
            "dict_keys",
            "dict_len",
            "dict_map_values",
            "dict_merge",
            "dict_new",
            "dict_remove",
            "dict_set",
            "dict_to_json",
            "dict_to_pairs",
            "dict_to_str",
            "dict_try_from_str",
            "dict_values",
        ],
    ),
    (
        "conversion",
        true,
        &[
            "as_f64",
            "as_i16",
            "as_i32",
            "as_i64",
            "as_i8",
            "as_u16",
            "as_u32",
            "as_u64",
            "as_u8",
            "base64_decode",
            "base64_encode",
            "f64_to_i64",
            "hex_decode",
            "hex_encode",
            "i64_to_f64",
            "i64_to_str_radix",
            "parse_bool",
            "parse_bool_or",
            "parse_float",
            "parse_float_or",
            "parse_int",
            "parse_int_or",
            "parse_int_radix",
            "to_str",
            "to_str_bool",
            "to_str_f64",
        ],
    ),
    (
        "math",
        true,
        &[
            "abs_f64",
            "abs_i32",
            "abs_i64",
            "bit_and",
            "bit_not",
            "bit_or",
            "bit_xor",
            "ceil",
            "ceil_f64",
            "clamp_f64",
            "clamp_i64",
            "decimal_abs",
            "decimal_div",
            "decimal_from_str",
            "decimal_neg",
            "decimal_round",
            "decimal_to_str",
            "exp",
            "floor",
            "floor_f64",
            "ln",
            "log10",
            "max_f64",
            "max_i32",
            "max_i64",
            "min_f64",
            "min_i32",
            "min_i64",
            "pow",
            "pow_i64",
            "random_f64",
            "random_i64",
            "round_f64",
            "shl",
            "shr",
            "sign_i64",
            "sqrt",
            "sqrt_f64",
            "srand",
            "wrapping_add",
            "wrapping_div",
            "wrapping_mul",
            "wrapping_rem",
            "wrapping_sub",
        ],
    ),
    (
        "json",
        false,
        &[
            "json_arr_f64",
            "json_arr_from_f64",
            "json_arr_from_i64",
            "json_arr_from_str",
            "json_arr_i64",
            "json_arr_str",
            "json_at",
            "json_from_pairs",
            "json_get_i64",
            "json_get_json",
            "json_get_str",
            "json_keys",
            "json_len",
            "json_parse",
            "json_path_f64",
            "json_path_i64",
            "json_path_json",
            "json_path_str",
            "json_stringify",
        ],
    ),
    (
        "console, time and process",
        false,
        &[
            "cli", "env_var", "eprint", "eprintln", "exec", "exit", "now_ms", "now_ns", "print",
            "println", "sleep_ms",
        ],
    ),
    (
        "testing",
        false,
        &[
            "assert",
            "assert_eq",
            "assert_eq_f64",
            "assert_eq_str",
            "assert_err",
        ],
    ),
    (
        "network, database and AI",
        false,
        &[
            "agent_detect_loop",
            "agent_trace_len",
            "agent_uncertainty",
            "ai_complete",
            "ai_cost_spent",
            "ai_extract_uncertain_f64",
            "ai_extract_uncertain_i64",
            "http_get",
            "http_post",
            "http_sse",
            "http_sse_post",
            "llm_alive",
            "llm_complete",
            "llm_open",
            "llm_spent",
            "sql_query",
        ],
    ),
    (
        "goals",
        false,
        &[
            "goal_best_input",
            "goal_best_inputs",
            "goal_best_inputs_f64",
            "goal_best_score",
            "goal_clear",
            "goal_continue",
            "goal_count",
            "goal_eval",
            "goal_history",
            "goal_run",
            "goal_run_categorical",
            "goal_run_constrained",
            "goal_run_multistart",
            "goal_run_random",
            "kernel_goal_best_score",
            "kernel_goal_budget_left",
            "kernel_goal_create",
            "kernel_goal_run",
            "kernel_goal_spent",
        ],
    ),
    (
        "uncertainty, probability and time-validity (`E`, `Var`, `P`: refinement predicates only)",
        false,
        &[
            "E",
            "Var",
            "P",
            "beta_cdf",
            "beta_mean",
            "beta_sample",
            "beta_variance",
            "categorical_cdf",
            "categorical_mean",
            "categorical_sample",
            "categorical_variance",
            "gaussian_cdf",
            "gaussian_pdf",
            "gaussian_sample",
            "temporal_at",
            "temporal_confidence",
            "temporal_is_valid",
            "temporal_new",
            "temporal_now",
            "uncertain_confidence",
            "uncertain_deterministic",
            "uncertain_dyn_f64",
            "uncertain_dyn_i64",
            "uncertain_new",
            "uncertain_new_f64",
            "rsi_route_uncertain",
            "adaptive_checkpoint_save",
            "adaptive_checkpoint_restore",
            "metal_verify_source",
            "metal_smt_equiv",
            "tensor_dot_f64",
        ],
    ),
    (
        "concurrency, capabilities, supervision and storage",
        false,
        &[
            "Chan::new",
            "atomic_cas_i64",
            "atomic_fetch_add_i64",
            "atomic_load_i64",
            "atomic_store_i64",
            "corrigible_halt",
            "corrigible_halted",
            "dstore_apply",
            "dstore_clear",
            "dstore_open",
            "dstore_value",
            "dstore_version",
            "os_axond_rpc",
            "host_await",
            "host_await_opt",
            "host_await_val",
            "host_await_val_opt",
            "principal_activate",
            "principal_authorize",
            "principal_budget_remaining",
            "principal_can_mint",
            "principal_current_name",
            "principal_holds",
            "principal_mint",
            "principal_root",
            "principal_spend",
            "sandbox_create",
            "sandbox_create_scoped",
            "sandbox_run",
            "scheduler_done_count",
            "scheduler_failed",
            "scheduler_failed_count",
            "scheduler_restart",
            "scheduler_result",
            "scheduler_run",
            "scheduler_spawn",
            "supervisor_alive",
            "supervisor_new",
            "supervisor_restarts",
            "supervisor_run",
            "supervisor_supervise",
            "tee_attest_measurement",
            "tee_in_enclave",
            "tee_seal",
            "tee_unseal",
        ],
    ),
    (
        "systems and bare metal",
        false,
        &[
            "bpf_get_smp_processor_id",
            "bpf_ktime_get_ns",
            "bpf_map_lookup_elem",
            "bpf_map_value_add",
            "fn_addr",
            "hlt",
            "lidt",
            "port_in_u8",
            "port_out_u8",
            "ptr_from_addr",
            "sti",
            "volatile_load_u16",
            "volatile_load_u32",
            "volatile_load_u64",
            "volatile_load_u8",
            "volatile_store_u16",
            "volatile_store_u32",
            "volatile_store_u64",
            "volatile_store_u8",
            "zephyr_console_putc",
        ],
    ),
];

/// The first sentence of a doc string: up to the first `.` that ends the
/// text or is followed by whitespace, outside backticks (so `e.g.` inside
/// code and `0.5` do not cut it).
pub fn first_sentence(doc: &str) -> &str {
    let b = doc.as_bytes();
    let mut code = false;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'`' => code = !code,
            b'.' if !code && (i + 1 == b.len() || b[i + 1].is_ascii_whitespace()) => {
                return &doc[..=i];
            }
            _ => {}
        }
    }
    doc.trim_end()
}

fn find(name: &str) -> Option<&'static BuiltinFn> {
    BUILTINS.iter().find(|b| b.name == name)
}

/// The whole card. Deterministic: the same binary prints the same bytes.
pub fn card() -> String {
    let mut out = String::from(CURATED);
    out.push_str(&format!("\n## 3. Builtins ({})\n", BUILTINS.len()));
    out.push_str(
        "\nEvery builtin, by signature. `T`, `K`, `V` are type parameters. The first five groups add the first \
         sentence of each builtin's documentation.\n",
    );
    for (heading, core, names) in GROUPS {
        out.push_str(&format!("\n### {heading}\n\n"));
        for name in names.iter() {
            // A name the table lacks is a test failure, never a card line.
            let Some(b) = find(name) else { continue };
            if *core {
                let doc = first_sentence(b.doc).replace('\n', " ");
                out.push_str(&format!("- `{}` - {doc}\n", b.signature()));
            } else {
                out.push_str(&format!("- `{}`\n", b.signature()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_groups_cover_every_builtin_exactly_once() {
        let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for (_, _, names) in GROUPS {
            for n in names.iter() {
                *seen.entry(n).or_default() += 1;
            }
        }
        let unknown: Vec<&&str> = seen.keys().filter(|n| find(n).is_none()).collect();
        assert!(
            unknown.is_empty(),
            "ATTACK: a card group names no builtin: {unknown:?}"
        );
        let twice: Vec<(&&str, &usize)> = seen.iter().filter(|(_, c)| **c > 1).collect();
        assert!(
            twice.is_empty(),
            "ATTACK: a builtin is in two card groups: {twice:?}"
        );
        let missing: Vec<&str> = BUILTINS
            .iter()
            .map(|b| b.name)
            .filter(|n| !seen.contains_key(n))
            .collect();
        assert!(
            missing.is_empty(),
            "ATTACK: a builtin is missing from the card: {missing:?}"
        );
    }

    /// The keys of the "Habits from other languages" list, in card order. A
    /// row is `- <key>: you may write <wrong> -> Axon writes <right>`; the list
    /// runs from its heading to the next heading.
    fn habit_keys(text: &str) -> Vec<&str> {
        let mut keys = Vec::new();
        let mut inside = false;
        for line in text.lines() {
            if line.starts_with('#') {
                inside = line == "### Habits from other languages";
                continue;
            }
            let Some(row) = line.strip_prefix("- ").filter(|_| inside) else {
                continue;
            };
            let (key, rest) = row.split_once(": you may write ").unwrap_or_else(|| {
                panic!("a habit row is not `- <key>: you may write ..`: {line:?}")
            });
            assert!(
                rest.contains(" -> Axon writes "),
                "a habit row names no Axon form: {line:?}"
            );
            keys.push(key);
        }
        keys
    }

    /// AG-1: (row key, a whole program in the Axon form, whole programs in the
    /// habit's form). Synthetic programs that name language forms only.
    const HABIT_FIXTURES: &[(&str, &str, &[&str])] = &[
        (
            "logic",
            "fn main() -> i64 {\n    let a = true\n    let b = false\n    if a || b { println(\"x\") }\n    if a && !b { println(\"y\") }\n    0\n}\n",
            &[
                "fn main() -> i64 {\n    let a = true\n    let b = false\n    if a or b { println(\"x\") }\n    0\n}\n",
                "fn main() -> i64 {\n    let a = true\n    let b = false\n    if a and b { println(\"x\") }\n    0\n}\n",
                "fn main() -> i64 {\n    let a = true\n    if not a { println(\"x\") }\n    0\n}\n",
            ],
        ),
        (
            "result",
            "fn main() -> i64 {\n    let r = parse_int(\"3\")\n    let v = match r { Ok(v) => v, Err(_) => return 1 }\n    println(to_str(v))\n    0\n}\n",
            &[
                "fn main() -> i64 {\n    let r = parse_int(\"3\")\n    if r is Err { println(\"e\") }\n    0\n}\n",
                "fn main() -> i64 {\n    let r = parse_int(\"3\")\n    if r.is_err() { println(\"e\") }\n    0\n}\n",
                "fn main() -> i64 {\n    let r = parse_int(\"3\")\n    r.unwrap()\n}\n",
            ],
        ),
        (
            "option",
            "fn main() -> i64 {\n    let o = Some(1)\n    match o {\n        Some(v) => println(to_str(v))\n        None => println(\"n\")\n    }\n    0\n}\n",
            &[
                "fn main() -> i64 {\n    let o = Some(3)\n    o.unwrap_or(0)\n}\n",
                "fn main() -> i64 {\n    let o = Some(1)\n    if o is Some(v) { println(\"x\") }\n    0\n}\n",
            ],
        ),
        (
            "empty",
            "fn main() -> i64 {\n    let xs: [i64] = []\n    println(to_str(len(xs)))\n    0\n}\n",
            &[
                "fn main() -> i64 {\n    let xs: [i64] = arr_new()\n    println(to_str(len(xs)))\n    0\n}\n",
                "fn main() -> i64 {\n    let xs: [i64] = Vec::new()\n    println(to_str(len(xs)))\n    0\n}\n",
            ],
        ),
        (
            "push",
            "fn main() -> i64 {\n    let xs: [i64] = []\n    xs = arr_push(xs, 1)\n    println(to_str(len(xs)))\n    0\n}\n",
            &["fn main() -> i64 {\n    let xs: [i64] = []\n    xs.push(1)\n    println(to_str(len(xs)))\n    0\n}\n"],
        ),
        (
            "pop",
            "fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let last = xs[len(xs) - 1]\n    xs = arr_take(xs, len(xs) - 1)\n    println(\"{to_str(last)} {to_str(len(xs))}\")\n    0\n}\n",
            &[
                "fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let last = xs.pop()\n    println(to_str(last))\n    0\n}\n",
                "fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let last = arr_pop(xs)\n    println(to_str(last))\n    0\n}\n",
            ],
        ),
        (
            "remove",
            "fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let i = 1\n    xs = arr_concat(arr_take(xs, i), arr_drop(xs, i + 1))\n    println(to_str(len(xs)))\n    0\n}\n",
            &["fn main() -> i64 {\n    let xs = [1, 2, 3]\n    xs = arr_remove(xs, 1)\n    println(to_str(len(xs)))\n    0\n}\n"],
        ),
        (
            "copy",
            "fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let ys = xs\n    println(to_str(len(ys)))\n    0\n}\n",
            &["fn main() -> i64 {\n    let xs = [1, 2, 3]\n    let ys = arr_copy(xs)\n    println(to_str(len(ys)))\n    0\n}\n"],
        ),
        (
            "repeat",
            "fn main() -> i64 {\n    let n = 3\n    let xs = arr_repeat(0, n)\n    println(to_str(len(xs)))\n    0\n}\n",
            &["fn main() -> i64 {\n    let n = 3\n    let xs = [0; n]\n    println(to_str(len(xs)))\n    0\n}\n"],
        ),
        (
            "suffix",
            "fn main() -> i64 {\n    let x = 0\n    x\n}\n",
            &[
                "fn main() -> i64 {\n    let x = 0i64\n    x\n}\n",
                "fn main() -> i64 {\n    println(to_str(0i64))\n    0\n}\n",
            ],
        ),
        (
            "record",
            "type Item = { name: str }\nfn main() -> i64 {\n    let n = \"a\"\n    let it = Item { name: n }\n    println(it.name)\n    0\n}\n",
            &["fn main() -> i64 {\n    let n = \"a\"\n    let it = { name: n }\n    println(it.name)\n    0\n}\n"],
        ),
        (
            "lambda",
            "fn main() -> i64 {\n    let f = |a: i64| a + 1\n    f(1)\n}\n",
            &["fn main() -> i64 {\n    let f = fn(a: i64) -> i64 { a + 1 }\n    f(1)\n}\n"],
        ),
        (
            "question",
            "fn g(s: str) -> i64 {\n    match parse_int(s) {\n        Ok(v) => v\n        Err(_) => 0\n    }\n}\nfn main() -> i64 { g(\"1\") }\n",
            &[
                "fn g(s: str) -> i64 {\n    let v = parse_int(s)?\n    v\n}\nfn main() -> i64 { g(\"1\") }\n",
                "fn g(s: str) -> bool {\n    let v = parse_int(s)?\n    v > 0\n}\nfn main() -> i64 { if g(\"1\") { 1 } else { 0 } }\n",
                "fn g(s: str) -> Option<i64> {\n    let v = parse_int(s)?\n    Some(v)\n}\nfn main() -> i64 {\n    match g(\"1\") {\n        Some(v) => v\n        None => 0\n    }\n}\n",
            ],
        ),
        (
            "type",
            "type T = { a: i64 }\nfn main() -> i64 {\n    let t = T { a: 1 }\n    t.a\n}\n",
            &["fn main() -> i64 {\n    type T = { a: i64 }\n    let t = T { a: 1 }\n    t.a\n}\n"],
        ),
        (
            "brace",
            "fn main() -> i64 {\n    println(\"{{\")\n    0\n}\n",
            &["fn main() -> i64 {\n    println(\"{\")\n    0\n}\n"],
        ),
        (
            "order",
            "fn main() -> i64 {\n    let c = \"q\"\n    if str_cmp(c, \"a\") >= 0 && str_cmp(c, \"z\") <= 0 { println(\"x\") }\n    0\n}\n",
            &["fn main() -> i64 {\n    let c = \"q\"\n    if c >= \"a\" && c <= \"z\" { println(\"x\") }\n    0\n}\n"],
        ),
    ];

    fn check_errors(src: &str) -> Vec<String> {
        crate::check_pipeline(src, "habit.ax")
            .into_iter()
            .filter(|d| d.severity == "error")
            .map(|d| format!("{} {}:{} {}", d.code, d.line, d.col, d.message))
            .collect()
    }

    /// AG-1 (CF-3): the card's habit list and this fixture name the same rows,
    /// every Axon form checks clean and every habit form is refused. A
    /// language change that makes a row untrue fails here.
    #[test]
    fn every_habit_row_is_true_of_the_checker() {
        let fixture: Vec<&str> = HABIT_FIXTURES.iter().map(|(k, _, _)| *k).collect();
        assert_eq!(
            habit_keys(CURATED),
            fixture,
            "ATTACK: the card's habit rows are not the fixture's rows"
        );
        for (key, good, bads) in HABIT_FIXTURES {
            let errors = check_errors(good);
            assert!(
                errors.is_empty(),
                "ATTACK: habit row `{key}`: the Axon form is refused: {errors:?}\n{good}"
            );
            assert!(!bads.is_empty(), "habit row `{key}` has no habit form");
            for bad in bads.iter() {
                assert!(
                    !check_errors(bad).is_empty(),
                    "ATTACK: habit row `{key}`: the habit form now checks clean\n{bad}"
                );
            }
        }
    }

    #[test]
    fn every_card_example_type_checks() {
        let text = card();
        let mut blocks = Vec::new();
        let mut cur: Option<String> = None;
        for line in text.lines() {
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
        assert!(cur.is_none(), "an unclosed ```axon block");
        assert!(
            blocks.len() >= 4,
            "the card's examples went missing: {}",
            blocks.len()
        );
        for src in &blocks {
            let errors: Vec<String> = crate::check_pipeline(src, "card.ax")
                .into_iter()
                .filter(|d| d.severity == "error")
                .map(|d| format!("{} {}:{} {}", d.code, d.line, d.col, d.message))
                .collect();
            assert!(
                errors.is_empty(),
                "ATTACK: a card example does not type-check: {errors:?}\n{src}"
            );
        }
    }

    #[test]
    fn the_card_is_deterministic_and_signs_every_builtin() {
        let a = card();
        assert_eq!(a, card());
        for b in BUILTINS {
            assert!(
                a.contains(&format!("- `{}`", b.signature())),
                "ATTACK: the card omits the signature of `{}`",
                b.name
            );
        }
        assert!(
            a.contains("- `read_file(path: str) -> Result<str, str>` - Read the entire contents of `path` as a UTF-8 string."),
            "ATTACK: a core-group builtin lost its first doc sentence"
        );
        assert!(
            !a.contains("@[contained("),
            "the card teaches no ceiling syntax"
        );
    }

    /// RC-2: `card-versions.txt` lists `<N> <sha256>` per card version; the
    /// last line is `CARD_VERSION` and the sha of today's `card()`. A card
    /// text change without a bump and an appended line fails here.
    #[test]
    fn the_card_hash_is_pinned_to_its_version() {
        use sha2::Digest;
        let file = include_str!("../card-versions.txt");
        let mut shas: Vec<&str> = Vec::new();
        for (i, line) in file.lines().enumerate() {
            let (n, sha) = line.split_once(' ').unwrap_or_else(|| {
                panic!("card-versions.txt:{}: not `<N> <sha256>`: {line:?}", i + 1)
            });
            assert_eq!(
                n.parse::<usize>().ok(),
                Some(i + 1),
                "card-versions.txt:{}: versions must run 1, 2, ... with no gap",
                i + 1
            );
            assert!(
                sha.len() == 64
                    && sha
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "card-versions.txt:{}: not a lowercase 64-hex sha256: {sha:?}",
                i + 1
            );
            assert!(
                !shas.contains(&sha),
                "card-versions.txt:{}: sha repeats an earlier card version",
                i + 1
            );
            shas.push(sha);
        }
        assert!(!shas.is_empty(), "card-versions.txt is empty");
        assert_eq!(
            shas.len(),
            CARD_VERSION as usize,
            "the last line of card-versions.txt is not CARD_VERSION"
        );
        let now: String = sha2::Sha256::digest(card().as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let pinned = shas[shas.len() - 1];
        assert_eq!(
            now, pinned,
            "ATTACK: the card text changed without a card version bump: card {CARD_VERSION} is pinned to {pinned}, \
             the card now hashes to {now}; bump CARD_VERSION and append a line to card-versions.txt"
        );
    }

    #[test]
    fn first_sentence_stops_at_the_first_sentence_end_outside_code() {
        assert_eq!(first_sentence("Read it. Then more."), "Read it.");
        assert_eq!(
            first_sentence("Write `fn f() { 0 }. ` here. More."),
            "Write `fn f() { 0 }. ` here.",
            "ATTACK: a full stop inside backticks cut a card doc sentence"
        );
        assert_eq!(
            first_sentence("Returns 0.5 or 1.0. Done."),
            "Returns 0.5 or 1.0."
        );
        assert_eq!(first_sentence("No full stop"), "No full stop");
    }
}
