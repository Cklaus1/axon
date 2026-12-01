# AGENTS.md

Guidance for AI coding agents and LLMs working in this repository.

## Writing Axon (`.ax`) code

**Read [`spec/axon-for-llms.md`](spec/axon-for-llms.md) first.** It is the concise,
task-oriented guide to the language: syntax, the `Option`/`Result` idiom, the builtin
surface, the common gotchas (borrow with `&[T]`, no operator-led line breaks, exhaustive
`match`), and the AI/capability features (`@[goal]`, `@[adaptive]`, `@[verify]`,
`@[contained]`, refinement `where`, effect rows).

Then, as needed:
- [`spec/stdlib.md`](spec/stdlib.md) — a curated builtin guide (the complete list is `AXON_REFERENCE.md`)
- [`spec/language-tour.md`](spec/language-tour.md) — full feature walkthrough
- [`spec/grammar.ebnf`](spec/grammar.ebnf) — exact grammar
- [`examples/asi/`](examples/asi/) — end-to-end AI workflows; the language's intended public face

## Running code

Execution is **interpreter-first** — do not reach for `axon build` (native LLVM) during
normal development.

```bash
cargo build -p axon-core --no-default-features --bin axon   # build the interpreter CLI (sub-second)
axon run file.ax      # type-check + interpret
axon check file.ax    # type-check only
axon test file.ax     # run @[test] functions
```

The tree-walking interpreter (`crates/axon-core/src/interp.rs`) is the **reference
execution semantics**. Any new language feature must be implemented there; native codegen
follows the interpreter, never the reverse.

## Working on the compiler

See [`CLAUDE.md`](CLAUDE.md) for the compiler-project conventions (pipeline, crate layout,
how to add a builtin, phase status) and [`ROADMAP.md`](ROADMAP.md) for forward planning.

`codegen` and `serde-json` combine freely (the old "collision" was the
internally-tagged AST serde derive, fixed in AX-10; see `BUILD_RESOLVED.md`).

## Bringing a decision to the owner

Every open question or decision you bring to the owner states, in this order:

1. **All the options** you can see, each with its strength and its risk.
2. **Your recommendation**, with its strength and its main risk.
3. **Your confidence** in the recommendation (high / medium / low, or a percentage) and what it rests on: what
   you measured or read versus what you inferred, and what would change your mind.
4. **At least one unconventional option** worth considering, even if you do not recommend it.

Keep it short: a table per question is enough. Do not stop at "should I?" without this context.
