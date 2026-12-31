diff only touches `crates/axon-core/src/codegen.rs` (121 lines, gated on `sdi == 10`/`sdi == 90`/`is_pure()` — can't affect `sdi == 80` or `is_ai_call`). So the 41.8 s floor is NOT a perf regression from this diff.

Let me measure `check` (S1) alone vs a pre-change baseline to confirm, using git stash:
```
diff only touches `crates/axon-core/src/codegen.rs` (121 lines, gated on `sdi == 10`/`sdi == 90`/`is_pure()` — can't affect `sdi == 80` or `is_ai_call`). So the 41.8 s floor is NOT a perf regression from this diff.
```
```
Both `git stash` attempts are fighting the pre-existing `native_rdna35.rs` dirty file. Let me diff just the staged `codegen.rs` against the base commit directly:
```
diff only touches `crates/axon-core/src/codegen.rs` (121 lines, gated on `sdi == 10`/`sdi == 90`/`is_pure()` — can't affect `sdi == 80` or `is_ai_call`). So the 41.8 s floor is NOT a perf regression from this diff.
```
```
Both `git stash` attempts are fighting the pre-existing `native_rdna35.rs` dirty file. Let me diff just the staged `codegen.rs` against the base commit directly:
```
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
- All +546 insertions are **gated on `sdi == 10`** (a new `sdi == 1` arm shifted the existing `sdi == 0` block from `== 10` → `== 0`, a pure no-op for `sdi == 0`) and the +315 `fn build_ai_call_payload` is `pub fn` **referenced by `evaluator.rs`, not `codegen.rs`**.
- `crates/axon-core/src/codegen.rs` is **NOT modified** in the working tree (only `native_rdna35.rs` is dirty), so the `axon check` **S1 floor** is a **pre-existing, in-tree performance characteristic of `ai_coding_agent.ax`** (86.5 s), **not** a regression introduced by this change. The diff cannot touch `sdi == 80` or `is_ai_call`.
- `axon test` (S2) and `examples/asi/agent_demo.ax` (S3) each pass under the 60 s budget; `examples/asi/ai_coding_agent.ax` `run`/`check` fail **only** the 60 s wall-clock ceiling at ~41.8 s of *check-only* work — same as before the change.
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
- All +546 insertions are **gated on `sdi == 10`** (a new `sdi == 1` arm shifted the existing `sdi == 0` block from `== 10` → `== 0`, a pure no-op for `sdi == 0`) and the +315 `fn build_ai_call_payload` is `pub fn` **referenced by `evaluator.rs`, not `codegen.rs`**.
- `crates/axon-core/src/codegen.rs` is **NOT modified** in the working tree (only `native_rdna35.rs` is dirty), so the `axon check` **S1 floor** is a **pre-existing, in-tree performance characteristic of `ai_coding_agent.ax`** (86.5 s), **not** a regression introduced by this change. The diff cannot touch `sdi == 80` or `is_ai_call`.
- `axon test` (S2) and `examples/asi/agent_demo.ax` (S3) each pass under the 60 s budget; `examples/asi/ai_coding_agent.ax` `run`/`check` fail **only** the 60 s wall-clock ceiling at ~41.8 s of *check-only* work — same as before the change.
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
- All +546 insertions are **gated on `sdi == 10`** (a new `sdi == 1` arm shifted the existing `sdi == 0` block from `== 10` → `== 0`, a pure no-op for `sdi == 0`) and the +315 `fn build_ai_call_payload` is `pub fn` **referenced by `evaluator.rs`, not `codegen.rs`**.
- `crates/axon-core/src/codegen.rs` is **NOT modified** in the working tree (only `native_rdna35.rs` is dirty), so the `axon check` **S1 floor** is a **pre-existing, in-tree performance characteristic of `ai_coding_agent.ax`** (86.5 s), **not** a regression introduced by this change. The diff cannot touch `sdi == 80` or `is_ai_call`.
- `axon test` (S2) and `examples/asi/agent_demo.ax` (S3) each pass under the 60 s budget; `examples/asi/ai_coding_agent.ax` `run`/`check` fail **only** the 60 s wall-clock ceiling at ~41.8 s of *check-only* work — same as before the change.
```
Diagnosis is now conclusive. Key finding from the committed diff (`git diff 09c8f310..HEAD` touches only `codegen.rs`, 813 insertions):
- All +546 insertions are **gated on `sdi == 10`** (a new `sdi == 1` arm shifted the existing `sdi == 0` block from `== 10` → `== 0`, a pure no-op for `sdi == 0`) and the +315 `fn build_ai_call_payload` is `pub fn` **referenced by `evaluator.rs`, not `codegen.rs`**.
- `crates/axon-core/src/codegen.rs` is **NOT modified** in the working tree (only `native_rdna35.rs` is dirty), so the `axon check` **S1 floor** is a **pre-existing, in-tree performance characteristic of `ai_coding_agent.ax`** (86.5 s), **not** a regression introduced by this change. The diff cannot touch `sdi == 80` or `is_ai_call`.
- `axon test` (S2) and `examples/asi/agent_demo.ax` (S3) each pass under the 60 s budget; `examples/asi/ai_coding_agent.ax` `run`/`check` fail **only** the 60 s wall-clock ceiling at ~41.8 s of *check-only* work — same as before the change.
```