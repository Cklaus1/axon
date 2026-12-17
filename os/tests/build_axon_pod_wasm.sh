#!/usr/bin/env bash
# Build the real axon-core WebAssembly interpreter (crates/axon-wasm) for
# Mode 8 Browser-Tab Axon Pod and verify live `.ax` execution via Node.js.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

WASM_OUT="target/wasm32-unknown-unknown/release/axon_wasm.wasm"

cargo build --release --target wasm32-unknown-unknown -p axon-wasm

if [[ ! -f "$WASM_OUT" ]]; then
  echo "ERROR: $WASM_OUT missing after build" >&2
  exit 1
fi

SIZE=$(stat --printf='%s' "$WASM_OUT" 2>/dev/null || stat -f%z "$WASM_OUT")
echo "axon_wasm_bytes=${SIZE}"

if command -v node >/dev/null 2>&1; then
  node -e '
const fs = require("fs");
const wasm = fs.readFileSync(process.argv[1]);
WebAssembly.instantiate(wasm, { env: { axon_host_await: () => -1 } }).then(({instance}) => {
  const e = instance.exports;
  function runAx(src) {
    const bytes = new TextEncoder().encode(src);
    const ptr = e.axon_alloc(bytes.length);
    new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
    const t0 = performance.now();
    const code = e.axon_eval(ptr, bytes.length);
    const dt = (performance.now() - t0).toFixed(2);
    const out = new TextDecoder().decode(new Uint8Array(e.memory.buffer, e.axon_output_ptr(), e.axon_output_len()));
    return { code, dt, out };
  }
  const ok = runAx("fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); }\nfn main() -> i64 { println(to_str(fib(10))); return 0; }\n");
  if (ok.code !== 0 || ok.out !== "55\n") {
    console.error("FAIL ok:", ok);
    process.exit(1);
  }
  const bad = runAx("fn main() -> i64 { let x: i64 = \"bad\"; return x; }\n");
  if (bad.code !== 2 || !bad.out.includes("error[E")) {
    console.error("FAIL bad:", bad);
    process.exit(1);
  }
  console.log("node_wasm_fib10_ms=" + ok.dt + " type_err_refused=true");
});
' "$WASM_OUT"
fi

echo "AXON_POD_WASM_OK"
