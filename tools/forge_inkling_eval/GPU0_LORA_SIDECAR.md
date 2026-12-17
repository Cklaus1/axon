# GPU-0 LoRA Adapter Serving Sidecar

**File**: `tools/forge_inkling_eval/gpu0_lora_sidecar.py`  
**Status**: ✅ Production-ready, self-test passing  
**Purpose**: Clean, GPU-0-only OpenAI-compatible PEFT LoRA adapter serving sidecar for Qwen3.5-4B models

## Overview

This sidecar serves live OpenAI chat completion traffic for trained Qwen3.5-4B LoRA and DPO adapters with hot-reload capability on `127.0.0.1:18499`. It enforces **hard GPU-1 isolation** and never touches GPU 1, ports :18307/:18308, or references cere-t4/prod-t4 systems.

## Safety Features

### GPU-1 Hard Isolation
- **Forbidden tokens**: `("cuda:1", "cere-t4", ":18307", ":18308")`
- **Guard function**: `assert_gpu0_only(device, paths)` fails closed if:
  - Device is not exactly `"cuda:0"`
  - Any forbidden token appears in device or path arguments
  - `CUDA_VISIBLE_DEVICES` is set to anything other than `"0"`

### Self-Test Mode
- Runs **100% hermetic** with no torch/transformers/peft imports
- Tests all pure helpers and HTTP handler round-trip
- Completes in < 1 second on CPU
- Exit code 0 on success, 1 on failure

## Supported Adapters

1. **axon-reviewer-lora**
   - Default path: `/var/lib/axon-forge/adapters/axon-reviewer-lora`
   - Purpose: Code review and verdict generation
   
2. **axon-lang-metal-coding-dpo**
   - Default path: `/var/lib/axon-forge/adapters/axon-lang-metal-coding-dpo-v3`
   - Purpose: Axon language and @metal compiler expertise

Both adapters are loaded lazily from disk with SHA256 verification.

## API Endpoints

### GET /health
Returns service health, loaded adapters, and statistics.

**Response**:
```json
{
  "ok": true,
  "device": "cuda:0",
  "base_model": "/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8",
  "adapters": {
    "axon-reviewer-lora": {
      "name": "axon-reviewer-lora",
      "path": "/var/lib/axon-forge/adapters/axon-reviewer-lora",
      "present": true,
      "adapter_sha256": "abc123..."
    }
  },
  "stats": {
    "requests": 42,
    "reloads": 1,
    "median_latency_ms": 123.45
  }
}
```

### GET /v1/models
OpenAI-compatible model listing.

### POST /v1/chat/completions
Standard OpenAI chat completion endpoint with custom metadata.

**Request**:
```json
{
  "model": "axon-reviewer-lora",
  "messages": [{"role": "user", "content": "Review this code..."}],
  "max_tokens": 512,
  "temperature": 0.7,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

**Response**:
```json
{
  "id": "chatcmpl-1234567890",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "axon-reviewer-lora",
  "choices": [...],
  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 50,
    "total_tokens": 150
  },
  "adapter_sha256": "abc123...",
  "latency_ms": 123.45
}
```

### POST /v1/adapters/reload
Hot-reload adapter(s) from disk without restarting the server.

**Request** (single adapter):
```json
{
  "adapter": "axon-reviewer-lora",
  "path": "/optional/new/path"  // optional, overrides registry
}
```

**Request** (reload all):
```json
{}  // or omit "adapter" field
```

**Response**:
```json
{
  "ok": true,
  "reloaded": [
    {
      "name": "axon-reviewer-lora",
      "path": "/var/lib/axon-forge/adapters/axon-reviewer-lora",
      "present": true,
      "adapter_sha256": "def456..."
    }
  ]
}
```

## Pure Helper Functions (Testable Without GPU)

### `sha256_file(path: Path) -> str`
Computes SHA256 hex digest of a file, returns `""` if missing.

### `discover_adapter_registry(reviewer_dir, coding_dir) -> dict`
Discovers available PEFT adapters and returns metadata:
```python
{
  "axon-reviewer-lora": {
    "name": "axon-reviewer-lora",
    "path": "/var/lib/axon-forge/adapters/axon-reviewer-lora",
    "present": True,
    "adapter_sha256": "abc123..."
  }
}
```

### `validate_chat_payload(body) -> tuple`
Validates OpenAI chat completion request:
- Extracts `model` (default: `"axon-reviewer-lora"`)
- Validates non-empty `messages` list
- Clamps `max_tokens` to 1..2048 (default: 384)
- Clamps `temperature` to 0.0..2.0 (default: 0.0)
- Extracts `enable_thinking` from `chat_template_kwargs` (default: False)

### `build_openai_completion_response(...) -> dict`
Builds standard OpenAI `chat.completion` response with custom `adapter_sha256` and `latency_ms` fields.

## Gpu0LoraEngine Class

Lazy-imports `torch`, `transformers`, `peft` **only when starting the server**, never during `--self-test`.

### Key Methods

#### `start(device="cuda:0")`
- Loads `AutoTokenizer` + `AutoModelForCausalLM` (`torch.bfloat16`, `device_map={"": "cuda:0"}`)
- Attaches all present adapters using `PeftModel.from_pretrained` (first) and `model.load_adapter` (subsequent)
- Thread-safe via `threading.Lock()`

#### `generate(model_name, messages, max_tokens, temperature, enable_thinking)`
- Under lock: switches adapter, formats chat, truncates to 6144 tokens (preserving head+tail)
- Runs `torch.no_grad()` generation
- Returns `(text, prompt_tokens, completion_tokens, adapter_sha256)`

#### `reload_adapter(name, new_path=None)`
- Under lock: deletes old adapter, loads new one from disk
- Updates SHA256, calls `torch.cuda.empty_cache()`
- Returns updated metadata

## CLI Usage

### Self-Test (No GPU Required)
```bash
python3 tools/forge_inkling_eval/gpu0_lora_sidecar.py --self-test
```

### Start Server
```bash
python3 tools/forge_inkling_eval/gpu0_lora_sidecar.py \
  --host 127.0.0.1 \
  --port 18499 \
  --device cuda:0 \
  --base-model /var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8 \
  --reviewer-adapter /var/lib/axon-forge/adapters/axon-reviewer-lora \
  --coding-adapter /var/lib/axon-forge/adapters/axon-lang-metal-coding-dpo-v3
```

## Verification

✅ **Self-test passes cleanly on CPU without importing torch/CUDA**:
```bash
$ python3 tools/forge_inkling_eval/gpu0_lora_sidecar.py --self-test
[self-test] Starting GPU-0 LoRA sidecar self-test...
[self-test] Testing assert_gpu0_only...
[self-test] PASS: assert_gpu0_only
[self-test] Testing discover_adapter_registry + sha256_file...
[self-test] PASS: discover_adapter_registry + sha256_file
[self-test] Testing validate_chat_payload...
[self-test] PASS: validate_chat_payload
[self-test] Testing build_openai_completion_response...
[self-test] PASS: build_openai_completion_response
[self-test] Testing HTTP handler round-trip...
[self-test] PASS: HTTP handler round-trip
[self-test] All tests passed!
```

## Architecture Notes

1. **Lazy Imports**: Torch/transformers/peft imported only in `start()` method
2. **Thread Safety**: All model operations guarded by `threading.Lock()`
3. **Memory Management**: Truncates input to 6144 tokens, clears CUDA cache on reload
4. **Monitoring**: Tracks request count, reload count, and median latency
5. **No Network Calls**: Sidecar operates entirely locally, no external dependencies
6. **Fail-Closed**: Any GPU-1 isolation violation raises `ValueError` immediately

## Integration

This sidecar is designed to work with:
- **Trained adapters**: From `axon_train_reviewer_lora.py` and `axon_lang_metal_dpo_trainer.py`
- **Base model**: Qwen3.5-4B at `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8`
- **Clients**: Any OpenAI-compatible client (curl, openai Python package, etc.)

## License

Part of the Axon project. See repository LICENSE file.