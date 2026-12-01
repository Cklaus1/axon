#!/usr/bin/env python3
"""The direct native arm's program for an OpenAI-compatible endpoint.

`forge-intel bench run --direct-generator cmd:PATH` calls PATH once per task,
with no arguments, the prompt on stdin, and reads the whole corrected file from
stdout (src/bench.rs, "The direct native arm"). This program makes ONE
chat-completions call with that prompt as the single user message and prints
the reply as the answer:

    POST $AXON_AI_BASE_URL/v1/chat/completions
    Authorization: Bearer $AXON_AI_API_KEY
    {"model": $FORGE_DIRECT_MODEL, "max_tokens": N,
     "messages": [{"role": "user", "content": <stdin>}]}

N is $AXON_CORTEX_AI_MAX_TOKENS, 1024 when unset: the cap `cortex repair
--generator ai:MODEL` sends, so the direct arm and the `cortex` arms answer
under one cap. $AXON_CORTEX_AI_REASONING_EFFORT, when set, is sent as
`reasoning_effort`, as the `cortex` arms send it.

A reply wrapped in one fenced code block is unwrapped, by the rule `cortex`
applies to its own `ai:` replies (crates/axon-cortex/src/ai.rs, `unfence`), so
a habit of fencing does not count against this arm alone.

Exit 0 with the reply on stdout; 2 when the environment is incomplete or
invalid; 3 when the reply stopped at the cap (`finish_reason` `length`),
whatever text it carries; 1 when the call failed or the reply is malformed or
empty. On any non-zero exit stdout is empty, so the harness writes nothing.
The key is never printed.

Python 3 standard library only. The harness's run deadline is the only
timeout: the program is killed at it.
"""

import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_MAX_TOKENS = 1024


def fail(code, message):
    sys.stderr.write(f"direct_openai: {message}\n")
    sys.exit(code)


def required(name):
    value = os.environ.get(name, "")
    if not value:
        fail(2, f"{name} is not set")
    return value


def max_tokens():
    raw = os.environ.get("AXON_CORTEX_AI_MAX_TOKENS")
    if raw is None:
        return DEFAULT_MAX_TOKENS
    if not raw.isascii() or not raw.isdigit() or int(raw) <= 0:
        fail(2, f"AXON_CORTEX_AI_MAX_TOKENS {raw!r} is not a whole number above 0")
    return int(raw)


def unfence(text):
    """The body of one fenced code block, or `text` unchanged."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    rest = stripped[3:]
    if "\n" not in rest:
        return text
    body = rest.split("\n", 1)[1]
    end = body.rfind("```")
    # An opening fence with no closing one is cut output, left as it is.
    return text if end < 0 else body[:end]


def main():
    base = required("AXON_AI_BASE_URL").rstrip("/")
    key = required("AXON_AI_API_KEY")
    model = required("FORGE_DIRECT_MODEL")
    cap = max_tokens()
    prompt = sys.stdin.buffer.read().decode("utf-8")

    body = {
        "model": model,
        "max_tokens": cap,
        "messages": [{"role": "user", "content": prompt}],
    }
    effort = os.environ.get("AXON_CORTEX_AI_REASONING_EFFORT")
    if effort:
        body["reasoning_effort"] = effort
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:
            raw = response.read()
    except urllib.error.HTTPError as e:
        detail = e.read()[:500].decode("utf-8", "replace")
        fail(1, f"HTTP {e.code} from the endpoint: {detail}")
    except (urllib.error.URLError, OSError) as e:
        fail(1, f"the request failed: {e}")

    try:
        reply = json.loads(raw)
        choice = reply["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        fail(1, f"the reply is not a chat completion: {raw[:500]!r}")
    if not isinstance(choice, dict):
        fail(1, "the reply's first choice is not an object")
    # Checked before the text: a reasoning model that spent the cap thinking
    # returns empty or null content.
    if choice.get("finish_reason") == "length":
        fail(3, f"reply truncated at max_tokens {cap} (finish_reason length)")
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        fail(1, "the reply is empty")
    answer = unfence(content)
    if not answer.strip():
        fail(1, "the reply is an empty code block")
    sys.stdout.write(answer)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
