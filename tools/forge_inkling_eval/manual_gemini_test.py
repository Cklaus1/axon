#!/usr/bin/env python3
import json
import sys
import os
import urllib.request
import threading
import time
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusen_router

def mock_handle_inference(self, shape, body, in_hdrs, stream_writer=None):
    import uuid
    oai_obj = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "cereworld"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello from mock engine!"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }
    return 200, "application/json", json.dumps(oai_obj).encode("utf-8"), {"X-Fusen-Tier": "tier_0_local"}

fusen_router.FusenRouterEngine.handle_inference = mock_handle_inference

def run_test():
    engine = fusen_router.FusenRouterEngine(gpu0_url="mock://", loopgate_url="mock://", start_poller=False)
    Handler = fusen_router.make_handler(engine)
    server = ThreadingHTTPServer(("127.0.0.1", 18998), Handler)
    
    t = threading.Thread(target=server.serve_forever)
    t.start()

    try:
        time.sleep(0.2)
        # 1. countTokens
        req = urllib.request.Request("http://127.0.0.1:18998/v1beta/models/cereworld:countTokens", data=json.dumps({"contents": [{"parts": [{"text": "hello"}]}]}).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            assert data.get("totalTokens") == 1, f"Expected totalTokens=1, got {data}"
            print("PASS: countTokens")

        # 2. generateContent
        req = urllib.request.Request("http://127.0.0.1:18998/v1beta/models/cereworld:generateContent", data=json.dumps({"contents": [{"parts": [{"text": "hello"}]}]}).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            assert data["candidates"][0]["content"]["parts"][0]["text"] == "Hello from mock engine!", f"Got: {data}"
            print("PASS: generateContent")

        # 3. streamGenerateContent (SSE)
        req = urllib.request.Request("http://127.0.0.1:18998/v1beta/models/cereworld:streamGenerateContent?alt=sse", data=json.dumps({"contents": [{"parts": [{"text": "hello"}]}]}).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            line = resp.readline()
            assert line.startswith(b"data: "), f"Got: {line}"
            payload = json.loads(line[6:].strip())
            assert payload["candidates"][0]["content"]["parts"][0]["text"] == "Hello from mock engine!", f"Got: {payload}"
            print("PASS: streamGenerateContent SSE")

        # 4. /v1beta/models
        req = urllib.request.Request("http://127.0.0.1:18998/v1beta/models")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            assert "models" in data
            print("PASS: GET /v1beta/models")

    finally:
        server.shutdown()
        t.join()

if __name__ == "__main__":
    run_test()