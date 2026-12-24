# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise JSON, SSE and rejected handoffs over loopback with two local HTTP fixtures."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

host = "127.0.0.1"
seen = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rid = "cmpl-" + self.headers["X-Request-Id"]
        assert self.path == "/v1/completions"
        seen.append(self.server.role)
        if self.server.role == "P":
            assert (
                not body["stream"]
                and body["max_tokens"] == 1
                and body["kv_transfer_params"]["do_remote_decode"]
            )
            layout = dict(
                layout_version=1,
                group_id=2,
                physical_block_size=128,
                window_size=128,
                in_flight_tokens=6,
                blocks_per_allocation=2,
                pool_type="private",
                allocation_handle=0,
                valid_length=2,
                confirmed_length=2,
                window_start=0,
                first_page_offset=0,
                last_page_valid_length=2,
                page_order=[1],
            )
            params = dict(
                remote_host=host,
                remote_engine_id="engine",
                remote_port=4000,
                remote_ptp_size=1,
                remote_multi_nodes_meta_mapping={},
                last_token_id=1,
                num_prompt_blocks=1,
                remote_block_ids=[[3], [4], [1], [1]],
                private_circle_layout=layout,
                do_remote_prefill=True,
                do_remote_decode=False,
                remote_request_id=rid + "-0" if body["prompt"][0] != 9 else "wrong",
            )
            result = json.dumps(dict(id=rid, kv_transfer_params=params))
        else:
            assert body["kv_transfer_params"]["remote_request_id"] == rid + "-0"
            assert body["max_tokens"] == 5
            result = json.dumps(
                {"id": rid, "choices": [{"index": 0, "text": "hello", "finish_reason": "stop"}]}
            )
            if body["stream"]:
                result = "data: " + result + "\n\ndata: [DONE]\n\n"
        data = result.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if body["stream"] else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(role):
    s = ThreadingHTTPServer((host, 0), Handler)
    s.role = role
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def main():
    assert __debug__ and not os.environ.get("TASK_DEVICE")
    p, d = serve("P"), serve("D")
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        AX_D_PREFIX_TIE="1",
        no_proxy=host,
        NO_PROXY=host,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        CUDA_VISIBLE_DEVICES="-1",
        ASCEND_RT_VISIBLE_DEVICES="-1",
    )
    env.pop("OPENAI_API_KEY", None)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "pd_proxy.py"),
            "--host",
            host,
            "--port",
            str(port),
            "--prefiller-hosts",
            host,
            "--prefiller-ports",
            str(p.server_port),
            "--decoder-hosts",
            host,
            "--decoder-ports",
            str(d.server_port),
            "--log-level",
            "ERROR",
        ],
        env=env,
    )
    try:
        with httpx.Client(base_url=f"http://{host}:{port}", trust_env=False, timeout=5) as c:
            for _ in range(100):
                assert proc.poll() is None
                try:
                    if c.get("/healthcheck").json()["status"] == "ok":
                        break
                except httpx.ConnectError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("proxy readiness timeout")
            for stream, first, status in [(False, 1, 200), (True, 1, 200), (False, 9, 502), (False, 1, 200)]:
                res = c.post(
                    "/v1/completions",
                    json=dict(
                        model="deepseek-v41", prompt=[first, 2, 3], temperature=0, max_tokens=5, stream=stream
                    ),
                )
                assert res.status_code == status, (res.status_code, res.text[:300])
                if status == 200:
                    assert "hello" in res.text and ("[DONE]" in res.text) == stream
                print("PASS", "SSE" if stream else "JSON", status)
            assert seen == list("PDPDPPD"), seen
            for _ in range(50):
                if c.get("/healthcheck").json()["request_num"] == 0:
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("proxy reservation leak")
            print("PASS rejected stale producer before decode and drained all requests")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for s in (p, d):
            s.shutdown()
            s.server_close()


if __name__ == "__main__":
    main()
