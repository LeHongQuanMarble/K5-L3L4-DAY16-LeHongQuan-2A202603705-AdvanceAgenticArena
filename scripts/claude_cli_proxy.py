#!/usr/bin/env python3
"""Proxy OpenAI-compatible -> `claude -p` (CHỈ để luyện tập, không phải đường chấm điểm).

Chạy:   python3 scripts/claude_cli_proxy.py --port 8787 [--model sonnet]
Rồi:    ARENA_BASE_URL=http://127.0.0.1:8787 ARENA_API_KEY=x ARENA_MODEL=claude-cli \
        python3 scripts/run_practice.py --model real --prompt-addendum --brief <id>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "sonnet"
LOG = None  # --log <file>: ghi lại output của mô hình để gỡ lỗi
CWD = tempfile.mkdtemp(prefix="claude-proxy-")  # thư mục trung tính, không nạp CLAUDE.md của dự án


def ask_claude(messages: list[dict]) -> str:
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    turns = [m for m in messages if m.get("role") != "system"]
    transcript = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in turns)
    prompt = (
        "Dưới đây là hội thoại đến hiện tại. Hãy viết ĐÚNG lượt assistant kế tiếp, "
        "theo đúng giao thức trong system prompt, không thêm nhãn [assistant].\n\n"
        + transcript
    )
    cmd = [
        "claude", "-p", "--model", MODEL, "--tools", "", "--no-session-persistence",
        "--disable-slash-commands", "--setting-sources", "",
        "--system-prompt", system or "Bạn là một trợ lý.",
    ]
    out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=CWD, timeout=180)
    if out.returncode != 0:
        raise RuntimeError(f"claude -p thoát {out.returncode}: {out.stderr[:300]}")
    return out.stdout.strip()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        try:
            text = ask_claude(body.get("messages", []))
            if LOG:
                with open(LOG, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"n_messages": len(body.get("messages", [])), "output": text}, ensure_ascii=False) + "\n")
            chars = sum(len(m.get("content", "")) for m in body.get("messages", []))
            payload = {
                "choices": [{"message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": chars // 4, "completion_tokens": max(1, len(text) // 4)},
            }
            code = 200
        except Exception as exc:  # noqa: BLE001 - proxy: báo lỗi về cho client
            payload, code = {"error": str(exc)}, 500
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):  # im lặng
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    MODEL = a.model
    LOG = a.log
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
