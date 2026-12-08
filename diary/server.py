"""Local-only web server (standard library). Listens on 127.0.0.1, with an optional passcode lock."""
import hashlib
import hmac
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import llm
from .engine import Diary

PAGE = Path(__file__).with_name("static") / "index.html"


def _hash(code, salt):
    return hashlib.pbkdf2_hmac("sha256", code.encode(), bytes.fromhex(salt), 200_000).hex()


def make_server(diary, port=8000):
    tokens = set()

    def stored():
        r = diary.q("SELECT v FROM settings WHERE k='pass'")
        return r[0]["v"] if r else None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def do_GET(self):
            if not self.local():
                return self.send(403, {"error": "local access only"})
            if self.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.local() or "application/json" not in self.headers.get("Content-Type", ""):
                return self.send(403, {"error": "forbidden"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with diary.lock:
                    self.send(*self.route(self.path, body))
            except (ValueError, KeyError, llm.LLMError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                self.send(500, {"error": f"{type(e).__name__}: {e}"})

        def route(self, path, b):
            saved = stored()
            authed = not saved or self.headers.get("X-Token") in tokens
            if path == "/api/status":
                return 200, {"locked": not authed, "has_pass": bool(saved), "ai": llm.provider(),
                             "sbert": bool(diary.embedder), "deberta": bool(diary.nli)}
            if path == "/api/unlock":
                salt, digest = saved.split(":") if saved else ("", "")
                if saved and hmac.compare_digest(_hash(b.get("code", ""), salt), digest):
                    token = secrets.token_hex(16)
                    tokens.add(token)
                    return 200, {"token": token}
                return 401, {"error": "Wrong passcode."}
            if not authed:
                return 401, {"error": "locked"}
            if path == "/api/passcode":
                code = b.get("code", "")
                if len(code) < 4:
                    raise ValueError("Use at least 4 characters.")
                salt = secrets.token_hex(16)
                diary.run("INSERT OR REPLACE INTO settings VALUES('pass',?)", f"{salt}:{_hash(code, salt)}")
                tokens.clear()
                token = secrets.token_hex(16)
                tokens.add(token)
                return 200, {"token": token}
            if path == "/api/lock":
                tokens.clear()
                return 200, {}
            if path == "/api/add":
                return 200, diary.add(b.get("text"), b.get("day"), b.get("source", "me"))
            if path == "/api/analyse":
                return 200, diary.analyse(int(b["id"]))
            if path == "/api/entries":
                return 200, diary.entries()
            if path == "/api/memories":
                return 200, diary.memories()
            if path == "/api/ask":
                return 200, {"answer": diary.ask(b.get("question"))}
            if path == "/api/resolve":
                diary.resolve(int(b["id"]), b.get("choice"))
                return 200, {}
            if path == "/api/delete":
                diary.delete(int(b["id"]))
                return 200, {}
            return 404, {"error": "not found"}

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    port = int(os.getenv("DIARY_PORT", "8000"))
    print("Loading (the first run may download models; this can take a few minutes)...")
    diary = Diary(os.getenv("DIARY_DB", "diary.db"))
    server = make_server(diary, port)
    print(f"AI: {llm.provider() or 'NOT CONFIGURED - see .env'}")
    print(f"Open your diary at  http://127.0.0.1:{port}   (Ctrl+C to stop)")
    server.serve_forever()
