import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

import trainer

WEB_ROOT = Path(__file__).parent / "web"
MAX_REQUEST_BYTES = 2_000_000
training_lock = Lock()


class Handler(BaseHTTPRequestHandler):
    def _json(self, status_code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self._json(200, trainer.status())
            return
        if path not in ("/", "/index.html"):
            self._json(404, {"error": "Not found"})
            return
        body = (WEB_ROOT / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/train", "/api/generate"):
            self._json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body must be between 1 byte and 2 MB.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            if path == "/api/train":
                if not training_lock.acquire(blocking=False):
                    self._json(409, {"error": "A training job is already running."})
                    return
                try:
                    result = trainer.train(payload.get("text"), payload.get("epochs", 5))
                finally:
                    training_lock.release()
            else:
                result = trainer.generate(payload.get("prompt"), payload.get("max_new_characters", 300))
            self._json(200, result)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"error": "Request body must contain valid UTF-8 JSON."})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except trainer.ModelUnavailableError as exc:
            self._json(409, {"error": str(exc)})
        except trainer.DependencyError as exc:
            self._json(503, {"error": str(exc)})
        except (OSError, RuntimeError) as exc:
            self._json(500, {"error": f"Unexpected server error: {exc}"})

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8080), Handler)
    print("Next AI listening at http://127.0.0.1:8080")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
