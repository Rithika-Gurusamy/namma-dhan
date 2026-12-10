import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from main import graph
from memory import ingest_pdf, list_uploaded_pdfs

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}


class ChatRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the HTML/CSS/JS UI and JSON chat/PDF-upload APIs."""

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, rel_path: str):
        target = (STATIC_DIR / rel_path.lstrip("/")).resolve()
        if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        content = target.read_bytes()
        content_type = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_body(self, max_bytes: int) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if not raw_length or not raw_length.isdigit():
            raise ValueError("Missing or invalid Content-Length header.")
        length = int(raw_length)
        if length <= 0:
            raise ValueError("Request body cannot be empty.")
        if length > max_bytes:
            raise OverflowError(f"File exceeds {max_bytes // (1024 * 1024)} MB limit.")
        return self.rfile.read(length)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_static("ui.html")
        elif path == "/api/documents":
            self._send_json(HTTPStatus.OK, {"documents": list_uploaded_pdfs()})
        else:
            self._send_static(path)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/upload":
            self._handle_upload()
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def _handle_chat(self):
        try:
            raw = self._read_body(1024 * 1024)
            data = json.loads(raw.decode("utf-8"))
            message = (data.get("message") or "").strip()
            if not message:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message cannot be empty."})
                return
            raw_lambda = data.get("lambda_mult", 0.6)
            try:
                lambda_mult = max(0.0, min(1.0, float(raw_lambda)))
            except (TypeError, ValueError):
                lambda_mult = 0.6
            result = graph.invoke({"user_input": message, "lambda_mult": lambda_mult})
            self._send_json(
                HTTPStatus.OK,
                {
                    "response": result["response"],
                    "sources": result.get("sources", []),
                },
            )
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _handle_upload(self):
        try:
            pdf_bytes = self._read_body(MAX_UPLOAD_BYTES)
            raw_name = self.headers.get("X-Filename", "document.pdf")
            filename = Path(unquote(raw_name)).name or "document.pdf"
            if not filename.lower().endswith(".pdf") or not pdf_bytes.startswith(b"%PDF-"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Please upload a valid PDF file."})
                return
            info = ingest_pdf(filename, pdf_bytes)
            self._send_json(HTTPStatus.OK, {"status": "ok", **info})
        except OverflowError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def run(host: str = "127.0.0.1", port: int = 8000):
    port = int(os.getenv("PORT", port))
    server = ThreadingHTTPServer((host, port), ChatRequestHandler)
    print(f"Server running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run()
