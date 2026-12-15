"""Serve the Qayyim UI and its local Hadith RAG API."""

import argparse
import json
import logging
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


WEB_ROOT = Path(__file__).resolve().parent
RAG_ROOT = WEB_ROOT.parent / "hadith_rag"
sys.path.insert(0, str(RAG_ROOT / "src"))

from hadith_rag.cli import _make_services, run_detailed

LOGGER = logging.getLogger("qayyim_web")
MAX_REQUEST_BYTES = 16_384
MAX_QUERY_LENGTH = 4_000
MAX_HISTORY_MESSAGES = 4


def make_handler(router, retrieval, answer_generator):
    class QayyimHandler(BaseHTTPRequestHandler):
        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return

            relative_path = unquote(path.lstrip("/")) or "index.html"
            try:
                file_path = (WEB_ROOT / relative_path).resolve(strict=True)
                file_path.relative_to(WEB_ROOT.resolve())
            except (OSError, ValueError):
                self.send_error(404)
                return
            if not file_path.is_file():
                self.send_error(404)
                return

            content_type, _ = mimetypes.guess_type(str(file_path))
            content_type = content_type or "application/octet-stream"
            if content_type.startswith("text/") or content_type in {
                "application/javascript",
                "application/json",
            }:
                content_type += "; charset=utf-8"
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if urlsplit(self.path).path != "/api/chat":
                self._send_json(404, {"error": "المسار المطلوب غير موجود."})
                return
            if "application/json" not in self.headers.get("Content-Type", ""):
                self._send_json(415, {"error": "يجب إرسال الطلب بصيغة JSON."})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "حجم الطلب غير صالح."})
                return
            if content_length < 1:
                self._send_json(400, {"error": "الطلب فارغ."})
                return
            if content_length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "حجم السؤال أكبر من الحد المسموح."})
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "تعذر قراءة بيانات الطلب."})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "صيغة الطلب غير صالحة."})
                return
            if payload.get("mode") != "hadith":
                self._send_json(
                    422,
                    {"error": "خدمة تشكيل النص غير مربوطة بعد. اختر وضع أسئلة الحديث."},
                )
                return

            query = payload.get("text")
            if not isinstance(query, str) or not query.strip():
                self._send_json(400, {"error": "اكتب سؤال الحديث أولًا."})
                return
            if len(query) > MAX_QUERY_LENGTH:
                self._send_json(413, {"error": "السؤال أطول من الحد المسموح."})
                return
            history = payload.get("history", [])
            if not isinstance(history, list):
                self._send_json(400, {"error": "سجل المحادثة غير صالح."})
                return
            history = history[-MAX_HISTORY_MESSAGES:]
            if any(
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("text"), str)
                or len(message["text"]) > MAX_QUERY_LENGTH
                for message in history
            ):
                self._send_json(400, {"error": "رسائل سجل المحادثة غير صالحة."})
                return

            try:
                details = run_detailed(
                    query.strip(),
                    router,
                    retrieval,
                    answer_generator,
                    history=history or None,
                )
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code in {429, 503, 504}:
                    LOGGER.warning("LLM provider temporarily unavailable: %s", exc)
                    self._send_json(
                        503,
                        {
                            "error": "الخدمة الخارجية مشغولة مؤقتا. "
                            "حاول إرسال السؤال مرة أخرى."
                        },
                    )
                    return
                LOGGER.exception("Hadith RAG request failed")
                self._send_json(
                    500,
                    {"error": "تعذر تنفيذ طلب الحديث. راجع سجل الخادم."},
                )
                return

            result = details["retrieval"]
            response = {
                "answer": details["answer"],
                "status": result.get("status"),
                "retrieved_count": len(result.get("results", [])),
                "gate": details["gate"],
            }
            if payload.get("debug") is True:
                routed = details["routed"]
                routed_data = (
                    routed.model_dump()
                    if hasattr(routed, "model_dump")
                    else routed.dict()
                )
                response["debug"] = {
                    "router": routed_data,
                    "retrieval": result.get("debug", {}),
                    "candidates": [
                        {
                            "rank": rank,
                            "id": item["record"]["id"],
                            "score": item.get("score"),
                            "hadith_text": item["record"]["arabic_norm"],
                            "book": item["record"]["book"],
                            "grade": item["record"]["grade"],
                        }
                        for rank, item in enumerate(result.get("results", []), 1)
                    ],
                }
            self._send_json(200, response)

        def log_message(self, format_string, *args):
            LOGGER.info("%s - %s", self.address_string(), format_string % args)

    return QayyimHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    services = _make_services(
        argparse.Namespace(
            database=None,
            backend="local-e5",
            lexical_only=False,
            qdrant=None,
        )
    )
    sqlite, qdrant, router, retrieval, answer_generator = services
    server = HTTPServer(
        (args.host, args.port),
        make_handler(router, retrieval, answer_generator),
    )
    LOGGER.info("Qayyim UI and Hadith RAG API ready at http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping Qayyim server")
    finally:
        server.server_close()
        sqlite.close()
        if qdrant is not None:
            qdrant.close()


if __name__ == "__main__":
    main()
