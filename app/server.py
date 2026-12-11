"""零依赖 HTTP 服务（标准库 http.server）。

路由
====
GET    /                       静态首页
GET    /static/<file>          静态资源
GET    /api/health             健康检查
GET    /api/state              全量快照（版号/会话/批次）
POST   /api/reset              清空全部内存状态

POST   /api/versions           发布权重向量与正温度，版号单调推进
GET    /api/versions           版号列表

POST   /api/sessions           建会话（锁定版号、正整数抽样额、种子）
GET    /api/sessions           会话列表

POST   /api/batches            按批号合入样本（原子校验，拒收保原态）
GET    /api/batches            批次列表
DELETE /api/batches/<batch_id> 撤回批次，释放样本号

GET    /api/sessions/<id>/evaluation?limit=N   离策评估结果
       （limit 可选非负整数：只返回占比降序前 N 条 samples 明细，
        估值 / 最大占比 / 复审序仍按全库计算）
"""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from app.core import (
    ConflictError,
    NotFoundError,
    Store,
    ValidationError,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


class ApiHandler(BaseHTTPRequestHandler):
    store = Store()  # 类级共享；Store 内部自带线程锁。

    # ---- 通用收发 ------------------------------------------------------- #

    def _send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, code: str, message: str) -> None:
        self._send_json({"error": code, "message": message}, status)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValidationError("Content-Length 非法") from exc
        if length <= 0:
            raise ValidationError("请求体必须是 JSON 对象")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValidationError("请求体读取不完整")
        try:
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"JSON 解析失败：{exc}") from exc
        if not isinstance(payload, dict):
            raise ValidationError("请求体必须是 JSON 对象")
        return payload

    def _query_limit(self):
        """解析评估接口的 ``?limit=N``；缺省返回 None（全量明细）。

        只接受非负整数（数字字面量，不接受符号 / 小数 / 空串）；
        非法值抛 ``ValidationError``（HTTP 400）。
        """
        raw = parse_qs(
            urlparse(self.path).query, keep_blank_values=True
        ).get("limit")
        if raw is None:
            return None
        if len(raw) != 1:
            raise ValidationError("limit 只能给出一次")
        text = raw[0]
        if not text or not text.isascii() or not text.isdigit():
            raise ValidationError("limit 必须是非负整数")
        return int(text)

    def _handle_domain_error(self, exc: Exception) -> None:
        if isinstance(exc, NotFoundError):
            self._send_error(404, "not_found", str(exc))
        elif isinstance(exc, ConflictError):
            self._send_error(409, "conflict", str(exc))
        elif isinstance(exc, ValidationError):
            self._send_error(400, "validation_error", str(exc))
        else:
            logging.getLogger("ope.server").exception("未预期的服务端错误")
            self._send_error(500, "internal_error", "服务端内部错误")

    # ---- 路由 ----------------------------------------------------------- #

    def do_GET(self) -> None:  # noqa: N802 (标准库命名)
        try:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return
            if path == "/api/health":
                self._send_json({"status": "ok"})
            elif path == "/api/state":
                self._send_json(self.store.snapshot())
            elif path == "/api/versions":
                self._send_json({"versions": self.store.list_versions()})
            elif path == "/api/sessions":
                self._send_json({"sessions": self.store.list_sessions()})
            elif path == "/api/batches":
                self._send_json({"batches": self.store.list_batches()})
            elif path.startswith("/api/sessions/") and path.endswith("/evaluation"):
                session_id = unquote(path[len("/api/sessions/"): -len("/evaluation")])
                limit = self._query_limit()
                self._send_json(self.store.evaluate(session_id, limit))
            else:
                self._send_error(404, "not_found", f"无此路由：{path}")
        except Exception as exc:  # 领域错误转响应，其余走默认 500
            self._handle_domain_error(exc)

    def do_POST(self) -> None:  # noqa: N802
        try:
            path = urlparse(self.path).path
            payload = self._read_json()
            if path == "/api/reset":
                self._send_json(self.store.reset())
            elif path == "/api/versions":
                self._send_json(
                    self.store.publish_version(
                        payload.get("weights"), payload.get("temperature")
                    ),
                    status=201,
                )
            elif path == "/api/sessions":
                self._send_json(
                    self.store.create_session(
                        payload.get("version_id"),
                        payload.get("sample_quota"),
                        payload.get("seed"),
                    ),
                    status=201,
                )
            elif path == "/api/batches":
                result = self.store.ingest_batch(
                    payload.get("batch_id"), payload.get("samples")
                )
                self._send_json(result, status=201)
            else:
                self._send_error(404, "not_found", f"无此路由：{path}")
        except Exception as exc:
            self._handle_domain_error(exc)

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            path = urlparse(self.path).path
            if path.startswith("/api/batches/"):
                batch_id = unquote(path[len("/api/batches/"):])
                self._send_json(self.store.withdraw_batch(batch_id))
            else:
                self._send_error(404, "not_found", f"无此路由：{path}")
        except Exception as exc:
            self._handle_domain_error(exc)

    # ---- 静态资源 ------------------------------------------------------- #

    def _serve_static(self, relative: str) -> None:
        # 防目录穿越。
        target = (STATIC_DIR / relative).resolve()
        if STATIC_DIR not in target.parents and target != STATIC_DIR:
            self._send_error(403, "forbidden", "非法路径")
            return
        if not target.is_file():
            self._send_error(404, "not_found", f"静态资源不存在：{relative}")
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(target.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # 静音默认访问日志，保留错误日志。
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        logging.getLogger("ope.server").debug("%s - %s", self.address_string(), fmt % args)


def _reject_constant(value: str):
    # 拒绝 NaN / Infinity 字面量进入服务端。
    raise ValidationError(f"不接受 JSON 特殊常量：{value}")


def create_server(host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), ApiHandler)
    # 请求线程按需创建、用完即退；避免大库评估并发时线程堆积。
    server.daemon_threads = True
    return server


def main() -> None:
    import os

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host, port)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("ope.server").info("离策评估服务监听 http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
