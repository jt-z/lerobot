#!/usr/bin/env python
"""咖啡订单 HTTP/JSON 收单接口：把外部订单投进 order_fsm.OrderFSM 串行执行。

对客户/上位机/语音程序的统一入口。收到订单后先校验、入队，由单 worker 逐个跑状态机
（机械臂只能串行，同时只能做一单）。语音程序、菜单点击、上位机都往这里 POST，避免各自拼
run_subtask.sh。

接口::

    POST /order             body: {"drink":"espresso","volume":"small","bean":1,"area":2}
                            → 202 {"order_id":"...","status":"queued"}
    GET  /order/<id>        → {"order_id":"...","status":"done","result":{...}}
    GET  /orders            → 最近若干单的状态列表
    GET  /health            → {"ok":true,"busy":false,"queue":0}

用法::

    python order_api.py --port 8770 --socket /path/coffee_agent.sock --ckpt /path/model
    bash run_order_api.sh

默认端口 8770；默认 socket 走 B601_AGENT_SOCKET，权重走 B601_ORDER_MODEL。
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from order_fsm import FSMConfig, Order, OrderFSM

MAX_RECENT = 200


class _Store:
    """内存订单状态表；单 worker 串行执行，worker 里写结果。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.orders: "OrderedDict[str, dict]" = OrderedDict()

    def put(self, order_id: str, status: dict) -> None:
        with self._lock:
            self.orders[order_id] = status
            while len(self.orders) > MAX_RECENT:
                self.orders.popitem(last=False)

    def get(self, order_id: str) -> dict | None:
        with self._lock:
            return self.orders.get(order_id)

    def list_recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            items = list(self.orders.values())[-limit:]
        return list(reversed(items))


class _Worker:
    def __init__(self, fsm: OrderFSM, store: _Store) -> None:
        self.fsm = fsm
        self.store = store
        self.q: queue.Queue[tuple[str, Order]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="order-worker", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            order_id, order = self.q.get()
            store = self.store
            store.put(order_id, {"order_id": order_id, "status": "running",
                                 "order": _order_dict(order)})
            try:
                result = self.fsm.run(order)
                status = "done" if result["result"] == "ok" else "failed"
                store.put(order_id, {"order_id": order_id, "status": status,
                                     "order": _order_dict(order), "result": result})
            except Exception as exc:  # noqa: BLE001 - 单子任务异常不拖垮服务
                store.put(order_id, {"order_id": order_id, "status": "error",
                                     "order": _order_dict(order),
                                     "error": f"{type(exc).__name__}: {exc}"})

    def submit(self, order: Order) -> str:
        order_id = order.order_id or uuid.uuid4().hex[:12]
        order.order_id = order_id
        self.store.put(order_id, {"order_id": order_id, "status": "queued",
                                  "order": _order_dict(order)})
        self.q.put((order_id, order))
        return order_id

    @property
    def queue_size(self) -> int:
        return self.q.qsize()


def _order_dict(order: Order) -> dict:
    return {
        "drink": order.drink, "volume": order.volume, "bean": order.bean,
        "area": order.area, "retry": order.retry, "timeout_s": order.timeout_s,
        "brew_wait_s": order.brew_wait_s,
    }


class Handler(BaseHTTPRequestHandler):
    worker: _Worker | None = None
    store: _Store | None = None

    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        sys.stderr.write(f"[api] {self.address_string()} {fmt % args}\n")

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            raise ValueError("缺少请求体")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        assert self.store is not None
        if path == "/health":
            assert self.worker is not None
            self._send_json(200, {"ok": True, "busy": self.worker.queue_size > 0,
                                  "queue": self.worker.queue_size})
            return
        if path == "/orders":
            self._send_json(200, {"orders": self.store.list_recent()})
            return
        if path.startswith("/order/"):
            order_id = path.rsplit("/", 1)[-1]
            rec = self.store.get(order_id)
            if rec is None:
                self._send_json(404, {"error": "not_found", "order_id": order_id})
            else:
                self._send_json(200, rec)
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/order":
            self._send_json(404, {"error": "not_found"})
            return
        try:
            data = self._read_json()
            order = Order.from_dict(data)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": "bad_request", "message": str(exc)})
            return
        assert self.worker is not None
        order_id = self.worker.submit(order)
        self._send_json(202, {"order_id": order_id, "status": "queued"})


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="咖啡订单 HTTP 接口")
    p.add_argument("--port", type=int, default=int(os.environ.get("B601_ORDER_API_PORT", "8770")))
    p.add_argument("--host", default=os.environ.get("B601_ORDER_API_HOST", "0.0.0.0"))
    p.add_argument("--socket", default="", help="agent socket（默认 B601_AGENT_SOCKET）")
    p.add_argument("--ckpt", default="", help="pi05 权重（默认 B601_ORDER_MODEL）")
    p.add_argument("--dry-run", action="store_true", help="状态机只打印计划，不动机器人")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = FSMConfig()
    if args.socket:
        cfg.socket = __import__("os").path.expanduser(args.socket)
    if args.ckpt:
        cfg.ckpt = __import__("os").path.expanduser(args.ckpt)

    fsm = OrderFSM(cfg, dry_run=args.dry_run)
    store = _Store()
    worker = _Worker(fsm, store)
    Handler.worker = worker
    Handler.store = store

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[api] 咖啡订单接口已启动：http://{args.host}:{args.port}  "
          f"socket={cfg.socket}  ckpt={cfg.ckpt}  dry_run={args.dry_run}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
