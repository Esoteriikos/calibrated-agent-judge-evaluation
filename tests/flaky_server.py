"""An HTTP server that answers like a chat endpoint, or fails in a chosen way."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Given how many requests came before and the request body, what to do.
Behaviour = Callable[[int, dict[str, Any]], tuple[Any, ...]]


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256
    behaviour: Behaviour

    def __init__(self, behaviour: Behaviour, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.behaviour = behaviour
        self.lock = threading.Lock()
        self.requests = self.active = self.peak = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # clients hanging up is part of the tests


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        with s.lock:
            number = s.requests
            s.requests += 1
            s.active += 1
            s.peak = max(s.peak, s.active)
        try:
            self._act(*s.behaviour(number, body))
        finally:
            with s.lock:
                s.active -= 1

    def _send(self, status: int, data: bytes, headers: dict[str, str], claim: int = 0) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(data) + claim))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _act(self, kind: str, *args: Any) -> None:
        if kind == "reply":
            text, delay = (*args, 0.0)[:2]
            time.sleep(delay)
            word = text.split()[0]
            other = "FAIL" if word == "PASS" else "PASS"
            top = [{"token": word, "logprob": -0.2}, {"token": other, "logprob": -1.7}]
            token = {"token": word, "top_logprobs": top}
            choice = {"message": {"content": text}, "logprobs": {"content": [token]}}
            self._send(200, json.dumps({"choices": [choice]}).encode(), {})
        elif kind == "status":
            status, headers = (*args, {})[:2]
            self._send(status, b"no", headers)
        elif kind == "body":
            self._send(200, args[0], {})
        elif kind == "cut":  # promise more bytes than are sent, then hang up
            self._send(200, b'{"choices": [', {}, claim=500)
            self.close_connection = True
        elif kind == "drop":
            self.close_connection = True
        else:
            raise AssertionError(kind)


@contextmanager
def serve(behaviour: Behaviour, port: int = 0) -> Iterator[_Server]:
    server = _Server(behaviour, port)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
