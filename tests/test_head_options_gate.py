"""HEAD / OPTIONS 不得绕过限流、鉴权与排空闸门。

实测（--rate-limit 2，连发 3 个 `HEAD /v1/models`，单进程与池都复现）：
三次全部返回 `405 Method Not Allowed`，没有一个 429。原因是
`do_HEAD` / `do_OPTIONS` 直接 `send_response` 后 `end_headers`，完全不跑
`_gate`（单进程）或 `gate` + 鉴权（池）；而 do_GET / do_POST 都会跑。
开了 api_key 时 HEAD 到业务路径也不校验，排空期也不返回 503 ——
前面几轮建立的「限流唯一口径」可以被两个方法整体绕过。

现在：
* 单进程 `_gate(path, require_auth=True)`，do_HEAD 完整检查；
  do_OPTIONS 用 `require_auth=False`（CORS 预检按规范不带
  Authorization，要求鉴权会让浏览器跨域调用全部失败），但限流与
  排空仍生效；
* 池新增 `_gate_common(path, require_auth=True)` 复用 gate + 鉴权 +
  `Retry-After`，do_HEAD / do_OPTIONS 都调用；
* HEAD 的错误响应按 HTTP 语义不带 body：`_json` 在 command == HEAD
  时把 body 置空并让 Content-Length 为 0，否则客户端不读残留字节，
  会污染同一 keep-alive 连接上的下一次响应解析；
* 两个 handler 的 `_cors` 加 `Access-Control-Max-Age: 600`，让浏览器
  缓存预检结果，避免每次跨域请求都消耗一次限流额度。

验证：限流第 3 个 HEAD → 429；429 带 Retry-After、Content-Length: 0
且无 body；OPTIONS 预检在开启 api_key 时仍 204；HEAD 业务路径无凭证
→ 401；探活路径连发 5 次不消耗额度；HEAD 错误后同连接 GET 正常。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

HOST = b"Host: x\r\n"
AUTH = b"Authorization: Bearer SEC\r\n"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(400):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, port
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(p):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()


def _raw(port, data, timeout=6):
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(timeout)
    s.sendall(data)
    out = b""
    try:
        while True:
            x = s.recv(65536)
            if not x:
                break
            out += x
    except socket.timeout:
        pass
    s.close()
    return out


def _status(out):
    return [x.decode() for x in out.split(b"\r\n")
            if x.startswith(b"HTTP/1.1 ")]


def _head(path=b"/v1/models", extra=b""):
    return b"HEAD " + path + b" HTTP/1.1\r\n" + HOST + extra + b"\r\n"


def _options(path=b"/v1/generate", extra=b""):
    return b"OPTIONS " + path + b" HTTP/1.1\r\n" + HOST + extra + b"\r\n"


class TestHeadOptionsRateLimit(unittest.TestCase):
    def _suite(self, p, base, port, deploy_extra):
        try:
            # 核心回归：限流 2，第 3 个 HEAD 必须是 429
            seq = []
            for _ in range(3):
                out = _raw(port, _head())
                seq.append(_status(out))
            self.assertEqual(
                seq,
                [["HTTP/1.1 405 Method Not Allowed"],
                 ["HTTP/1.1 405 Method Not Allowed"],
                 ["HTTP/1.1 429 Too Many Requests"]],
                f"HEAD 不得绕过限流: {seq}")
            self.assertIn(b"Retry-After:", out)
            self.assertIn(b"Access-Control-Max-Age: 600", out)
            # HEAD 错误不能有 body，否则污染 keep-alive
            self.assertIn(b"Content-Length: 0", out)
            self.assertNotIn(b'"code"', out)

            # OPTIONS 同样受限流约束（免费预检洪泛也不行）
            port2 = _free_port()
            p2, _, _ = _start(port2, ("--rate-limit", "1",
                                      *deploy_extra))
            try:
                first = _raw(port2, _options())
                second = _raw(port2, _options())
                self.assertEqual(_status(first),
                                 ["HTTP/1.1 204 No Content"])
                self.assertEqual(_status(second),
                                 ["HTTP/1.1 429 Too Many Requests"])
                self.assertIn(b"Retry-After:", second)
            finally:
                _stop(p2)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port, ("--rate-limit", "2")),
                    deploy_extra=())

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--rate-limit", "2",
                                  "--workers", "2")),
                    deploy_extra=("--workers", "2"))


class TestHeadOptionsAuth(unittest.TestCase):
    """开启 api_key 时：HEAD 要鉴权，CORS 预检免鉴权。"""

    def _suite(self, p, base, port):
        try:
            # OPTIONS 预检按规范不携带凭证，必须仍可用
            out = _raw(port, _options(extra=b"Origin: https://example.com\r\n"))
            self.assertEqual(_status(out),
                             ["HTTP/1.1 204 No Content"])
            self.assertIn(b"Access-Control-Allow-Origin: *", out)
            self.assertIn(b"Access-Control-Max-Age: 600", out)

            # HEAD 到业务路径无凭证 -> 401，且无 body
            out = _raw(port, _head())
            self.assertEqual(_status(out),
                             ["HTTP/1.1 401 Unauthorized"])
            self.assertIn(b"Content-Length: 0", out)
            self.assertNotIn(b'"code"', out)
            self.assertIn(b"X-Request-Id:", out)

            # 带凭证仍是原本的 405 契约
            out = _raw(port, _head(extra=AUTH))
            self.assertEqual(_status(out),
                             ["HTTP/1.1 405 Method Not Allowed"])

            # HEAD 探活始终免鉴权、免限流
            for _ in range(5):
                out = _raw(port, _head(b"/live"))
                self.assertEqual(_status(out), ["HTTP/1.1 200 OK"])
            self.assertIn(b"Content-Length: 0", out)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port, ("--api-key", "SEC",
                                  "--rate-limit", "20")))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--api-key", "SEC",
                                  "--rate-limit", "20",
                                  "--workers", "2")))


class TestHeadErrorKeepAlive(unittest.TestCase):
    """HEAD 错误不写 body，同连接后续请求不能被残留字节污染。"""

    def _suite(self, p, base, port):
        try:
            data = (_head() +
                    b"GET /live HTTP/1.1\r\n" + HOST + b"\r\n")
            out = _raw(port, data)
            self.assertEqual(
                _status(out),
                ["HTTP/1.1 401 Unauthorized", "HTTP/1.1 200 OK"],
                out[:600])
            self.assertIn(b'{"status": "alive"}', out)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port, ("--api-key", "SEC")))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--api-key", "SEC",
                                  "--workers", "2")))


class TestCorsMaxAge(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            out = _raw(port, _options())
            self.assertIn(b"Access-Control-Max-Age: 600", out)
            self.assertEqual(_status(out),
                             ["HTTP/1.1 204 No Content"])
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
