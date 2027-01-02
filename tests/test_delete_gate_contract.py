"""DELETE 必须与其它方法共用同一套准入闸门（单进程/池契约一致）。

实测（--api-key SEC，两种部署形态对比）：

===================  ==========  ==========
请求                    单进程        池
===================  ==========  ==========
DELETE /live             404         401
DELETE /v1/health        404         401
DELETE /ready            404         401
DELETE /metrics          404         401
===================  ==========  ==========

根因：池 ``do_DELETE`` 的鉴权写成了
``if st.api_key and not _auth_ok(...)``，漏了
``path not in HEALTH_PATHS``，而 do_GET / do_POST / do_HEAD 都有。
全服务「探活端点免鉴权、免限流」的既有口径在池的 DELETE 上被破坏；
更麻烦的是 gate + 鉴权 + Retry-After 这段在池里被抄了 4 遍
（do_GET / do_POST / do_DELETE / do_OPTIONS），每抄一次就可能漂一次。

现在池新增 ``_ProxyHandler._gate_common(path, require_auth=True)`` 作为
唯一入口，do_GET / do_POST / do_DELETE / do_HEAD / do_OPTIONS 全部调用；
单进程继续用 ``_gate``。两种形态下 DELETE 探活路径都回到 404（未知
路径），业务路径无凭证 401、带凭证 404，功能与计数不变。

守护：真实会话创建→删除→重复删除、限流 429 + Retry-After、探活 DELETE
不消耗额度，以及源码级断言「池的四个 do_* 都走 _gate_common」，
防止以后再次分叉。
"""
from __future__ import annotations

import inspect
import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.workers import _ProxyHandler  # noqa: E402

HOST = b"Host: x\r\n"
KEY = "SEC"
AUTH_HEADERS = {"Authorization": f"Bearer {KEY}"}
HEALTH_DELETES = ("/live", "/v1/health", "/ready", "/metrics")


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


def _req(method, url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(headers or {})
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=10) as x:
            return x.status, dict(x.headers), x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


class TestSingleGateAuthority(unittest.TestCase):
    """源码级守护：池的准入逻辑不能再被抄成多份。"""

    def test_all_do_methods_use_gate_common(self):
        for name in ("do_GET", "do_POST", "do_DELETE", "do_HEAD",
                     "do_OPTIONS"):
            with self.subTest(method=name):
                src = inspect.getsource(getattr(_ProxyHandler, name))
                self.assertIn("_gate_common(", src, name)
                self.assertNotIn("resolve_client_ip(", src, name)
                self.assertNotIn('_extra_headers["Retry-After"]', src,
                                 name)

    def test_single_gate_common_definition(self):
        src = inspect.getsource(_ProxyHandler)
        self.assertEqual(src.count("def _gate_common("), 1)


class _DeleteContractMixin:
    DEPLOY_EXTRA = ()

    def _start_auth(self, extra=()):
        port = _free_port()
        return _start(port, ("--api-key", KEY, "--rate-limit", "20",
                             *self.DEPLOY_EXTRA, *extra))

    def test_health_path_delete_is_not_401(self):
        p, _, port = self._start_auth()
        try:
            for path in HEALTH_DELETES:
                with self.subTest(path=path):
                    out = _raw(port, b"DELETE " + path.encode() +
                               b" HTTP/1.1\r\n" + HOST + b"\r\n")
                    self.assertEqual(_status(out),
                                     ["HTTP/1.1 404 Not Found"],
                                     out[:300])
                    self.assertIn(f"未知路径 {path}".encode(), out)
        finally:
            _stop(p)

    def test_business_delete_requires_auth(self):
        p, base, port = self._start_auth()
        try:
            out = _raw(port, b"DELETE /v1/nope HTTP/1.1\r\n" + HOST +
                       b"\r\n")
            self.assertEqual(_status(out),
                             ["HTTP/1.1 401 Unauthorized"])
            out = _raw(port, b"DELETE /v1/nope HTTP/1.1\r\n" + HOST +
                       b"Authorization: Bearer " + KEY.encode() +
                       b"\r\n\r\n")
            self.assertEqual(_status(out),
                             ["HTTP/1.1 404 Not Found"])
        finally:
            _stop(p)

    def test_session_delete_lifecycle(self):
        p, base, _ = self._start_auth()
        try:
            code, _, text = _req("POST", base + "/v1/sessions",
                                 {"seed": 1}, AUTH_HEADERS)
            self.assertEqual(code, 200, text)
            sid = json.loads(text)["session_id"]
            url = base + "/v1/sessions/" + sid
            self.assertEqual(_req("DELETE", url)[0], 401)
            code, _, text = _req("DELETE", url, headers=AUTH_HEADERS)
            self.assertEqual(code, 200, text)
            self.assertTrue(json.loads(text)["deleted"])
            self.assertEqual(_req("DELETE", url, headers=AUTH_HEADERS)[0],
                             404)
        finally:
            _stop(p)

    def test_health_deletes_do_not_consume_quota(self):
        p, _, port = self._start_auth()
        try:
            for path in HEALTH_DELETES:
                for _ in range(3):
                    out = _raw(port, b"DELETE " + path.encode() +
                               b" HTTP/1.1\r\n" + HOST + b"\r\n")
                    self.assertEqual(_status(out),
                                     ["HTTP/1.1 404 Not Found"])
            # 12 个探活 DELETE 之后，业务 DELETE 仍不该是 429
            out = _raw(port, b"DELETE /v1/nope HTTP/1.1\r\n" + HOST +
                       b"\r\n")
            self.assertEqual(_status(out),
                             ["HTTP/1.1 401 Unauthorized"],
                             "探活 DELETE 不应消耗限流额度")
        finally:
            _stop(p)

    def test_rate_limited_delete_has_retry_after(self):
        port = _free_port()
        p, _, _ = _start(port, ("--rate-limit", "2",
                                *self.DEPLOY_EXTRA))
        try:
            seq = []
            for _ in range(3):
                out = _raw(port, b"DELETE /v1/sessions/xxx HTTP/1.1\r\n"
                           + HOST + b"\r\n")
                seq.append(_status(out)[0])
                last = out
            self.assertEqual(seq,
                             ["HTTP/1.1 404 Not Found",
                              "HTTP/1.1 404 Not Found",
                              "HTTP/1.1 429 Too Many Requests"])
            self.assertIn(b"Retry-After:", last)
        finally:
            _stop(p)


class TestSingleProcess(_DeleteContractMixin, unittest.TestCase):
    DEPLOY_EXTRA = ()


class TestWorkerPool(_DeleteContractMixin, unittest.TestCase):
    DEPLOY_EXTRA = ("--workers", "2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
