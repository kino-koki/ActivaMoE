"""准入顺序一致 + Expect 预检必须消耗（且只消耗一次）限流额度。

三处实测缺陷，单进程与 --workers 池都复现或对比复现：

A) 鉴权与限流顺序漂移：--api-key SEC --rate-limit 2 下连发 3 个无
   凭证 POST，单进程是 401/401/401 且**完全不消耗额度**（`_gate` 把
   鉴权放在限流之前，401 直接 return），随后 3 个带凭证请求仍拿到
   200/200/429；池是 401/401/429。单进程等于对未认证洪泛不限流，
   攻击者可无限打 401（解析、计数、访问日志全照跑）。现在单进程
   `_gate` 与池 `_gate_common`（st.gate 先于 auth）同序：排空 →
   限流 → 鉴权。

B) Expect 预检拒绝路径绕过限流：`Expect: 100-continue` 叠加重复
   Content-Length / 错误 CT / 超大 CL / 错误 Bearer 时，预检在
   handle_expect_100 里直接拒绝并 return False，标准库不调用 do_*，
   `_gate` 永远不会运行。--rate-limit 2 下连发 5 次全是 400/401，
   没有一次 429。现在拒绝分支过一遍 `check_error_path`。

C) 「先发 100 再 429」：预检通过时服务端先发 `100 Continue` 承诺
   接收 body，客户端上传完才在 `_gate` 里被限流（第 3 个合法 Expect
   是 100 + 429），白费最多 1 MiB 上行，同样违反 RFC 7231 §5.1.1。
   现在通过分支也消耗一次额度，并用 `_expect_rate_checked` 让
   `_gate` / `st.gate` 跳过重复扣减；排空与鉴权检查不受该标记影响。

守护：三种部署/请求形态的行为序列、429 的 Retry-After 与状态行、
以及 --rate-limit 20 下 3 个合法 Expect 的 requests/errors/latency/
token 计数（证明每请求恰好一次额度、无双重计数）。
"""
from __future__ import annotations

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

HOST = b"Host: x\r\n"
KEY = "SEC"
AUTH = b"Authorization: Bearer SEC\r\n"
BODY = json.dumps({"prompt": "ROMEO: ", "max_new_tokens": 2}).encode()
CLEN = b"Content-Length: " + str(len(BODY)).encode() + b"\r\n"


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


def _raw(port, data, timeout=8):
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


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


def _first(out):
    st = _status(out)
    return st[0] if st else "NONE"


def _post(extra=b""):
    return (b"POST /v1/generate HTTP/1.1\r\n" + HOST
            + b"Content-Type: application/json\r\n" + CLEN
            + extra + b"\r\n" + BODY)


def _expect(extra=b"", body=BODY):
    return (b"POST /v1/generate HTTP/1.1\r\n" + HOST
            + b"Content-Type: application/json\r\n" + CLEN
            + b"Expect: 100-continue\r\n" + extra + b"\r\n" + body)


EXPECT_REJECT = {
    "重复 CL": (b"POST /v1/generate HTTP/1.1\r\n" + HOST
              + b"Content-Type: application/json\r\n"
              + b"Content-Length: 5\r\nContent-Length: 9\r\n"
              + b"Expect: 100-continue\r\n\r\n"),
    "错误 CT": (b"POST /v1/generate HTTP/1.1\r\n" + HOST
              + b"Content-Type: text/plain\r\nContent-Length: 2\r\n"
              + b"Expect: 100-continue\r\n\r\n"),
    "超大 CL": (b"POST /v1/generate HTTP/1.1\r\n" + HOST
              + b"Content-Type: application/json\r\n"
              + b"Content-Length: 99999999\r\n"
              + b"Expect: 100-continue\r\n\r\n"),
    "错误 Bearer": (b"POST /v1/generate HTTP/1.1\r\n" + HOST
                  + b"Content-Type: application/json\r\n"
                  + b"Content-Length: 2\r\n"
                  + b"Authorization: Bearer WRONG\r\n"
                  + b"Expect: 100-continue\r\n\r\n"),
}


class _DeployMixin:
    DEPLOY_EXTRA = ()

    # ---- A) 鉴权 / 限流顺序 ----
    def test_unauthenticated_flood_consumes_quota(self):
        port = _free_port()
        p, _, _ = _start(port, ("--api-key", KEY, "--rate-limit", "2",
                                *self.DEPLOY_EXTRA))
        try:
            seq = [_first(_raw(port, _post())) for _ in range(3)]
            self.assertEqual(seq,
                             ["HTTP/1.1 401 Unauthorized",
                              "HTTP/1.1 401 Unauthorized",
                              "HTTP/1.1 429 Too Many Requests"],
                             "无凭证洪泛必须消耗限流额度")
            seq = [_first(_raw(port, _post(AUTH))) for _ in range(2)]
            self.assertEqual(seq,
                             ["HTTP/1.1 429 Too Many Requests"] * 2,
                             "额度被未认证请求消耗后不得重新放行")
        finally:
            _stop(p)

    # ---- B) Expect 预检拒绝路径 ----
    def test_expect_reject_paths_are_rate_limited(self):
        for name, data in EXPECT_REJECT.items():
            with self.subTest(case=name):
                port = _free_port()
                p, _, _ = _start(port, ("--api-key", KEY,
                                        "--rate-limit", "2",
                                        *self.DEPLOY_EXTRA))
                try:
                    seq = []
                    for _ in range(3):
                        out = _raw(port, data)
                        seq.append(_status(out))
                        last = out
                    self.assertEqual(seq[2],
                                     ["HTTP/1.1 429 Too Many Requests"],
                                     f"{name}: {seq}")
                    self.assertIn(b"Retry-After:", last)
                    self.assertEqual(last.count(b"100 Continue"), 0)
                    self.assertEqual(len(_status(last)), 1)
                finally:
                    _stop(p)

    # ---- C) 合法的 Expect 不能「先 100 再 429」----
    def test_expect_allowed_path_no_100_then_429(self):
        port = _free_port()
        p, _, _ = _start(port, ("--rate-limit", "2",
                                *self.DEPLOY_EXTRA))
        try:
            seq = []
            for _ in range(3):
                out = _raw(port, _expect())
                seq.append(_status(out))
                last = out
            self.assertEqual(
                seq,
                [["HTTP/1.1 100 Continue", "HTTP/1.1 200 OK"],
                 ["HTTP/1.1 100 Continue", "HTTP/1.1 200 OK"],
                 ["HTTP/1.1 429 Too Many Requests"]],
                "额度耗尽时不应先发 100 Continue")
            self.assertEqual(last.count(b"100 Continue"), 0)
            self.assertIn(b"Retry-After:", last)
            self.assertEqual(len(_status(last)), 1)
        finally:
            _stop(p)

    def test_expect_consumes_exactly_one_quota_slot(self):
        """宽松限流下 3 个合法 Expect 全成功，且计数不重复。"""
        port = _free_port()
        p, base, _ = _start(port, ("--rate-limit", "20",
                                   *self.DEPLOY_EXTRA))
        try:
            a = _metrics(base)
            for _ in range(3):
                out = _raw(port, _expect())
                self.assertEqual(
                    _status(out),
                    ["HTTP/1.1 100 Continue", "HTTP/1.1 200 OK"],
                    out[:400])
            c = _metrics(base)
            # 3 个请求 + 1 次 /v1/metrics 抓取自身
            self.assertEqual(c["requests"] - a["requests"], 4)
            self.assertEqual(c["errors"] - a["errors"], 0)
            self.assertEqual(c["latency_ms"]["count"]
                             - a["latency_ms"]["count"], 3)
            self.assertEqual(c["total_tokens"] - a["total_tokens"], 6)
        finally:
            _stop(p)

    def test_expect_with_auth_still_works(self):
        """携带凭证的 Expect 不被 _expect_rate_checked 漏掉鉴权。"""
        port = _free_port()
        p, _, _ = _start(port, ("--api-key", KEY, "--rate-limit", "20",
                                *self.DEPLOY_EXTRA))
        try:
            ok = _expect(AUTH)
            self.assertEqual(_status(_raw(port, ok)),
                             ["HTTP/1.1 100 Continue",
                              "HTTP/1.1 200 OK"])
            self.assertEqual(_status(_raw(port, _expect())),
                             ["HTTP/1.1 401 Unauthorized"])
        finally:
            _stop(p)


class TestSingleProcess(_DeployMixin, unittest.TestCase):
    DEPLOY_EXTRA = ()


class TestWorkerPool(_DeployMixin, unittest.TestCase):
    DEPLOY_EXTRA = ("--workers", "2")


class TestRateLimitZero(unittest.TestCase):
    """不限流时所有新兜底都不得误挡正常 Expect。"""

    def _suite(self, extra):
        port = _free_port()
        p, _, _ = _start(port, ("--rate-limit", "0", *extra))
        try:
            for _ in range(4):
                self.assertEqual(_status(_raw(port, _expect())),
                                 ["HTTP/1.1 100 Continue",
                                  "HTTP/1.1 200 OK"])
            for name, data in EXPECT_REJECT.items():
                with self.subTest(case=name):
                    self.assertNotIn("429", _first(_raw(port, data)))
        finally:
            _stop(p)

    def test_single_process(self):
        self._suite(())

    def test_pool(self):
        self._suite(("--workers", "2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
