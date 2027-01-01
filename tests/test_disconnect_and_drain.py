"""幽灵生成取消与 SIGTERM 排空回归测试。

修复前的真实故障：
- SSE 客户端断开后，服务端仍把 generator 迭代到 max_new_tokens，
  白跑满 1024 个 token；内核发送缓冲会把断连后的前若干次写全部
  收下，等 BrokenPipe 抵达时生成早已结束（业界称为幽灵生成，
  是 LLM 服务生产故障的常见来源）。断连分支还把已发出的 token
  记成 0，并误计入 errors。
- 池 proxy 断连后不关闭到 worker 的连接，上游 worker 继续跑满。
- daemon_threads=True 下 SIGTERM 直接杀掉在途线程：没有排空期、
  /ready 不摘流量、新请求继续被接收。

现在：MSG_PEEK 非阻塞探测对端 FIN，取消时记 cancelled_total 并如实
计入已发 token；proxy 断开上游连接形成取消闭环；SIGTERM 先 drain
（/ready 503 + 新业务请求 503 + 在途跑完）再关服务，带超时上限。
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.runtime import ActivaMoE  # noqa: E402
from activamoe.server import serve  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(url, timeout=30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _post(base, body, timeout=30):
    r = urllib.request.Request(
        base + "/v1/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return _do(r, timeout)


def _do(req, timeout=30):
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _start(pool=False):
    port = _free_port()
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--shutdown-timeout", "20"]
    if pool:
        cmd += ["--workers", "2"]
    proc = subprocess.Popen(cmd, cwd=ROOT,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if _get(base + "/live", 1)[0] == 200:
                return proc, base
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill()


def _metrics(base):
    return json.loads(_get(base + "/v1/metrics")[2])


def _disconnect_after_lines(port, lines=12, n=1024):
    """发 SSE 请求，读若干行后真正关闭连接（含 makefile 的 fd）。"""
    b = json.dumps({"prompt": "ROMEO: ", "max_new_tokens": n,
                    "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(
        b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
        b"Content-Type: application/json\r\nContent-Length: "
        + str(len(b)).encode() + b"\r\n\r\n" + b)
    f = s.makefile("rb")
    for _ in range(lines):
        f.readline()
    # 必须连 makefile 一起关，否则 fd 仍被引用、连接根本没断
    f.close()
    s.close()


class _CancelMixin:
    pool = False

    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start(pool=cls.pool)
        cls.port = int(cls.base.rsplit(":", 1)[1])

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)

    def test_disconnect_cancels_ghost_generation(self):
        before = _metrics(self.base)
        _disconnect_after_lines(self.port, n=1024)
        # 等待取消与收尾完成
        for _ in range(60):
            after = _metrics(self.base)
            if after["cancelled"] > before["cancelled"]:
                break
            time.sleep(0.05)
        self.assertGreater(after["cancelled"], before["cancelled"],
                           "断连必须记为取消")
        emitted = after["total_tokens"] - before["total_tokens"]
        self.assertLess(emitted, 64,
                        f"断连后仍生成了 {emitted} 个 token（幽灵生成）")
        self.assertEqual(after["errors"], before["errors"],
                         "客户端断连不是服务端错误")
        code, _, body = _get(self.base + "/metrics")
        self.assertEqual(code, 200)
        self.assertIn("activamoe_cancelled_total", body.decode())

    def test_normal_stream_still_completes(self):
        before = _metrics(self.base)["cancelled"]
        code, _, body = _post(self.base, {"prompt": "ROMEO: ",
                                         "max_new_tokens": 16,
                                         "stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b"[DONE]", body)
        self.assertEqual(_metrics(self.base)["cancelled"], before,
                         "正常完成不能被误判为取消")


class TestSingleProcess(_CancelMixin, unittest.TestCase):
    pass


class TestWorkerPool(_CancelMixin, unittest.TestCase):
    pool = True

    def test_upstream_worker_also_cancels(self):
        """proxy 断开到 worker 的连接，上游同样不能跑满。"""
        before = _metrics(self.base)
        _disconnect_after_lines(self.port, n=1024)
        for _ in range(60):
            after = _metrics(self.base)
            if after["cancelled"] > before["cancelled"]:
                break
            time.sleep(0.05)
        # per_worker 里被路由到的那个 worker 也应记取消
        total = sum(w.get("cancelled", 0)
                    for w in after.get("per_worker", []))
        self.assertGreaterEqual(total, 1, after.get("per_worker"))


class TestDrain(unittest.TestCase):
    def _embedded(self, **kw):
        port = _free_port()
        model = ActivaMoE.from_pretrained(MODEL, backend="mmap")
        srv = serve(model, host="127.0.0.1", port=port,
                    blocking=False, **kw)
        return model, srv, f"http://127.0.0.1:{port}"

    def test_draining_state(self):
        model, srv, base = self._embedded(shutdown_timeout=5.0)
        try:
            code, _, _ = _get(base + "/ready")
            self.assertEqual(code, 200)
            srv.draining = True
            code, _, body = _get(base + "/ready")
            self.assertEqual(code, 503)
            d = json.loads(body)
            self.assertTrue(d["checks"]["draining"])
            self.assertEqual(d["workers_alive"], 1,
                             "排空期不该谎报 worker 全挂")
            code, _, body = _post(base, {"prompt": "x",
                                        "max_new_tokens": 2})
            self.assertEqual(code, 503, body)
            # /live 与 /metrics 仍可访问，供编排层/监控观察排空过程
            self.assertEqual(_get(base + "/live")[0], 200)
            self.assertEqual(_get(base + "/metrics")[0], 200)
            snap = srv.metrics_snapshot()
            self.assertEqual(snap["draining"], 1)
        finally:
            srv.shutdown()
            srv.server_close()
            model.close()

    def test_drain_waits_for_in_flight_with_timeout(self):
        model, srv, base = self._embedded(shutdown_timeout=0.2)
        try:
            # 人为占住一个在途计数，drain 应在超时后返回而不是死等
            srv.begin_request()
            t = time.perf_counter()
            srv.drain()
            self.assertLess(time.perf_counter() - t, 2.0)
            srv.end_request()
            t = time.perf_counter()
            srv.drain()
            self.assertLess(time.perf_counter() - t, 0.5)
        finally:
            srv.shutdown()
            srv.server_close()
            model.close()

    def test_sigterm_drains_in_flight(self):
        proc, base = _start()
        out = {}

        def inflight():
            out["r"] = _post(base, {"prompt": "ROMEO: ",
                                    "max_new_tokens": 512,
                                    "stream": True}, timeout=30)

        t = threading.Thread(target=inflight)
        t.start()
        time.sleep(0.08)
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.05)
        try:
            ready = _get(base + "/ready", 3)[0]
            new = _post(base, {"prompt": "x", "max_new_tokens": 2}, 3)[0]
            out["ready"], out["new"] = ready, new
        except Exception:
            pass
        t.join(timeout=30)
        self.assertIn("r", out)
        code, _, body = out["r"]
        self.assertEqual(code, 200, body[:200])
        self.assertIn(b"[DONE]", body, "SIGTERM 不得截断在途请求")
        self.assertEqual(out.get("ready"), 503)
        self.assertEqual(out.get("new"), 503)
        try:
            self.assertEqual(proc.wait(timeout=20), 0)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("排空后进程未能正常退出")

    def test_cli_rejects_bad_shutdown_timeout(self):
        for v in ("-1", "nan", "99999"):
            with self.subTest(v=v):
                r = subprocess.run(
                    [sys.executable, "-m", "activamoe.cli", "serve",
                     "--model", MODEL, "--shutdown-timeout", v],
                    cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
