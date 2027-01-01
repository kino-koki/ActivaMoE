"""就绪判据必须基于「能响应」而不是「进程活着」。

修复前的真实故障（实测）：
- 对 worker 发 SIGSTOP：进程 poll() 仍是 None，workers_alive=2，
  /ready 返回 200，K8s 会继续把流量打进来；但 /v1/health 串行调用
  每个 worker 且用默认 timeout=90，直接挂死；/v1/metrics 的 per_worker
  也是串行 timeout=5，同样超时。
- /v1/models、/v1/stats 死盯 worker0，worker0 卡住就 5s 后 502，
  哪怕其它 worker 完全健康。

现在：后台并发短超时探活维护 responsive 标志；/ready 每次实时并发
探测（0.4s 上限），至少一个 worker 能响应才 200；/v1/health、
/v1/metrics、/v1/sessions 的 worker 调用全部并发 + 0.6s 上限；
models/stats 按探活结果挑可用 worker。
"""
from __future__ import annotations

import json
import os
import signal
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


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _req(method, url, body=None, timeout=3):
    data = json.dumps(body).encode() if body is not None else None
    h = {}
    if data is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return x.status, x.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _start(extra=()):
    port = _free_port()
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--workers", "2", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT,
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if _req("GET", base + "/live", timeout=1)[0] == 200:
                return p, base
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("池服务未能启动")


def _stop(p):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()


def _pids(base):
    return [w["pid"] for w in json.loads(
        _req("GET", base + "/v1/health")[1])["worker_health"]]


class _ProbeMixin:
    def test_normal_ready_and_responsive_gauge(self):
        code, body = _req("GET", self.base + "/ready")
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["checks"]["workers_responsive"], 2, d)
        _, prom = _req("GET", self.base + "/metrics")
        self.assertIn(b"activamoe_workers_responsive 2", prom)
        self.assertIn(b"activamoe_ready 1", prom)

    def test_one_worker_stopped_still_serves(self):
        pids = _pids(self.base)
        try:
            os.kill(pids[0], signal.SIGSTOP)
            time.sleep(0.2)
            t0 = time.perf_counter()
            code, body = _req("GET", self.base + "/ready")
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertEqual(code, 200, body)
            d = json.loads(body)
            self.assertEqual(d["checks"]["workers_responsive"], 1, d)
            # 另一个 worker 仍要能生成
            code, body = _req(
                "POST", self.base + "/v1/generate",
                {"prompt": "ROMEO: ", "max_new_tokens": 4}, timeout=10)
            self.assertEqual(code, 200, body)
        finally:
            os.kill(pids[0], signal.SIGCONT)

    def test_models_and_stats_skip_stalled_worker(self):
        """以前死盯 worker0；worker0 卡住就 5s 后 502。"""
        pids = _pids(self.base)
        try:
            os.kill(pids[0], signal.SIGSTOP)
            time.sleep(0.2)
            for p in ("/v1/models", "/v1/stats"):
                with self.subTest(p=p):
                    t0 = time.perf_counter()
                    code, body = _req("GET", self.base + p, timeout=3)
                    self.assertLess(time.perf_counter() - t0, 1.5)
                    self.assertEqual(code, 200, body)
        finally:
            os.kill(pids[0], signal.SIGCONT)

    def test_stalled_worker_fails_fast_not_90s(self):
        """粘性会话指向卡死 worker 时也必须秒级失败。"""
        _, body = _req("POST", self.base + "/v1/sessions", {"seed": 0})
        sid = json.loads(body)["session_id"]
        code, _ = _req("POST", self.base + "/v1/generate",
                       {"prompt": "ROMEO: ", "max_new_tokens": 4,
                        "session_id": sid}, timeout=10)
        self.assertEqual(code, 200)
        pids = _pids(self.base)
        try:
            for pid in pids:
                os.kill(pid, signal.SIGSTOP)
            time.sleep(0.2)
            t0 = time.perf_counter()
            code, body = _req("POST", self.base + "/v1/generate",
                              {"prompt": "x", "max_new_tokens": 2,
                               "session_id": sid}, timeout=4)
            dt = time.perf_counter() - t0
            self.assertLess(dt, 2.0, f"耗时 {dt:.2f}s，转发仍在挂死")
            self.assertGreaterEqual(code, 500, (code, body[:200]))
        finally:
            for pid in pids:
                os.kill(pid, signal.SIGCONT)

    def test_all_workers_stopped_unready_but_probes_fast(self):
        pids = _pids(self.base)
        try:
            for pid in pids:
                os.kill(pid, signal.SIGSTOP)
            time.sleep(0.2)
            t0 = time.perf_counter()
            code, body = _req("GET", self.base + "/ready", timeout=2)
            dt = time.perf_counter() - t0
            self.assertEqual(code, 503, body)
            self.assertLess(dt, 1.2, f"readiness 耗时 {dt:.2f}s")
            d = json.loads(body)
            self.assertEqual(d["workers_alive"], 2,
                             "进程确实还活着，不能靠 poll() 判活")
            self.assertEqual(d["checks"]["workers_responsive"], 0, d)
            t0 = time.perf_counter()
            code, hb = _req("GET", self.base + "/v1/health", timeout=2)
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertEqual(code, 200)
            h = json.loads(hb)
            self.assertEqual(h["status"], "degraded")
            self.assertFalse(h["ready"])
            self.assertEqual(h["workers_responsive"], 0)
            self.assertTrue(all(w["responsive"] is False
                                for w in h["worker_health"]))
            t0 = time.perf_counter()
            code, prom = _req("GET", self.base + "/metrics", timeout=2)
            self.assertLess(time.perf_counter() - t0, 0.5)
            self.assertEqual(code, 200)
            self.assertIn(b"activamoe_ready 0", prom)
            self.assertIn(b"activamoe_workers_responsive 0", prom)
            # 聚合接口也不能挂住
            t0 = time.perf_counter()
            code, _ = _req("GET", self.base + "/v1/metrics", timeout=2)
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertEqual(code, 200)
        finally:
            for pid in pids:
                os.kill(pid, signal.SIGCONT)
        # 恢复后自动重新接流量
        for _ in range(20):
            if _req("GET", self.base + "/ready")[0] == 200:
                break
            time.sleep(0.1)
        self.assertEqual(_req("GET", self.base + "/ready")[0], 200)


class TestPoolWithSupervisor(_ProbeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start()

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)


class TestPoolWithoutSupervisor(_ProbeMixin, unittest.TestCase):
    """关闭自动重启不影响响应性探测。"""
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start(extra=("--no-worker-supervisor",))

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
