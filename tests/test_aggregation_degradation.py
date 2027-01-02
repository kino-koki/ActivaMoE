"""池聚合接口不能把「查不到 worker」伪装成「空列表 200」。

实测（--workers 2，两个 worker 各持 1 个会话，再全部 SIGSTOP）：
- `/v1/sessions` 旧实现把每个 worker 的超时异常吞成 None，然后返回
  `200 {"object":"list","data":[],"workers":2}`。明明有 2 个活跃会话，
  却报告「空列表且成功」——运维排障会被引到完全错误的方向；
- `/v1/metrics` 的 `per_worker` 里两项都是 `{"error":"timed out"}`，
  但 master 自身 metrics 仍 200 且 `errors=0`，Prometheus 抓取端
  没有任何可告警信号；
- `/v1/health` 的 `sessions.active` 只是「可见会话数」，部分 worker
  卡死时会被误读成全集群总数。

现在：
* 新增 counter `aggregation_unavailable_total`（`_COUNTERS` / `_HELP`），
  单进程恒 0，两种部署形态的 `/metrics` TYPE 集合保持一致；
* `/v1/sessions`：全部 worker 不可用 -> 统一 503 JSON 错误（计入
  errors）；部分不可用 -> 200 但带 `degraded` / `unavailable_workers`
  / `workers_responded`，data 只含成功 worker 的会话；
* `/v1/metrics`：`per_worker_unavailable` 列出失败 worker idx，
  `aggregation_unavailable` 给出累计失败次数；
* `/v1/health` 的 `sessions` 在部分探活失败时带 `partial` 与
  `workers_responded`，正常态不改变既有三键契约。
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

from activamoe.observability import render_prometheus  # noqa: E402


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
    for _ in range(120):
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


def _get(base, ep, timeout=8):
    try:
        with urllib.request.urlopen(base + ep, timeout=timeout) as x:
            return x.status, x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _create(base, seed):
    body = json.dumps({"seed": seed}).encode()
    r = urllib.request.Request(
        base + "/v1/sessions", data=body,
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=5))["session_id"]


def _pids(base):
    h = json.loads(_get(base, "/v1/health")[1])
    return [x["pid"] for x in h["worker_health"]]


class TestPrometheusCounterShape(unittest.TestCase):
    def test_counter_rendered_with_help(self):
        text = render_prometheus({"requests_total": 1,
                                  "errors_total": 0,
                                  "tokens_total": 0,
                                  "uptime_seconds": 1.0,
                                  "aggregation_unavailable_total": 5})
        self.assertIn("# TYPE activamoe_aggregation_unavailable_total "
                      "counter", text)
        self.assertIn("activamoe_aggregation_unavailable_total 5", text)
        self.assertIn("# HELP activamoe_aggregation_unavailable_total",
                      text)

    def test_both_deployments_have_the_counter(self):
        shapes = []
        for extra in ((), ("--workers", "2")):
            port = _free_port()
            p, base, _ = _start(port, extra)
            try:
                text = _get(base, "/metrics")[1]
                names = set(l.split()[2] for l in text.splitlines()
                            if l.startswith("# TYPE "))
                self.assertIn("activamoe_aggregation_unavailable_total",
                              names)
                self.assertIn("activamoe_aggregation_unavailable_total 0",
                              text)
                shapes.append(names)
            finally:
                _stop(p)
        self.assertEqual(shapes[0], shapes[1])


class TestPoolAggregationDegradation(unittest.TestCase):
    def setUp(self):
        self.port = _free_port()
        self.p, self.base, _ = _start(
            self.port, ("--workers", "2", "--no-worker-supervisor"))
        self.sids = [_create(self.base, 1), _create(self.base, 2)]
        self.pids = _pids(self.base)
        self.stopped = []

    def tearDown(self):
        for pid in self.stopped:
            try: os.kill(pid, signal.SIGCONT)
            except (ProcessLookupError, PermissionError): pass
        _stop(self.p)

    def _stop_worker(self, idx):
        os.kill(self.pids[idx], signal.SIGSTOP)
        self.stopped.append(self.pids[idx])
        # 等后台探活把 responsive 标成 False
        time.sleep(1.2)

    def test_normal_state_has_no_degradation_markers(self):
        code, body = _get(self.base, "/v1/sessions")
        j = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(len(j["data"]), 2)
        self.assertNotIn("degraded", j)
        self.assertNotIn("unavailable_workers", j)
        m = json.loads(_get(self.base, "/v1/metrics")[1])
        self.assertEqual(m["per_worker_unavailable"], [])
        self.assertEqual(m["aggregation_unavailable"], 0)
        h = json.loads(_get(self.base, "/v1/health")[1])
        self.assertNotIn("partial", h["sessions"])

    def test_partial_degradation_is_explicit(self):
        self._stop_worker(1)
        code, body = _get(self.base, "/v1/sessions")
        j = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(j["degraded"], True)
        self.assertEqual(j["unavailable_workers"], [1])
        self.assertEqual(j["workers_responded"], 1)
        self.assertEqual(len(j["data"]), 1,
                         "只应列出可响应 worker 的会话")
        self.assertEqual({s["worker"] for s in j["data"]}, {0})

        m = json.loads(_get(self.base, "/v1/metrics")[1])
        self.assertEqual(m["per_worker_unavailable"], [1])
        self.assertGreater(m["aggregation_unavailable"], 0)
        self.assertIn("activamoe_aggregation_unavailable_total",
                      _get(self.base, "/metrics")[1])

        h = json.loads(_get(self.base, "/v1/health")[1])
        self.assertEqual(h["sessions"]["partial"], True)
        self.assertEqual(h["sessions"]["workers_responded"], 1)
        self.assertEqual(h["status"], "ok",
                         "仍有健康 worker 时 ready 不应被误摘")

    def test_all_workers_unavailable_is_503_not_empty_list(self):
        self._stop_worker(0)
        self._stop_worker(1)
        code, body = _get(self.base, "/v1/sessions")
        j = json.loads(body)
        self.assertEqual(code, 503, body)
        self.assertIn("所有 worker 均不可用", j["error"]["message"])
        self.assertNotIn("object", j)

        m = json.loads(_get(self.base, "/v1/metrics")[1])
        self.assertEqual(m["per_worker_unavailable"], [0, 1])
        self.assertGreater(m["aggregation_unavailable"], 0)
        self.assertIn("activamoe_aggregation_unavailable_total",
                      _get(self.base, "/metrics")[1])

        h = json.loads(_get(self.base, "/v1/health")[1])
        self.assertEqual(h["sessions"]["partial"], True)
        self.assertEqual(h["status"], "degraded")

    def test_recovery_clears_degradation_markers(self):
        self._stop_worker(1)
        self.assertEqual(json.loads(
            _get(self.base, "/v1/sessions")[1])["degraded"], True)
        os.kill(self.pids[1], signal.SIGCONT)
        self.stopped.remove(self.pids[1])
        time.sleep(1.2)
        code, body = _get(self.base, "/v1/sessions")
        j = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(len(j["data"]), 2)
        self.assertNotIn("degraded", j)
        self.assertEqual(json.loads(
            _get(self.base, "/v1/metrics")[1])["per_worker_unavailable"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
