"""池 supervisor 自动恢复回归测试。

修复前的真实故障：worker 进程崩溃（OOM / kill -9 / 段错误）后，
master 只是把它留在 workers 列表里，/v1/health 仍显示 alive=False
但永远不恢复；只剩 1/2 容量，全挂时变成持续的 502 僵尸服务，
必须人工重启整个池。粘性绑定还指向旧进程，导致 404。

现在：_PoolState 保存每个 idx 的 worker 构造工厂，后台 supervisor
每 0.5s 探活，崩溃后原样重建并 wait_ready，解绑指向该 idx 的会话，
记 worker_restarts_total；停机时先停 supervisor 再停 worker，避免
SIGTERM 与重启互相打架。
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


def _get(url, timeout=30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(base, path, obj, timeout=30):
    r = urllib.request.Request(
        base + path, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return x.status, json.load(x)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _metrics(base):
    return json.loads(_get(base + "/v1/metrics")[1])


class TestWorkerSupervisor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        port = _free_port()
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(port), "--quiet",
             "--workers", "2"],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                if _get(cls.base + "/live", 1)[0] == 200:
                    break
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("池服务未能启动")

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try: cls.proc.wait(timeout=30)
            except subprocess.TimeoutExpired: cls.proc.kill()

    def _restarts(self):
        return _metrics(self.base)["worker_restarts"]

    def test_0_initial_state(self):
        d = _metrics(self.base)
        self.assertEqual(d["workers_total"], 2)
        self.assertEqual(d["workers_alive"], 2)
        self.assertEqual(d["worker_restarts"], 0)
        self.assertEqual(d["worker_restart_failures"], 0)
        self.assertEqual(_get(self.base + "/ready")[0], 200)

    def test_1_prometheus_exposes_counter(self):
        code, body = _get(self.base + "/metrics")
        self.assertEqual(code, 200)
        t = body.decode()
        self.assertIn("# TYPE activamoe_worker_restarts_total counter", t)
        self.assertIn("activamoe_worker_restarts_total ", t)

    def test_2_kill_worker_recovers_and_unbinds(self):
        # 先建立粘性绑定，确保重启会清理它
        code, r = _post(self.base, "/v1/sessions", {"seed": 0})
        self.assertEqual(code, 200)
        sid = r["session_id"]
        code, _ = _post(self.base, "/v1/generate",
                        {"prompt": "ROMEO: ", "max_new_tokens": 4,
                         "session_id": sid})
        self.assertEqual(code, 200)
        self.assertGreaterEqual(_metrics(self.base)["sid_bindings"], 1)

        h = json.loads(_get(self.base + "/v1/health")[1])
        winfo = h["worker_health"]
        self.assertEqual(len(winfo), 2)
        self.assertTrue(all(w["pid"] for w in winfo))

        before = self._restarts()
        os.kill(winfo[0]["pid"], signal.SIGKILL)

        ok = False
        for _ in range(60):
            time.sleep(0.25)
            d = _metrics(self.base)
            if d["worker_restarts"] > before:
                ok = True
                break
        self.assertTrue(ok, "supervisor 未自动拉起崩溃的 worker")
        self.assertEqual(d["workers_alive"], 2, d)
        self.assertEqual(d["worker_restart_failures"], 0, d)
        self.assertEqual(d["sid_bindings"], 0,
                         "重启后必须解绑指向旧进程的粘性会话")

        # 新 worker 的 pid 必须不同，且能正常生成
        h2 = json.loads(_get(self.base + "/v1/health")[1])
        new_pids = {w["idx"]: w["pid"] for w in h2["worker_health"]}
        self.assertNotEqual(new_pids[0], winfo[0]["pid"])
        self.assertEqual(new_pids[1], winfo[1]["pid"],
                         "不该重启健康的 worker")
        code, r = _post(self.base, "/v1/generate",
                        {"prompt": "ROMEO: ", "max_new_tokens": 6})
        self.assertEqual(code, 200, r)
        self.assertTrue(r["choices"][0]["text"])

        # 旧会话内容随进程消失：应明确 404，而不是挂住或 500
        code, r = _post(self.base, "/v1/generate",
                        {"prompt": "x", "max_new_tokens": 2,
                         "session_id": sid})
        self.assertEqual(code, 404, r)

    def test_3_sigterm_stops_supervisor_cleanly(self):
        """停机时 supervisor 不能再拉起任何 worker。"""
        port = _free_port()
        proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(port), "--quiet",
             "--workers", "2"],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                if _get(base + "/live", 1)[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.05)
        h = json.loads(_get(base + "/v1/health")[1])
        pids = [w["pid"] for w in h["worker_health"]]
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 0,
                         "SIGTERM 必须干净退出而不是与重启拉锯")
        time.sleep(0.5)
        for pid in pids:
            with self.subTest(pid=pid):
                alive = os.path.exists(f"/proc/{pid}")
                # 僵尸也可能残留 /proc，检查状态而不是存在性
                if alive:
                    st = open(f"/proc/{pid}/stat").read().split()[2]
                    self.assertEqual(st, "Z",
                                     f"worker {pid} 未被回收: state={st}")

    def test_4_prometheus_helper_accepts_new_field(self):
        t = render_prometheus({"worker_restarts_total": 3})
        self.assertIn("activamoe_worker_restarts_total 3", t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
