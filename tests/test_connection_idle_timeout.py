"""连接空闲超时：防止 slowloris / 空闲 keep-alive 永久占线程。

修复前实测（ThreadingHTTPServer 默认 socket 无超时）：
挂 10 个「完成一次 /live 后不再发请求」的 keep-alive 连接 + 10 个
「只发半截请求行」的慢连接，线程数 4 -> 24；等 12 秒仍是 24，只有
客户端主动 close 才降回 4。生产上少量连接即可把线程池耗尽。

现在两个 handler 通过 timeout property 让 socketserver 的
StreamRequestHandler.setup() 对每条连接 settimeout(--connection-timeout，
默认 60s，范围 1~600)；读请求行/headers 与 keep-alive 空闲等待到期时
handle_one_request 安静断连（不是 HTTP 请求，不进 requests/errors、不打
traceback）。SSE 写超时归入 cancelled 而非服务端错误。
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

from activamoe.server import (DEFAULT_CONNECTION_TIMEOUT,  # noqa: E402
                              ActivaMoEServer, _Handler)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--connection-timeout", "2", *extra]
    log = f"/tmp/activamoe_idle_{port}.log"
    f = open(log, "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=f)
    base = f"http://127.0.0.1:{port}"

    def why():
        # 云端 CI 上曾出现「服务未能启动」但注解里没有任何服务端
        # 信息，无法区分「进程崩溃」与「共享 runner 加载慢」。把
        # stderr 日志尾部带进异常，下次一眼定位。
        try:
            with open(log, "r", errors="replace") as g:
                return g.read()[-1500:].strip()
        except OSError:
            return "(无日志)"

    # 池要起两个 worker 各自加载权重，共享 runner 上可能明显慢于本地；
    # 120×0.05s=6s 太紧。放宽到 400×0.05s=20s，但进程一退出立刻失败。
    for _ in range(400):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, port, log, f
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(
                f"服务进程提前退出 rc={p.returncode}: {why()}")
        time.sleep(0.05)
    raise RuntimeError(f"服务未能启动（20s 超时）: {why()}")


def _stop(p, f=None):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()
    if f is not None:
        f.close()


def _threads(p):
    path = f"/proc/{p.pid}/task"
    if not os.path.isdir(path):
        return None
    return len(os.listdir(path))


def _idle_keepalive(port):
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"GET /live HTTP/1.1\r\nHost: x\r\n\r\n")
    # 必须按 Content-Length 读满整个响应：单次 recv 可能只拿到响应头，
    # 残留 body 会被后面「服务端已关闭」的 EOF 断言误读成"还活着"。
    f = s.makefile("rb")
    n = 0
    while True:
        line = f.readline()
        if line in (b"\r\n", b""):
            break
        if line.lower().startswith(b"content-length:"):
            n = int(line.split(b":", 1)[1])
    if n:
        f.read(n)
    return s


def _half_request(port):
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n")
    return s


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


class TestTimeoutWiring(unittest.TestCase):
    def test_handler_timeout_comes_from_server(self):
        self.assertEqual(DEFAULT_CONNECTION_TIMEOUT, 60.0)
        srv = ActivaMoEServer.__new__(ActivaMoEServer)
        srv.connection_timeout = 2.0
        h = _Handler.__new__(_Handler)
        h.server = srv
        self.assertEqual(h.timeout, 2.0)

    def test_cli_validation(self):
        for v in ("0", "0.5", "601", "abc"):
            with self.subTest(v=v):
                r = subprocess.run(
                    [sys.executable, "-m", "activamoe.cli", "serve",
                     "--model", MODEL, "--connection-timeout", v],
                    cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn("connection-timeout", r.stdout + r.stderr)


class TestIdleConnectionReclaim(unittest.TestCase):
    def _suite(self, p, base, port, log, f):
        socks = []
        try:
            before = _metrics(base)
            base_threads = _threads(p)
            for _ in range(10):
                socks.append(_idle_keepalive(port))
            for _ in range(10):
                socks.append(_half_request(port))
            time.sleep(0.5)
            peak = _threads(p)
            if peak is not None:
                self.assertGreaterEqual(peak - (base_threads or 0), 18,
                                       "20 条连接应各占一个线程（允许少量波动）")
            # 10 个 /live keep-alive 本身就是真实请求；从这里取基线，
            # 只看「空闲超时窗口」内的增量。
            attached = _metrics(base)
            self.assertGreater(attached["requests"], before["requests"])

            # 等超过 2s 的空闲超时，连接应被服务端关闭、线程回收
            time.sleep(4)
            after = _metrics(base)
            # /v1/metrics 抓取自身就是一个 HTTP 请求（begin_request 在
            # parse_request 时已入账），所以只允许 +1 = 本次抓取。
            self.assertEqual(after["requests"],
                             attached["requests"] + 1,
                             "空闲超时不是 HTTP 请求，窗口内不该有额外请求")
            self.assertEqual(after["errors"], attached["errors"],
                             "空闲超时不该抬高 errors_total")
            self.assertEqual(after["cancelled"],
                             attached["cancelled"])
            if base_threads is not None:
                # 池的 supervisor 每 0.5s 用 ThreadPoolExecutor 并发探活
                # 每个 worker（瞬时 +N 个线程），单次采样撞上探活窗口
                # 就会多出 1~2 个线程。实测全量 pytest 跑到 18 分钟时
                # 出现过一次 `7 not less than or equal to 6`，单独重跑
                # 3/3 通过 —— 是采样时序，不是连接没回收。改成在回收
                # 窗口内轮询，只要观测到回落即判定完成；真正的语义由
                # 上面「窗口内无额外请求/errors/cancelled」和下面的
                # EOF 断言守护，不靠一次瞬时线程快照。
                limit = base_threads + 2
                deadline = time.monotonic() + 4.0
                observed = []
                while True:
                    t = _threads(p)
                    observed.append(t)
                    if t is None or t <= limit or time.monotonic() >= deadline:
                        break
                    time.sleep(0.25)
                self.assertLessEqual(t, limit,
                                     f"空闲连接线程未被回收: {observed}")

            # 服务端已 FIN：客户端再读应得到 b''
            for s in socks[:2]:
                s.settimeout(2)
                try:
                    self.assertEqual(s.recv(16), b"",
                                     "服务端未关闭空闲连接")
                except (ConnectionResetError, OSError):
                    pass

            # 正常请求与 SSE 仍完全可用
            self.assertEqual(urllib.request.urlopen(
                base + "/live", timeout=5).status, 200)
            body = json.dumps({"prompt": "ROMEO: ",
                               "max_new_tokens": 4,
                               "stream": True}).encode()
            r = urllib.request.Request(
                base + "/v1/generate", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=20) as x:
                data = x.read().decode()
            self.assertIn("data: ", data)
            self.assertIn("[DONE]", data)
            # 关键回归：timeout socket 上 MSG_PEEK|MSG_DONTWAIT 曾被
            # Python 的 select 等待逻辑卡满 timeout，导致首个 token 后
            # 就被误判「客户端已走」——响应 200 却一个事件都没有。
            self.assertGreaterEqual(data.count("data: "), 4,
                                   "SSE 事件不应被连接超时截断")

            # 断连取消能力不能因为加了连接超时而退化
            c = socket.create_connection(("127.0.0.1", port))
            c.settimeout(5)
            cancel_body = json.dumps(
                {"prompt": "ROMEO: ", "max_new_tokens": 1024,
                 "stream": True}).encode()
            c.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Type: application/json\r\nContent-Length: "
                      + str(len(cancel_body)).encode() + b"\r\n\r\n"
                      + cancel_body)
            cf = c.makefile("rb")
            for _ in range(8):
                if cf.readline() in (b"\r\n", b""):
                    break
            for _ in range(2):
                cf.readline()
            cf.close()
            c.close()
            time.sleep(0.8)
            after_cancel = _metrics(base)
            self.assertGreater(after_cancel["cancelled"],
                               after["cancelled"],
                               "短连接超时下断连取消仍应生效")
            self.assertEqual(after_cancel["errors"], after["errors"],
                             "取消不该抬高 errors_total")

            f.flush()
            with open(log) as fh:
                lines = fh.readlines()
            self.assertEqual(lines, [],
                             "空闲超时不应打 traceback: " + "".join(lines[:3]))
        finally:
            for s in socks:
                try: s.close()
                except OSError: pass
            _stop(p, f)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
