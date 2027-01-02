"""池 master 在 worker 上游提前断连时不得破坏响应边界 / 伪装成成功。

用「假上游」替代 worker 端口精确复现三个真实缺陷（同进程起池后把
state.workers[i].port 全部指向一个 socketserver，按请求路径返回不完整
响应；探活 /v1/health 仍返回正常 JSON，保证 responsive 不被干扰）：

1) 非流式上游声明 Content-Length: 100 却只发 6 字节就关闭：
   _pipe 的 send_response(200) 已把状态行写进 _headers_buffer 但未
   flush，r.read() 抛 IncompleteRead 后外层 502 又 send_response 追加
   一条 —— 实测客户端收到
   `HTTP/1.1 200 OK` 与 `HTTP/1.1 502 Bad Gateway` 拼在同一个响应里，
   且 200 没有 Content-Length，keep-alive 直接挂死。
2) SSE 上游发 1 个 token 后提前关闭：HTTPResponse.readline() 只返回
   EOF 不抛异常，master 当成正常结束，实测 errors=0 / cancelled=0 /
   访问日志 status=200，把上游故障伪装成成功。
3) 三处 `worker 不可用: {e}` 把 IncompleteRead 内部异常文本回给客户端，
   与既有「5xx 不回显内部异常」的契约不一致。

现在：_pipe 非流式 read 异常清 _headers_buffer；end_headers 后记
_response_committed，外层 catch 在已提交时只补 SSE error 事件、不写
第二条状态行；SSE 缺 `data: [DONE]` 且非客户端取消时记 502；所有
502 用固定文案 + 断连，内部异常只在 verbose 下打服务端日志。
"""
from __future__ import annotations

import json
import os
import socket
import socketserver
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

from activamoe import workers  # noqa: E402


OK_JSON = (b'{"status":"ok","mode":"single-process",'
           b'"version":"0.1a0","license":"LicenseRef-MITNC-1.0",'
           b'"sessions":{"active":0,"limit":64,"ttl_s":600.0},'
           b'"workers":1,"workers_total":1,"workers_alive":1,'
           b'"workers_responsive":1,"features":[],"backend":"mmap",'
           b'"scheduler":"dynamic","blas_threads_per_worker":1}')


class _FakeUpstream(socketserver.BaseRequestHandler):
    mode = "short_json"

    def handle(self):
        self.request.settimeout(5)
        try:
            data = self.request.recv(65536)
        except Exception:
            return
        head = data.split(b"\r\n\r\n", 1)[0]
        line = head.split(b"\r\n", 1)[0] if head else b""
        path = line.split(b" ")[1] if len(line.split(b" ")) > 1 else b"/"
        # 探活/聚合必须正常响应，否则 supervisor 会把所有 worker 标成
        # 无响应，pick() 走不到我们想测的转发路径。
        if path.startswith(b"/v1/health") or path == b"/live":
            body = OK_JSON
            self.request.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + b"Content-Length: " + str(len(body)).encode()
                + b"\r\nConnection: close\r\n\r\n" + body)
            return
        if path in (b"/v1/metrics", b"/v1/sessions", b"/v1/models",
                    b"/v1/stats"):
            body = b"{}"
            self.request.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + b"Content-Length: " + str(len(body)).encode()
                + b"\r\nConnection: close\r\n\r\n" + body)
            return
        if self.mode == "short_sse":
            self.request.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream; charset=utf-8\r\n"
                b"Content-Length: 100\r\n\r\n"
                b'data: {"token": "x"}\n\n')
            return
        # 非流式：声明 100 字节，只发 6 字节
        self.request.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"Content-Length: 100\r\n\r\n" + b'{"a":1')


class _FakeServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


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


class _PoolWithFakeUpstream:
    def __init__(self, mode):
        self.mode = mode
        self.port = _free_port()
        self.fake = _FakeServer(("127.0.0.1", 0),
                                type("_H", (_FakeUpstream,),
                                     {"mode": mode}))
        self.fake_thread = threading.Thread(
            target=self.fake.serve_forever, daemon=True)
        self.fake_thread.start()
        self.fake_port = self.fake.server_address[1]
        self.srv = workers.serve_pool(
            MODEL, port=self.port, blocking=False,
            worker_supervisor=False)
        self.st = self.srv.state
        self.base = f"http://127.0.0.1:{self.port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(self.base + "/live",
                                       timeout=1).read()
                break
            except Exception:
                time.sleep(0.02)
        self.real_ports = [w.port for w in self.st.workers]
        for w in self.st.workers:
            w.port = self.fake_port
        time.sleep(0.6)  # 等一轮 probe_all 稳定 responsive

    def close(self):
        for w, p in zip(self.st.workers, self.real_ports):
            w.port = p
        self.srv.shutdown()
        self.srv.server_close()
        for w in self.st.workers:
            try: w.stop()
            except Exception: pass
        self.fake.shutdown()
        self.fake.server_close()
        self.fake_thread.join(timeout=5)


def _post_request(body, path="/v1/generate"):
    return (b"POST " + path.encode() + b" HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body)


class TestPoolUpstreamDisconnect(unittest.TestCase):
    def _check_single_502(self, ctx, body, path="/v1/generate"):
        a = ctx.st.counters()[1]
        out = _raw(ctx.port, _post_request(body, path))
        status = [l for l in out.split(b"\r\n")
                  if l.startswith(b"HTTP/1.1 ")]
        self.assertEqual(len(status), 1,
                         "只能有一条状态行: " + repr(status))
        self.assertIn(b"502 Bad Gateway", status[0], out[:600])
        self.assertIn(b"Connection: close", out[:600])
        self.assertIn(b'"code": 502', out)
        self.assertNotIn(b"IncompleteRead", out,
                         "内部异常文本不得回显给客户端")
        self.assertIn("worker 不可用，请稍后重试".encode(), out)
        c = ctx.st.counters()[1]
        self.assertEqual(c - a, 1, "502 应计入 errors")
        return out

    def test_short_json_response_is_single_502(self):
        ctx = _PoolWithFakeUpstream("short_json")
        try:
            self._check_single_502(
                ctx, b'{"prompt":"ROMEO: ","max_new_tokens":2}')
            # 下游客户端用标准库也应正常解析成 HTTPError，而不是
            # 卡在缺 Content-Length 的 200 上
            r = urllib.request.Request(
                ctx.base + "/v1/generate",
                data=b'{"prompt":"ROMEO: ","max_new_tokens":2}',
                headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as c:
                urllib.request.urlopen(r, timeout=10)
            self.assertEqual(c.exception.code, 502)
        finally:
            ctx.close()

    def test_aggregate_get_retries_without_stacking_status_lines(self):
        """do_GET 的 models/stats 会逐个 worker 重试，缓存也不能叠加。"""
        ctx = _PoolWithFakeUpstream("short_json")
        try:
            # 让 /v1/models 也走不完整响应路径
            orig = _FakeUpstream.handle

            def patched(self):
                self.request.settimeout(5)
                try: self.request.recv(65536)
                except Exception: return
                self.request.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 100\r\n\r\n" + b'{"a":1')
            # 用子类覆盖 handler，避免影响其它测试
            ctx.fake.RequestHandlerClass.handle = patched
            out = _raw(ctx.port,
                       b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
            status = [l for l in out.split(b"\r\n")
                      if l.startswith(b"HTTP/1.1 ")]
            self.assertEqual(len(status), 1, repr(status))
            self.assertIn(b"502 Bad Gateway", status[0], out[:600])
            self.assertNotIn(b"IncompleteRead", out)
        finally:
            ctx.close()

    def test_short_sse_is_error_not_success(self):
        ctx = _PoolWithFakeUpstream("short_sse")
        try:
            a = ctx.st.counters()[1]
            cn = ctx.st.n_cancelled
            body = (b'{"prompt":"ROMEO: ","max_new_tokens":4,'
                    b'"stream":true}')
            out = _raw(ctx.port, _post_request(body))
            status = [l for l in out.split(b"\r\n")
                      if l.startswith(b"HTTP/1.1 ")]
            self.assertEqual(len(status), 1, repr(status))
            self.assertIn(b"200 OK", status[0],
                          "SSE 协议层仍是 200")
            self.assertIn("上游流式响应不完整".encode(), out)
            self.assertNotIn(b"HTTP/1.1 502", out,
                             "已提交的 SSE 流不能再写第二条状态行")
            self.assertEqual(ctx.st.counters()[1] - a, 1)
            self.assertEqual(ctx.st.n_cancelled, cn,
                             "上游故障不能记成客户端取消")
            self.assertEqual(out.count(b'data: {"token"'), 1)
        finally:
            ctx.close()


class TestNormalSseHasDone(unittest.TestCase):
    """真实 worker 的 SSE 必须带 [DONE]，且不得被新判据误报。"""

    def test_pool_sse_normal(self):
        import subprocess
        port = _free_port()
        p = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(port), "--quiet",
             "--workers", "2"],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(base + "/live",
                                           timeout=1).read()
                    break
                except Exception:
                    time.sleep(0.05)
            a = json.load(urllib.request.urlopen(
                base + "/v1/metrics", timeout=5))
            for obj, path in (
                    ({"prompt": "ROMEO: ", "max_new_tokens": 4,
                      "stream": True}, "/v1/generate"),
                    ({"prompts": ["ROMEO: "], "max_new_tokens": 4,
                      "stream": True}, "/v1/batch_generate")):
                r = urllib.request.Request(
                    base + path, data=json.dumps(obj).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(r, timeout=20) as x:
                    out = x.read()
                self.assertIn(b"data: [DONE]", out)
                self.assertNotIn(b'"error"', out)
            c = json.load(urllib.request.urlopen(
                base + "/v1/metrics", timeout=5))
            self.assertEqual(c["errors"] - a["errors"], 0)
            self.assertEqual(c["cancelled"] - a["cancelled"], 0)
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=30)
                except subprocess.TimeoutExpired: p.kill()


def _raw_expect(port, head, body, timeout=10):
    """发 Expect: 100-continue，等 100 后再发 body，返回全部字节。"""
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(timeout)
    s.sendall(head)
    out = b""
    try:
        while b"100 Continue" not in out:
            x = s.recv(65536)
            if not x:
                break
            out += x
        if b"100 Continue" in out:
            s.sendall(body)
        while True:
            x = s.recv(65536)
            if not x:
                break
            out += x
    except socket.timeout:
        pass
    s.close()
    return out


def _expect_head(body):
    return (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode()
            + b"\r\nExpect: 100-continue\r\n\r\n")


class TestExpect100FinalStatusLine(unittest.TestCase):
    """100 Continue 是中间响应，不能让外层误判「最终响应已提交」。

    上一轮给 end_headers 加 _response_committed 后实测回归：
    Expect: 100-continue + worker 不可用时，客户端只收到
    `HTTP/1.1 100 Continue` 再接一段裸 `data: {"error":...}`，
    没有最终状态行，urllib 直接 BadStatusLine。
    """

    def test_expect_then_short_json_yields_real_502(self):
        ctx = _PoolWithFakeUpstream("short_json")
        try:
            body = b'{"prompt":"ROMEO: ","max_new_tokens":2}'
            a = ctx.st.counters()[1]
            out = _raw_expect(ctx.port, _expect_head(body), body)
            status = [l for l in out.split(b"\r\n")
                      if l.startswith(b"HTTP/1.1 ")]
            self.assertEqual(status,
                             [b"HTTP/1.1 100 Continue",
                              b"HTTP/1.1 502 Bad Gateway"],
                             out[:700])
            self.assertIn(b'"code": 502', out)
            self.assertIn(b"Connection: close", out)
            self.assertNotIn(b"IncompleteRead", out)
            self.assertNotIn(b'data: {"error"', out,
                             "非流式路径不该吐 SSE 事件")
            self.assertEqual(ctx.st.counters()[1] - a, 1)
        finally:
            ctx.close()

    def test_expect_then_short_sse_yields_sse_error_not_status_line(self):
        ctx = _PoolWithFakeUpstream("short_sse")
        try:
            body = (b'{"prompt":"ROMEO: ","max_new_tokens":4,'
                    b'"stream":true}')
            a = ctx.st.counters()[1]
            out = _raw_expect(ctx.port, _expect_head(body), body)
            status = [l for l in out.split(b"\r\n")
                      if l.startswith(b"HTTP/1.1 ")]
            self.assertEqual(status,
                             [b"HTTP/1.1 100 Continue",
                              b"HTTP/1.1 200 OK"], out[:700])
            self.assertIn("上游流式响应不完整".encode(), out)
            self.assertNotIn(b"HTTP/1.1 502", out,
                             "已提交的 SSE 不能追加第二条最终状态行")
            self.assertEqual(ctx.st.counters()[1] - a, 1)
        finally:
            ctx.close()

    def test_expect_normal_has_final_status_line(self):
        """真实 worker 下 100 + 200，且只算一次请求、不涨 errors。"""
        import subprocess
        for extra in ((), ("--workers", "2")):
            with self.subTest(extra=extra):
                port = _free_port()
                p = subprocess.Popen(
                    [sys.executable, "-m", "activamoe.cli", "serve",
                     "--model", MODEL, "--port", str(port), "--quiet",
                     *extra],
                    cwd=ROOT, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
                base = f"http://127.0.0.1:{port}"
                try:
                    for _ in range(120):
                        try:
                            urllib.request.urlopen(
                                base + "/live", timeout=1).read()
                            break
                        except Exception:
                            time.sleep(0.05)
                    a = json.load(urllib.request.urlopen(
                        base + "/v1/metrics", timeout=5))
                    body = (b'{"prompt":"ROMEO: ",'
                            b'"max_new_tokens":4}')
                    out = _raw_expect(port, _expect_head(body), body)
                    status = [l for l in out.split(b"\r\n")
                              if l.startswith(b"HTTP/1.1 ")]
                    self.assertEqual(status,
                                     [b"HTTP/1.1 100 Continue",
                                      b"HTTP/1.1 200 OK"], out[:700])
                    self.assertIn(b'"text"', out)
                    c = json.load(urllib.request.urlopen(
                        base + "/v1/metrics", timeout=5))
                    # metrics 查询自身 +1，生成 +1
                    self.assertEqual(c["requests"] - a["requests"], 2)
                    self.assertEqual(c["errors"] - a["errors"], 0)
                    self.assertEqual(
                        c["latency_ms"]["count"]
                        - a["latency_ms"]["count"], 1)
                finally:
                    if p.poll() is None:
                        p.terminate()
                        try: p.wait(timeout=30)
                        except subprocess.TimeoutExpired: p.kill()


class TestProbeConnectionCleanup(unittest.TestCase):
    """supervisor 每 0.5s × N 并发探活，卡死 worker 不能持续漏 fd。"""

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"),
                         "需要 /proc/self/fd 统计打开的文件描述符")
    def test_ping_worker_never_leaks_sockets(self):
        import types
        from activamoe.workers import _PoolState

        # 假上游接受连接但不返回任何字节，逼出 getresponse() 超时
        fake = socket.socket()
        fake.bind(("127.0.0.1", 0))
        fake.listen(64)
        stop = threading.Event()

        def hold_then_close(c):
            # 保持连接不发任何字节，逼客户端 getresponse() 真正超时；
            # 短暂持有后关掉，避免测试自己淹没 fd 统计。
            time.sleep(0.15)
            try: c.close()
            except OSError: pass

        def accept_loop():
            while not stop.is_set():
                try:
                    fake.settimeout(0.1)
                    c, _ = fake.accept()
                    threading.Thread(target=hold_then_close, args=(c,),
                                     daemon=True).start()
                except socket.timeout:
                    continue
                except OSError:
                    break
        t = threading.Thread(target=accept_loop, daemon=True)
        t.start()

        st = _PoolState([types.SimpleNamespace(port=fake.getsockname()[1])],
                        None, 0, 0)
        st.probe_timeout = 0.05
        try:
            # 预热，排除首次 import / 线程创建的一次性 fd
            for _ in range(5):
                st.ping_worker(0)
            before = len(os.listdir("/proc/self/fd"))
            # CPython 的引用计数会把 HTTPConnection 立刻交给 GC，
            # 因此 fd 计数未必增长，但 socket.__del__ 会发出
            # "unclosed socket" ResourceWarning —— 这正是「靠 GC 才
            # 关闭」的证据；非 CPython 上就是真泄漏。用 warning 守护
            # 确定性关闭，比只数 fd 更可靠。
            import gc
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                for _ in range(40):
                    ok, _ = st.ping_worker(0)
                    self.assertFalse(ok, "无响应的上游必须判为不健康")
                    gc.collect()
                leaks = [x for x in caught
                         if issubclass(x.category, ResourceWarning)
                         and "unclosed" in str(x.message)]
            self.assertEqual(leaks, [],
                             f"探活超时留下了 {len(leaks)} 个未关闭 socket")
            after = len(os.listdir("/proc/self/fd"))
            self.assertLess(after - before, 10,
                            f"40 次探活超时泄漏了 {after - before} 个 fd")
            self.assertEqual(st.responsive[0], False)
        finally:
            stop.set()
            t.join(timeout=5)
            fake.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
