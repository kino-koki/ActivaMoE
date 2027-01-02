"""批量流式 strict 路径必须真的推 chunk 事件（B=1 自动 strict）。

实测缺口：/v1/batch_generate 带 stream=true 且只有 1 条 prompt 时，
batch_generate 走 `goes_strict = strict or B == 1` 分支，而该分支完全
不调用 on_step。结果 SSE 里一个 batch.chunk 都没有，只有
`{"done":true,"steps":0,"texts":["the "]}` + [DONE]：客户端看到
「零步却生成了文本」，steps 与 tail 自相矛盾，master 侧 total_tokens
也因 emitted=0 漏记。池模式一样（master 转发到 worker 仍是 B=1）。
B>=2 走批量前向，on_step 正常，作为对照。

修复：
* ActivaMoE.generate 增加 on_step(step, [token])，在 stream_generate
  的迭代中逐 token 实时回调（回调抛断连异常可立即中断生成，不是
  「攒完再补发」），并在 finally 显式 close iterator；
* BatchEngine.batch_generate 的 strict 分支在 B==1 时透传回调；
  B>1 且库 API 直接带 on_step 时按最短长度补推，保证事件契约；
* 批量流式失败补齐 _status=500 / _log_error，与 _stream 同口径
  （SSE 响应头仍是 200，靠 error 事件表达失败）。

验证：B=1 SSE 4 个 chunk、steps=4、token 序列与非流式一致、
total_tokens 如实增加；B=2 仍 4 个 chunk；回调第 1 步抛异常即
中断生成；失败时 errors+1、日志 500/error、延迟分位 +0。
"""
from __future__ import annotations

import contextlib
import io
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

from activamoe.batch import BatchEngine  # noqa: E402
from activamoe.runtime import ActivaMoE  # noqa: E402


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


def _post(base, path, obj, timeout=20):
    body = json.dumps(obj).encode()
    r = urllib.request.Request(base + path, data=body,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as x:
        return x.read().decode()


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


def _events(out):
    return [json.loads(l[6:]) for l in out.splitlines()
            if l.startswith("data: {")]


class TestEngineOnStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ActivaMoE.from_pretrained(MODEL)

    def test_single_request_on_step_is_realtime_and_matches_tokens(self):
        be = BatchEngine(self.model)
        seen = []
        r = be.batch_generate(["ROMEO: "], 4, seed=0,
                              on_step=lambda t, x: seen.append((t, list(x))))
        self.assertEqual(len(seen), 4)
        self.assertEqual([t for t, _ in seen], [0, 1, 2, 3])
        self.assertEqual([x[0] for _, x in seen], r.results[0].tokens)
        self.assertEqual([x.text for x in r.results], ["the "])

    def test_callback_exception_interrupts_generation(self):
        """回调在迭代中触发，而非生成结束后补发。"""
        be = BatchEngine(self.model)
        seen = []

        def cb(t, toks):
            seen.append((t, list(toks)))
            if t == 1:
                raise ConnectionResetError("client left")
        with self.assertRaises(ConnectionResetError):
            be.batch_generate(["ROMEO: "], 4, seed=0, on_step=cb)
        self.assertEqual([t for t, _ in seen], [0, 1],
                         "必须在第 1 步就中断，而不是跑满 4 步")

    def test_multi_request_strict_still_emits_steps(self):
        be = BatchEngine(self.model)
        seen = []
        r = be.batch_generate(["ROMEO: ", "JULIET: "], 4, strict=True,
                              seed=0,
                              on_step=lambda t, x: seen.append((t, list(x))))
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(len(x) == 2 for _, x in seen))
        self.assertEqual([x[0] for _, x in seen], r.results[0].tokens)

    def test_generate_without_callback_unchanged(self):
        """on_step 是可选参数，不改变原有逐 token 结果。"""
        g = self.model.generate("ROMEO: ", max_new_tokens=4, seed=0)
        self.assertEqual(g.text, "the ")


class TestBatchStreamHttp(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            obj = {"prompts": ["ROMEO: "], "max_new_tokens": 4,
                   "stream": True, "seed": 0}
            a = _metrics(base)
            out = _post(base, "/v1/batch_generate", obj)
            ev = _events(out)
            chunks = [e for e in ev if e.get("object") == "batch.chunk"]
            tails = [e for e in ev if e.get("done")]
            self.assertEqual(len(chunks), 4,
                             "B=1 strict 必须推 4 个 batch.chunk")
            self.assertEqual([c["step"] for c in chunks], [0, 1, 2, 3])
            self.assertTrue(all(len(c["tokens"]) == 1 for c in chunks))
            self.assertEqual(len(tails), 1)
            self.assertEqual(tails[0]["steps"], 4)
            self.assertIn(b"data: [DONE]", out.encode())

            plain = json.loads(_post(
                base, "/v1/batch_generate",
                {"prompts": ["ROMEO: "], "max_new_tokens": 4, "seed": 0}))
            self.assertEqual(tails[0]["texts"],
                             [x["text"] for x in plain["results"]])
            self.assertEqual([c["tokens"][0] for c in chunks],
                             plain["results"][0]["tokens"])

            c = _metrics(base)
            self.assertGreaterEqual(c["total_tokens"] - a["total_tokens"], 4,
                                    "流式 token 不能因 steps=0 漏记")
            self.assertEqual(c["errors"], a["errors"])

            # B=2 走批量前向，作为对照不受影响
            out2 = _post(base, "/v1/batch_generate",
                         {"prompts": ["ROMEO: ", "JULIET: "],
                          "max_new_tokens": 4, "stream": True, "seed": 0})
            chunks2 = [e for e in _events(out2)
                       if e.get("object") == "batch.chunk"]
            self.assertEqual(len(chunks2), 4)
            self.assertTrue(all(len(x["tokens"]) == 2 for x in chunks2))
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))


class TestBatchStreamFailureMarksLog(unittest.TestCase):
    def test_sse_failure_is_500_in_access_log(self):
        from activamoe import cli

        port = _free_port()
        model = ActivaMoE.from_pretrained(MODEL)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            srv = cli.serve(model, port=port, blocking=False,
                            verbose=False, log_json=True)
            base = f"http://127.0.0.1:{port}"
            try:
                for _ in range(120):
                    try:
                        urllib.request.urlopen(base + "/live",
                                               timeout=1).read()
                        break
                    except Exception:
                        time.sleep(0.02)
                a = _metrics(base)

                def boom(*args, **kwargs):
                    raise RuntimeError("injected batch stream failure")
                srv.batch_engine.batch_generate = boom

                out = _post(base, "/v1/batch_generate",
                            {"prompts": ["ROMEO: "],
                             "max_new_tokens": 4, "stream": True})
                self.assertIn('"error"', out)
                time.sleep(0.3)
                c = _metrics(base)
                self.assertEqual(c["errors"] - a["errors"], 1)
                self.assertEqual(c["latency_ms"]["count"],
                                 a["latency_ms"]["count"],
                                 "失败的生成不该进延迟分位")
                self.assertEqual(c["cancelled"], a["cancelled"])
            finally:
                srv.shutdown()
                srv.server_close()
        lines = [json.loads(l) for l in buf.getvalue().splitlines()
                 if l.strip()]
        gen = [r for r in lines
               if r.get("path") == "/v1/batch_generate"]
        self.assertEqual(len(gen), 1)
        self.assertEqual(gen[0]["status"], 500)
        self.assertEqual(gen[0]["level"], "error")
        self.assertIn("error", gen[0])
        self.assertNotIn("cancelled", gen[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
