"""JSON 非有限数值不得打穿 HTTP 层，整数字段类型契约必须统一。

实测（--rate-limit 0，单进程与 --workers 池对比）：

============================  ==============  ==============
请求体                          单进程            池
============================  ==============  ==============
{"max_new_tokens":1e999}       **零响应断连**    **502**
{"max_new_tokens":-1e999}      **零响应断连**    **502**
{"seed":1e999}                 **零响应断连**    **502**
============================  ==============  ==============

根因：``1e999`` 是合法 JSON 数字语法，但 Python ``json.loads`` 把它
解析成 ``float('inf')``；``_int_field`` 里的 ``int(raw)`` 抛
**OverflowError**（不是 ValueError 子类），绕过 do_POST 的
``except (TypeError, ValueError)`` 冒到 socketserver —— 单进程连接直接
断开、零响应且打一屏 traceback，池里 worker 线程炸掉使 master 返回
502 并误报「worker 不可用」。``Infinity`` / ``-Infinity`` 字面量同理。
代码里原本有 ``math.isfinite`` 检查，但放在 ``int(raw)`` **之后**，
非有限值永远走不到那里。

同时发现同一请求里两个整数字段契约分叉：``max_new_tokens: "16"``
被 `_int_field` 的宽松 ``int(str)`` 接受返回 200，而 ``seed: "1"``
被 `SamplingParams.from_dict(strict=True)` 拒绝返回 400；
``max_new_tokens: null`` 更是被 `req.get()` 当成「字段没出现」，静默
用默认 16 生成。HTTP 层此前的既定口径是「只接受 JSON 数字，拒绝
bool/字符串/null」。

现在 `_int_field`：
* 用 sentinel 区分「字段没出现」与「显式 null」，只有前者才回退别名/缺省；
* 只接受 int / 有限 float（拒 bool、str、None、容器）；
* 非有限 float 在 int() **之前**拦下，消息带 ``inf`` / ``-inf``；
* ``except`` 补 ``OverflowError`` 兜底；
* 有限整值 float（16.0）与整数、范围检查的行为保持不变。

所有 6 个调用点（普通生成、sessions、batch 的 n/seed/seeds、
max_tokens 别名）在两种部署形态都走同一份实现，因此一并覆盖。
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

from activamoe.server import _int_field, MAX_NEW_TOKENS  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=(), log=None):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet", *extra]
    f = open(log, "w") if log else subprocess.DEVNULL
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=f)
    base = f"http://127.0.0.1:{port}"
    for _ in range(400):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, port, f
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(p, f=None):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()
    if f is not None and hasattr(f, "close"):
        f.close()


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
    ls = [x.decode() for x in out.split(b"\r\n")
          if x.startswith(b"HTTP/1.1 ")]
    return ls[0] if ls else "NONE"


def _post(body, path=b"/v1/generate"):
    bb = body.encode() if isinstance(body, str) else body
    return (b"POST " + path + b" HTTP/1.1\r\nHost: x\r\n"
            + b"Content-Type: application/json\r\n"
            + b"Content-Length: " + str(len(bb)).encode()
            + b"\r\n\r\n" + bb)


# (请求, 期望码, 错误体里应出现的关键字)
INVALID = {
    "n 1e999": (_post('{"prompt":"a","max_new_tokens":1e999}'), 400,
               "有限整数"),
    "n -1e999": (_post('{"prompt":"a","max_new_tokens":-1e999}'), 400,
                "有限整数"),
    "n Infinity": (_post('{"prompt":"a","max_new_tokens":Infinity}'), 400,
                   "有限整数"),
    "n -Infinity": (_post('{"prompt":"a","max_new_tokens":-Infinity}'), 400,
                    "有限整数"),
    "n NaN": (_post('{"prompt":"a","max_new_tokens":NaN}'), 400,
              "有限整数"),
    "seed 1e999": (_post('{"prompt":"a","seed":1e999}'), 400, "有限整数"),
    "seed Infinity": (_post('{"prompt":"a","seed":Infinity}'), 400,
                      "有限整数"),
    "max_tokens 别名 1e999": (_post('{"prompt":"a","max_tokens":1e999}'),
                            400, "有限整数"),
    "n 字符串": (_post('{"prompt":"a","max_new_tokens":"16"}'), 400,
               "必须是整数"),
    "n null": (_post('{"prompt":"a","max_new_tokens":null}'), 400,
              "必须是整数"),
    "seed null": (_post('{"prompt":"a","seed":null}'), 400, None),
    "seed 字符串": (_post('{"prompt":"a","seed":"1"}'), 400, None),
    "sessions seed 1e999": (
        _post('{"seed":1e999}', b"/v1/sessions"), 400, "有限整数"),
    "sessions seed 字符串": (
        _post('{"seed":"1"}', b"/v1/sessions"), 400, "必须是整数"),
    "batch n 1e999": (
        _post('{"prompts":["a"],"max_new_tokens":1e999}',
              b"/v1/batch_generate"), 400, "有限整数"),
    "batch seeds 1e999": (
        _post('{"prompts":["a"],"seeds":[1e999]}',
              b"/v1/batch_generate"), 400, "有限整数"),
    "batch seeds 字符串": (
        _post('{"prompts":["a"],"seeds":["1"]}',
              b"/v1/batch_generate"), 400, "必须是整数"),
}

VALID = {
    "n 正常整数": (_post('{"prompt":"a","max_new_tokens":2}'), 200),
    "n 整值浮点": (_post('{"prompt":"a","max_new_tokens":2.0}'), 200),
    "n 缺省": (_post('{"prompt":"a"}'), 200),
}


class TestIntFieldUnit(unittest.TestCase):
    """引擎级：不依赖服务进程，直接打各种 Python 值。"""

    def test_non_finite(self):
        for v in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(v=v):
                with self.assertRaises(ValueError) as cm:
                    _int_field({"x": v}, "x", 1, 1, MAX_NEW_TOKENS)
                self.assertIn("有限整数", str(cm.exception))

    def test_reject_types(self):
        for v in ("16", "abc", None, True, False, [], {}, b"16"):
            with self.subTest(v=v):
                with self.assertRaises(ValueError) as cm:
                    _int_field({"x": v}, "x", 1, 1, MAX_NEW_TOKENS)
                self.assertIn("必须是整数", str(cm.exception))

    def test_accepted(self):
        self.assertEqual(
            _int_field({"x": 16}, "x", 1, 1, MAX_NEW_TOKENS), 16)
        self.assertEqual(
            _int_field({"x": 16.0}, "x", 1, 1, MAX_NEW_TOKENS), 16)
        self.assertEqual(_int_field({}, "x", 7, 1, MAX_NEW_TOKENS), 7)

    def test_aliases_and_bounds(self):
        self.assertEqual(_int_field({"max_tokens": 5}, "x", 1, 1,
                                    MAX_NEW_TOKENS, aliases=("max_tokens",)),
                         5)
        for v in (0, 1025, 2.5):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    _int_field({"x": v}, "x", 1, 1, MAX_NEW_TOKENS)


class _HttpMixin:
    DEPLOY_EXTRA = ()

    def _suite(self):
        port = _free_port()
        log = f"/tmp/activamoe_numeric_{port}.log"
        p, _, _, f = _start(port, ("--rate-limit", "0",
                                   *self.DEPLOY_EXTRA), log)
        try:
            for name, (data, code, keyword) in INVALID.items():
                with self.subTest(case=name):
                    out = _raw(port, data)
                    self.assertEqual(
                        _status(out), f"HTTP/1.1 {code} Bad Request",
                        f"{name}: {out[:300]!r}")
                    self.assertIn(b'"code": 400', out)
                    if keyword:
                        self.assertIn(keyword.encode(), out)
                    self.assertIn(b"X-Request-Id:", out[:500])
            for name, (data, code) in VALID.items():
                with self.subTest(case=name):
                    self.assertEqual(_status(_raw(port, data)),
                                     f"HTTP/1.1 {code} OK")
            # 一整批畸形数值之后服务仍完整可用，且 stderr 没有 traceback
            self.assertEqual(_status(_raw(port, VALID["n 正常整数"][0])),
                             "HTTP/1.1 200 OK")
            f.flush()
            err = open(log).read()
            self.assertNotIn("Traceback", err, err[-1500:])
            self.assertNotIn("OverflowError", err, err[-1500:])
        finally:
            _stop(p, f)

    def test_numeric_contract(self):
        self._suite()


class TestSingleProcess(_HttpMixin, unittest.TestCase):
    DEPLOY_EXTRA = ()


class TestWorkerPool(_HttpMixin, unittest.TestCase):
    DEPLOY_EXTRA = ("--workers", "2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
