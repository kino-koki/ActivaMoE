"""采样参数类型契约与 dense 权重形状快速失败回归测试。

修复前的真实故障：
- SamplingParams.from_dict(strict=True) 仍用 float(raw)/int(float(raw))，
  所以 HTTP 里 temperature=true 静默变成随机采样、"0.8" 被吞下、
  top_k=2.7 被截成 2 —— 与 _int_field 的严格口径不一致。
- load_dense 只查缺失张量与 tok_emb 行数：head 少几列就静默变成
  另一个词表，router 少几列就少选专家，Wq/pos_emb 畸形则在前向炸
  matmul 报错甚至 IndexError traceback；`info` 一律显示 ok。

只依赖标准库 + numpy。
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.runtime import load_dense, ModelConfig  # noqa: E402
from activamoe.sampling import SamplingParams, selfcheck  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "activamoe.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=120)


def _req(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"Content-Type": "application/json"} if data else {}
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestSamplingParamsStrict(unittest.TestCase):
    def test_sampler_selfcheck_unchanged(self):
        out = selfcheck()
        self.assertTrue(out["reproducible"])
        self.assertEqual(out["greedy"], 1)
        self.assertEqual(out["topk_greedy"], 1)

    def test_strict_accepts_json_numbers(self):
        p = SamplingParams.from_dict(
            {"temperature": 0.9, "top_k": 5, "top_p": 0.8,
             "repetition_penalty": 1.2, "repetition_window": 16,
             "seed": 7}, strict=True)
        self.assertEqual(p.to_dict(),
                         {"temperature": 0.9, "top_k": 5, "top_p": 0.8,
                          "repetition_penalty": 1.2,
                          "repetition_window": 16, "seed": 7})

    def test_strict_rejects_wrong_types(self):
        cases = [
            ({"temperature": True}, "temperature 必须是数字"),
            ({"top_p": False}, "top_p 必须是数字"),
            ({"temperature": "0.8"}, "temperature 必须是数字"),
            ({"top_k": "5"}, "top_k 必须是数字"),
            ({"repetition_penalty": None},
             "repetition_penalty 必须是数字"),
            ({"top_k": 2.7}, "top_k 必须是整数"),
            ({"repetition_window": 2.9}, "repetition_window 必须是整数"),
            ({"seed": 1.5}, "seed 必须是整数"),
            ({"temperature": float("nan")},
             "temperature 必须是有限数字"),
            ({"temperature": 6.0},
             "temperature 必须在 [0.0, 5.0] 内"),
            ({"top_k": -1}, "top_k 必须在 [0, 1000000] 内"),
        ]
        for d, hint in cases:
            with self.subTest(d=d):
                with self.assertRaises(ValueError) as cm:
                    SamplingParams.from_dict(d, strict=True)
                self.assertIn(hint, str(cm.exception))

    def test_lenient_mode_keeps_historical_clamping(self):
        # 内部/离线实验用，不能因为 HTTP 收紧而改变行为
        p = SamplingParams.from_dict({"temperature": "oops",
                                      "top_k": 2.7,
                                      "top_p": float("inf")})
        self.assertEqual(p.temperature, 0.0)
        self.assertEqual(p.top_k, 2)
        self.assertEqual(p.top_p, 1.0)
        p2 = SamplingParams.from_dict({"temperature": True})
        self.assertEqual(p2.temperature, 1.0)


class TestHTTPSamplingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet"],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        for _ in range(80):
            try:
                if _req("GET", cls.base + "/v1/health")[0] == 200:
                    return
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.1)
        cls.tearDownClass()
        raise RuntimeError("服务未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()

    def _post(self, path, body):
        return _req("POST", self.base + path, body)

    def test_bad_sampling_types_are_400(self):
        cases = [
            {"temperature": True}, {"temperature": "0.8"},
            {"top_p": False}, {"top_k": 2.7},
            {"repetition_window": 2.9}, {"seed": 1.5},
            {"repetition_penalty": None},
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                code, body = self._post(
                    "/v1/generate",
                    {"prompt": "ROMEO: ", "max_new_tokens": 4, **extra})
                self.assertEqual(code, 400, body)
                self.assertIn("参数非法", body)

    def test_valid_sampling_still_200(self):
        code, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 8,
             "temperature": 0.9, "top_k": 5, "top_p": 0.9,
             "repetition_penalty": 1.1, "repetition_window": 16,
             "seed": 7})
        self.assertEqual(code, 200, body)
        self.assertEqual(len(json.loads(body)["tokens"]), 8)

    def test_batch_path_uses_same_strictness(self):
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 4, "temperature": True})
        self.assertEqual(code, 400, body)
        self.assertIn("temperature 必须是数字", body)
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 4, "top_k": 3, "temperature": 0.5})
        self.assertEqual(code, 200, body)


class TestDenseShapeValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "model")
        shutil.copytree(MODEL, self.dir, dirs_exist_ok=True)
        self.cfg = ModelConfig.load(
            os.path.join(self.dir, "runtime_config.json"))
        z = np.load(os.path.join(self.dir, "dense.npz"))
        self.data = {k: z[k] for k in z.files}

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, mut):
        d = {k: v.copy() for k, v in self.data.items()}
        mut(d)
        np.savez(os.path.join(self.dir, "dense.npz"), **d)

    def test_valid_model_loads(self):
        out = load_dense(self.dir, self.cfg)
        self.assertEqual(out["head"].shape, (self.cfg.d,
                                            self.cfg.vocab_size))

    def test_bad_shapes_fail_fast_with_actionable_message(self):
        cases = [
            (lambda d: d.update(head=d["head"][:, :10]), "head:"),
            (lambda d: d.update(**{"L0.Wq": d["L0.Wq"][:, :30]}),
             "L0.Wq:"),
            (lambda d: d.update(pos_emb=d["pos_emb"][:10]), "pos_emb:"),
            (lambda d: d.update(**{"L0.router": d["L0.router"][:, :4]}),
             "L0.router:"),
            (lambda d: d.update(**{"ln_f.g": d["ln_f.g"][:10]}),
             "ln_f.g:"),
        ]
        for mut, hint in cases:
            with self.subTest(hint=hint):
                self._write(mut)
                with self.assertRaises(ValueError) as cm:
                    load_dense(self.dir, self.cfg)
                self.assertIn("形状与 runtime_config.json 不符",
                              str(cm.exception))
                self.assertIn(hint, str(cm.exception))

    def test_missing_tensor_still_reports_name(self):
        self._write(lambda d: d.pop("L1.Wo"))
        with self.assertRaises(ValueError) as cm:
            load_dense(self.dir, self.cfg)
        self.assertIn("缺少张量", str(cm.exception))
        self.assertIn("L1.Wo", str(cm.exception))

    def test_cli_info_rejects_corrupt_weights_without_traceback(self):
        self._write(lambda d: d.update(head=d["head"][:, :10]))
        r = _cli("info", "--model", self.dir)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("张量形状与 runtime_config.json 不符", r.stderr)
        r2 = _cli("generate", "--model", self.dir,
                  "--prompt", "ROMEO: ", "-n", "4")
        self.assertEqual(r2.returncode, 2, r2.stderr)
        self.assertNotIn("Traceback", r2.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
