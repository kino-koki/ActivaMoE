"""量化质量报告 quality_report / CLI 误用防护回归测试。

修复前的真实故障：
- ``quality --fp32 served_model --quant served_model`` 静默输出
  「质量报告 fp32/None」+ cos=1.0 + 一致率 1.0 的假报告，其实是在拿
  fp32 跟自己比；用户会误以为量化几乎无损。
- 反过来把量化目录传给 --fp32 同样静默给出无意义数字。
- 两个不同配置的目录也会算出误导性结论。
- ``--seeds 0`` 触发 numpy RuntimeWarning + "zero-size array to
  reduction operation..."。
- quality 的 --fp32 / --quant 目录完全没预检，不存在时只抛裸
  OSError 路径，没有可操作提示。

现在三类误用一律 exit 2 中文提示，正确路径仍给出真实有损报告。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.quant import quality_report  # noqa: E402


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "activamoe.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=300)


class QualityFixture(unittest.TestCase):
    """共享量化目录，避免每个用例都重新量化。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.qdir = os.path.join(cls.tmp.name, "model_int4")
        r = _cli("quantize", "--model", MODEL, "--out", cls.qdir,
                 "--dtype", "int4", "--axis", "tensor")
        assert r.returncode == 0, r.stdout + r.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestQualityCLI(QualityFixture):
    def _quality(self, fp32, quant, *extra):
        return _cli("quality", "--fp32", fp32, "--quant", quant,
                    "--seeds", "2", "--tokens", "4", *extra)

    def assert_clean_error(self, r, hint):
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn(hint, r.stderr)
        self.assertNotIn("质量报告", r.stdout,
                         "误用不能输出假的质量报告")

    def test_valid_report_is_real(self):
        r = self._quality(MODEL, self.qdir)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("质量报告 int4/tensor", r.stdout)
        self.assertNotIn("cos=1.0 ", r.stdout,
                         "正确路径应体现量化有损")

    def test_quant_is_not_quantized(self):
        self.assert_clean_error(
            self._quality(MODEL, MODEL),
            "--quant 目录不是量化模型")

    def test_fp32_is_quantized(self):
        self.assert_clean_error(
            self._quality(self.qdir, MODEL),
            "--fp32 目录是量化模型")

    def test_both_quantized(self):
        self.assert_clean_error(
            self._quality(self.qdir, self.qdir),
            "--fp32 目录是量化模型")

    def test_mismatched_config(self):
        diff = os.path.join(self.tmp.name, "model_diff")
        shutil.copytree(self.qdir, diff)
        p = os.path.join(diff, "runtime_config.json")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        d["model_type"] = "another_model"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)
        self.assert_clean_error(
            self._quality(MODEL, diff),
            "runtime_config.json 不一致")

    def test_seeds_zero(self):
        r = _cli("quality", "--fp32", MODEL, "--quant", self.qdir,
                 "--seeds", "0", "--tokens", "4")
        self.assert_clean_error(r, "--seeds 必须 >= 1")
        self.assertNotIn("RuntimeWarning", r.stderr)

    def test_missing_dir_is_actionable(self):
        r = self._quality(os.path.join(self.tmp.name, "nope"), self.qdir)
        self.assert_clean_error(r, "--fp32 目录不存在")
        self.assertIn("activamoe convert", r.stderr)
        r = self._quality(MODEL, os.path.join(self.tmp.name, "nope"))
        self.assert_clean_error(r, "--quant 目录不存在")

    def test_report_file_only_written_on_success(self):
        out = os.path.join(self.tmp.name, "q.json")
        r = self._quality(MODEL, MODEL, "--out", out)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(os.path.exists(out))


class TestQualityReportAPI(QualityFixture):
    def test_library_rejects_misuse(self):
        cases = [
            (MODEL, MODEL, "--quant 目录不是量化模型"),
            (self.qdir, MODEL, "--fp32 目录是量化模型"),
            (self.qdir, self.qdir, "--fp32 目录是量化模型"),
        ]
        for fp32, quant, hint in cases:
            with self.subTest(hint=hint):
                with self.assertRaises(ValueError) as cm:
                    quality_report(fp32, quant, seeds=1, tokens=2,
                                   quiet=True)
                self.assertIn(hint, str(cm.exception))

    def test_library_valid(self):
        rep = quality_report(MODEL, self.qdir, seeds=1, tokens=2,
                             quiet=True)
        self.assertEqual(rep["dtype"], "int4")
        self.assertEqual(rep["axis"], "tensor")
        self.assertEqual(rep["quant_dir"], self.qdir)
        self.assertLess(rep["expert_output_cos"]["mean"], 1.0)
        self.assertGreater(rep["expert_output_rel_err"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
