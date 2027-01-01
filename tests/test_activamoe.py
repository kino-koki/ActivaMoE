"""ActivaMoE 标准回归测试（unittest，pytest 亦可直接收集）。

运行：
    python -m unittest discover -s tests -v
    python -m pytest -q tests

设计原则：只测「对外承诺」，不重复 e2e.py 的 48 项 HTTP 自检。
所有测试使用仓库自带的 served_model，不需要联网、不需要 GPU、
不生成 .weights 大文件，适合放进 CI 每次 push 都跑。
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.build_wheel import build  # noqa: E402
from activamoe.runtime import ActivaMoE  # noqa: E402
from activamoe.version import (DISPLAY_VERSION, LICENSE_ID,  # noqa: E402
                               VERSION)


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "activamoe.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=180)


class TestMetadata(unittest.TestCase):
    """版本与许可证只能有一个事实源，且必须随 wheel 分发。"""

    def test_single_source_of_truth(self):
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
            pyproject = f.read()
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
        self.assertIsNotNone(m, "pyproject.toml 缺少 version")
        self.assertEqual(m.group(1), VERSION)
        with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8") as f:
            self.assertIn(LICENSE_ID, f.read())
        self.assertEqual(DISPLAY_VERSION, "0.1alpha")

    def test_wheel_license_and_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = build(d)
            self.assertEqual(os.path.basename(path),
                             f"activamoe-{VERSION}-py3-none-any.whl")
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                dist = f"activamoe-{VERSION}.dist-info"
                meta = z.read(f"{dist}/METADATA").decode("utf-8")
                self.assertIn("MITNC-1.0", meta)
                self.assertNotRegex(meta, r"(?m)^License: MIT\s*$",
                                    "wheel 仍在冒充纯 MIT 许可证")
                self.assertIn("License-File: LICENSE", meta)
                self.assertIn(f"{dist}/LICENSE", names)
                self.assertIn(LICENSE_ID,
                              z.read(f"{dist}/LICENSE").decode("utf-8"))
                self.assertIn("activamoe/version.py", names)
                self.assertIn(f"Version: {VERSION}", meta)
                # RECORD 的哈希与大小必须与实际内容一致
                rec = list(csv.reader(io.StringIO(
                    z.read(f"{dist}/RECORD").decode("utf-8"))))
                for name, digest, size in rec:
                    if not digest:      # RECORD 自身
                        continue
                    data = z.read(name)
                    want = "sha256=" + base64.urlsafe_b64encode(
                        hashlib.sha256(data).digest()).rstrip(b"=").decode()
                    self.assertEqual(digest, want, name)
                    self.assertEqual(int(size), len(data), name)

    def test_health_reports_version(self):
        m = ActivaMoE.from_pretrained(MODEL, backend="mmap", budget_mib=0.0)
        try:
            h = m.health()
            self.assertEqual(h["version"], VERSION)
            self.assertEqual(h["license"], LICENSE_ID)
            self.assertEqual(h["display_version"], DISPLAY_VERSION)
            self.assertEqual(h["status"], "ok")
        finally:
            m.close()


class TestCIWorkflow(unittest.TestCase):
    """CI 配置本身也要被守护。

    曾出现 ``runs-on`` 在 verify 作业里写了两次，导致工作流无效：
    run 显示 failure 却生成 0 个 job，排查成本很高。这里用标准库
    做轻量结构检查，不引入 PyYAML 依赖。
    """

    def _lines(self):
        with open(os.path.join(ROOT, ".github", "workflows", "ci.yml"),
                  encoding="utf-8") as f:
            return [l.rstrip("\n") for l in f
                    if l.strip() and not l.lstrip().startswith("#")]

    def test_jobs_and_triggers_present(self):
        lines = self._lines()
        self.assertIn("on:", [l.strip() for l in lines])
        jobs = [l.strip()[:-1] for l in lines
                if l.startswith("  ") and not l.startswith("    ")
                and l.rstrip().endswith(":")]
        self.assertIn("verify", jobs)
        self.assertIn("e2e", jobs)

    def test_no_duplicate_job_level_keys(self):
        seen = {}
        job = None
        for l in self._lines():
            if (l.startswith("  ") and not l.startswith("    ")
                    and l.rstrip().endswith(":")):
                job = l.strip()[:-1]
            elif l.startswith("    ") and not l.startswith("      ") \
                    and ":" in l:
                key = l.strip().split(":", 1)[0]
                seen.setdefault((job, key), 0)
                seen[(job, key)] += 1
        dup = [k for k, v in seen.items() if v > 1]
        self.assertEqual(dup, [], f"作业级键重复: {dup}")

    def test_e2e_installs_requests(self):
        text = "\n".join(self._lines())
        self.assertIn("requests>=2.28", text,
                      "e2e 自检依赖 requests，漏装会让作业永远 import 失败")


class TestRuntime(unittest.TestCase):
    """核心承诺：三后端同一前向，输出逐 token 一致。"""

    def test_three_backends_agree(self):
        texts = {}
        for backend in ("resident", "sharded", "mmap"):
            m = ActivaMoE.from_pretrained(MODEL, backend=backend,
                                          budget_mib=0.0)
            try:
                texts[backend] = m.generate("ROMEO: ", 8, 0.0, 0)
            finally:
                m.close()
        self.assertEqual(len(set(t.text for t in texts.values())), 1)
        self.assertEqual(len(set(tuple(t.tokens) for t in texts.values())), 1)
        self.assertTrue(all(len(t.tokens) == 8 for t in texts.values()))

    def test_sampling_reproducible(self):
        m = ActivaMoE.from_pretrained(MODEL, backend="mmap", budget_mib=0.0)
        try:
            a = m.generate("ROMEO: ", 12, 0.8, 7)
            b = m.generate("ROMEO: ", 12, 0.8, 7)
            self.assertEqual(a.tokens, b.tokens)
        finally:
            m.close()


class TestCLI(unittest.TestCase):
    """命令行应该是可脚本化、会明确报错、不吐 traceback 的。"""

    def test_version(self):
        r = _cli("--version")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(VERSION, r.stdout)
        self.assertIn(LICENSE_ID, r.stdout)

    def test_missing_model_is_actionable(self):
        r = _cli("generate", "--model", "./definitely-not-here", "-n", "2")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("模型目录不存在", r.stderr)
        self.assertIn("activamoe convert", r.stderr)

    def test_model_root_gives_actionable_error(self):
        r = _cli("info", "--model", ".")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("runtime_config.json", r.stderr)

    def test_invalid_params_not_silently_swallowed(self):
        for args, hint in (
            (("-n", "-3"), "必须 >= 1"),
            (("--temperature", "-1"), "不能为负"),
            (("--budget", "-1"), "不能为负"),
        ):
            with self.subTest(args=args):
                r = _cli("generate", "--model", MODEL, "--prompt", "hi", *args)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertIn(hint, r.stderr)

    def test_zero_tokens_is_rejected(self):
        # 与 HTTP 侧的 1..1024 一致：0 以前静默返回空文本（exit 0）
        r = _cli("generate", "--model", MODEL, "--prompt", "hi", "-n", "0")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("必须 >= 1", r.stderr)
        r2 = _cli("generate", "--model", MODEL, "--prompt", "hi",
                  "-n", "99999")
        self.assertEqual(r2.returncode, 2, r2.stderr)
        self.assertIn("[1, 1024]", r2.stderr)

    def test_generate_json_is_machine_readable(self):
        r = _cli("generate", "--model", MODEL, "--prompt", "ROMEO: ",
                 "-n", "8", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["version"], VERSION)
        self.assertEqual(d["prompt"], "ROMEO: ")
        self.assertEqual(len(d["tokens"]), 8)
        self.assertIsInstance(d["text"], str)
        self.assertGreater(len(d["text"]), 0)
        self.assertIn("wall_ms", d["stats"])
        self.assertIn("backend", d["stats"])

    def test_verify_still_passes(self):
        r = _cli("verify", "--model", MODEL)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("verify OK", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
