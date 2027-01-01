"""部署清单 manifest.json / 分片完整性的快速失败回归测试。

修复前的真实故障（用损坏的部署目录实测）：
- 顶层数组 -> verify 报 "list indices must be integers"，info 抛
  AttributeError traceback 或显示 ok；
- shards 长度不足 -> verify 抛 IndexError traceback；
- slot_bytes=7 -> struct.error: unpack_from requires a buffer...；
- 缺 shards -> 隐晦的 list indices 错误；info 往往仍显示 ok；
- 极短分片文件 -> struct.error / np.frombuffer 隐晦报错。
现在统一由 manifest.load_manifest 在加载期给出可操作中文提示。

也守护 wheel 必须把新模块 manifest.py 打进去，否则脱离源码树安装后
runtime 的 import 会直接失败。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.manifest import load_manifest  # noqa: E402
from activamoe.runtime import ModelConfig  # noqa: E402


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "activamoe.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=180)


class TestLoadManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "manifest.json")
        with open(os.path.join(MODEL, "manifest.json"),
                  encoding="utf-8") as f:
            self.base = json.load(f)
        self.cfg = ModelConfig.load(
            os.path.join(MODEL, "runtime_config.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, mut=None, raw=None):
        if raw is not None:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(raw)
            return
        d = json.loads(json.dumps(self.base))
        if mut:
            new = mut(d)
            if isinstance(new, dict):
                d = new
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(d, f)

    def test_valid_manifest(self):
        self._write()
        man = load_manifest(self.dir, self.cfg, required=True)
        self.assertEqual(len(man["shards"]), self.cfg.L * self.cfg.E)

    def test_missing_file(self):
        self.assertEqual(load_manifest(self.dir, self.cfg), {})
        with self.assertRaises(ValueError) as cm:
            load_manifest(self.dir, self.cfg, required=True)
        self.assertIn("缺少 manifest.json", str(cm.exception))

    def test_bad_toplevel_and_json(self):
        self._write(raw="[1, 2]")
        with self.assertRaises(ValueError) as cm:
            load_manifest(self.dir, self.cfg)
        self.assertIn("顶层必须是 JSON 对象", str(cm.exception))
        self._write(raw="{bad")
        with self.assertRaises(ValueError) as cm:
            load_manifest(self.dir, self.cfg)
        self.assertIn("JSON 解析失败", str(cm.exception))

    def test_slot_bytes(self):
        for v, hint in ((7, ">= 48 的整数"), ("abc", ">= 48 的整数"),
                        (True, ">= 48 的整数")):
            with self.subTest(v=v):
                self._write(lambda d, v=v: d.update(slot_bytes=v))
                with self.assertRaises(ValueError) as cm:
                    load_manifest(self.dir, self.cfg)
                self.assertIn(hint, str(cm.exception))

    def test_shard_entry_type_without_cfg(self):
        self._write(lambda d: d.update(shards=[1, 2]))
        with self.assertRaises(ValueError) as cm:
            load_manifest(self.dir)
        self.assertIn("必须是对象", str(cm.exception))

    def test_shards_shape(self):
        cases = [
            (lambda d: d.pop("shards"), "缺少 shards 数组"),
            (lambda d: d.update(shards=d["shards"][:3]), "与配置不符"),
            (lambda d: d["shards"][0].update(sha256="bad"),
             "64 位十六进制哈希"),
            (lambda d: d["shards"][1].update(bytes=0), "正整数"),
            (lambda d: d.update(shards=[1, 2]), "与配置不符"),
        ]
        for mut, hint in cases:
            with self.subTest(hint=hint):
                self._write(mut)
                with self.assertRaises(ValueError) as cm:
                    load_manifest(self.dir, self.cfg)
                self.assertIn(hint, str(cm.exception))


class TestCLIFailFast(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "model")
        shutil.copytree(MODEL, self.dir, dirs_exist_ok=True)
        self.path = os.path.join(self.dir, "manifest.json")
        with open(self.path, encoding="utf-8") as f:
            self.base = json.load(f)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, mut=None, raw=None):
        if raw is not None:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(raw)
            return
        d = json.loads(json.dumps(self.base))
        new = mut(d) if mut else None
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(new if isinstance(new, dict) else d, f)

    def _assert_clean(self, cmd, hint):
        r = _cli(cmd, "--model", self.dir)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn(hint, r.stderr)

    def test_corrupt_manifest_never_shows_ok_or_traceback(self):
        cases = [
            (lambda d: d.pop("shards"), "缺少 shards 数组"),
            (lambda d: d.update(shards=d["shards"][:3]), "与配置不符"),
            (lambda d: d.update(slot_bytes=7), ">= 48 的整数"),
            (lambda d: d["shards"][0].update(sha256="bad"),
             "64 位十六进制哈希"),
        ]
        for mut, hint in cases:
            with self.subTest(hint=hint):
                self._write(mut)
                self._assert_clean("verify", hint)
                self._assert_clean("info", hint)

    def test_top_level_array(self):
        self._write(raw="[1,2]")
        self._assert_clean("verify", "顶层必须是 JSON 对象")
        self._assert_clean("info", "顶层必须是 JSON 对象")

    def test_bad_json(self):
        self._write(raw="{bad")
        self._assert_clean("verify", "JSON 解析失败")

    def test_missing_manifest_verify_is_actionable(self):
        os.remove(self.path)
        self._assert_clean("verify", "缺少 manifest.json")

    def test_valid_model_still_verifies(self):
        r = _cli("verify", "--model", self.dir)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r2 = _cli("info", "--model", self.dir)
        self.assertEqual(r2.returncode, 0, r2.stderr)


class TestShardIntegrityAndWheel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "model")
        shutil.copytree(MODEL, self.dir, dirs_exist_ok=True)
        self.path = os.path.join(self.dir, "shards", "L000.ash")
        with open(self.path, "rb") as f:
            self.data = f.read()

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_tiny_shard_is_actionable(self):
        with open(self.path, "wb") as f:
            f.write(b"ABCD1234")
        r = _cli("verify", "--model", self.dir)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("分片 L0E0 不完整", r.stderr)

    def test_quantize_short_shard_is_actionable(self):
        with open(self.path, "wb") as f:
            f.write(self.data[:100])
        out = os.path.join(self.tmp.name, "q")
        r = _cli("quantize", "--model", self.dir, "--out", out)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("源分片 L0E0 不完整", r.stderr)

    def test_wheel_contains_manifest_module(self):
        out = os.path.join(self.tmp.name, "dist")
        r = subprocess.run(
            [sys.executable, "-m", "activamoe.build_wheel", "--out", out],
            cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        whl = glob.glob(os.path.join(out, "*.whl"))[0]
        with zipfile.ZipFile(whl) as z:
            names = z.namelist()
        self.assertIn("activamoe/manifest.py", names)
        self.assertIn("activamoe/runtime.py", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
