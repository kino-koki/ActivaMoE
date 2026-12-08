"""ActivaMoE 命令行入口。"""
from __future__ import annotations

import argparse
import sys


def main():
    ap = argparse.ArgumentParser(description="ActivaMoE 推理框架评测")
    ap.add_argument("--v1", action="store_true", help="运行 v1 旧版评测")
    ap.add_argument("--test", action="store_true", help="只跑回归测试")
    ap.add_argument("--cold-tier", default="dram", choices=["dram", "ssd"],
                    help="冷专家所在存储层")
    ap.add_argument("--slots", type=int, default=8, help="每层设备侧专家槽位数")
    ap.add_argument("--tau", type=float, default=0.75, help="预取置信度阈值")
    ap.add_argument("--tokens", type=int, default=60, help="评测轨迹长度")
    ap.add_argument("--batch-max", type=int, default=64, help="最大 batch")
    ap.add_argument("--no-sweep", action="store_true", help="跳过 slots×tau 扫描")
    ap.add_argument("--suffix", default="", help="产物文件名后缀，便于多配置并存")
    ap.add_argument("--slot-scope", default="per_layer",
                    choices=["per_layer", "global"],
                    help="槽位池作用域：每层独立 / 全局共享（后者显存更低）")
    ap.add_argument("--budget", type=float, default=None,
                    help="给定显存预算 MiB，只跑自动配参并打印推荐")
    args = ap.parse_args()

    if args.budget is not None:
        from activa_moe.config import Config
        from activa_moe.router import PreRouter
        from activa_moe.runtime import autotune
        from activa_moe.scaling import _ScaleRouter, synthetic_trace
        cfg = Config(slots_per_layer=args.slots, prefetch_tau=args.tau,
                     cold_tier=args.cold_tier, slot_scope=args.slot_scope)
        bb = _ScaleRouter(cfg, seed=7)
        tr = synthetic_trace(cfg, bb, 30, seed=99)
        pr = PreRouter(cfg).fit(tr)
        out = autotune(cfg, tr, args.budget, pr=pr,
                       exact_only=(args.budget <= 12))
        print(f"显存预算 {args.budget:.1f} MiB ｜ 可行候选 {out['n_candidates']} 组")
        b = out["best"]
        if b is None:
            print("该预算下无可行配置（连稠密常驻都放不下）")
            return 1
        print(f"推荐: {b['scope']} / {b['slots']} 槽 / tau={b['tau']:.2f} / "
              f"i4={b['i4']:.2f}")
        print(f"实际驻留 {b['mib']:.1f} MiB ｜ 预期 {b['tps']:.0f} tok/s ｜ "
              f"stall {b['stall']:.4f} ms/tok ｜ 命中率 {b['hit']*100:.0f}%")
        print("\n前 5 名:")
        for i, c in enumerate(out["top"], 1):
            print(f"  {i}. {c['scope']:>10} {c['slots']:>2}槽 "
                  f"tau={c['tau']:.2f} i4={c['i4']:.2f} "
                  f"{c['mib']:>5.1f}MiB {c['tps']:>6.0f}tok/s")
        return 0

    if args.test:
        from activa_moe.tests import main as run_tests
        ok, _ = run_tests()
        return 0 if ok else 1

    if args.v1:
        from activa_moe.bench import main as run_v1
        run_v1()
        return 0

    args.batch_sizes = [b for b in (1, 4, 8, 16, 32, 64) if b <= args.batch_max]
    from activa_moe.bench_v2 import main as run_v2
    (report, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
     manifest) = run_v2(args)
    print(f"\n报告:    {report}\n机制图:  {p1}\n服务图:  {p2}\n规模图:  {p3}"
          f"\n边界图:  {p4}\n统计图:  {p5}\nL0图:    {p6}\n元控图:  {p7}"
          f"\nCPU图:   {p8}\n真实前向: {p9}\n相变图:  {p10}\n真模型:  {p11}"
          f"\nmanifest:{manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
