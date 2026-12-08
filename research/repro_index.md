# 0.1α 研究实验一页索引（自动生成，勿手改）

> ⚠️ **仅试验阶段 · 完全未在 GPU 上实测 · 未加载真实大模型权重**。
> 本页所有数字都是 (c) 类：本机 CPU / numpy、解析式仿真、自训练 tiny
> 字符级 MoE。报告中 (a) 类数字是他人在其硬件上的实测，不可横比，
> 不代表本原型表现。

## 一键复现

```bash
python research/run_research.py     # 第一轮：trace 账本 + 六种策略 A/B
python research/run_phase2.py       # 第二轮：门控 / 分组 / 全因子 / 偏移表
python research/verify_all.py       # 收口：口径标记 + 同源 + 偏移表往返
```

## 产物与结论

| 产物 | 内容 | 结论 |
|---|---|---|
| `trace_ledger.json` / `policy_ab.json` / `policy_ab.png` | 真实 router 账本、六种策略 A/B | 策略收益有限（最佳 +4.32pp），否决继续投入 |
| `prefetch_gate.json` / `prefetch_gate.png` | mincore 门控 + 注入延迟扫描 | **降级为形式验证**；门控是 window/delay 比值开关；页冷热对照失败 |
| `grouping.json` | 跨请求 Jaccard 分组 + strict 对拍 | **否决接入**；命中 0 变化、GEMM +103%、wall 无改善 |
| `quant_factor.json` | 9 配置 × 2 页状态全因子 | 位宽影响随后端反转；冷/热对照未建立 |
| `offset_table.json` | safetensors (层,专家) 偏移表 | 16/16 逐字节对拍；GGUF 未读未验证 |
| `model_from_offsets/` | 偏移表重建的可部署目录 | 分片逐字节相同、三后端逐 token 一致 |
| `verify_all.json` | 本页自检结果 | 见下 |

## 收口自检

- 检查项 **16/16** 通过
- 运行时缓存与离线 A/B **同源**（`VictimSelector`），默认策略仍是 `lru`
- `--cache-policy` / `--gemm-backend` 为可开关能力，**未改默认推理路径**

## 仍然没做（不是遗漏，是硬件边界）

- 无任何 GPU / CUDA 实测，无 35B-A3B、671B 等真实大模型权重加载；
- GGUF 解析未读未验证（`OffsetTable.from_gguf` 明确抛 NotImplementedError）；
- 冷/热页对照在本容器无法建立（`mincore` 恒报 0 页驻留、fadvise 无效）；
- 预取注入延迟是解析式仿真，不是设备实测；
- 报告第十一章列出的 9 类结论，全部必须等真实 GPU + 真实权重。

**CPU 侧到此收口**。在跨过硬件门槛前，本仓库保持 0.1α 试验口径，
不写「超越 / 领先 / 可用」，不做容量规划或上线决策。
