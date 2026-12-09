# 0.1α 研究实验一页索引（自动生成，勿手改）

> ⚠️ **仅试验阶段 · 完全未在 GPU 上实测 · 未加载真实大模型权重**。
> 本页所有数字都是 (c) 类：本机 CPU / numpy、解析式仿真、自训练 tiny
> 字符级 MoE。报告中 (a) 类数字是他人在其硬件上的实测，不可横比，
> 不代表本原型表现。

## 一键复现

```bash
python research/run_research.py     # 第一轮：trace 账本 + 六种策略 A/B
python research/run_phase2.py       # 第二轮：门控 / 分组 / 全因子 / 偏移表
python research/run_phase3.py       # 第四轮：命名适配 / trace 敏感性 / 声明审计
python research/run_phase5.py       # 第五轮：P5 计算图内核的 CPU 验证
python research/run_phase6.py       # 第六轮：合成 Qwen3-MoE 计算图链路闭环
python research/run_phase7.py       # 第七轮：与真实 HF 建模源码核对契约
python research/run_phase8.py       # 第八轮：融合格式链路闭环 + P4 接口化
python research/run_phase9.py       # 第九轮：跨 seed 鲁棒性复验 + 结论修订账本
python research/run_phase10.py      # 第十轮：多分片契约修复 + 真实公开元数据审计
python research/run_phase11.py      # 第十一轮：真实计算图语义对齐 + 真实形状偏移表压测
python research/run_phase12.py      # 第十二轮：Attention/RoPE 契约 + 完整常驻账 + HF 语义闭环
python research/run_phase13.py      # 第十三轮：config 逐字段核对 + 上下文口径 + 量化打包契约
python research/run_phase14.py      # 第十四轮（收口轮）：结构完整 decoder 链路 + 量化 5 步转换器
python research/run_phase15.py      # 第十五轮：接真实权重前的最后三项静态前置
python research/verify_all.py       # 收口：口径 + 同源 + 往返 + 接入层 + 内核 + 链路 + 契约 + 融合 + 鲁棒性 + 分片 + 语义 + attn + 元数据 + 完整结构 + 静态前置
```

## 第三、四轮

| 轮次 | 做了什么 | 结论 |
|---|---|---|
| 三（收口） | `--cache-policy` 接进运行时、`VictimSelector` 与离线同源、偏移表端到端重建 | 5/5 同源；默认 lru 未改；抓到 2 个真 bug |
| 五（P5 内核） | 4 个适配内核（BF16 / 分组 int4 含 zero / SwiGLU / RoPE）与独立参考对拍，合成 Qwen3 链路 | 全部对上；但量化相对 L2 误差 0.2279，**有损**；7 项 gap 仍 5 项需真实权重+GPU |
| 六（链路闭环） | 命名/偏移 → 按 (层,专家) 分片 → 只读激活专家 → int4/BF16 → SwiGLU → greedy；G4 共享专家结构账 | 6/6 硬检查；发现**激活漂移**（量化改变后续步 router top-k）；省驻留上限降 0.03~8.33pp |
| 七（源码核对） | 取 `transformers` 真实建模源码，把 4 套命名约定对其 state_dict 跑一遍；补融合约定与按专家切片 | **旧约定 expert 命中 0**（此前 4/4 只是自造假头部自验）；融合格式每专家 **2 次 pread**；MoE 层数被朴素推断高估 7 层；**G7 下调**，三态 2/3/5 → **1/4/6** |
| 八（融合闭环） | `parse_fused_offsets` → 2 次 pread → BF16 → SwiGLU → greedy；真实 (out,in)/RMSNorm 语义；缓存粒度预算扫描；P4 接口化 | 15 组逐 token 一致、记账全干净；**缓存「必须成对」预期被数据推翻**（阈值 18432B）；布局字节相同 pread 2×；P4 6 项仍 5 项未满足 |
| 九（鲁棒性） | 8 seed × 3 拓扑复验缓存结论；12 seed 复验激活漂移；48 配置解析稀疏层；13 条结论修订账本 | 缓存两结论 **24/24 稳定**（但预算网格**内生性**已声明）；抓到第六轮**判据口径错误**（layer0 12/12、整步 8/12）；一致率跨 seed **0~100%**；默认 step=1 时高估 0；账本 6 站得住 / 3 降级 / 3 推翻 / 1 需限定 |
| 十（分片） | 真实多分片 `index.json` 契约；修 `inspect_checkpoint` 静默漏报；真实公开 config/index 文本审计；真实规模解析账 | **12 布局里 11 种旧路径给错、7 种「非零但错误」部分漏报**；第三次命名盲区（MLX `switch_mlp`）；真实 30B-A3B 单步 **3.375 GiB**、驻留比 **6.25%**、缓存阈值同为 3.375 GiB；48 层全 MoE、高估 0 |
| 十一（语义） | 对真实建模源码逐项对齐 R8 链路；按真实 k/E 比例多层自回归；真实形状 header-only 偏移表压测 | **R7 的 E+1=共享专家被推翻**（是 mask padding 占位类）；k=2 掩盖累加顺序差异、真实 k=8 才显现（但 token 级等价）；单步 argmax 全一致是假象，关归一化在真实比例下 **6/6 组第 0 步激活翻转**、token 一致率 **25.69% vs 94.44%**；BF16 回退改轨迹不改 token；**6144 条目 / 零权重字节读写**算对 |
| 十二（attn） | 真实 `rotate_half`/qk_norm/GQA/RoPE 源码核对；完整常驻账；把真实 HF 语义接进多分片链路；dtype→I/O 账 | **R5 的 RoPE 内核写错且『独立参考』同错**（第五次盲区、首个内核 bug，hf vs legacy cos **0.5774**）；**R11 dense 低估 1.688 GiB**（1.183→2.871）；完整参数 **30.53 B** 自校验；32K 不可省下限 **9.246 GiB**；完整 BF16（含 logits 回退）使 token 一致率 **100%→77.08%**，**收紧** R11 结论；逐层 Jaccard **0.7995**、pread 差 **-2.333**；闭环 9/9 与同口径参考一致 |
| 十三（契约） | 首次逐字段核对元数据本身；上下文三档 KV 账；MLX/AWQ/自研量化打包契约；model 级边界 | **18 字段一致 / 0 错 / 1 快照分歧 / 15 漏登记 / 默认值陷阱 5 处**；`head_dim` **不在 Config 类**（兜底 64 会少 0.844 GiB）；**R12 的 9.246 只是 32K 档**，40960→**9.996**、128K→**18.246 GiB**；**第六次盲区：自研 int4 是第三种量化格式**，误读相对 L2 **1.21 / 0.73**；token 结论建立在合成 head + ones final norm |
| 十四（**收口**） | 结构完整 decoder 参考链路（含 attention/GQA/qk_norm/split-half RoPE/causal mask/KV cache/final norm/lm_head）+ 纯 Python 独立参考 + 量化 5 步转换器 | **核心主张在完整结构下仍成立**（激活专家 vs 全量 maxerr **0**、cache vs 重算 **~1e-6**、3/3 逐 token 一致）；纯 Python 独立参考 maxerr **~1e-6**，挡住「同错互验」；**R12 RoPE bug 在完整链路里确实改输出**（交错式 token 一致率 **33.33%**）、tied head **0%**；量化转换器可执行：**AWQ group 对齐 128→128 无损**（0.143822）、跨 group **0.200838**、MLX 轴不同**必有损**（0.16519）、漏 order 逆重排 **1.234716**；**CPU 侧静态核对到此收口** |
| 十五（**静态前置补完**） | 完整 checkpoint 键清单 / 形状·轴契约；generation_config + 停止条件；完整 decoder 的 BF16 复验 | **HF 融合版 531 键 / 30.53 B / 56.87 GiB BF16**，与 R12 **独立自校验一致**；**R11 探针漏 337 键且把 `lm_head.weight` 写成 `[d,V]`（真实 `[V,d]`）**（第七次契约盲区）；所有 Linear 是 `(out,in)` → 接权重须转置；**74 GB 全量常驻 vs 9.246 GiB 按需下限两个口径**；**Base eos 151643 与 tokenizer 151645 冲突**（issue #1422）、R14 **从没检查 EOS**；**BF16 在完整 decoder 上 100% token 一致，与 R12 的 77.08% 相反**（gap 1.158 > 扰动 0.0696）；**静态侧至此真的做完** |
| 四（接入层） | 4 套主流 MoE 命名适配、外部 trace 导入与敏感性、全仓声明审计、**GPU 迁移施工图** | **名字能解析 ≠ 权重能直接用**（7 项 gap，CPU 仅可验 2 项）；上一轮「策略收益有限」是**负载依赖**结论；4 份旧报告补齐 0.1α 口径头 |

第四轮产物：`name_probe/naming_report.json`、
`trace_sensitivity/sensitivity_report.json`（含 4 套合成 trace）、
`claim_audit.json` / `claim_audit.md`、`phase3_summary.json`、
`GPU_MIGRATION.md`。

**施工图不是实验结果**：9 个 GPU 实验（E1–E9）全部尚未执行，
P4（真实权重 + GPU + 同口径基线）与 P5（SwiGLU / 真实反量化 / RoPE
计算图）是硬门槛。跨过去之前不写「可用」「超越」。

## 产物与结论

| 产物 | 内容 | 结论 |
|---|---|---|
| `trace_ledger.json` / `policy_ab.json` / `policy_ab.png` | 真实 router 账本、六种策略 A/B | 策略收益有限（最佳 +4.32pp），否决继续投入 |
| `prefetch_gate.json` / `prefetch_gate.png` | mincore 门控 + 注入延迟扫描 | **降级为形式验证**；门控是 window/delay 比值开关；页冷热对照失败 |
| `grouping.json` | 跨请求 Jaccard 分组 + strict 对拍 | **否决接入**；命中 0 变化、GEMM +103%、wall 无改善 |
| `quant_factor.json` | 9 配置 × 2 页状态全因子 | 位宽影响随后端反转；冷/热对照未建立 |
| `offset_table.json` | safetensors (层,专家) 偏移表 | 16/16 逐字节对拍；GGUF 未读未验证 |
| `model_from_offsets/` | 偏移表重建的可部署目录 | 分片逐字节相同、三后端逐 token 一致 |
| `name_probe/naming_report.json` | 4 套主流 MoE 命名 + 语义 gap | 名字映射解决但权重不可直接用 |
| `trace_sensitivity/sensitivity_report.json` | 4 套合成 trace 回放 | 策略结论负载依赖（高倾斜下 +14.93pp） |
| `claim_audit.json` / `.md` | 14 条历史表述的口径登记 | 4 份旧报告已补 0.1α 头 |
| `kernel_probe.json` / `p5_pipeline.json` | 4 个适配内核对拍 + 合成链路 | 内核写对了，端到端没做 |
| `gap_revision.json` | 7 项 gap 三态修订 | 2 完整可验 / 3 仅内核 / 5 需真实权重+GPU |
| `graph_bridge/graph_bridge_report.json` | 合成 Qwen3-MoE 计算图链路 6 组变体 | 6/6 硬检查；含激活漂移与缓存 pread 账 |
| `phase6_summary.json` | 第六轮摘要 | G4 结构账 CPU 可验，路由局部性仍需真权重 |
| `real_spec/source_manifest.json` | 真实建模源码 URL + 关键行摘录 | 权重下载仍 403；**源码级**核对，非权重文件验证 |
| `real_spec/spec_probe.json` | 旧约定命中矩阵 / 融合切片 / 稀疏层 | 0 命中 / 2 次 pread / 高估 7 层 |
| `gap_revision_v7.json` | G7 下调后的权威三态 | **1/4/6**，v5 的 2/3/5 已标记 historical |
| `fused_bridge/fused_bridge_report.json` | 语义 / 缓存扫描 / 布局对照 | 0 误差 / 阈值 18432B / 字节相同 pread 2× |
| `fused_bridge/p4_contract.json` | P4 六项要求 + 只读头部结构预检 | 5 项未满足；权重数据区 0 字节；`synthetic_demo_only` |
| `robustness/robustness_report.json` | 24 组缓存 + 12 seed 漂移 + 48 配置解析 | 100%/100%；layer0 12/12、整步 8/12；step=1 高估 0 |
| `shard_bridge/shard_bridge_report.json` | 多分片链路 / 审计 / 12 布局扫描 | 9 组逐 token 一致、记账全干净；11/12 旧路径错 |
| `real_semantics/real_semantics_report.json` | 真实语义对拍 / 自回归 / E+1 纠正 / 形状压测 | 25.69% vs 94.44%；6144 条目；零权重字节读写 |
| `preflight/preflight_report.json` | 531 键清单 / eos 冲突 / BF16 复验 | 30.53 B 自校验；151643≠151645；100% vs 77.08% |
| `preflight/preflight_excerpt.txt` | 建模源码 / generation_config 关键行摘录 | 非 curl 原始文件；不提交第三方源码副本 |
| `full_decoder/full_decoder_report.json` | 结构完整链路 / 独立参考 / 量化 5 步转换器 | 激活 vs 全量 0 误差；交错式 RoPE 33.33%；AWQ 无损 0.143822 |
| `meta_contract/meta_contract_report.json` | config 三方对账 / 上下文三档 / 量化格式对拍 | 18 一致、5 陷阱；18.246 GiB；误读 1.21 |
| `meta_contract/source_excerpt.txt` | 两份 config 快照 + 多份源码关键行摘录 | **非 curl 原始文件**；不提交第三方源码副本 |
| `attn_contract/attn_contract_report.json` | RoPE bug / qk_norm / GQA / 完整常驻账 | hf vs legacy cos 0.5774；30.53 B；32K 下限 9.246 GiB |
| `attn_contract/attn_source_excerpt.txt` | Attention 段真实源码关键行摘录（45 条） | **不提交第三方源码副本** |
| `hf_bridge/hf_bridge_report.json` | 真实 HF 语义多分片闭环 + dtype→I/O 账 | 9/9 闭环；Jaccard 0.7995；pread 差 -2.333 |
| `real_semantics/source_excerpt.txt` | 真实建模源码关键行摘录（22 条） | **不提交第三方源码副本** |
| `real_meta_report.json` | 真实公开 config/index 文本登记 + 规模账 | **非本沙盒下载的原始文件**；跨量化格式**不可横比** |
| `claim_ledger.md` | 13 条历史结论 + 第十轮追加 4 条 | 引用历史数字前必查 `status` 与 `scope` |
| `GPU_MIGRATION.md` | E1–E9 可执行施工图 | **全部尚未执行**；P5 = 内核 + 两条合成链路 + 源码契约 + 融合闭环 + 鲁棒性复验，真实权重端到端没做 |
| `verify_all.json` | 本页自检结果 | 见下 |

## 收口自检

- 检查项 **148/148** 通过
- 运行时缓存与离线 A/B **同源**（`VictimSelector`），默认策略仍是 `lru`
- `--cache-policy` / `--gemm-backend` 为可开关能力，**未改默认推理路径**

## 仍然没做（不是遗漏，是硬件边界）

- 无任何 GPU / CUDA 实测，无 35B-A3B、671B 等真实大模型权重加载；
- GGUF 解析未读未验证（`OffsetTable.from_gguf` 明确抛 NotImplementedError）；
- 冷/热页对照在本容器无法建立（`mincore` 恒报 0 页驻留、fadvise 无效）；
- 预取注入延迟是解析式仿真，不是设备实测；
- 4 套命名约定只用**合成的零权重假头部**验证，未下载任何真实 checkpoint；
- 4 套敏感性 trace 全是**合成**，不是真实模型 router 遥测；
- 第五轮 4 个内核与合成链路用的是**随机合成权重**，只证明内核逻辑写对，
  不证明真实 checkpoint 可加载（真实 GPTQ actorder / 共享专家 / MLA / tokenizer 未对齐）；
- 第六轮链路是**自定义合成 int4 格式 + 固定 seed 随机权重**，无 attention /
  KV cache / tokenizer / 真实位置编码，只跑 MoE block + 线性 head；
  **未接入默认 `runtime._step`**；量化相对 fp32 的逐 token 一致率 100% / 25%
  如实记录，不是「量化无损」的证据；
- 第七轮规范来自 **GitHub raw 上的 transformers 建模源码**，真实 checkpoint
  下载仍被 403 拒绝，**没有解析或加载过任何真实权重文件**；融合约定只用
  合成假头部验证；旧 4 套约定对真实融合名字 expert 命中 0；
- 第八轮链路是**合成 BF16 权重**（真实命名与 shape，但不是真实 checkpoint），
  无 attention / KV / tokenizer / 真实 RoPE，只跑 MoE block + RMSNorm +
  线性 head；与默认 `runtime._step` 完全隔离；缓存扫描 15 组的 I/O 数字
  是离线账，不是 wall 延迟；`inspect_checkpoint` 只读头部、权重数据区 0 字节；
- 第九轮全部是**合成权重离线账 + 纯结构解析**；缓存预算档按 step_bytes
  比例构造，阈值落在 1.0× 部分**内生于网格**，不是完全独立验证；
  第六轮「首步激活必然一致」硬判据已**修正为第 0 层**；
  `claim_ledger.md` 标出 3 条已推翻、3 条已降级结论，引用前必查；
- 第十轮的真实元数据是**公开网页文本转述**，不是本沙盒下载的原始文件
  （huggingface.co 直连仍 403）；MLX 6bit / 4bit / AWQ 4bit 的
  `total_size` 与条目数**不可横比**；规模账是 (a) 解析账、非 GPU 实测，
  不含 attention / dense / embed / KV / 量化元数据；
- 第十一轮的建模源码是 curl 到的公开文件，但**只提交关键行摘录**、
  不提交源码副本；权重全部合成，header-only 压测**零权重字节读写**；
  语义对拍中的 `argmax` 是**线性 head + 合成权重**，不是真实语言模型
  输出；`norm_topk_prob`/BF16 回退结论是**多层合成离线观测**，需加
  dtype 口径限定，不可直接外推真实 BF16 前向的激活轨迹；
- 第十二轮**修正 R5 的 RoPE 内核结论**（内核本身写错，旧实现保留并标注
  不适用真实模型）；**修正 R11 的 dense 1.183 GiB**；完整常驻账是
  (a) 解析值、非 GPU 实测，不含激活值/临时 buffer/CUDA context/碎片；
  dtype→I/O 账是合成离线对照，历史 fp32 轨迹数字只能当**同量级估计**；
- 第十三轮的 config 快照是**公开页面收录文本**（非 curl 原始文件），
  两份快照在 `intermediate_size` 上分歧且未确认哪个是 Base 版；
  MLX/AWQ 打包是**按公开契约重建的模拟**，不是其内核复现；上下文账
  按 token 数线性外推 KV，**不宣称模型在 128K 下能正常工作**；
- 第十四轮的「结构完整 decoder」是**小尺寸合成权重的参考实现**
  （d=32 / L=2 / E=8 / fp32 主算），不是真实语言模型；无 tokenizer、
  无真实 checkpoint、无 GPU。它的 token 序列只是合成链路的输出，
  **不是语言模型质量证据**；量化转换器验证的是格式契约，不是真实
  量化模型精度。**CPU 侧静态核对到此收口**：剩余项需真实权重
  （直连 403）/ tokenizer / GPU，继续堆静态核对只会灌水；
- 报告第十一章列出的 9 类结论，全部必须等真实 GPU + 真实权重
  （见 `GPU_MIGRATION.md` 的 E1–E9 与 P4/P5 门槛）。

**CPU 侧到此收口**。在跨过硬件门槛前，本仓库保持 0.1α 试验口径，
不写「超越 / 领先 / 可用」，不做容量规划或上线决策。
