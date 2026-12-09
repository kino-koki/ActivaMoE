# GPU 迁移施工图（0.1α 之后的唯一路径）

> ⚠️ **这份文件不是实验结果，是施工方案。**
> 本仓库 **0.1α · 仅试验阶段 · 完全未在 GPU 上实测 · 未加载任何真实
> 大模型权重**。下面每一个实验都**尚未执行**，所有数字都是「要测什么」
> 而不是「测到了什么」。写它的目的，是把「必须等 GPU」从一句托辞
> 变成可排期、可验收、可否决的工程清单。

## 0. 前置门槛（不满足就不要启动）

| # | 门槛 | 当前状态 | 验收方式 |
|---|---|---|---|
| P1 | 五步 CPU 实验全部产出 (c) 类指标表 | ✅ 已完成 | `research/verify_all.py` 16/16 |
| P2 | 加载器抽象在 CPU 上通过一致性测试 | ✅ 已完成 | 偏移表重建：分片逐字节相同、三后端 3/3 |
| P3 | 命名适配 + 语义 gap 清单 | ✅ 本轮完成 | `research/name_probe/naming_report.json` 4/4 |
| P4 | 真实权重 + 可用 GPU + 同口径基线系统 | ❌ **未满足** | 需要外部资源 |
| P5 | 专家前向改为 SwiGLU / 真实量化反量化 / RoPE | ⚠️ **部分推进**：4 个内核（**其中 RoPE 已证伪**）+ 合成链路 + 源码契约 + 融合闭环 + 鲁棒性复验 + 多分片修复 + 真实计算图语义 + Attention/GQA/RoPE 契约 + 量化打包契约 + 结构完整 decoder 参考链路 + 可执行量化转换器 + **完整键清单/生成契约/BF16 复验**；**真实权重端到端仍未满足** | `run_phase5/6/7/8/9/10/11/12/13/14/15.py`，见下各节 |

**P4 / P5 是硬门槛**。在它们到位前，任何「GPU 加速比」都是编造。
尤其注意 `naming.py` 的结论：**能解析出 `(层,专家)` 偏移表 ≠ 能加载
真实 MoE 权重**。

### P5 内核：CPU 侧已验到哪一步（第五轮）

`activamoe/kernels.py` + `python research/run_phase5.py` 把 P5 里
**内核逻辑本身**在合成随机权重上验实了，每个都与独立手写参考对拍：

| 内核 | 对拍结果 | 覆盖 gap |
|---|---|---|
| `f32_to_bf16` / `bf16_to_f32`（RTN 位操作） | 位级再编码完全一致 | G7 |
| `group_int4_dequantize`（group_size + zero + scale + nibble 交错） | 0 误差 | G3 的逻辑部分 |
| `swiglu_ffn`（SiLU(gate)⊙up→down） | ≤ 4.5e-8 | G1 的逻辑部分 |
| `rope`（rotate_half，pos=0/7/31） | ≤ 1.5e-7 | G6 的逻辑部分 |

合成 Qwen3 风格链路跑通，但**量化输出相对 L2 误差 0.2279**
（group_size 4→16 时元数据从 1024B 降到 256B、误差从 0.175 升到
0.279）——有损，不是「量化无损」。BF16 再叠加 6.3e-4 输出误差。

**关键限定（v5 状态，已被第七轮修订）**：当时写的是 2/3/5 三态。
第七轮与真实 transformers 建模源码核对后发现 **G7 命名适配被高估**
（旧约定对真实融合张量 0 命中），现已下调；权威三态见
`research/gap_revision_v7.json`：**1 项完整 CPU 可验 / 4 项仅内核或
约定 CPU 可验 / 6 项仍需真实权重 + GPU**。真实 GPTQ 的 actorder、
scale/zero 排布、共享专家路由、MLA/GQA、tokenizer 一个都没碰；
`weights_directly_usable` 仍是 **False**，内核也**没有接入默认推理路径**。

所以 P5 的准确状态是「**内核写对了，端到端没做**」，不是「已完成」。

### P5 计算图链路：合成权重上的闭环（第六轮）

`activamoe/graph.py` + `python research/run_phase6.py` 把上一节的零件
**拼成一条链**：

```
假 safetensors 头部 → (层,专家) 连续分片 → 只 pread 激活专家
→ 打包 int4(zero/scale/group_size) 反量化 → BF16 往返
→ SwiGLU 专家前向 → router top-k → 加权残差 → greedy 出 token
```

6 组变体（有无共享专家 × `no_cache`/`lru_cache`/`bf16`）的硬检查
**6/6 通过**：漏读 0、意外读 0、未激活专家的磁盘字节区间零触碰、
缓存只减少 pread（16→13 / 24→13）而**逐 token 输出不变**、首步激活
集合与 fp32 参考一致。

**一个新发现，比链路闭环本身更值钱**：量化误差经残差累积改变下一层
的 `h`，进而改变 router 的 top-k —— 首步激活集合一致，后续步出现
`drift_steps=[1,2]` / `[2,3]`。也就是说**「只加载激活参数」框架看到的
激活轨迹会随量化位宽漂移**，预测器与缓存不能假定与 fp32 同轨迹。
这是结构性风险，不是 bug，也没被藏。

同时如实记录：int4 链路相对 fp32 参考的逐 token 一致率分别是
**100%** 和 **25%**（共享专家把系数放大后第 1 步就分岔）。第五轮已证
量化输出相对 L2 误差 0.2279，这里既没把分岔包装成 bug，也没把
「碰巧全对」包装成量化无损。

**边界一步没挪**：权重是固定 seed 的受控随机值，打包是自定义合成格式
（不是 GPTQ/AWQ）；没有 attention / KV cache / tokenizer / 真实位置
编码，只跑 MoE block + 线性 head；与默认 `runtime._step` 完全隔离，
**没有接入默认推理路径**；`weights_directly_usable` 仍是 **False**。

### G4 共享专家：结构账 CPU 可验，路由局部性仍需真权重

共享专家每个 token 恒定参与 → **必须常驻**，且激活集合里多一个固定项，
所以「只加载激活参数」的省驻留上限从 `1-k/E` 降到
`1-(k+1)/(E+1)`。合成链路实证与公式对上：E=8/k=2 时 0.7500 →
0.6667（首步激活 4/16 → 6/18）。

| 配置 | 无共享 | 有共享 | 下降 |
|---|---:|---:|---:|
| E=8, k=2 | 0.7500 | 0.6667 | 8.3333 pp |
| E=32, k=4 | 0.8750 | 0.8485 | 2.6515 pp |
| E=64, k=8 | 0.8750 | 0.8615 | 1.3462 pp |
| E=256, k=8 | 0.9688 | 0.9650 | 0.3769 pp |

**E 越小影响越明显，细粒度大 E 时几乎可忽略**。这部分是纯结构数学 +
合成链路实证，CPU 可验；但「共享专家如何改变真实 router 的局部性与
缓存命中」仍需真实模型 trace，本仓库**不下该结论**（见第十章 trace
偏差风险）。G4 整体仍列在「仍需真实权重 + GPU」的 5 项里，三态计数
不变。

**P5 现在准确说法**：内核写对了 + 合成计算图链路闭环，
**真实权重端到端没做**。

### 第七轮：与真实 HF 建模源码核对契约（挖出一个高估）

前六轮的命名适配（含第四轮「4/4 自动识别全对」）**只用自己造的假头部**
验证。本轮从 GitHub raw 取 `transformers` 的 Qwen3-MoE / Mixtral 建模
源码做静态核对（`research/real_spec/source_manifest.json` 记了 URL 与
关键行号；再次尝试下载真实 checkpoint 仍被沙盒出网策略 **403 拒绝**，
所以这是**源码级**核对，不是权重文件验证）。

**核心发现：真实最新实现根本没有 per-expert 独立张量名。**

| 真实 state_dict | 形状 | 源码行 |
|---|---|---|
| `model.layers.{l}.mlp.experts.gate_up_proj` | `(E, 2*ff, d)` 3D 融合 | qwen3_moe L219 |
| `model.layers.{l}.mlp.experts.down_proj` | `(E, d, ff)` 3D 融合 | L220 |
| `model.layers.{l}.mlp.gate.weight` | `(E, d)` router | L257 |

把旧 4 套约定对这组真实名字跑一遍：**expert 命中 0**（仅
`qwen3moe_hf` 的 router 正则碰巧对上 1 处）。也就是说第四轮那句
「名字映射解决」准确含义是「**我自定义/历史分立格式**可解析」，
不能推广到真实 checkpoint —— **G7 从「已解决」下调为「部分解决」**。

本轮补了 `qwen3moe_fused` / `mixtral_fused` 两套约定与
`parse_fused_offsets()`（合成融合假头部验证：3 个 MoE 层、24 个专家
条目、错误 0、每专家 2 次 pread）。由此得到三条结构结论：

1. **I/O 模式不同**：融合格式下激活专家 e 不是「一个连续 slot」，而是
   从 `gate_up_proj` 与 `down_proj` 两个**不相邻**大张量各切一片 →
   **每专家至少 2 次 pread**。第六轮合成链路的「单连续 slot」是自定义
   格式的便利，不是真实 HF 契约；缓存槽位与预取粒度要按「双张量切片」
   重设。总字节数与分立格式相同，省的仍是驻留不是字节。
2. **层数会被高估**：`decoder_sparse_step` / `mlp_only_layers` 决定哪些
   层是 MoE（源码 L310-315）。12 层、step=2、mlp_only=[0,3] 时只有
   **5 层** MoE，朴素 `max(layer_idx)+1` 会高估 7 层，进而高估槽位账。
3. **共享专家编码为额外路由类**：`one_hot(..., num_classes=E+1)`，
   `expert_idx == E` 时 Experts 模块内 `continue`（L231/237），
   不是独立张量名。

**gap 三态修订（v5 → v7）**：2/3/5 → **1/4/6**（互斥分类 1+4+2=7，
第四类「需真实权重」是重叠视图）。7 项里 **6 项仍需真实权重 + GPU**
端到端对齐。`research/gap_revision.json` 已标记为 historical。

**边界**：规范来源是公开建模源码，不是权重文件；融合约定仍只用合成
假头部验证；没有 GPU 实测、没有下载或加载真实大模型权重、默认推理
路径未改。

### 第八轮：融合格式按需加载链路闭环 + P4 接口化

第七轮只解析了融合偏移表，**没把它接进 pread 路径**。这一轮把
`parse_fused_offsets() → 2 次 pread → BF16 反解 → gu/dn 切片 →
fused SwiGLU → router top-k → RMSNorm 残差 → greedy` 跑通
（`activamoe/fused.py`，`python research/run_phase8.py`）。

**先纠两个语义偏差**（都是第六轮自定义格式带来的）：

| 项 | 第六轮自定义 | 真实 HF 契约 |
|---|---|---|
| 线性权重 | `(in, out)`，`x @ W` | **`(out, in)`**，`W @ x` |
| gate/up | 两个独立矩阵 | **沿输出维拼接** `gu=(2*ff,d)`，`.chunk(2,dim=-1)` 切输出 |
| norm | LayerNorm（减均值） | **RMSNorm**（`x*rsqrt(var+eps)*g`） |

`fused_vs_split_consistency()` 用 `gu=concat([gate.T,up.T])`、
`dn=down.T` 交叉对拍：**融合 vs 分立 0 误差**、vs 独立逐元素参考
8.94e-8 —— 转置/拼接语义写对了。

**链路与记账**（合成 BF16 权重，同口径，隔离量化损失）：无缓存 /
成对 / 独立三种模式 × 5 档预算，共 15 组，
**逐 token 与内存参考全部一致**；漏读 0、意外读 0、未激活专家字节
区间零触碰。

**缓存粒度：预期被数据推翻。** 原以为「两片访问同步 → 必须成对缓存、
独立一定更差」，实际分预算：

| 预算 B | 成对容量 | gu/dn 容量 | none | pair | indep | half_paired |
|---:|---:|---:|---:|---:|---:|---:|
| 6144 | 2 | 1/3 | 72 | 72 | 72 | 0 |
| 12288 | 4 | 3/6 | 72 | 72 | **65** | 7 |
| 18432 | 6 | 4/9 | 72 | **58** | 61 | 11 |
| 24576 | 8 | 6/12 | 72 | 56 | **55** | 9 |
| 49152 | 16 | 12/24 | 72 | **36** | 38 | 2 |

单步激活 6 专家 / **18432 B**。预算低于它时成对缓存被单步流量全部
挤掉、命中 0、纯做无用淘汰；而独立缓存里 `down` 片只有 `gate_up`
片一半大，同样半预算能装更多专家，反而省 pread（12288 时省 7 次），
代价是 **half_paired 半配对**。预算够时成对才起效（49152 时省 36 次）。
所以缓存粒度**不是「必须成对」**，而是与预算 / 片大小相关的权衡。

**布局对照**：HF 双张量 48 次 pread / 73728 B，自定义单连续 slot
24 次 / **73728 B** —— 总字节完全相同（省的是驻留不是字节），
pread 正好 **2.0×**。第六轮「单连续 slot」是自定义便利，接入真实
权重必须按双张量切片重设 provider 与缓存粒度。

**P4 从一句话变成接口**：`activamoe/real_adapter.py` 给出 6 项要求、
5 项 P5 子项、15 种 dtype 表、`inspect_checkpoint()` 只读头部/config
的结构预检（**权重数据区 0 字节**）、`p4_status()` 机器可读状态。
本沙盒 6 项里 **5 项仍未满足**（R1 真实权重 / R2 config / R3
tokenizer / R4 GPU / R5 基线）；`inspect_checkpoint` 唯一能跑通的对象
是本仓库合成文件，明确返回 `synthetic_demo_only`、`is_real=False`。

**边界一步没挪**：合成 BF16 权重、真实命名与 shape，但**不是任何真实
checkpoint**；真实权重下载仍 403；无 attention / KV / tokenizer /
真实 RoPE，只跑 MoE block + RMSNorm + 线性 head；与默认
`runtime._step` 完全隔离；`weights_directly_usable` 仍是 **False**。

**P5 现在准确说法**：内核写对了 + 分立/融合两条合成链路都闭环 +
真实建模源码契约核对 + P4 已接口化 + 历轮结论跨 seed 复验 +
多分片正确性 bug 已修 + 真实计算图语义已逐项对齐 + Attention/RoPE 契约
已核对（并修掉一个内核 bug）+ 元数据逐字段核对 + 量化打包契约证伪 +
结构完整 decoder 参考链路 + 量化 5 步转换器；
**CPU 侧静态核对到此收口；真实权重端到端没做**。

### 第九轮：历轮结论的鲁棒性复验（不新增机制）

前八轮几乎所有「发现」都来自**固定 seed 的单条轨迹**。这一轮把它们
拿去跨随机条件反复测（`activamoe/robustness.py`，
`python research/run_phase9.py`），并把结果做成
`research/claim_ledger.md` **结论修订账本**（机器可读，13 条）。

**1. 缓存结论被加固 —— 但要点明内生性。** 8 seed × 3 拓扑 × 5 预算
= 24 组：阈值结论 **24/24**、紧预算独立更优 **24/24**（方向 24/24
一致，二项 p≈0），token 全一致。这是本项目少见的正面复核。
**但预算档是按各自 `step_bytes` 的 0.33/0.67/1.0/1.33/2.67 倍构造的**，
所以「首次起效恰落在 1.0×」**部分内生于网格**，不能算完全独立验证；
独立成立的是「成对槽位需 ≥ 单步激活字节才不被挤空」的容量论证。
第八轮只报 1 个 seed 的 18432 B，本轮说明它是
`L*k*3*ff*d*itemsize` 的函数，随拓扑变（**18432 / 30720 / 36864 B**）。

**2. 抓到第六轮一个判据口径错误（真 bug）。** 第六轮把「首步**所有层**
激活集合必然与 fp32 一致」当硬断言，2 条轨迹碰巧全过。跨 12 seed：
**只有 8/12 成立** —— 第 1 层的 `h` 已被第 0 层量化输出改变，
router top-k 完全可以翻。真正必然一致的是**第 0 层**（`h` 未被任何
量化残差污染）：**12/12**。已回写 `graph.py`：硬判据改为
`layer0_activation_identical`，首步整步一致降级为软报告；
`graph_bridge_report.json` 已重出，6/6 仍通过。

同时量化了第六轮两个数字的适用边界：漂移发生率 **100%**（12/12，
确实是结构性风险），但 int4 vs fp32 逐 token 一致率跨 seed 是
**0~100%（均值 54.17%）**、5/12 完全无分岔 —— 第六轮单轨迹的
**100% / 25% 不能当量化精度结论外推**。

**3. 第七轮高估结论需限定。** 48 配置解析：高估量 0~61 层，但在
`step=1` 且无 `mlp_only_layers` 时**高估 0**（4 个规模全 0）。
真实 Qwen3-MoE 默认正是 `decoder_sparse_step=1`、
`mlp_only_layers=[]`（configuration 源码 L94/L108），所以「朴素推断
高估 7 层」只在**稀疏步长>1 或有排除层的变体**上成立，不是普遍结论。

**4. 结论修订账本。** 13 条被写进报告的判断里：
**6 站得住 / 3 已降级 / 3 已推翻 / 1 需限定**。被推翻的包括
「C int8 GEMM 能省算力」「4/4 命名全对 / G7 已解决」「首步激活必然一致」；
被降级的包括「预取零收益 +37%」「gap 三态 2/3/5」「缓存必须成对」。
账本自检规则：标为 overturned/revised 的条目必须有非空 evidence 与
overturned_by。**引用任一历史数字前先查 status 与 scope**，
不要把 conditional / revised 当确定结论。

**边界**：全部是合成权重离线账 + 纯结构解析；没有 GPU 实测、没有下载
或加载真实大模型权重、默认推理路径未改、`weights_directly_usable`
仍是 **False**。这一轮没有新增机制，只回答「之前那些结论还能信多少」。

### 第十轮：多分片契约修复 + 真实公开元数据审计

前九轮所有偏移表与 pread 链路都隐含**单文件假设**。但真实 30B+ 的
HF checkpoint 几乎一定是多分片：`model.safetensors.index.json` 的
`weight_map` 把张量名映射到 `model-0000N-of-000NN.safetensors`，
`metadata.total_size` 是所有张量数据区之和，加载器据此**只打开对应
的那一个分片** [citation:2][citation:4]。真实 30B-A3B 的量化仓库就
有 4~5 个分片 [citation:2][citation:5]。

**1. 修掉一个正确性 bug：静默漏报。** 旧 `inspect_checkpoint` 对每个
shard 单独 `parse_fused_offsets` 再取 `entries` 最大者。当同层的
`gate_up_proj` 与 `down_proj` 分落不同文件时，每个文件都凑不成一对
→ **报 0 个 MoE 层且不抛错**。更麻烦的是「层分散到多个 shard、同层
两片恰好同片」时，它只报最大单文件的层数，给出**非零但错误**的值。

12 种分片布局扫描（3 模式 × 2/3/4/6 片）：**11 种给错**，分布是
`full_underreport 4 / partial_underreport 7 / coincidentally_correct 1`。
7 种部分漏报最危险——看起来像个正常的 MoE 层数，不会触发任何告警。

审计函数自己也踩了两个坑并已修正：① 只判「old==0」会把部分漏报
（报 1/2 而非 3）误判为通过，改为 `old_count != new_count` 并分三类；
② 修好 `inspect_checkpoint` 后不能再调用它来代表「旧行为」，否则
变成自己验自己 —— 改为**显式复现历史逐文件逻辑**。

修复：`activamoe/sharded.py` 按 `weight_map` 跨文件聚合，产出
`(shard_file, start, end)` **二维偏移表**；`ShardedFusedRunner` 对每个
shard 各开一个 fd 按名 pread；`inspect_checkpoint` 检测到 index.json
时走该路径。3 seed × 3 分片模式 = 9 组链路**逐 token 与内存参考一致**、
漏读 0 / 意外读 0 / 未激活字节零触碰、`total_size` 对账一致、
完整性错误 0；跨片专家占比 0~100%，每专家仍 2 次 pread。

**2. 真实公开元数据照出第三次命名盲区。** 真实
`Qwen3-30B-A3B-Base` 的 config 为 `L=48 / E=128 / k=8 / d=2048 /
ff=768 / decoder_sparse_step=1 / mlp_only_layers=[] / BF16`
[citation:1][citation:3]。而真实 MLX 量化版 index.json 里专家命名是
`mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`
[citation:2][citation:4] —— **R7 六套约定对其专家张量命中 0**
（仅共用的 router 名命中），本轮新增 `mlx_switch_mlp` 约定命中 5 个
专家张量 + 2 个 router/附属。量化版附带的 `.scales` / `.biases` 说明
偏移表必须区分权重与量化元数据，不能一律当权重反量化。这是继
R7 融合张量、R8 真实语义之后的**第三次命名契约盲区**。

不同量化格式的张量粒度差异极大：MLX-4bit 的 `weight_map` 约 1351 条、
AWQ-4bit 约 56115 条（**41.54×**）[citation:4][citation:5]；
`total_size` 也因位宽 / 打包 / scales 而不同，**一律不可横比**。
这里只用于证明「真实 index.json 确实多分片、且粒度随量化格式变」。

**3. 第一次用真实目标模型规模算账（纯解析，非实测）**：

| 量 | 值 |
|---|---:|
| 每专家（3 矩阵，BF16） | 9.0 MiB |
| 单步激活 `L*k` | 384 专家 = **3.375 GiB** |
| 全量专家权重 | 54.0 GiB |
| 理想驻留比 `k/E` | **6.25%** |
| 成对缓存起效阈值（= 单步激活字节） | **3.375 GiB** |
| MoE 层数 / 朴素推断高估 | 48 / **0** |

两条会改变操作的结论：① 第八/九轮在缩尺模型上看到的 18432 B
**完全不能外推** —— 真实规模下要让成对缓存不被单步流量挤空，槽位
预算至少要 3.375 GiB，这对「极低显存占用」是**硬约束 / 反例**；
② 真实 config 的 `decoder_sparse_step=1 / mlp_only_layers=[]` 使
48 层全是 MoE、朴素推断高估 0，**实证印证第九轮「高估结论需限定」**。
另外 `norm_topk_prob=True`（源码默认是 False），router 后处理口径
不能照抄建模源码默认 [citation:1]。

该账**只算专家三矩阵**，不含 attention / dense MLP / embed / lm_head /
KV cache / 量化元数据；不是性能数字，不能用于容量规划或选型。

**边界一步没挪**：真实元数据来自**公开网页文本转述**，不是本沙盒下载
的原始文件（huggingface.co 直连仍 403，`weight_bytes_read=0`）；
所有链路权重仍是合成 BF16；**完全未 GPU 实测、未下载或加载真实大模型
权重**、默认推理路径未改、`weights_directly_usable` 仍 **False**。
`claim_ledger.md` 已追加 C14–C17，其中 2 条标为已推翻。

### 第十一轮：真实计算图语义逐项对齐 + 真实形状偏移表压测

前几轮反复说「内核写对了 / 合成链路闭环」，但 R8 链路是照着
*自己理解的* HF 语义写的。这轮直接 curl `transformers` main
`modeling_qwen3_moe.py`（HTTP 200 / 30363 B），逐行核对，
**只提交 22 条关键行摘录**，不提交第三方源码副本。

**1. 推翻 R7 一条结论（第四次真实契约盲区）。** R7 把
`one_hot(top_k_index, num_classes=E+1)`（L231）的额外类解释成
「共享专家的路由类」。真实 `Qwen3MoeSparseMoeBlock.__init__`
（L273-276）只有 `self.experts` 和 `self.gate`，**没有任何
shared_expert**；第 E 类在 `expert_hit` 里被
`if expert_idx == self.num_experts: continue`（L237-238）跳过，是配合
`@use_experts_implementation` 的 **mask padding 占位类**。真实
`Qwen3-30B-A3B` config 也没有 `shared_expert_intermediate_size`。
→ **R6 的 shared 分支不适用于真实目标模型**，其「省驻留上限从
`1-k/E` 降到 `1-(k+1)/(E+1)`」的结构账不能用在目标模型上；G4 的
「结构账已验、真实路由未验」应改为「结构账本身对目标模型不适用」。

**2. 真实语义与 R8 有 4 处偏差**：

| 项 | 真实 HF | R8 链路 |
|---|---|---|
| 累加顺序 | `for expert_idx in expert_hit` **expert index 升序** + `index_add_`（L235-245） | **top-k 权重降序** |
| 乘权重点 | 先算完 expert 输出再 `* top_k_weights`（L244） | `w[i]*ffn(...)` 后累加 |
| top-k 权重 | `norm_topk_prob` 是**开关**（L264-265）+ `.to(router_logits.dtype)` **BF16 回退**（L266） | **永远归一化**、一路 float32 |
| softmax | 显式 `dtype=torch.float`（L262）、对 **probs** 取 topk | 等价（已对齐） |

router `bias=False`（L257）、`F.linear = h @ W.T`、RMSNorm、
`gate/up` 沿输出维拼接、`hidden_act=silu` 均与 R8 已对齐。

**3. 缩尺 k=2 把差异完全掩盖。** 单步对拍 12 seed：topk 一致
100%、argmax ours==hf 100%、maxerr 0。但
`order_error_by_k` 显示：**k=2 时累加顺序误差 0/12 非零**（两项浮点
加法可交换），k=4 起 11/12、k=8（真实目标模型）**12/12 非零**
（~2.4e-7）。所以「逐 bit 等价」是缩尺假象。不过多层自回归
9/9 条件下 **ours==hf token 全部一致** —— 准确定性是
「非逐 bit 等价，但目标口径下 token 级等价」。

**4. 单步 argmax 全一致是假象，且结论方向随 k/E 比例反转。**
第一版自回归探针固定 `E=16`，k=8 时 `k/E=50%`，与真实目标
`E=128 / k=8 = 6.25%` 完全不同 —— 未归一化 top-k 权重和的量级
不同，**结论方向会反过来**（已修正为 configs 显式给 E）。

按真实比例复测：关掉 `norm_topk_prob` 后 **6/6 组激活集合从第 0 步
就翻转**、token 一致率仅 **25.69%**；缩尺 25% 比例下却是 **94.44%**。
原因：未归一化 top-k 权重和随 k/E 变小 → 残差缩放更剧烈 → 下一层
router 更快翻转。单步里「整体缩放不改 argmax」把它完全藏住了。

**5. BF16 回退改轨迹但未必改 token。** 9 组里 **4 组**在
第 0/1 步激活集合已漂移，token 却全部一致。所以前面几轮所有基于
**fp32 路由权重**的「激活轨迹 / 缓存局部性 / 预取」结论，在真实
BF16 前向里都要加 **dtype 口径限定** —— 这是一条会影响缓存设计
的结构性提醒，不是实现 bug。

**6. 真实形状偏移表压力测试（header-only，零权重字节读写）。**
用真实 config 维度（L=48 / E=128 / d=2048 / ff=768 / BF16）造
只含 safetensors header 的 16 分片目录：物理文件共 **22.9 KiB**，
逻辑 `total_size` = **55.183 GiB**（专家三矩阵 **54.0 GiB** +
dense 1.183 GiB；第十轮 54.0 GiB 只算专家，口径不矛盾）。
二维偏移表产出 **6144/6144 专家条目、48 MoE 层**，每专家
**9.0 MiB**，`total_size` 对账一致、完整性错误 0；同片布局跨片
0%、故意跨片布局 100%，两种都算对。抽查 4 个 `(层,专家)` 的
`(shard, start, end)` 定位与字节数全部正确。
**意义**：接真实权重前可以先用公开 config + 公开 index 名字做纯
结构预检，**不需要下载任何权重字节**。

**边界**：权重全部合成 BF16；header-only 文件不写任何专家权重字节；
无 attention / KV / tokenizer / RoPE；`argmax` 走线性 head + 合成
权重，不是真实语言模型输出；**完全未 GPU 实测、未下载或加载真实
大模型权重**、默认推理路径未改、`weights_directly_usable` 仍
**False**。`claim_ledger.md` 追加 C18–C21（2 条推翻、1 条降级、
1 条需限定）。

### 第十二轮：Attention / GQA / RoPE 契约 + 完整常驻账 + HF 语义闭环

前十一轮一直把「attention / KV / RoPE 未适配」挂在 P5 缺口里，但没
真去读那部分源码。这轮 curl 同一份 `modeling_qwen3_moe.py`，
核对 attention 段（**只提交 45 条关键行摘录**）。

**1. 抓到第一个内核实现本身的 bug（第五次真实契约盲区）。**
真实 `rotate_half`（L51-55）是
`cat(-x[..., d//2:], x[..., :d//2])` —— **前后半分配对**；
R5 `kernels.rope` 用 `x[..., 0::2] / x[..., 1::2]` ——
**交错式复数配对**（GPT-NeoX 风格）。两者角度序列相同、配对维度
完全不同：12 seed × 5 pos = 60 组下最大差 **3.6219**、平均 cos
**0.5774**，是结构性不等价而非浮点差。更糟的是 R5 的
`rope_reference` 也是交错式复数实现（两者 cos ≈ **1.0000**，
差异仅 fp32 向量化 vs Python 双精度舍入），所以「与独立参考对拍
全过」是**两个同错实现互相验证**。

修法：新增 `hf_rotate_half` / `hf_inv_freq` / `hf_rope` /
`hf_rope_reference`（真独立复数参考，按 split-half 配对），与真实
参考 maxerr **2.38e-7**；旧 `rope` 原样保留并明确标注「交错式，
**不适用于真实 Qwen3-MoE**」，不改 R5 历史报告正文，只在账本
把其结论标为已推翻。

**2. 其余真实 attention 语义**：`q_norm` / `k_norm` 是 **per-head**
RMSNorm（L147-148，作用在 head_dim=128，不是 hidden_size）——
把整个 hidden_size 当一维做 norm 平均差 **0.4423**；
`num_key_value_groups = 32//4 = 8`、`repeat_kv` 先 expand 再
reshape（L92-93）、`scaling = head_dim ** -0.5 = 0.088388`；
真实 RMSNorm 内部 fp32 算 variance、输出回退 input_dtype
（L296-300），cos/sin 也 `.to(dtype=x.dtype)`（L424），
BF16 回退误差 RoPE **0.0110** / attn logits **0.0071**。
`config.intermediate_size=6144` **不产生参数**：step=1 /
mlp_only=[] 使 `(l+1)%1==0` 对 48 层全成立（L310-315），
**0 个 dense MLP 层**，不能把 dense MLP 算进常驻账。

**3. 完整常驻账，修正 R11 的不完整 dense。** R11 的 header-only
目录只放了 router + input_layernorm + embed + lm_head，算出
dense **1.183 GiB**，漏了 q/k/v/o_proj、post_attention_layernorm、
q_norm/k_norm。完整分解：

| 项 | 值 |
|---|---:|
| 专家三矩阵 | **54.0 GiB** (28.99 B params) |
| attention 投影 | 1.688 GiB |
| embed + lm_head | 1.159 GiB |
| dense 合计 | **2.871 GiB** (低估 **1.688**) |
| 完整参数量 | **30.53 B**（与公开 30B-A3B 量级自校验） |
| KV cache | **96 KiB/token**，32K = **3.0 GiB** |
| 单步专家缓冲 | 3.375 GiB |

**「极低显存」的真实下限不是 `k/E × 全量`**：不可省的三项是
dense 2.871 + KV(32K) 3.0 + 单步专家缓冲 3.375 ≈ **9.246 GiB**。
R10 的 6.25% 只是**专家权重占比**，不是整机显存占比。
该账是 (a) 解析值，不含激活值 / 临时 buffer / CUDA context /
碎片，不是性能数字，不能用于容量规划。

**4. 把真实 HF 语义真正接进多分片链路。** `HFSemanticsRunner`
复用 R10 的 `(shard,start,end)` 二维偏移表 / pread / 缓存，
只把 router（`norm_topk_prob` 开关 + BF16 权重回退 + 可选
BF16 logits）与累加（expert index 升序、先算输出再乘权重）换成
真实实现。真实 k/E=6.25%（E=128/k=8，小 d/ff 合成权重）：
3 seed × 3 分片模式 = **9 组全部逐 token 与同口径内存参考一致**、
漏读 0 / 意外读 0 / 未激活字节零触碰 / `total_size` 对账一致 /
完整性错误 0。**「只加载激活专家、不改输出」在真实 k/E 比例 +
真实 HF 语义 + 多分片契约下仍成立。**

但与 ours 口径链路只有 **6/9** 组逐 token 一致：本链路用的是
**完整 BF16 口径**（router logits 也回退），而 R11 的
`bf16cast` 只回退 top-k 权重、logits 仍 fp32。真实 `F.linear`
在 BF16 下输出本来就是 BF16，所以这 3 组分岔**收紧了 R11 的
「BF16 回退 token 全一致」结论** —— 那只在「仅权重回退」的
窄口径下成立。

**5. dtype → I/O 账：把「需加口径限定」变成数字。** 6 seed ×
8 token 对照：仅回退权重时 token 一致率 **100.0%**（印证 R11），
连 logits 一起回退降到 **77.08%**；逐层激活集合平均 Jaccard
**0.7995**；`pread` 均值差 **-2.333**、命中数差 **+1.167**、
**3/6** 个 seed 出现 pread 变化。结论：前面基于 fp32 路由权重做的
缓存命中 / 预取 / 跨请求去重数字，在真实 BF16 口径下**不能当精确值
引用**，只能当同量级估计；差异是**小量级**，本轮给的是差异量级，
不是新的性能结论。

**边界**：权重全部合成 BF16；链路仍无 attention / KV /
tokenizer / RoPE 接入；`argmax` 走线性 head + 合成权重；
**完全未 GPU 实测、未下载或加载真实大模型权重**、默认推理路径
未改、`weights_directly_usable` 仍 **False**。
`claim_ledger.md` 追加 C22–C26（2 条推翻、1 条收紧、1 条需限定、
1 条实证账）。

### 第十三轮：元数据逐字段核对 + 上下文口径 + 量化打包契约

前十二轮所有账都建立在 `REAL_MODEL_META` 上，而 R10 自己写明那是
「公开页面 / 技术文章的**文本转述**，非本沙盒下载的原始文件」——
**元数据本身从没被逐字段核过**。这轮补上，并核对两件一直被含糊
带过的东西：上下文长度、量化打包格式。

**来源等级（如实）**：两份 `config.json` 全文来自公开页面收录文本
（huggingface.co 直连仍 403），**不是本沙盒 curl 的原始文件**；
`configuration_qwen3_moe.py`（HTTP 200 / 4198 B）、
`mlx/nn/layers/quantized.py`（15026 B）、AutoAWQ
`packing_utils.py`（3283 B）是本轮 curl 到的公开源码，**只提交
关键行摘录**；MLX affine 公式来自公开官方文档。

**1. 三方对账结果**：R10 已登记 19 字段里 **18 个核对一致、0 个错**
（含 `head_dim=128` / `rope_theta=1e6` / `norm_topk_prob=True`），
1 个因**两份快照分歧**单列：`intermediate_size` 一份 8192、
一份 6144（R10 用 6144，Config 类默认也是 6144）。如实登记为
分歧、不假装确认哪个是 Base 版；且 `step=1 / mlp_only=[]` →
**0 个 dense MLP 层**，该字段**不产生参数**，常驻账不受影响。

**R10 漏登记 15 个字段**，其中 `tie_word_embeddings=false` 直接
决定 R12 常驻账里 embed/lm_head 要算两份（R12 恰好对了，但当时
没核过）；`max_position_embeddings=40960` 决定 KV 账；
`output_router_logits=false` / `router_aux_loss_coef=0.001` 是
训练 aux loss 口径；`use_cache=true` / `sliding_window=null` /
`use_sliding_window=false` 决定 causal mask 与 KV。

**默认值陷阱共有 5 处**：`Qwen3MoeConfig` 源码默认
`num_hidden_layers=24`（真实 48）、`norm_topk_prob=False`（真实
True）、`max_position_embeddings=32768`（真实 40960）、
`sliding_window=4096`（真实 null）、`rope_parameters=None`（真实用
旧字段 `rope_theta`/`rope_scaling`）。R10 只登记了
`norm_topk_prob` 一个 —— 照抄源码默认会把层数、上下文、mask
口径全算错。

**2. `head_dim` 根本不在 `Qwen3MoeConfig` 类里**（建模 L129 用
`getattr(config,"head_dim", hidden_size//num_attention_heads)` 兜底）；
真实 config 显式给 **128**。若照兜底算成 64 → attention 投影减半、
dense **2.871→2.027 GiB**、总参数 **30.53→30.08 B**。HF 文档
公开量级是 **30.5B total / 3.3B active**，R12 用 128 得 30.53 B
吻合、兜底 64 偏低，反证 128 正确。

**3. 上下文口径：R12 的 9.246 GiB 只是其中一档。** KV =
**96 KiB/token**（48 层 × 2 × Hkv4 × hd128 × 2B），随上下文
**线性涨**：

| 口径 | token | KV | 不可省下限 |
|---|---:|---:|---:|
| R12 采用的 32K | 32768 | 3.0 GiB | **9.246 GiB** |
| config `max_position_embeddings` | 40960 | 3.75 GiB | **9.996 GiB** |
| 官方 128K（YaRN） | 131072 | 12.0 GiB | **18.246 GiB** |

下限 = dense 2.871 + KV(S) + 单步专家缓冲 3.375。官方 128K 需
YaRN 外推，与 config 的 40960 **不是同一口径**；本账只按 token
数线性外推 KV，**不宣称模型在 128K 下能正常工作**。

**4. 第六次真实契约盲区：自研 int4 是第三种量化格式。**
R7/R9 的量化端到端闭环只证明「自研格式自洽」，从没验证过能读
任何真实量化权重。三种格式在**容器 dtype、打包轴、order 重排、
group 轴、零点语义、张量名**上全不同：

| | 容器 | 打包轴 | group | 反量化 | 张量名 |
|---|---|---|---|---|---|
| 自研 int4 | uint8（两 nibble/字节） | flatten row-major | 32 | `(q-zero)*scale` | `packed/scales/zeros` |
| AWQ 4bit | int32（8 nibble/字） | columnwise + `AWQ_REVERSE_ORDER=[0,4,1,5,2,6,3,7]` | 128 | `(q-z)*s` | `qweight/qzeros/scales` |
| MLX affine 4bit | uint32（8 nibble/字） | 顺序 uint32，bits[4k,4k+4) | 64 | `w_i = s·q_i - β` | `weight/scales/biases` |

8 seed 合成对拍：三种格式各自按正确公式反量化的相对 L2 在
**0.089~0.145**；但把 AWQ/MLX 的打包字节流按自研解包规则误读，
误差爆到 **1.213 / 0.728** —— 不是精度差，是**完全读错**。
接真实量化权重前必须：① 张量名映射（含 MLX `switch_mlp` 融合 /
AWQ per-expert）② 按对应容器解包 ③ AWQ order 逆重排
④ 按对应 affine/AWQ 公式反量化 ⑤ shape/轴重排。
**模拟边界**：AWQ/MLX 的打包与反量化是按公开源码/官方文档契约
**重建的模拟**，不是其内核复现；MLX group 轴按 flatten 连续 64
元素模拟，未复现 C++ 精确布局。

**5. model 级前向边界**：真实 L496 是**学出来的** final RMSNorm
（前面合成链路用 `np.ones(d)`）、L587 `lm_head` 独立
（tie=false）、L473 causal mask、L462 `DynamicCache`、
L607/639 `logits_to_keep`、L540-573 aux loss 仅训练用。
所以前面所有「逐 token 一致 / 激活轨迹 / 缓存命中」结论都建立在
**合成 embed + 合成 lm_head + ones final norm + 无 attention/KV/
tokenizer/RoPE** 的链路上，证明的是「按需加载激活专家不改*这条
合成链路*的输出」，**不是**真实语言模型的输出等价。

**边界**：config 快照非 curl 原始文件、源码只提交摘录；全部合成
权重；解析账不含激活值 / 临时 buffer / CUDA context / 碎片，
不能用于容量规划；**完全未 GPU 实测、未下载或加载真实大模型
权重**、默认推理路径未改、`weights_directly_usable` 仍 **False**。
`claim_ledger.md` 追加 C27–C31（2 条推翻、2 条需限定/补口径、
1 条已核对但需补全）。

### 第十四轮（收口轮）：结构完整 decoder 参考链路 + 量化 5 步转换器

前十三轮把真实契约逐块核对了一遍，但所有自回归链路始终是
「MoE block + RMSNorm + 合成线性 head + `ones` final norm +
**无 attention / KV / RoPE / tokenizer**」。这轮把散落的静态结论
收口成**一条能跑的、结构契约完整的合成参考链路**，并回答悬了
十三轮的问题：补全这些组件后，「只加载激活专家、不改输出」还
成立吗？

**1. 权威 Spec 落地。** `Qwen3MoeSpec` 把 R13 核对过的真实 config
**34 字段**变成对象：`head_dim` 显式 **128** 并**拒绝**
`getattr` 兜底 64（R13 已证那会少 0.844 GiB）；5 处默认值陷阱
护栏；`tie_word_embeddings=false` → lm_head 独立；
`num_key_value_groups=8`；MoE 层 48 / dense MLP 层 0。
`small_spec()` 只缩尺寸（d=32 / H=4 / Hkv=1 / hd=8 / L=2 /
E=8 / k=2 / ff=16 / V=24），**不删任何结构开关**。

**2. `FullDecoder`：首次结构完整。** 逐层按真实
`Qwen3MoeDecoderLayer.forward`（L331-350）：
`input_ln` → q/k/v_proj → **per-head** qk_norm → **split-half
RoPE**（`hf_rope`）→ GQA `repeat_kv` → causal mask →
`scaling=head_dim**-0.5` → softmax → o_proj → residual →
`post_ln` → 真实 router + 激活专家 SwiGLU → residual；
顶层按 L496 **学出来的** final RMSNorm、L587 **独立** lm_head
（tie=false）、L639 `logits_to_keep`；含 **KV cache 增量更新**。
前十三轮的链路全都没有这些。

**3. 独立参考防同错（把 R5 教训变成方法论）。**
`pure_python_decode_step` 是**逐元素纯 Python**实现：手工矩阵乘、
手写 split-half 旋转、手写 softmax、手写 SwiGLU，**不调用任何
numpy 内核、不复用 `hf_rope` / `_rmsnorm` / `softmax_topk` /
`fused_swiglu_ffn`**。与向量化路径 maxerr **~1.43e-6 ~ 3.10e-6**
（仅 fp32 向量化 vs Python 双精度舍入）。R5 那种「两个同错实现
互相验证」在这里被结构性挡住。

**4. 四组对照（3 seed × prompt 3 + 生成 3）。**

| 对照 | 结果 |
|---|---|
| 纯 Python 独立参考 vs 向量化 | maxerr **1.43e-6 ~ 3.10e-6** |
| 只算 top-k 专家 vs 全量 E 个专家（非 top-k 权重 0） | maxerr **0.00e+00**，3/3 逐 token 全一致 |
| KV cache 增量 vs 每步重算完整 prefix | maxerr **7.15e-7 ~ 1.91e-6**，3/3 逐 token 全一致 |
| 结构简化：学出来的 final norm → `ones` | token 一致率 **83.33%** |
| 结构简化：独立 lm_head → tied | token 一致率 **0.0%** |
| 结构简化：split-half RoPE → R5 交错式 | token 一致率 **33.33%** |

**核心主张在完整 decoder 下仍成立**；但 **R12 的 RoPE 内核 bug
在完整链路里确实改输出**，不是纸面差异（小 hd 下角度数值不敏感，
配对维度下标错了就分岔）。同时把 R13 说的「合成链路简化」量化了。

**5. I/O 账口径改定。** 每步 **17 类 dense 组件全部参与且常驻**，
expert 只读 k×L=4 个（比全量 E×L=16 少 **75%**）。R10 的 6.25%
是 **expert 权重占比**，不是整机显存占比 —— 与 R12/R13 完整
常驻账闭环对上。

**6. R13 的「5 步」变成可执行转换器。** `awq_to_internal` /
`internal_to_awq` / `mlx_to_internal` 覆盖：① 张量名映射
② 容器解包 ③ AWQ `AWQ_REVERSE_ORDER` 逆重排 ④ 公式转换
⑤ shape 重排。**新发现：无损/有损边界不是「格式不同就必有损」**：

| 路径 | 相对 L2 | 判定 |
|---|---:|---|
| AWQ 原始 | 0.143822 | 基准 |
| AWQ → 自研（group 对齐 128→128） | **0.143822** | **byte-level 无损** |
| AWQ → 自研 → AWQ（round-trip） | **0.143822** | 无损 |
| AWQ → 自研（跨 group 128→32） | 0.200838 | 有损（二次量化） |
| MLX 原始 | 0.089333 | 基准 |
| MLX → 自研 | 0.16519 | **必有损**（轴不同） |
| 漏第 ③ 步 order 逆重排 | **1.234716** | 完全读错 |

原因：AWQ 与自研都沿 in 轴按列独立分组，且 `(q-z)*s ≡
(q-zero)*scale`（自研 `zeros` 是 fp32 容器，能装整数 z），group
对齐时只改容器/打包/命名即可无损；MLX 的 scales/biases 是 **1D
按 flatten 连续 64 元素**共享，自研是 **2D 按列**分组，**轴不同**
必须反量化到 fp32 再重量化；`w=s·q-β` 对应 `scale=s, zero=β/s`。

**7. 为什么 CPU 侧到此收口（不再堆静态核对）。**
真实 config 已三方对账并落地、建模源码语义已逐行核对、结构完整
合成参考链路已跑通并用纯 Python 独立参考对拍、量化格式契约已核对
且转换器可执行。剩余三项 —— **真实权重下载**（huggingface.co 直连
403）、**真实 tokenizer 文件**、**真实 GPU 上的 kernel/带宽/时延
实测** —— 都不是本沙盒能静态补齐的；继续堆静态核对只会灌水。

**边界**：权重**全部合成、小尺寸**、fp32 主算（BF16 全局回退见
R12/R13）；**无 tokenizer、无真实 checkpoint、无 GPU**；这是
「结构契约完整的参考实现」，**不是真实语言模型**，token 序列不是
质量证据；AWQ/MLX 打包仍是按公开契约重建的模拟、非内核复现。
**完全未 GPU 实测、未下载或加载真实大模型权重**、默认推理路径
未改、`weights_directly_usable` 仍 **False**。
`claim_ledger.md` 追加 C32–C36。

### 第十五轮：接真实权重前的最后三项静态前置补完

上一轮「CPU 侧收口」指静态核对已无新方向；但「收口」不等于
「接真实权重前没静态活儿了」。这轮补完三件**不需要新资源**、
却直接决定「真实权重能不能读对」的事。

**1. 完整 checkpoint 键清单 + 形状/轴契约（第七次契约盲区）。**
从 curl 到的建模源码推导 HF 融合版应有结构：
**531 键 = 每层 11 × 48 + 顶层 3**，**30.532 B 参数 /
56.871 GiB BF16**，与 R12 完整常驻账 **30.532 B 独立自校验一致**
（两条完全独立的路径算出同一个数）。每层 11 个键：
`self_attn.{q,k,v,o}_proj.weight` (4) +
`self_attn.{q,k}_norm.weight` (2) +
`{input,post_attention}_layernorm.weight` (2) +
`mlp.experts.{gate_up_proj,down_proj}` (2) + `mlp.gate.weight` (1)。

**R11 的 header-only 形状探针每层只放了 4 个键**（gu / dn /
gate / input_layernorm），**漏 7 个 × 48 = 336 个**，顶层还漏
`model.norm.weight`；更关键：它把 `model.lm_head.weight` 写成
**`[d, V]`**，而真实 `nn.Linear(d, V, bias=False)` (L587) 的
weight 是 **`[V, d]`**。元素数相同 → 解析账从没发现，但接真实
权重按 `[d, V]` reshape/转置会**静默错位**。

**轴契约**：所有 `nn.Linear` 的 weight 是 `(out, in)`，合成链路
`FullDecoder` 用 `(in, out)` 列主序 → **q/k/v/o_proj 与 lm_head
接权重必须转置**；`embed_tokens` 同为 `[V, d]` 不用转；专家
`gate_up_proj` / `down_proj` 与 `F.linear` 配合形状一致不用转。
`q_norm.weight` 是 `[head_dim=128]` 不是 `[hidden_size=2048]`
（L147 注释明说 "only on the head dim"）。

四种命名变体对照：HF 融合版 ~531、旧版 per-expert ~18867、
MLX `switch_mlp` ~1351、AWQ ~56115（R10 登记）。config 的
`transformers_version=4.51.0` 与 main 分支源码未必同一 commit，
**必须按仓库实际文件判断**，不能照抄。

**口径澄清**：vLLM 官方 recipe 标 BF16 `vram_minimum_gb: 74` **GB**
（全量权重常驻 ≈56.87 GiB + KV/激活/框架开销），与 9.246 GiB
「dense 常驻 + KV(32K) + 单步激活专家缓冲」的**按需加载解析下限**
是**两个部署方案**，不可混用。recipe 的 128K YaRN override
附官方警告 "leave this off unless you actually serve long prompts —
it can cost quality below 32K"，**印证 R13**：128K 与 config
40960 不是同一口径。

**2. generation_config 核对 + 生成停止契约。**
Base 版（138 B）：`do_sample=false` / `eos_token_id=151643`
(`<|endoftext|>`) / `max_new_tokens=2048` /
`transformers_version=4.37.0`。但 tokenizer 的 eos 是
`<|im_end|>`=**151645** —— GitHub issue **#1422** 官方
2025-05-20 确认 Base 系列三份配置 eos 不一致并修复，现象是
「生成停止失败、benchmark 解析报错、分数下降」。Instruct-2507 版
（239 B）口径又完全不同：`do_sample=true` +
`temperature=0.7/top_p=0.8/top_k=20` + eos 列表
`[151645, 151643]` + `pad_token_id`。**R14 的 FullDecoder 用
`argmax` 跑满固定步数、完全没检查 EOS**；前面所有「逐 token
一致」都是贪心、跑满口径，采样口径下不可复现。

确定性对照（合成贪心链路）：eos 取表内缺席 id → 跑满 12 步
（不误触发）；取生成序列内等效 id → 3/3 seed 在**预期命中位置**
停止（2/7/2 步）；换成另一个 id → 跑出不同步数（7/12/1）。
部分 seed 贪心链路进入重复循环、找不到可用中间 eos，如实登记
`no_candidate`。**真实 eos 151643 超出合成词表 V=24**，本轮只能
验证「停止机制存在与否」，**不能验证真实 eos 取值是否正确**。

**3. 完整 decoder 的 BF16 数值复验（收紧 R12）。**
R12 的「完整 BF16 使 token 一致率 100%→77.08%」是在**简化链路**
上测的。在结构完整 decoder 上：5/5 seed、全步 argmax 一致率
**100.0%**（与 R12 **相反**），但 logits 绝对误差仍达
**0.0696**。原因可量化：top-1/top-2 间隔均值 **1.1581**
（最小 0.4856）远大于扰动 → argmax 不翻转。只权重 BF16 maxerr
**0.062**，逐组件回退后升到 **0.0696** —— 激活回退确实累加
误差，只是没到翻转阈值。**「BF16 会不会改 token」依赖链路结构
与 logits 间隔，不能从简化链路外推**；这从数值上坐实了 R13/R14
反复强调的边界。

真实源码其实是**混合精度**：RMSNorm L296-300、attention
softmax L113、router L262-266 都在 fp32 做归约再 `.to(dtype)`
回退。R14 的 fp32 主算恰好与归约段一致；前面十四轮「逐 token
一致」是**同精度口径下的结构等价**，不是 BF16 部署承诺。
`bf16_global` 是组件边界近似模拟、**非 GPU 内核复现**。

**静态侧至此真的做完**：config 三方对账、建模源码语义、结构
完整参考链路、量化契约与转换器、完整键清单/轴契约、生成配置
与停止条件、完整 decoder 的 BF16 复验，七项全齐。剩余三项 ——
真实权重下载（403）、真实 tokenizer 文件、真实 GPU 实测 ——
都不是静态核对能补的。

**边界**：键清单是从建模源码**推导的应有结构**，不是读到的真实
`index.json`；generation_config / issue / recipe 是公开页面收录
文本、非 curl 原始文件；权重全部合成小尺寸；**无 tokenizer 文件、
无真实 checkpoint、无 GPU**；BF16 是位级模拟。默认推理路径未改、
`weights_directly_usable` 仍 **False**。`claim_ledger.md`
追加 C37–C41（2 条推翻、2 条口径澄清、1 条收紧）。

## 1. 最小硬件 / 软件配置（建议，不是已拥有）

- 单卡 24GB 级 GPU（用于制造真实的「装不下」约束，否则卸载无意义）
- 主机 DRAM ≥ 模型 int4 权重总量，NVMe 可选作二级冷层
- 一份**真实开源 MoE** 权重（如 Qwen3-30B-A3B 类，含共享专家与否要记录）
- 同机同量化同上下文的基线：llama.cpp / vLLM / KTransformers 至少其一
- CUDA 内核路径：grouped GEMM 或复用现成 `grouped_mm`，**不要先写自定义
  专家 GEMM**——本原型已证伪「自写 C int8 比 OpenBLAS fp32 快」

## 2. 按顺序的九个实验（对应研究报告第十一章）

**E1 · PCIe 拷贝能否被隐藏，隐藏比例多少**
- 指标：单步 H2D 拷贝耗时 / 总步耗时、计算-拷贝重叠率、不同常驻比例下的 TPOT
- 判据：重叠率 > 0 且 TPOT 相对「纯按需加载」下降，才算预取成立
- 否决：拷贝占单步 < 5% → 直接记录「此硬件下预取无意义」，与 PSR 在
  35B-A3B 上的观测对齐，不再投入预测器

**E2 · 槽池 + 动态重映射 vs 逐专家 H2D**
- 指标：H2D 调用次数、平均拷贝字节、TPOT、峰值显存
- 判据：调用数下降且显存不升；流式实践报 10.1→34.6 tok/s 是**他人**
  数字，只作方向，不作为本原型预期值

**E3 · 真实 router 的缺失率与局部性**
- 指标：每 token 平均缺失专家数、相邻 token 复用、Top-20% 流量占比、
  共享专家对 SRP 的影响
- 判据：与 `research/trace_sensitivity/` 四套合成 profile 对照，判断本原型
  策略结论落在哪一档；**本轮已证明策略收益是负载依赖的**（高倾斜
  合成 trace 下 LFU 比 LRU 高 14.93pp，而 tiny trace 只有 +4.32pp）

**E4 · 量化位宽跨越「常驻专家数门槛」**
- 指标：int4/FP8 下可常驻专家数、缺失率、每 token 拷贝字节
- 判据：缺失率随位宽**非线性**下降才算成立；本原型 CPU 侧已观测到
  「方向随后端反转」（resident 下 int4 更慢、sharded/mmap 下略快），
  GPU 上是否同样反转是 open question

**E5 · 真实冷层（NVMe）IOPS → 吞吐传递系数**
- 指标：随机读 IOPS、prefill/decode 吞吐、batch 增大时的换页抖动临界点
- 否决：大 batch 因抖动崩塌 → 把「攒批收益只在专家已在快速层时成立」
  写成显式限制，不要靠调参硬撑

**E6 · 有损机制的质量稳定性**
- 对象：cache-aware routing、专家替换、投机执行专家
- 指标：完整评测集分数、贪心解码一致性、HumanEval 类反转现象
- 硬约束：**只能作为带醒目开关的对照分支**，默认保持逐 token 一致契约

**E7 · 同机同口径 tok/s 对比**
- 前提：E1–E6 完成、且基线系统同机同量化同上下文
- 输出：一张表，写清硬件 / 量化 / 上下文 / batch / 是否含共享专家
- **禁止**把不同论文的数字横比；禁止写「超越 / 领先」除非同一张表里
  同口径胜出且给出置信区间

**E8 · 多卡 EP / all-to-all / 张量并行组合**
- 更远期；本原型无通信层，需先补 expert-parallel 抽象

**E9 · 端到端长会话与显存全账**
- 指标：KV cache 随上下文增长何时反超专家常驻、窗口截断后的行为
- 本原型 CPU 侧已给出「KV 会反超」的容量账，GPU 上需重新测

## 3. 迁移后的第一份报告只回答一个问题

建议的第一份 GPU 报告题目：

> 在单卡 24GB、<某真实 MoE> Int4、batch=1 下，本原型槽位重映射 +
> 自适应预取相对「纯按需加载」的 TPOT 变化，以及拷贝占单步比例。

**不要**一次性对比全部系统、不要报多档加速比、不要复用本仓库 CPU 侧的
任何绝对毫秒数。先把一条因果链测实，再扩。

## 4. 验收与否决纪律（沿用本仓库既有做法）

- 每次只开一个开关、每次只回答一个问题，便于归因；
- 所有指标做交错重复 + 配对 + CI，不写死方向；
- 负面结果照写（本仓库已有 8 条「不成立/冲突」证据与多项否决结论）；
- 口径分三类：(a) 他人硬件实测、(b) 仿真/缩尺、(c) 本原型自有观测，
  全文不混用；
- 文档顶部永久保留 0.1α 期间的免责声明，直到 E1–E9 全部完成并复核。

## 5. 现在能给的结论（一句话）

**CPU 侧已收口：机制、正确性、可开关能力、偏移表往返、命名适配、
trace 敏感性、声明审计全部齐备。** 剩下的不是「再优化一轮」，而是
P4/P5 两道硬件与计算图门槛；跨过去之前，本仓库不写「可用」「超越」，
也不做任何容量规划依据。
