# 结论修订账本（0.1α · 第九轮）

> 本仓库**完全未 GPU 实测、未加载真实大模型权重**。下表是「哪些 CPU 侧结论还站得住」的机器可读账；引用任一历史数字前先看 `status` 与 `scope`。

共 13 条：conditional 1、overturned 3、revised 3、upheld 6

| 编号 | 轮次 | 结论 | 状态 | 适用范围 / 修订依据 |
|---|---:|---|---|---|
| C01 | R1 | 只加载激活专家、不改输出（GELU tiny 模型逐 token 一致） | ✅ 站得住 | 自训练 tiny / 自定义格式 |
| C02 | R2 | 预取在 CPU 热页下零收益（曾报 +37% 变慢） | ⚠️ 已降级 | 单次 wall；多轮复验后方向与百分比都不成立 |
| C03 | R3 | 写 C int8 GEMM 内核能省算力 | ❌ 已推翻 | 实测比 OpenBLAS fp32 慢 2~6×，端到端 15/15 全慢 |
| C04 | R4 | 4/4 命名自动识别全对，G7 名字映射已解决 | ❌ 已推翻 | 自造假头部自验；真实融合张量下 expert 命中 0 |
| C05 | R5 | gap 三态 2/3/5 | ⚠️ 已降级 | 已标记 historical，superseded_by v7 |
| C06 | R6 | 量化导致激活漂移，是结构性风险 | ✅ 站得住 | 跨 12 seed 漂移 100% 成立；但第六轮硬判据口径已修正，单轨迹 100%/25% 一致率不可外推；复验 {"n_seeds": 12, "drift_pct": 100.0, "layer0_identical": 12, "first_step_all_layers_identic |
| C07 | R6 | 共享专家使省驻留上限下降 0.03~8.33pp | ✅ 站得住 | 纯结构数学 + 合成实证 |
| C08 | R7 | 朴素 max(layer)+1 会高估 MoE 层数（12 层高估 7 层） | 🔶 需限定 | step=2 / mlp_only 非空时成立；默认 step=1 时高估 0；复验 {"n_configs": 48, "step1_no_exclusion_overestimate": [0, 0, 0, 0]} |
| C09 | R8 | 缓存必须成对（后被第八轮自己改为预算相关权衡） | ⚠️ 已降级 | 固定 seed=31 单条轨迹；本轮跨 seed 复验；复验 {"tight_independent_better_pct": 100.0} |
| C10 | R8 | 成对缓存起效阈值 = 单步激活字节 18432 B | ✅ 站得住 | 本轮跨 8 seed × 3 拓扑复验；复验 {"threshold_holds_pct": 100.0} |
| C11 | R8 | HF 双张量与自定义单 slot 总字节相同、pread 2× | ✅ 站得住 | 布局恒等式，与 seed 无关 |
| C13 | R6 | 首步激活集合必然与 fp32 参考一致（曾作硬断言） | ❌ 已推翻 | 跨 12 seed 仅 8/12；第 1 层 h 已被第 0 层量化残差改变 |
| C12 | R8 | P4 门槛已接口化（6 项里 5 项未满足） | ✅ 站得住 | 静态状态，非性能结论 |

## 本轮三个关键结果

1. **缓存结论被加固，但要点明内生性**：24 组条件下阈值结论 100.0%、紧预算独立更优 100.0%（方向 24/24 一致）。但预算档按 step_bytes 比例构造，阈值落在 1.0× 部分内生于网格；独立依据是「成对槽位需 ≥ 单步激活字节才不被挤空」的容量论证。
2. **抓到第六轮一个判据口径错误**：「首步所有层激活必然一致」跨 12 seed 只有 8/12 成立；真正必然的是第 0 层 (12/12)。已回写 `graph.py`，硬判据改为 `layer0_activation_identical`。
3. **第七轮高估结论需限定**：step=1 / 无 mlp_only_layers（真实 Qwen3-MoE 默认配置）时朴素推断高估 **0**；「高估 7 层」只在稀疏步长>1 或有排除层时成立。

## 账本自检规则

status ∈ {overturned, revised} 的条目必须有非空 evidence 与 overturned_by

**边界**：全部合成权重 / CPU 离线账 + 纯结构解析；没有 GPU、没有真实 checkpoint、默认推理路径未改、`weights_directly_usable` 仍为 False。


---

## 第十轮追加（多分片 + 真实元数据）

> 本节是独立追加，不改写上表 13 条历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C14 | `inspect_checkpoint` 能正确识别任意 checkpoint 的 MoE 层数 | ❌ **已推翻** | 12 种分片布局里 **11 种给错**，其中 **7 种是「非零但错误」的部分漏报**；已改为按 `index.json` 的 `weight_map` 跨文件聚合 |
| C15 | 命名约定已覆盖真实生态 | ❌ **已推翻（第三次）** | 真实 MLX 量化仓库用 `mlp.switch_mlp.*`，R7 六套约定对其专家张量命中 **0** |
| C16 | 第七轮「朴素推断高估 MoE 层数」是普遍结论 | 🔶 **需限定→已实证** | 真实 `Qwen3-30B-A3B-Base` config 为 `decoder_sparse_step=1` / `mlp_only_layers=[]`，48 层全是 MoE，高估 **0** |
| C17 | 「极低显存」与「成对缓存起效」可同时成立 | ⚠️ **硬约束** | 真实规模单步激活 384 专家 = **3.375 GiB**，而成对缓存起效阈值恰等于这个字节数；缩尺模型的 18432 B 不可外推 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；真实元数据来自
公开网页文本转述，不是本沙盒下载的原始文件（huggingface.co 直连仍 403）。
不同量化格式的 `total_size` / 条目数**不可横比**。


---

## 第十一轮追加（真实计算图语义对齐）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C18 | R7：`one_hot(num_classes=E+1)` 的额外类是共享专家 | ❌ **已推翻** | 真实 `Qwen3MoeSparseMoeBlock` 只有 `experts` + `gate`，**无 shared_expert**；第 E 类在 L237-238 被 `continue`，是 **mask padding 占位类**。R6 的 shared 分支不适用于真实 Qwen3-30B-A3B |
| C19 | R8 链路与真实 HF 实现逐 bit 等价 | ⚠️ **降级** | k=2 时累加顺序差为 0 是**两项加法可交换**的假象；真实 k=8 时 12/12 非零（~1e-7）。但多层自回归下 **9/9 条件 token 全一致**，故为「非逐 bit、token 级等价」 |
| C20 | 关掉 `norm_topk_prob` 影响不大（单步 argmax 100% 一致） | ❌ **已推翻** | 真实 k/E=6.25% 下 **6/6 组第 0 步激活翻转**、token 一致率仅 **25.69%**；缩尺 k/E=25% 时 94.44% —— **结论方向随比例反转** |
| C21 | 激活轨迹 / 缓存局部性结论可外推到真实 BF16 前向 | 🔶 **需限定** | `router_top_value.to(router_logits.dtype)` 的 BF16 回退在 **4/9 组**改变激活轨迹（第 0/1 步），但 token 全部一致；前面基于 fp32 路由权重的轨迹结论都要加 dtype 口径 |

**第四次真实契约盲区**（R7 融合张量 / R8 线性语义 / R10 MLX 命名 /
R11 E+1 误读）。本轮仍**完全未 GPU 实测、未下载或加载真实大模型权重**；
真实源码是 curl 到的公开文件，权重全部合成；header-only 压测
**零权重字节读写**。


---

## 第十二轮追加（Attention / RoPE 契约 + 完整常驻账 + HF 语义闭环）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C22 | R5 的 RoPE 内核「与独立参考对拍全过、写对了」 | ❌ **已推翻（第五次契约盲区，第一个内核实现 bug）** | 真实 `rotate_half` 是前后半分 `cat(-x[d/2:], x[:d/2])`（L53-55），R5 是交错式复数配对；两者最大差 **3.6219**、平均 cos **0.5774**。而 R5 的「独立参考」也是交错式（cos≈**1.0**），属**两个同错实现互验** |
| C23 | R11 的 dense = 1.183 GiB | ❌ **已推翻** | 漏了 q/k/v/o_proj、post_attention_layernorm、q_norm/k_norm；完整 dense = **2.871 GiB**，低估 **1.688 GiB** |
| C24 | R11：BF16 回退改变激活轨迹但 **token 全一致** | ⚠️ **收紧** | 那只在「仅回退 top-k 权重」窄口径成立（本轮对照 token 一致率 **100.0%**）；真实 `F.linear` 连 router logits 也是 BF16，加上后降到 **77.08%**，闭环链路与 ours 口径只有 **6/9** 组逐 token 一致 |
| C25 | 历史基于 fp32 路由权重的缓存命中 / 预取 / 去重数字可作精确值 | 🔶 **需限定** | 逐层激活平均 Jaccard **0.7995**、pread 均值差 **-2.333**、命中差 **1.167**、**3/6** 个 seed 出现变化；只能当同量级估计 |
| C26 | 「极低显存」下限可近似为 `k/E × 全量` | 📐 **实证账** | 不可省三项：dense **2.871 GiB** + KV(32K) **3.0 GiB** + 单步专家缓冲 **3.375 GiB** ≈ **9.246 GiB**；R10 的 6.25% 只是**专家权重占比**，不是整机显存占比 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；建模源码只提交
关键行摘录；全部链路权重为合成 BF16；header-only / 离线账零权重字节读写。


---

## 第十三轮追加（元数据 / 上下文 / 量化打包契约）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C27 | R10 的真实元数据「文本转述」可直接作地基 | ✅ **已核对，但需补全** | 两份公开 config.json 快照 + curl 到的 Config 类默认值三方对账：R10 已登记 **18** 字段一致、**0** 错、**1** 因快照分歧单列（`intermediate_size` 8192/6144，step=1 不产生参数）；**漏登记 15 个字段**，其中 `tie_word_embeddings=false` 决定 embed/lm_head 两份、`max_position_embeddings=40960` 决定 KV 账 |
| C28 | `head_dim` 可照 `Qwen3MoeConfig` 源码默认推 | ❌ **已推翻（第六次契约盲区第一半）** | `head_dim` **不在 Config 类里**（建模 L129 用 `getattr` 兜底）；真实 config 显式 **128**。照兜底算成 64 → attention 投影减半、dense **2.871→2.027 GiB**、总参数 **30.53→30.08 B**（与 HF 文档 30.5B 不符，反证 128 正确）。另发现**默认值陷阱 5 处**（层数 24/48、上下文 32768/40960、norm_topk_prob、sliding、rope 字段迁移），R10 只登记了 1 处 |
| C29 | R12 的 9.246 GiB 是「极低显存下限」 | 📐 **必须带上下文口径** | 32K → **9.246 GiB**；config `max_position_embeddings=40960` → **9.996 GiB**；官方 128K（YaRN）→ **18.246 GiB**。KV **96.0 KiB/token** 随上下文线性涨 |
| C30 | R7/R9 的 int4 量化端到端闭环能接真实量化权重 | ❌ **已推翻（第六次契约盲区第二半）** | MLX affine 4bit（uint32 / group 64 / `scales+biases` / `w=s·q-β`）、AWQ（int32 columnwise + `AWQ_REVERSE_ORDER` / group 128 / `(q-z)·s`）、自研（uint8 双 nibble / flatten / group 32 / `(q-z)·s`）**容器、打包轴、重排、group、零点、张量名全不同**；正确反量化相对 L2 **0.089357~0.144753**，误读爆到 **1.213017 / 0.727923** |
| C31 | 前面「逐 token 一致 / 激活轨迹 / 缓存命中」可外推真实模型 | 🔶 **需限定** | 所有链路都是**合成 embed + 合成 lm_head + `ones` final norm + 无 attention/KV/tokenizer/RoPE**；真实 L496 是学出来的 final norm、L587 `lm_head` 独立（tie=false）、L473 causal mask、L462 DynamicCache。结论只证明「按需加载激活专家不改*这条合成链路*的输出」 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；config 快照是
公开页面收录文本（非 curl 原始文件），源码只提交关键行摘录；量化
对拍的 AWQ/MLX 打包是按公开契约**重建的模拟**，不是其内核复现。


---

## 第十四轮追加（收口轮：结构完整链路 + 量化转换器）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C32 | 「只加载激活专家、不改输出」只在「MoE block + 合成 head」的简化链路上验过 | ✅ **已在完整 decoder 下复核成立** | 补上 attention / GQA / per-head qk_norm / split-half RoPE / causal mask / KV cache / 学出来的 final norm / 独立 lm_head / logits_to_keep 后：激活专家 vs 全量专家 maxerr **0.0e+00**、KV cache 增量 vs 每步重算 prefix maxerr **1.9e-06**，3/3 seed 逐 token 全一致 |
| C33 | 「独立参考对拍全过」足以证明实现正确 | ✅ **方法论已加固** | 新增 `pure_python_decode_step`：逐元素纯 Python、不调用任何 numpy 内核、不复用 `hf_rope`/`rmsnorm`/`softmax_topk`/`fused_swiglu_ffn`，与向量化路径 maxerr **3.1e-06**（仅 fp32 向量化 vs Python 双精度舍入）。R5「两个同错实现互验」被结构性挡住 |
| C34 | 前面 token 结论可外推到真实结构 | 🔶 **需限定（已量化）** | 把学出来的 final norm 换成 `ones` → token 一致率 **83.33%**；把独立 lm_head 换成 tied → **0.0%**；把 split-half RoPE 换成 R5 交错式 → **33.33%**。R12 的内核 bug 在完整链路里**确实改输出**，不是纸面差异 |
| C35 | I/O 账里「只读 k/E」等价于「整机只读 k/E」 | 📐 **口径改定** | 完整链路每步 **17 类 dense 组件全部参与且常驻**，expert 只读 k×L=4（比全量 E×L=16 少 **75.0%**）。R10 的 6.25% 只是 **expert 权重占比**，与 R12/R13 完整常驻账闭环对上 |
| C36 | 接真实量化权重「必须 5 步」只是清单 | ✅ **已可执行，且分出无损/有损** | `awq_to_internal` / `internal_to_awq` / `mlx_to_internal` 覆盖张量名映射、容器解包、AWQ order 逆重排、公式转换、shape 重排。**AWQ group 对齐 128→128 可 byte-level 无损**（相对 L2 与原始同为 **0.143822**，逆向 round-trip 同值）；跨 group 128→32 升到 **0.200838**；MLX 因 1D flatten group vs 自研 2D 按列分组**轴不同必须有损**（**0.16519**）；漏第 ③ 步 order 逆重排爆到 **1.234716** |

**权威 Spec**：`Qwen3MoeSpec` 落地 R13 核对过的 **34 字段**，
`head_dim` 显式 **128** 并**拒绝** `getattr` 兜底
64；5 处默认值陷阱护栏；
`tie_word_embeddings=False` → lm_head 独立；
`num_key_value_groups=8`；
MoE 层 48 / dense MLP 层 0。

**CPU 侧到此收口**：真实 config 已三方对账、建模源码语义已逐行核对、
结构完整合成参考链路已跑通并用纯 Python 独立参考对拍、量化格式契约
已核对且转换器可执行。剩余三项 —— 真实权重下载（huggingface.co 直连
403）、真实 tokenizer 文件、真实 GPU 上的 kernel/带宽/时延实测 ——
**都不是本沙盒能静态补齐的**，继续堆静态核对只会灌水。

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重、无 tokenizer**；
权重全部合成小尺寸、fp32 主算（BF16 全局回退见 R12/R13）；
AWQ/MLX 打包仍是按公开契约**重建的模拟**、非内核复现；
默认推理路径未改、`weights_directly_usable` 仍 False。


---

## 第十五轮追加（收口后的静态前置补完）

> 本节独立追加，不改写上表历史结论的状态计数。上一轮「CPU 侧收口」
> 指静态核对已无新方向；用户要求把**接真实权重前最后能静态做完**
> 的三件事补完。做完之后静态侧才真的没有可补项。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C37 | R11 的 header-only 形状探针覆盖了真实 checkpoint 结构 | ❌ **已推翻（第七次契约盲区）** | 从建模源码推导的完整 HF 融合版是 **531 键 / 每层 11 个**；R11 每层只放 **4 个**，漏 q/k/v/o_proj 4 + q_norm/k_norm 2 + post_attention_layernorm 1 = **336 个**，顶层还漏 `model.norm.weight`。更关键：R11 把 `lm_head.weight` 写成 **`[d, V]`**，真实 `nn.Linear(d,V)` 是 **`[V, d]`**（L587）—— 元素数相同所以解析账没发现，接权重按它 reshape 会**静默错位** |
| C38 | 合成链路的权重布局可直接套真实 checkpoint | 📐 **需转置（轴契约）** | 所有 `nn.Linear` 的 weight 是 **`(out,in)`**，`FullDecoder` 用 **`(in,out)`** 列主序 → **q/k/v/o_proj 与 lm_head 接权重必须转置**；`embed_tokens` 同为 `[V,d]` 不用转；专家 `gate_up_proj`/`down_proj` 与 `F.linear` 配合形状一致不用转。`q_norm.weight` 是 **`[head_dim=128]`** 不是 `[hidden_size=2048]`（L147 注释明说 only on the head dim）。完整清单 **30.532 B / 56.871 GiB BF16**，与 R12 的 30.532 B **独立自校验一致** |
| C39 | 「极低显存 9.246 GiB」可直接对标部署显存 | 📐 **两个口径，必须写明** | vLLM 官方 recipe 标 **74 GB**（全量 BF16 权重常驻，≈56.871 GiB 权重 + KV/激活/框架开销）；9.246 GiB 是「dense 常驻 + KV(32K) + 单步激活专家缓冲」的**按需加载解析下限**，全量专家不驻留。另 recipe 的 128K YaRN override 附官方警告「leave this off unless you actually serve long prompts — it can cost quality below 32K」，**印证 R13**：128K 与 config 40960 不是同一口径 |
| C40 | R14 的逐 token 生成流程是完整的 | ❌ **已推翻：从没检查 EOS** | Base `generation_config.json`：`do_sample=false` / `eos_token_id=151643` (`<|endoftext|>`) / `max_new_tokens=2048`；但 tokenizer 的 eos 是 `<|im_end|>`=**151645** —— GitHub issue **#1422** 官方 2025-05-20 确认不一致并修复（现象：生成停止失败、benchmark 解析报错、分数下降）。Instruct-2507 版口径又完全不同：`do_sample=true` + `temperature=0.7/top_p=0.8/top_k=20` + eos 列表 `[151645,151643]`。R14 用 `argmax` 跑满固定步数、**完全没有停止检查**；前面所有「逐 token 一致」都是贪心、跑满口径 |
| C41 | R12 的「完整 BF16 使 token 一致率 100%→77.08%」可外推 | 🔶 **已收紧：在完整 decoder 上相反** | 结构完整 decoder 上 5/5 seed、全步 argmax 一致率 **100.0%**（R12 简化链路 77.08%），logits 绝对误差仍达 **0.0696**。原因可量化：top-1/top-2 间隔均值 **1.1581**（最小 0.4856）远大于扰动 → argmax 不翻转。只权重 BF16 maxerr **0.062**，逐组件回退后升到 **0.0696**。**『BF16 会不会改 token』依赖链路结构与 logits 间隔，不能从简化链路外推**；数值上坐实 R13/R14 的边界 |

**EOS 停止机制确定性对照**（合成贪心链路）：eos 取表内缺席 id → 跑满
12 步（不误触发）；取生成序列内等效 id → 在**预期命中
位置**停止（3/3 seed 全部吻合）；换成另一个 id → 跑出不同步数。
部分 seed 贪心链路进入重复循环、找不到可用中间 eos，如实登记为
`no_candidate`，不伪造对照。**真实 eos id 151643 超出合成词表 V=24**，
本轮只能验证「停止机制存在与否」，**不能验证真实 eos 取值是否正确**。

**真实源码的精度口径是混合而非全程 BF16**：RMSNorm L296-300、
attention softmax L113、router L262-266 都在 fp32 做归约再
`.to(dtype)` 回退。R14 的 fp32 主算恰好与归约段一致；前面十四轮
「逐 token 一致」是**同精度口径下的结构等价**，不是 BF16 部署的
数值承诺。本轮 `bf16_global` 是组件边界近似模拟、**非 GPU 内核复现**。

**静态侧至此真的做完**：config 三方对账、建模源码语义、结构完整
参考链路、量化契约与转换器、**完整键清单/轴契约**、**生成配置与
停止条件**、**完整 decoder 的 BF16 复验** 全部完成。剩余三项 ——
真实权重下载（直连 403）、真实 tokenizer 文件、真实 GPU 实测 ——
都不是静态核对能补的。

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重、无 tokenizer
文件**；键清单是**从建模源码推导的应有结构**，不是读到的真实
`index.json`；generation_config 是公开页面收录文本、非 curl 原始文件；
权重全部合成小尺寸。默认推理路径未改、`weights_directly_usable`
仍 **False**。
