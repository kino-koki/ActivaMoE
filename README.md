# ActivaMoE

[![CI](https://github.com/kino-koki/ActivaMoE/actions/workflows/ci.yml/badge.svg)](https://github.com/kino-koki/ActivaMoE/actions/workflows/ci.yml)

> ⚠️ **0.1α · 仅试验阶段 · 完全未在 GPU 上实测**
>
> 本仓库是**研究原型，不是可用 / 生产级推理引擎**。
> - **完全未进行任何 GPU 实测**：没有 CUDA / GPU 内核，没有加载过
>   35B-A3B 等真实大模型权重，也没有任何 GPU 显存或吞吐数据。
> - 文中所有性能、内存、吞吐数字均来自本机 **CPU（numpy + 可选 C
>   内核）**、解析式仿真、缩尺模型或自训练的 tiny 字符级 MoE；
>   **不得外推**到真实模型、真实硬件或 GPU。
> - 没有生产级压测、容器实构建、分布式会话、TLS / 完整鉴权等生产护栏。
> - 请勿据此做容量规划、技术选型或上线决策。
>
> 展示版本 **0.1α** 对应 PEP 440 包版本 `0.1a0`（wheel 文件名用后者，
> 以保证 `pip install` 可用）。开发过程中出现的 0.1.0–0.9.0 只是
> 内部迭代标记，现统一归为 **0.1α 试验版**。


> **状态：可安装、可跑通链路的研究原型**。它能把真实 safetensors
> 权重转成按 `(层,专家)` 分片的目录、起 HTTP 服务并通过
> `POST /v1/generate` / SSE 生成文本，端到端自检在三种后端全通过。
> 但**它只是用来验证机制的试验件**：自带模型是字符级 tiny MoE，
> 没有 GPU 实测、没有真实大模型权重、不是生产推理引擎。
> 装与用见 **[QUICKSTART.md](QUICKSTART.md)**，证据与边界见
> **[DEPLOYMENT.md](DEPLOYMENT.md)**。
>
> **服务化运维面**（探针分离 `/live` `/ready`、Prometheus `/metrics`、
> 结构化访问日志、env 凭据、Docker/K8s 基线）已补齐，但**引擎侧仍未
> 达到生产级**：逐项差距、验收标准与 E1–E9 路径见
> **[PRODUCTION_READINESS.md](PRODUCTION_READINESS.md)**。

> **工程化状态（0.1α 收口后）**：`--version`、`/v1/health` 上报版本与
> 许可证；生成支持 `eos_token_id` 与文本 `stop`（`finish_reason` 会如实
> 返回 `stop` 而非恒为 `length`）；服务契约含唯一响应 id、完整 `usage`
> 与覆盖 4xx/5xx 的错误率；严格的参数类型契约、会话 TTL/LRU、
> 配置与权重形状快速失败均生效；
> `tests/` 提供 326 项标准回归测试
> （含 HTTP 参数契约：非法输入一律 400 而非静默钳制或 500），
> `.github/workflows/ci.yml` 在
> Python 3.9 / 3.12 上守护「三后端逐 token 一致、真 HTTP 冒烟、
> wheel 脱离源码树可安装可运行」，并有独立作业跑 48 项 HTTP 自检；
> wheel 随包分发 `LICENSE` 全文，
> 版本与许可证统一由 `activamoe/version.py` 给出。这些是**可用性护栏**，
> 不改变上面「无 GPU 实测、无真实大模型权重、非生产引擎」的定性。


一个独立实现的 MoE 推理框架原型：**显存里只保留固定数量的专家槽位，把路由选中的专家动态映射进来**，而不是把整个模型权重加载进 GPU。

> **研究方向（0.1α 新增）**：已完成一份多源深度研究与借鉴落地，
> 见 [research/借鉴引入.md](research/借鉴引入.md) 与
> [research/相似方向深度研究与借鉴.md](research/相似方向深度研究与借鉴.md)。
> 含真实 trace 账本、六种缓存策略 A/B（收益有限）、跨请求去重账本，
> 以及**第二轮把五步最小实验全部跑完**的结果：预取门控降级为形式验证、
> Jaccard 分组被否决、量化位宽影响随后端反转、safetensors 偏移表 16/16
> 逐字节对拍；第三轮把策略真正接进运行时（`--cache-policy`，默认 lru）、
> 用偏移表端到端重建模型目录、并加 16 项复现自检。
> 第四轮补上 4 套主流 MoE 命名适配（结论：**名字能解析 ≠ 权重能直接用**，
> 7 项语义 gap）、外部 trace 敏感性（上一轮策略结论是**负载依赖**的）、
> 全仓声明审计（4 份旧报告补齐 0.1α 头）与
> [GPU 迁移施工图](research/GPU_MIGRATION.md)（E1–E9 **尚未执行**）。
> 第五轮把 P5 里的 4 个计算图内核（BF16 / 分组 int4 含 zero /
> SwiGLU / RoPE）在合成数据上验实，但量化相对 L2 误差 0.2279
> **有损**，7 项 gap 仍 5 项需真实权重 + GPU；P5 准确状态是
> **「内核写对了，端到端没做」**。
> 第六轮把内核拼成一条**合成 Qwen3-MoE 计算图链路**（偏移 → 只读
> 激活专家 → int4/BF16 → SwiGLU → greedy），6/6 硬检查通过，
> 并发现**激活漂移**（量化改变后续步 router top-k）这一会影响预取
> 设计的真问题；G4 共享专家结构账也 CPU 验实。
> 第七轮换外部尺子：取 `transformers` 真实建模源码核对命名契约，发现
> 旧 4 套约定对真实 **3D 融合专家张量** `expert 命中 0`（此前 4/4 只是
> 自造假头部自验），**G7 下调**、gap 三态 2/3/5 → **1/4/6**；真实
> checkpoint 下载仍被 403 拒绝。
> 第八轮把融合偏移表接进真实 `pread` 路径并闭环（15 组逐 token 一致、
> 记账全干净），纠了 `(out,in)` / 输出维拼接 / RMSNorm 三处语义偏差，
> **推翻「必须成对缓存」先验**（阈值 = 单步激活字节 18432B），
> 并把 P4 六项要求变成可调用接口 —— 但 **5 项仍未满足**。
> 第九轮做**跨 seed 鲁棒性复验**：缓存两结论 24/24 稳定（但预算网格
> **内生性**已声明）；抓到第六轮**判据口径错误**并修正（第 0 层 12/12、
> 整步 8/12）；一致率跨 seed **0~100%**；默认 step=1 时层数高估为 0。
> 新增 `research/claim_ledger.md`：13 条历史结论里 **3 条已推翻、
> 3 条已降级**，引用前必查。
> 第十轮修掉**多分片静默漏报**（12 布局 11 种给错、7 种「非零但错误」），
> 真实公开元数据照出**第三次命名盲区**（MLX `switch_mlp`）；
> 首次用真实目标模型规模算账：单步 **3.375 GiB**、驻留比 **6.25%**、
> 缓存阈值同为 3.375 GiB —— 对「极低显存」是硬约束。真实元数据为
> **网页文本转述**，非本沙盒下载的原始文件，跨量化格式不可横比。
> 第十一轮对真实建模源码逐行核对：**R7 的 E+1=共享专家被推翻**
> （是 mask padding 占位类），**第四次契约盲区**；k=2 缩尺掩盖累加
> 顺序差异（真实 k=8 才显现，但 token 级仍等价）；单步 argmax 全一致
> 是假象，关 `norm_topk_prob` 在真实 k/E=6.25% 下 **6/6 组第 0 步激活
> 翻转**、token 一致率 **25.69% vs 94.44%**；BF16 回退改轨迹不改 token。
> 真实形状 header-only 压测 **6144 条目 / 零权重字节读写**算对。
> 第十二轮抓到**第一个内核实现本身的 bug**：R5 的 RoPE 用了交错式
> 配对，真实 HF 是 split-half `rotate_half`（hf vs legacy cos **0.5774**），
> 且 R5 的「独立参考」同错 —— **第五次契约盲区**。同时修正 R11 的
> dense 账（1.183 → **2.871 GiB**），完整参数 **30.53 B**，32K 上下文
> 不可省显存下限 ≈ **9.246 GiB**（不是 6.25%）。真实 HF 语义已接入
> 多分片链路（9/9 闭环），完整 BF16 口径下 token 一致率
> **100% → 77.08%**，历史 fp32 轨迹数字只能当同量级估计。
> 第十三轮把前十二轮一直当地基、却从没核过的**元数据逐字段对账**：
> 18 一致 / 0 错 / 1 快照分歧 / **15 漏登记** / **5 处默认值陷阱**；
> `head_dim` **不在 Config 类里**（兜底 64 会少 0.844 GiB）。
> 上下文下限必须带口径：32K **9.246** / 40960 **9.996** /
> 128K **18.246 GiB**。**第六次契约盲区**：自研 int4 是第三种
> 量化格式，MLX/AWQ/自研在容器、打包轴、重排、group、零点、
> 张量名上全不同，误读相对 L2 爆到 **1.21 / 0.73** —— 量化闭环
> **不能直读真实量化权重**。所有 token 结论都建立在合成 head +
> ones final norm 上。
> 第十四轮（**收口轮**）首次跑通**结构完整的合成参考链路**：
> `Qwen3MoeSpec`（34 字段、`head_dim` 显式 128 并拒绝兜底 64）+
> `FullDecoder`（attention / GQA / per-head qk_norm / split-half
> RoPE / causal mask / KV cache / 学出来的 final norm / 独立
> lm_head 全在）。**核心主张在完整结构下仍成立**：激活专家 vs
> 全量 maxerr **0**、cache vs 重算 **~1e-6**、3/3 逐 token 一致；
> 纯 Python 独立参考 maxerr **~1e-6**，挡住「同错互验」。
> 但 **R12 的 RoPE bug 在完整链路里确实改输出**（交错式 token
> 一致率 **33.33%**），tied head **0%**。量化 5 步转换器可执行：
> **AWQ group 对齐 128→128 无损**（0.143822）、MLX 轴不同
> **必有损**（0.16519）、漏 order 逆重排 **1.234716**。
> **CPU 侧静态核对到此收口**：再往下需要真实权重（直连 403）、
> 真实 tokenizer、真实 GPU，不是继续堆核对能解决的。
> 第十五轮（**静态前置补完**）把接真实权重前最后能静态做完的
> 三件事收尾：完整 HF 融合版 checkpoint **531 键 / 30.53 B /
> 56.87 GiB BF16**（与 R12 独立自校验一致）；**R11 探针漏 337 键
> 且把 `lm_head.weight` 写成 `[d,V]`（真实 `[V,d]`）**；所有
> Linear 是 `(out,in)` → 接权重须转置；**74 GB 全量常驻 vs
> 9.246 GiB 按需下限是两个口径**。generation_config 侧发现
> **Base eos 151643 与 tokenizer 151645 冲突**（issue #1422）、
> **R14 链路从没检查 EOS**。BF16 复验**收紧 R12**：完整 decoder
> 上 5/5 seed 全步 **100%** token 一致（R12 简化链路 77.08%），
> 因 top-1/top-2 间隔 1.158 ≫ 扰动 0.0696 —— 「BF16 会不会改
> token」不能从简化链路外推。
> **静态侧至此真的做完**，剩余仅 P4/P5 硬件与真实权重端到端对接门槛。

## 解决什么问题

MoE 的「总参数」决定要存多少，「激活参数」决定每步要算多少。传统推理把两者绑在一起，于是 35B-A3B 也要按 35B 准备显存。本框架把两者拆开：

- 冷层（DRAM / NVMe）保存按专家分片的只读权重；
- 设备层只放固定数量的专家槽位，**峰值驻留与专家池大小解耦**；
- 路由结果出来后，缺的专家才从冷层流式读入，并由预测式预取尽量把这段 I/O 藏进前面层的计算里。

## 核心机制

| 机制 | 作用 |
|---|---|
| 动态槽位重映射 | 驻留 = 槽位数 × 专家字节数，与专家池大小解耦 |
| `global` 槽位作用域 | 所有层共用一个池，专家驻留降到 **O(1)**，与层数、专家数都无关 |
| 置信度驱动跨层预取 | 稀疏 top-K 转移表，用第 l 层**已确定**的路由结果预测下一层 |
| 带宽自适应预算 + AIMD | 按重叠窗口裁剪预取集合，并按时间线迟到率闭环收缩/放大 |
| 时间衰减成本淘汰 | 缓存跟随当前负载，不被历史热度锁死 |
| 混合精度冷回退 | 低重要性 expert 走 int4 副本（**可关闭**，关闭后输出逐 token 一致） |
| 请求级局部性编排 | `auto` 模式试跑候选方案按实测吞吐选最优，不硬套分组 |
| 双流时间线 | 计算流与拷贝流共享带宽，stall 由调度得出而非公式假设 |
| 在线自监督漂移恢复 | 下一层真实激活回灌转移表，域切换后几步内恢复预取召回 |
| 预取可靠性门控 | 按预测名次维护经验命中率，只搬过线候选，砍掉约 79% 浪费 |
| 给定预算自动配参 | `autotune(budget_mib)` 搜作用域/槽位/tau/i4 的最优组合 |
| 统计置信度 | 多 seed 独立回放、bootstrap CI、配对精确检验、Holm 校正 |
| 机制归因 | 双带宽逐项累加 / 留一法消融、交互效应、逐层瓶颈诊断 |
| 跨 token 首层预取 | 修复 L0 盲区：沿用上一 token 首层激活，几乎零额外 I/O |
| 在线元控制器 | 规则先验缩候选 → 一次性校准 → 锁定最优档；8 个档位覆盖预取/门控/跨token/混合精度/预算 |
| CPU 边缘部署 | 35B-A3B 按层稀疏 int4 分片 + pread 复用缓冲 + 热专家槽位，主机内存 ~2.9 GiB |
| CPU 真实前向 | int4 分片真写盘 → 反量化 → SwiGLU matmul → 自回归出 token；fp32 对照、8 seed 分岔、分项计时 |
| 统计复验与相变 | 三组交错计时复验、槽位字节预算 LRU、冷读延迟相变 + oracle 上界、7 配置尺度拟合 |
| 真实小 MoE 验证 | 公开语料真训练 → safetensors 真实权重 → 按 (层,专家) 分片 → KV-cache decode 只加载激活专家 |

## 关键结果（默认 DRAM 配置）

- **26 MiB** 峰值驻留 vs 全量常驻 584 MiB（4.5%），吞吐 **96%**
- 13 个机制级对照中，时间线 stall 比静态热缓存低约 5×，命中率高于静态方案的同分布校准上界
- 专家数 64 → 4096、层数 12 → 96 的规模扫描：全量常驻线性涨到 72 GiB，全局池的**专家槽位部分恒为 2.25 MiB**
- 槽位缓存命中达到 Belady OPT 上界的约 58%；可靠性门控把总冷层 I/O 从信息论下界的约 5.9× 压到约 2.6×
- 域中途切换时冻结预测器召回崩到 0.004，在线自监督恢复到 0.67（前 5 token 即到 0.47）
- 8 个独立 seed：吞吐 95% CI 约 ±2.6 tok/s；与 HOBBIT 式只差 1.4 tok/s（0.3%，效应量「中」），**不能宣称大幅领先**
- 双带宽消融：窄带宽下单独开预取 stall **+66%**，固定预算控制把它拉回并反超；宽带宽下预算与 AIMD 完全空转（Δ=0）
- 逐层诊断定位 L0 为瓶颈；修复后 L0 未命中率 **57% → 36%**（persist 模式），I/O 几乎不涨，但端到端吞吐只提升约 0.3%（L0 仅占 1/12 层）
- 反直觉：复杂跨层转移表召回仅 22%，「沿用上一 token 首层 ids」达 72%——时间自相关才是正确信号；静态热专家常驻（含作弊校准）全面不敌在线方案
- 适用边界：收益依赖负载时间局部性（同域块 1→20 时重叠率 26%→90%），7 档扫描全部改善但幅度有限
- 元控制器在 16 个环境（3 档局部性 × 4 档带宽 + 域切换）上：相对固定默认档平均 **+4.9 tok/s**（13/16 更优，p=0.032），离作弊 oracle 平均遗憾 **1.68%**、最差 5.64%；遗憾主要来自校准期（1.59%）而非规则屏蔽（0.09%）
- **诚实结论**：自动选档相对「离线挑的最佳固定档」平均 −1.71 tok/s、p=0.317，**没有显著优势**。价值在于无需预知环境，不是超过最优调参
- **CPU 边缘（新）**：35.2B 总 / 3.12B 激活，专家全放磁盘（15.82 GiB int4），4K 上下文主机内存仅 **2.89 GiB**（全量 fp16 70.4 GiB 的 22.7 分之一）；真实 pread 搬 3.5 GiB 后进程 RSS 只涨约 12 MiB
- **代价诚实写**：纯 CPU 估算 3~4 tok/s（I/O 瓶颈），且**没有执行 35B GEMM 前向**；预取线程在无真实计算可重叠时零收益；内核 page cache 是另一本账
- **CPU 真实前向（新）**：缩尺模型真的算出 token；关掉量化时与 fp32 参考 **100% 逐 token 一致**（证明无实现 bug）；激活专家**漏读 0、意外读 0**；单 token 只读 16.7% 专家，但 16 token 轨迹去重合覆盖率 94.4%（两个口径不能混）
- **反直觉且已证伪的过度结论**：per-channel 局部误差更小（12.6% vs 18.4%）却在一条轨迹上第 3 token 突然分岔；8 个 seed 配对检验证明分岔时点对种子敏感，**不能凭单轨迹判定量化口径优劣**
- **预取隔离**：层内顺序预取 100% 命中、0 作废，wall 仍变慢约 15% → 上一轮「零收益」细化为「预测器不准」+「即使全命中，重叠窗口仍不够」两层原因；反量化比 GEMM 还贵
- **自我纠错（新）**：上一轮把预取劣势写成具体百分比，那是单次 wall 测量，已作废。三组独立交错复验改报**配对差 + CI + p 值**；p 值随机器负载漂移，能守住的只有「热页下无可测收益」
- **内存闭环（新）**：上一轮真实前向的槽位曾是无限字典、悄悄驻留 51 MiB，已改为按字节预算 LRU；峰值严格 ≤ 预算，小预算命中率塌到 0 且读盘次数翻倍
- **预取相变（新）**：注入可模拟冷读延迟 + 提前整整一层的 oracle 上界，约 **0.2–0.3 ms** 起深度预取转正（8 ms 时改善 35%）；提前一个专家始终无收益 → 决定收益的是**提前量 ≥ 设备延迟**，不是「有没有计算」
- **尺度外推（新）**：7 个缩尺配置真跑拟合，R²≈0.87；外推到 35B 得三种口径分歧 7.6×，只用于说明第 26 章估计偏乐观，不作性能预测
- **真模型验证（新）**：在真实公开的 tinyshakespeare（396,053 字符 / 62 词表）上用 autograd+Adam **真训练**一个 2 层 / 64 维 / 8 专家 tiny MoE，loss **3.63→1.87**；权重以真实 `safetensors` 落盘
- **核心主张第一次用非随机权重验证**：全量常驻 A 与「专家只放磁盘、按真实 router 激活 pread」B 共用同一套 KV-cache decode 前向 → **逐 token 100% 一致、logits 最大误差 0.0、漏读 0、意外读 0**；带字节预算 LRU 后 pread 从 76 降到 40 次，输出仍一致
- **真实 router 交叉检验**：相邻 token 激活重叠仅 **35%**，落在前面合成负载 26%~90% 区间的**最下沿** → 前面所有跨 token 预取结论在真实模型上要再打一折；专家使用 Gini 0.20（负载均衡有效但「用得均匀」≠「相邻用得一样」）
- **诚实边界**：这是本环境自己训练的小模型，不是下载的公开预训练 checkpoint（出网策略拒绝 HF/ModelScope，GitHub raw 可用故语料真实）；torch 缺 CUDA 运行库，训练用 autograd、推理用 numpy；模型极小，RSS 被运行时开销主导，不能外推显存节省
- 52 项回归测试全部通过，含「精确模式逐 token 一致」「过度预取有害」「Belady 上界」「I/O 下界」「带宽敏感性」「配对精确检验」「跨 token 账目闭合」「静态 pin 域漂移」「遗憾分解」「元控制器确定性」「规模解耦 O(1)」

**边界**：全量常驻在纯延迟上仍最优（0 stall）；本框架赢的是显存受限下的帕累托。长上下文时 KV cache 会反超槽位池成为显存主项——框架解决的是权重占用，不是上下文占用。这是可运行原型 + 仿真评测，不是真实 GPU 上的 671B 实测。

## 目录

```
activa_moe/
  config.py      配置 + 带宽/算力解析模型
  store.py       专家分片冷存储（mmap）、int4 副本、分层/全局槽位池、预取暂存
  router.py      可前向 MoE 骨架、路由轨迹、稀疏 top-K 跨层预测器
  engine.py      策略抽象、回放引擎、真实自回归前向、局部性调度器
  baselines.py   13 个机制级对照策略（llama.cpp / HOBBIT / ProMoE / SMoE / OD-MoE 路线）
  timeline.py    双流时间线模拟 + AIMD 预算控制器
  serve.py       batched decode 回放 + 自动编排
  precision.py   量化误差界、端到端一致性、质量—延迟权衡
  adapters.py    HF 张量名映射 + safetensors 风格 manifest + 按名读取
  scaling.py     规模扫描、显存全账、多配置稳健性矩阵
  theory.py      Belady OPT 上界、I/O 信息论下界、实测标定、带宽敏感性
  runtime.py     在线漂移恢复、预取可靠性门控、给定预算自动配参
  stats.py       多 seed 置信度、配对精确检验、双带宽消融、逐层诊断
  crosstoken.py  L0 瓶颈修复：跨 token 预取 / 静态 pin / 负载局部性扫描
  meta.py        在线元控制器：8 档位、规则先验、一次性校准、多环境遗憾分解
  cpu_edge.py    CPU 边缘部署：35B-A3B 分片仓库、真实 I/O/RSS、内存账、报告章节
  cpu_real.py    CPU 真实前向：int4 量化/反量化、自回归、分项计时、多 seed 分岔
  cpu_deep.py    三组计时复验、有界槽位、冷读相变、尺度拟合外推
  real_model.py  真实语料训练 tiny MoE、safetensors 权重、按激活专家分片验证
  bench.py       v1 评测
  bench_v2.py    完整评测（主入口）
  tests.py       52 项回归测试
run_bench.py     命令行入口
```

## 运行

```bash
cd /data/workspace/ActivaMoE
python run_bench.py                              # 完整评测（DRAM 默认）
python run_bench.py --test                       # 只跑回归测试
python run_bench.py --cold-tier ssd --suffix ssd # 第二组硬件配置，产物另存
python run_bench.py --slot-scope global          # 极致低显存档
python run_bench.py --budget 16                  # 给定 16 MiB 显存预算自动配参
python run_bench.py --v1                         # 旧版报告
```

首次运行生成约 600 MiB 专家分片权重（缓存在 `.weights/`，之后复用）。
产出：评测报告、七张图（机制与时间线 / 质量与服务端 / 规模与稳健性 /
理论边界与自适应 / 统计与归因 / L0 瓶颈修复 / 元控制器 / CPU 边缘部署 / CPU 真实前向 / 统计复验与相变 / 真实模型验证）、`model_manifest.json`。

不确定自己的负载适合哪套参数时，直接用元控制器（无需离线调参）：

```python
from activa_moe.meta import MetaAdaptivePolicy
p = MetaAdaptivePolicy(cfg, store, prerouter=pr, window=4, lock=True)
```

它会在前几个窗口试完候选档位后锁定最优，全程不预知未来轨迹；
`exact_only=True` 会屏蔽所有混合精度档位，保证逐 token 精确。

无 GPU、内存吃紧时，用 CPU 边缘档（专家权重落磁盘）：

```python
from activa_moe.cpu_edge import (CPU35BConfig, SparseShardStore,
                                 CPUStreamingRunner, memory_ledger,
                                 collect_cpu_edge)
cfg = CPU35BConfig()                 # 35.2B 总 / 3.12B 激活
print(memory_ledger(cfg, 4096))      # 4K 上下文约 2.89 GiB
d = collect_cpu_edge(cfg)            # 真实 pread / RSS / 内存账 / 吞吐边界
```

注意：本档验证的是**内存与存储层级可行**，吞吐是解析估算，不是实测
token/s；接真实权重只需把 `SparseShardStore.read_into` 的字节流送进
反量化 + GEMM 内核。

想看「真的算出一个 token」那条路径：

```python
from activa_moe.cpu_real import RealCPUConfig, collect_cpu_real
d = collect_cpu_real()
print(d["quality"]["exact|none"]["token_agree"])   # 1.0，证明前向无 bug
print(d["activation_ledger"]["missing"])           # 0，无漏读
```

`exact=True` 关掉量化走 fp32 原权重，其余调度逻辑不变，用来隔离
量化误差；`bifurcation_sweep()` 在多 seed 上量离散 argmax 的分岔时点。

想验证结论稳不稳、预取在什么条件下才有用：

```python
from activa_moe.cpu_deep import (timing_replicates, slot_budget_sweep,
                                 latency_sweep, scaling_fit)
t = timing_replicates(reps=12)        # 交错顺序 + 配对精确检验
s = slot_budget_sweep()               # 槽位按字节预算 LRU
l = latency_sweep()                   # 冷读相变 + oracle 上界
f = scaling_fit()                     # 缩尺拟合，不可当 35B 预测
```

`latency_sweep()` 里的 `oracle` 注入下一层真实 ids，是作弊上界，
用来定位「提前量」这个变量，不可部署。

想看**非随机权重**的验证（真训练、真 checkpoint、真按激活加载）：

```python
from activa_moe.real_model import collect_real_model
d = collect_real_model()          # 复用 real_assets/tiny_moe.safetensors
r = d["rec"]
print(r["all_equal"], r["max_logit_diff"])   # True, 0.0
print(r["missing"], r["unexpected"])         # 0, 0
print(r["router_overlap_mean"])              # 真实 router 的时间局部性
```

`force_train=True` 会从 `tinyshakespeare.txt` 重新训练（约 100 s）。
分片仓库由 checkpoint 在**进程独立的临时目录**自动生成、用完即删，
不进交付包，也不会在两档并行评测时互相覆盖。

## 接入真实模型

只需实现 `read(layer, eid, precision) -> (w1, wg, w2, nbytes)`：

- `adapters.py` 已提供 Qwen3-MoE / Mixtral / DeepSeek-V3 三种张量命名模板的双向解析，
  以及记录 HF 键名 / shape / dtype / 分片文件 / 字节偏移的 manifest；
  `MappedShardStore` 与该接口同签名，已验证按名读取与原始分片逐元素一致。
- `Engine.generate()` 是完整自回归前向循环，`Policy.layer()` 决定每个专家从哪层存储取用。
- 接 CUDA 时把 `DeviceSlotPool` / `GlobalSlotPool` 的张量换成 device tensor、
  `_read` 换成异步 H2D 拷贝即可，调度与统计逻辑不用改。

## 关键可调参数（`config.py` / CLI）

`slots_per_layer` 或 `global_slots`（显存上限）、`slot_scope`（`per_layer` / `global`）、
`prefetch_tau`（预取预算与带宽浪费权衡）、`prefetch_depth`、`cold_tier`
（`dram` / `ssd`）、`bw_pcie_gbs`、`compute_gflops`。

`mixed_precision=False` 即**精确模式**：不做任何近似，输出与全量常驻逐 token 一致。
混合精度、专家替换等近似都是显式可关闭的选项。

想开启第 0 层修复（推荐 `persist`，无需训练、几乎零额外 I/O）：

```python
from activa_moe.crosstoken import CrossTokenActivaPolicy, CrossTokenPreRouter
cross = CrossTokenPreRouter(cfg).fit(train_trace)      # hybrid 模式才需要
policy = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                                cross_router=cross, cross_mode="persist")
```

`crosstoken.locality_sweep()` 可在自己的回放轨迹上量相邻首层重叠率，
判断该方案在你的负载下值不值得开。

## 边界声明

- 可独立运行的框架原型 + 解析式带宽/算力仿真 + 双流调度模拟，**不是**真实 GPU 上的 671B 级实测；
  未直接运行 llama.cpp / KTransformers / vLLM / HOBBIT 等第三方实现。
- 对照是自建的策略基线，按各自公开工作的**核心机制**复现，不是逐行移植；
  额外给了 OD-MoE oracle 预测器上界与静态热缓存同分布校准上界，避免把基线故意做弱。
- 规模扫描用合成路由轨迹（真实 router 分布 + 占位权重），只测策略行为，命中率数字不代表真实模型。
- 报告里的绝对 tok/s 是同口径比较尺度，**不是 GPU 实测**：本机 CPU 路径的真实
  wall-clock 比解析值慢约几十倍；带宽 ≥2.4 GB/s 时策略排序完全一致（τ=1.0），
  低于该值预取策略会翻转。Belady OPT 假设已知完整未来，只是尺子不是方案。
- 可靠性门控是最优阈值随负载变化的在线闭环，默认值是鲁棒区间内的一点。
- 置信区间只覆盖路由分布随机性（8 seed × 32 token 短轨迹），不覆盖硬件差异或真实模型系统误差；消融的边际贡献是条件效应，机制间存在交互，不能线性相加。
- 跨 token 首层预取依赖路由的时间自相关，真实模型强度未知；上线前应在自己的回放轨迹上量相邻首层重叠率。端到端吞吐提升仅零点几个百分点，不是大幅提速。
- 第 29 章的 tiny MoE 是**本环境自己训练**的，不是公开预训练 checkpoint；模型很小（2 层 / 64 维 / 8 专家），RSS 被 numpy/autograd 运行时开销主导，不能外推大模型的显存节省；训练 soft routing 与推理 top-k 不完全一致；分片是本机热文件。生成文本只作可用性展示。
- 第 28 章的三组计时是本机 wall 实测，p 值随机器负载漂移；设备延迟由 `sleep` 模拟而非真实 NVMe；oracle 预取注入真实 ids 属作弊上界；尺度外推跨 4 个数量级且含固定 Python 开销，只说明第 26 章估计偏乐观，不能当性能预测。
- CPU 真实前向是**缩尺模型**（6 层 / 256 维 / 12 专家），不是 35B 全尺寸 GEMM；attn 单层线性简化、权重随机、磁盘为本机热临时文件。分项 wall 单次测量、本机波动约 ±5 ms，百分比只作方向参考。多 seed 分岔只覆盖该缩尺配置。
- CPU 边缘档没有执行 35B GEMM 前向；稀疏零页与真实 NVMe 行为不同，进程 RSS 低不代表内核 page cache 低；按层分片是本机单文件 1 GiB 上限逼出来的。纯 CPU 个位数 tok/s 是「能跑」不是「好用」。
- 元控制器的奖励来自解析式时间线 wall-clock，不是真实 GPU 耗时；16 个环境都是合成轨迹 + 假设带宽。离线 oracle 用完整评测轨迹作弊，元控制器相对「离线挑的最佳固定档」无显著优势（p=0.317），校准期代价在中短轨迹上尤其明显。
- 权重随机初始化，用于验证系统行为而非模型质量。

完整数据与结论见 `ActivaMoE_评测报告.md`。

---

## 许可

本仓库采用 **MITNC-1.0**（MIT + NO CLAUDE License，`LicenseRef-MITNC-1.0`），许可全文见 [`LICENSE`](LICENSE)。源码可用、**非 OSI 开源**；第 2 节对特定主体设排除条款，任何再分发或衍生作品须保留版权声明与该条款。第三方组件与上游权重各自保留原许可（见仓库内 `NOTICE` 或上游声明）。

> 状态口径以本仓库 `README.md`、`CHANGELOG.md`（如有）与实际代码为准；历史评估报告中的结论按各自勘误说明使用。
