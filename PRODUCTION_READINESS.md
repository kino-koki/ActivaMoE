# 生产就绪状态与差距清单

> **结论先行：本仓库尚未达到「真正的生产引擎级别」，且在当前环境
> （无 GPU、无真实大模型权重、无真实流量）无法达成。** 本文把可判定
> 的差距固化下来，避免用「能用 / 全绿 CI」冒充「生产级」。
>
> 对照口径来自业界主流推理栈（vLLM / SGLang / TGI）的公开生产实践：
> PagedAttention 类 KV 内存管理、连续批处理、分块 prefill、前缀缓存、
> 张量/专家并行、量化内核、Prometheus 指标、探针分离、TTFT/TPOT SLO、
> 真实流量压测与模型-硬件矩阵回归。[vLLM 文档](https://docs.vllm.com.cn/) ·
> [vLLM 生产部署指南](https://www.aprilzz.com/tutorials/vllm-production-deployment-guide) ·
> [vLLM 生产质量流程](https://vllm.com.cn/blog/2026-07-16-keeping-vllm-production-quality)

## 1. 已经做到（服务化 / 运维面）

这些是真实可复现的，由 `tests/` 424 项标准回归、48 项 HTTP E2E、
24 项池自检、三后端 verify 与 wheel 脱树安装守护，CI 三作业全绿。

| 维度 | 现状 |
|---|---|
| 接口契约 | OpenAI 风格 completions/chat、严格参数校验、统一 JSON 错误 + CORS、HEAD/未知方法契约 |
| 生成正确性 | 三后端逐 token 一致、不同 seed 独立 rng、停止条件（EOS / stop / SSE tail）、会话 KV 等价性 |
| 批处理 | 显式 `batch_generate`、严格路径、批量 SSE、透明自动攒批、迭代级连续批处理、池 split |
| 韧性 | 请求体大小/超时/短读防护、限流、并发上限、常量时间鉴权、SSE 断连取消（含池侧上游连接闭环）、SIGTERM 排空、池 worker 崩溃自动拉起与绑定解绑、响应性就绪判据与并发短超时探活、会话流式续期/活跃计数与取消后状态一致性、可信代理客户端身份与防伪造限流（含重复 XFF/凭证头歧义）、内部探活与业务指标隔离、LRU 限流与容量防御、请求体边界与 CL/TE、CL/CL、TE/TE 请求走私防护、Content-Type 媒体类型契约（415）、Expect 100 预检与 health 双形态契约、解析失败/HTTP/0.9 响应契约、Prometheus 告警闭环与反代流式头、取消/失败请求与延迟 SLI 隔离及 SSE 失败可观测性、批量流式 strict 路径逐 token 事件、池聚合降级显式标记与可告警 counter、池上游断连响应边界与探活连接确定性关闭、Expect 100 中间响应与最终状态行判定、Expect 预检覆盖 body 大小与媒体类型、HEAD/OPTIONS 纳入限流鉴权与排空闸门、标准库错误路径的限流兜底、池准入闸门收敛为唯一实现、准入顺序一致与 Expect 预检限流闭环、JSON 非有限数值与整数字段契约、畸形请求访问日志完整性与排空期入口矩阵一致性、连接空闲超时与 slowloris 防护、调度器超时放弃任务清理、粘性绑定回收；engine 侧仍无显存驱动的抢占/准入 |
| 可观测 | `/metrics`（Prometheus 0.0.4 文本）、`/v1/metrics`（JSON）、在途请求数/峰值（按请求粒度，空闲 keep-alive 不虚占）、延迟分位、错误率、取消数、worker 重启数/响应数、token 计数、生成请求延迟分位与同窗口 _sum/_count（不含探活/抓取）、结构化 JSON 访问日志 + `X-Request-Id` 全链路透传（池模式含 worker）、错误体带 `request_id`、`429` 带 `Retry-After` |
| 探针 | `/live` 与 `/ready` 分离；池模式下 worker 全挂时 `/ready` 返回 503、`/v1/health` 报 `degraded`、`activamoe_ready=0`，不再出现「health 200 但全部 502」的僵尸服务 |
| 部署 | 非 root 镜像、固定 tag、凭据走 `ACTIVAMOE_API_KEY`（不进命令行）、Docker healthcheck、K8s 探针/NetworkPolicy 示例、日志轮转、优雅停机 |

**这些属于「把服务做稳」，不等于「把引擎做强」。** 生产故障的大头确实来自
接入层与运维面，但引擎侧的能力缺口无法靠运维补上。

## 2. 未达成的硬门槛（引擎侧）

以下每一条都需要外部资源，本仓库**没有**、也**不能假装已验证**：

1. **真实大模型权重**。`research/GPU_MIGRATION.md` 明确：`weights_directly_usable`
   仍是 `False`，`real_large_model_loaded`、`gpu_tested` 均为 `false`；
   现有链路权重全是合成 BF16 / 位级模拟，默认推理路径未改。
2. **GPU 实测与内核**。没有 CUDA/HIP/ROCm 后端、没有 FlashAttention 类
   attention 内核、没有 CUTLASS/Triton 级 GEMM/MoE 内核、没有 CUDA Graph。
   E1–E9 九个实验**全部尚未执行**，文档里的数字都是「要测什么」而非结果。
3. **KV 内存管理**。没有 PagedAttention 式分页 KV / block table，会话 KV
   是进程内 Python list；没有前缀缓存、没有分块 prefill、没有 preemption
   与抢占恢复。连续批处理只是迭代级原型，没有显存预算驱动的调度。
4. **并行与分布式**。没有张量/流水/专家并行、没有 all-to-all、没有多节点；
   `--workers` 是本机多进程绕 GIL，不是模型并行。
5. **量化生产路径**。int8/int4 打包与 C int8 内核存在，但 `quantize` 自己
   声明不是 GPTQ/AWQ；quality 报告如实给出有损误差与分岔点；
   没有 FP8、没有 KV cache 量化、没有 Tensor Core 级 INT4 指令路径。
6. **SLO 与容量模型**。没有 TTFT / TPOT / 排队时间 / 抢占率的实测分位，
   没有按模型-硬件组合的夜间性能矩阵，没有真实流量形态的压测
   （`benchmark_serving` 等价物）。现有吞吐数字都是 tiny MoE 的 CPU 估算，
   文档已声明**不得外推到真实模型/GPU**。
7. **多租户与网关**。没有按租户配额、优先级、灰度/版本路由、模型目录控制面、
   扩缩容信号（队列深度驱动）与灾备演练。`/metrics` 免鉴权，靠
   `NetworkPolicy` 隔离；这属于接入层职责，仓库只给了示例。

## 3. 验收标准（什么才算「生产引擎级」）

按业界共识，至少同时满足：

- **正确性**：真实权重端到端输出与权威基线逐 token / 质量评测对齐；
  夜间模型-硬件矩阵跑性能 + 准确率 + 函数调用评估，回归可定位到单次运行。
- **性能**：给出真实模型/GPU 上 TTFT P95/P99、TPOT P95、吞吐、排队时间
  与显存峰值的压测报告，并声明 SLO（例如可用性 99.9%、TTFT P99 ≤ 3s、
  TPOT P95 ≤ 60ms），阈值经真实流量校准。
- **韧性**：显存水位驱动的准入/抢占与 KV 块回收（**仍缺**）、客户端
  断连取消后端生成与优雅排空（服务层已做到）、worker 崩溃自动恢复与
  绑定解绑、响应性摘流量与快速失败（池层已做到）、故障域隔离、明确的降级策略与演练记录。
- **运维**：Prometheus 指标 + 告警、探针分离、凭据与制品不可变版本、
  队列深度驱动的扩缩容、结构化日志与 request id 全链路。
- **发布**：固定镜像 digest / 模型 revision / tokenizer revision 的不可变
  快照、灰度与回滚路径。

第 4 项（运维）本轮已补齐基线；第 1/2/3/5 项完全依赖 E1–E9 与硬件。

## 4. 可执行路径

1. 准备：可用 GPU（含驱动/CUDA 兼容矩阵）、目标 MoE 的真实权重与
   tokenizer、同机同口径基线系统。
2. 按 `research/GPU_MIGRATION.md` 依次做 E1–E6（PCIe 隐藏比例、槽池重映射、
   真实 router 缺失率、量化位宽门槛、NVMe IOPS 传递系数、有损质量稳定性），
   每轮把 `claim_ledger.md` 的结论按实测改写，**保留证伪记录**。
3. E7 做同机同口径 tok/s 对比，E8 做多卡 EP/TP 组合，E9 做长会话显存全账。
4. 把默认推理路径切到真实权重 + GPU 内核，移除 `0.1α` 免责声明之前，
   先完成模型-硬件矩阵、真实流量压测与 SLO 校准。
5. 只有 E1–E9 全部完成并复核、且上述验收标准逐项有证据，才能把定性从
   「CPU-only 研究原型」改成「生产引擎」。

**在此之前，任何「已达生产级」的说法都不成立。** 本仓库的价值在于：
把服务化契约、可观测性、韧性与诚实的证据链做扎实，为后续真实权重/GPU
工作提供一个不会被数字误导的基线。
