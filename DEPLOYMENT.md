# ActivaMoE 现在能用吗：能，以及怎么用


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


前面 31 章是**评测主线**（机制、仿真、统计、真训练小 MoE 验证）。
这一份是**产品交付**：一个能装、能起服务、能通过 HTTP 真正生成文本的
推理引擎。两者是同一个仓库里的两条线，不要混。

> **研究方向（0.1α 新增）**：已完成一份多源深度研究与借鉴落地，
> 见 [research/借鉴引入.md](research/借鉴引入.md) 与
> [research/相似方向深度研究与借鉴.md](research/相似方向深度研究与借鉴.md)。
> 含真实 trace 账本、六种缓存策略 A/B（结论：本负载下收益有限）、
> 跨请求去重账本，以及明确的未做项与「必须等 GPU」清单。

## 一句话

`activamoe` 已经是可安装的 Python 包：把真实 safetensors 权重转成
按 `(层,专家)` 分片的目录，然后起 HTTP 服务；请求进去，文本出来。
**运行时只依赖 numpy**，不需要 torch / autograd / safetensors / web 框架。

## 装

```bash
cd ActivaMoE
python -m pip install -e .                 # 开发
# 或标准 wheel（已构建好，见 dist/）
python -m pip install --no-deps dist/activamoe-0.1a0-py3-none-any.whl
activamoe --help
```

wheel 已实测：装到干净目录 `/tmp/amoe_clean` 后，**脱离源码目录**
`import activamoe` 与 `python -m activamoe.cli generate` 都成功。
（沙盒里 setuptools 的 `copystat` 被拒，所以 wheel 由
`python -m activamoe.build_wheel` 按 PEP 427 直接生成，
产物是标准 `py3-none-any`，普通环境用 `pip wheel .` 也一样能建。）

## 五条命令

```bash
# 1. 真实权重 -> 可部署目录（自带 tinyshakespeare 真训练产物）
activamoe convert --checkpoint real_assets/tiny_moe.safetensors \
                  --config real_assets/config.json \
                  --corpus tinyshakespeare.txt --out ./served_model

# 2. 16 个分片 SHA256 + 三后端输出一致性校验
activamoe verify --model ./served_model

# 3. 本地生成
activamoe generate --model ./served_model --prompt "ROMEO: " -n 16 --stats

# 4. 起 HTTP 服务
activamoe serve --model ./served_model --port 8080 --backend mmap --budget 1

# 5. 真起服务、真发网络请求的端到端自检
activamoe selftest --model ./served_model --backend mmap
```

HTTP 接口：`GET /v1/health`、`GET /v1/models`、`GET /v1/stats`、
`POST /v1/generate`、`POST /v1/completions`（OpenAI 风格别名），
`stream: true` 返回 SSE。完整示例见 `QUICKSTART.md`。

## 实测证据（不是"理论上可以"）

**端到端 `activamoe selftest`：三种后端各 15/15 通过。**
它真的用子进程起服务、用 HTTP 发请求：

- 健康检查 / 模型列表
- 非流式生成，结果与本地引擎**逐 token 一致**（16 token）
- SSE 流式收到 8 个逐 token 事件，与非流式前缀一致，末尾有统计与 `[DONE]`
- **并发 8 请求全部成功**，且与本地串行结果逐项一致
- 超长 prompt 走滑动窗口不崩；错误输入 400、未知路径 404
- 累计统计随请求增长；SIGTERM 优雅退出（exit 0）

样例输出：`'the sir, the sir'`（三种后端完全相同）。

**放大权重的真实 RSS 探针**（`python -m activamoe.memory_probe`，
4 层 / 16 专家 / d=128 / ff=512，逻辑分片 32.25 MiB，独立子进程测
`/proc/self/statm`）：

| 后端 | RSS 增量 | 相对 resident |
|---|---:|---:|
| `resident` | 35.24 MiB | — |
| `sharded` | **2.83 MiB** | 省 32.41 MiB |
| `mmap` | 22.92 MiB | 省 12.32 MiB |

三后端输出仍一致。`mmap` 省得少是有原因的：文件页计入进程 RSS，
这次短轨迹激活了 64 个专家里的 38 个，多数页都被调进来了。
**`sharded` 最省进程堆但 I/O 最大（39 MB），`mmap` 是折中**——
这是工程权衡，不是"某个后端全面赢"。探针权重是随机合成的，
只验证内存结构；模型正确性由 `verify` 与真训练权重负责。

## 三种后端

| backend | 专家权重在哪 | 适用 |
|---|---|---|
| `mmap` | 磁盘只读映射，内核按需调页（默认推荐） | 部署，进程堆无专家副本 |
| `sharded` | 磁盘，按真实 router 激活 `pread` | 统计/对照，读盘账最清晰 |
| `resident` | 全部常驻内存 | 对照、模型很小时 |

三者共用**同一个** `_forward_step`，唯一差别是 `provider(l,e)` 的来源，
所以输出一致由构造保证，并由 `verify` 实测。

并发安全性：每请求独立 KV cache、独立读盘缓冲、独立统计差值；
共享的只有线程安全的专家槽位。

## 边界（必须读）

- **纯 CPU / numpy，没有 GPU 内核、量化内核、连续批处理、CUDA。**
  这是能真跑、能起服务的引擎，不是高吞吐生产推理栈。
  接 35B-A3B 需要真实 FFN 内核与冷存储调优，目前做不到。
- 自带模型是在 tinyshakespeare 上真训练的**字符级 tiny MoE**
  （2 层 / 64 维 / 8 专家），用来验证链路，生成文本没有语言质量。
  要跑自己的模型，checkpoint 需符合
  `L{层}.E{专家}.W1/b1/W2/b2` + `L{层}.Wq/Wk/Wv/Wo/router/ln1.g/ln2.g`
  这套张量 schema。
- 上下文受 `max_position_embeddings` 限制，超出按滑动窗口丢最早 KV。
- HTTP 服务**无鉴权、无 TLS、无限流**，生产请放网关后面。
- `mmap` 的"省内存"是**进程堆**层面，整机页缓存由内核管理，不等于 0。
- 训练用 soft routing、推理用 top-k，两者不完全一致（tiny 实验的简化）。

## 和评测报告的关系

`ActivaMoE_评测报告.md`（31 章）负责回答"这个机制成不成立、
离理论上界多远、什么时候失效"；本文件负责回答"能不能装、
能不能起服务、能不能通过 HTTP 拿到文本"。前者是证据，后者是工具。

---

# 第二轮：从「能起服务」到「能长期用」

上一节交付的是能装、能起服务、能拿到文本的最小引擎。这一轮补的是
真实服务必须有的东西，同时把**新测出来的负面结果**放在最前面。

## 新增能力

| 能力 | 接口 / 参数 | 实测 |
|---|---|---|
| 有状态会话（KV 跨请求复用） | `/v1/sessions` CRUD、`session_id` | 两轮生成与「拼接历史一次性生成」**逐 token 等价** |
| 完整采样器 | `temperature` / `top_k` / `top_p` / `repetition_penalty` / `seed` | 同 seed 可复现；`top_k=1` 等价 greedy；惩罚项改变输出 |
| OpenAI chat 兼容 | `POST /v1/chat/completions` | 返回 `choices[0].message.content` |
| 延迟分位与 token 计数 | `GET /v1/metrics` | p50/p95/p99、错误率、`total_tokens` |
| Bearer 鉴权 | `--api-key` | 无 key 401、有 key 200、`/v1/health` 免检 |
| 每 IP 限流 | `--rate-limit N` | 超额 429，health 不消耗额度 |
| 并发上限 | `--max-concurrency N` | 超限 429，信号量保护 |
| 压测工具 | `activamoe bench` | 真起服务、线程池并发、出延迟分布 |
| 容器配方 | `Dockerfile` / `docker-compose.yml` | 非 root、只读、HEALTHCHECK、512 MB 限额 |

端到端 `activamoe selftest` 从 15 项扩到 **32 项**，三种后端
`mmap` / `sharded` / `resident` 各 **32/32 通过**；
`python -m activamoe.test_product` **19/19 通过**（含脱离源码目录
安装 wheel 后 import）。主框架 52 项回归仍全过。

## 负面结果一：并发不带来吞吐扩展

`activamoe bench` 真起服务、真发 HTTP，60 请求 / 并发 12：

| 后端 | 成功 | tok/s | p50 | p95 |
|---|---|---:|---:|---:|
| `mmap` | 60/60 | 701 | 131 ms | 184 ms |
| `sharded` | 60/60 | 642 | — | 181 ms |

**这些绝对数字是字符级 tiny MoE（8 token/请求、本机 CPU）的实测，
不能外推到任何真实模型。** 更有意义的是并发扩展性扫描
（24 请求各档、mmap）：

| 并发 | tok/s | 相对并发 1 | p95 |
|---:|---:|---:|---:|
| 1 | 842 | 1.00× | 11 ms |
| 2 | 561 | **0.67×** | 33 ms |
| 4 | 627 | 0.75× | 58 ms |
| 8 | 654 | 0.78× | 110 ms |
| 16 | 729 | 0.87× | 214 ms |

**全部低于 1×**：加并发不会更快，反而更慢；错误率始终 0，但 p95
随并发近似线性恶化。原因是 GIL + numpy/BLAS 线程争抢，纯 CPU 下
多个请求在抢同一份算力。所以「服务能并发且结果正确」与
「吞吐能扩展」是两件事——**这一版只做到了前者**。要真正扩展，
需要多进程 worker（每进程独占 BLAS 线程）或 GPU 内核，都没做。

## 负面结果二：会话等价性只在窗口内成立

会话两轮与拼接一次性逐 token 一致，是**累计位置 <
`max_position_embeddings`（本模型 24）时**才成立的性质。
实测把会话推到 pos=83 后：

- KV 每层严格有界在 24 条，不泄漏；`recent` 也截到 4096；
  服务进程内 IP 限流桶与延迟列表同样有界。
- 响应带 `window_truncated: true` 与 `kv_entries`，调用方知道已超窗。
- 会话**仍可继续生成、不崩**，但输出与「把历史拼起来重新生成」
  不再一致——因为本模型用绝对位置表，超窗后 `pos % W` 循环复用，
  而一次性路径把 prompt 截断后从 `j=0` 重新编号。

这是 tiny 模型位置编码的固有限制，不是实现 bug；换成 RoPE /
相对位置的真实模型不会有这个差异。**别把会话等价性当成无限上下文
的证明**。

## 长期服务修掉的两处泄漏

- `recent`（repetition penalty 历史）原本随会话无限增长 → 截到 4096。
- 限流 IP 桶原本只增不减 → 定期清理过期条目并设 4096 上限。
- 延迟列表原本无限增长 → 保留最近 4000 条。

三者都是"跑一晚上会慢慢涨"的类型，不是当场可见的故障，所以单列出来。

## 容器：给了配方，没实构建

`Dockerfile`（python:3.11-slim、只装 numpy + wheel、非 root、
只读根文件系统、HEALTHCHECK 打 `/v1/health`）和
`docker-compose.yml`（端口、512 MB 限额、`EXTRA_ARGS` 预留鉴权/限流）
都写好了。**沙盒里没有 docker / podman，所以没有实际 build 过镜像**，
命令是：

```bash
docker build -t activamoe:0.1a0 .
docker run --rm -p 8080:8080 -e EXTRA_ARGS="--api-key sk-xxx --rate-limit 120" activamoe:0.1a0
```

未实构建这一点必须写清楚，不能当成已验证的部署路径。

## 这轮之后，"能用"的准确含义

- ✅ 装得上、起得来、HTTP 能拿文本、能流式、能多轮会话、能限流鉴权、
  能看指标、能压测、三种后端输出一致。
- ❌ 仍然**纯 CPU / numpy，无 GPU、无量化内核、无连续批处理**；
  并发吞吐不扩展；模型是字符级 tiny MoE；会话超窗后与重算不等价；
  容器镜像没实构建。

所以它现在是一个**功能完整、边界清楚的轻量推理服务**，
适合验证链路、小模型 CPU 部署、当参考实现；
不是能扛线上流量的高吞吐推理栈。

---

# 第三轮：把「并发不扩展」这个上轮结论真的修掉

上一轮写下的最刺眼负面结果是：**单进程加并发不带来吞吐扩展**
（GIL + BLAS 线程争抢，并发 2/4/8/16 相对串行只有 0.67~0.87×）。
这一轮没有绕过它，而是正面解决：用**多进程 worker 池**绕开 GIL。

## 做法

```bash
activamoe serve --model ./served_model --workers 2 --port 8080
activamoe selftest-pool --model ./served_model --workers 2
activamoe bench --model ./served_model --workers 3 --requests 60 --concurrency 12
```

- master 只做路由与转发，不做前向；N 个 worker 各是完整
  `ActivaMoE` 实例，绑定 127.0.0.1 独立端口。
- 启动 worker 前设 `OPENBLAS_NUM_THREADS=1` 等（子进程全新解释器，
  一定在 import numpy 前生效），每进程独占一份算力。
- 无状态请求**轮询**；有状态会话按 `sid_owner` **粘性路由**——
  KV 在 worker 进程内，随机分发会让第二轮 404，所以必须绑定。
- SSE 按行透传，不缓冲；master 自带鉴权/限流/并发上限/延迟指标，
  worker 不暴露公网。
- `pick()` 会跳过已退出的 worker；全部退出返回 502。
- SIGTERM 时 master 停 accept 后逐个 terminate worker，
  自检确认**没有残留子进程**。

## 实测：真的扩展了，但别把单次当好数字

三次独立重复（`scaling_repeat.json`，24 请求/档、mmap、8 token/请求）：

| 配置 | 三次 tok/s | 中位数 | 相对单进程串行 |
|---|---|---:|---:|
| 1 worker, 并发 1 | 902 / 911 / 915 | **911** | 1.00× |
| 1 worker, 并发 4 | 553 / 702 / 803 | **702** | 0.77× |
| 2 worker, 并发 4 | 1389 / 1394 / 1584 | **1394** | **1.53×** |
| 3 worker, 并发 8 | 1509 / 1604 / 2058 | **1604** | **1.76×** |
| 3 worker, 并发 12 | 1297 / 1777 / 1779 | **1777** | **1.95×** |

单次扫描（`scaling_result.json`）曾跑出 3 worker / 并发 12 =
1823 tok/s（2.34×），**但三次重复波动到 1297~2058，不能当稳定值**。
本机 cgroup 是 2 核 quota，所以上限本来就约 2×，1.5~2.0× 是合理的；
超过 2× 属短时突发，不要依赖。

另一个更有意义的对照：相对「单进程硬加并发」（702），
2 worker 是 1394，约 **1.99×**。也就是说上轮那句
「别指望多并发提升吞吐」现在要改成：**单进程里别指望，
多进程里可以，但上限受 CPU 核数约束**。

代理本身有开销：单次观察 2 worker / 并发 1 是 733 tok/s，
单进程 / 并发 1 是 780 tok/s（约 6%），这一项没做重复，
不作为定论。

## 代价：内存近线性增长，不是免费

放大权重（4 层 / 16 专家 / 32 MiB 分片）实测 `pool_memory_big.json`：

| 后端 | 1→2 worker | 3 worker 合计 | 每 worker |
|---|---|---:|---:|
| `mmap` | 82.6 MiB | **123.7 MiB** | 41.2 MiB |
| `resident` | 107.4 MiB | **161.1 MiB** | 53.7 MiB |

`mmap` 下专家物理页由内核共享，但每个 worker 仍要付一份稠密权重
+ numpy 运行时 + 各自 RSS 里已调入的页；`resident` 则把 32 MiB
专家权重每进程全量复制一份，3 worker 比 mmap 多 37 MiB。
**所以多进程是拿内存换吞吐**：worker 数不要超过 CPU 核数，
大模型上优先 `mmap` / `sharded`，别用 `resident` 开池。

tiny 自带模型下三后端每 worker 都约 20 MiB（`pool_memory.json`），
差异被运行时开销淹没，那个数字不能用来判断后端优劣。

## 自检抓到的一个真 bug

`selftest-pool` 的限流检查第一次 **FAIL**（`codes=[200,200,200]`）。
查下去是 master 的 `gate()` 里写了「开了 api_key 就 return None」，
把限流整段跳过了——鉴权本来就在 handler 里读 header 做，
这个 early return 是多余的。修掉后 `codes=[200,429,429]`。
单进程版没这个问题（它是顺序执行两个判断）。
**这类"看着该生效、实际静默跳过"的故障，只有真发请求才抓得到。**

池自检 `activamoe selftest-pool` 共 17 项，覆盖：池健康 / BLAS 绑核 /
确实起了 N 个独立进程 / 非流式与本地引擎一致 / SSE 透传 /
会话粘性两轮与拼接一次性逐 token 等价 / 会话归属标注 / 未知 sid 404 /
并发 8 请求 / 聚合指标含 per_worker / 鉴权 / 限流 /
master 与 worker 级联退出无残留。

实测通过组合：
- 2 worker mmap **17/17**
- 3 worker mmap **17/17**
- 2 worker sharded **17/17**
- 单进程旧路径 **32/32**（没有回归）
- 产品自检 19/19、主框架 52/52 回归仍全过

## 新边界（都要读）

- **会话绑定表在 master 进程内存里**，master 或 worker 重启即丢，
  不是分布式会话；多机部署需要外部路由/共享状态，没做。
- 多进程**内存近线性增长**，worker 数受 CPU 核数与内存双重约束；
  本机 2 核 quota，开 3 个以上只会更慢更占内存。
- 代理多一跳；SSE 按行透传不缓冲，但延迟有一层转发开销。
- 压测绝对 tok/s 是**字符级 tiny MoE / 8 token 每请求 / 本机 CPU**，
  不能外推到任何真实模型。
- 仍是**纯 CPU / numpy，无 GPU、无量化内核、无连续批处理**；
  容器镜像依然没有实际 build（沙盒无 docker/podman）。

## 三轮之后，"能用"的准确含义

| | 状态 |
|---|---|
| 装得上、起得来、HTTP 拿文本、SSE 流式 | ✅ |
| 多轮会话、采样、chat 兼容、鉴权限流、指标 | ✅ |
| 单进程并发吞吐扩展 | ❌（GIL，固有限制） |
| **多进程并发吞吐扩展** | ✅ 1.5~2.0×，受 CPU 核数约束 |
| GPU 内核 / 量化 / 连续批处理 / 分布式会话 | ❌ 没做 |
| 容器镜像实构建 / 真实大模型权重 | ❌ 没做 |

现在它是一个**功能完整、能靠多进程吃到多核、边界写清楚的
轻量 CPU 推理服务**。仍然不是扛线上流量的生产推理栈。

---

# 第四轮：把「内存占用极低」从仿真变成产品里的真实开关

前三轮产品运行时存的是 **fp32 专家分片**。评测主线里做过 int4 量化，
但那是缩尺原型，没进可安装引擎。这一轮把量化做进产品路径，
直接对上最初那条诉求：磁盘与驻留字节要真的降下来。

## 新增

```bash
activamoe quantize --model ./served_model --out ./model_int4 \
                   --dtype int4 --axis tensor \
                   --report quant_int4.json --quality --seeds 12
activamoe verify   --model ./model_int4          # 自动识别格式
activamoe quality  --fp32 ./served_model --quant ./model_int4 --seeds 12
activamoe serve    --model ./model_int4 --backend mmap --budget 1
```

V2 分片（`AMQ2`）：W1/W2 压成 int8 或 int4（两 nibble/字节），
支持 per-tensor / per-channel scale；b1/b2 与 scale 保持 fp32。
运行时按 magic 分派——`AMOE` 走 fp32 老路径、`AMQ2` 走反量化路径，
**上层前向一行没改**，fp32 目录零回归。反量化结果在 mmap/sharded
下进同一套字节预算 LRU，避免每 token 重做一遍。
`health` 与生成 `stats` 都带 `quant_dtype` / `quant_axis`。

## 收益：字节是结构性的，内存要分后端看

tiny 自带模型：分片 68 → 20 / 12 KiB，目录 1.062 → 0.312 / 0.188 MiB。

放大权重（4 层 / 16 专家 / d128 / ff512，随机合成，**只量结构**）
`quant_memory.json`：

| 指标 | fp32 | int8 | int4 |
|---|---:|---:|---:|
| 磁盘分片 | 32.25 MiB | 8.25 MiB | **4.25 MiB** |
| `sharded` RSS 增量 | 15.15 MiB | 13.85 MiB | **2.77 MiB** |
| `mmap` RSS 增量 | 23.30 MiB | 19.15 MiB | **6.67 MiB** |
| `resident` RSS 增量 | 35.64 MiB | 35.41 MiB | **35.34 MiB** |

**`resident` 几乎不省**——它在加载时反量化一次、常驻 fp32，
省的是磁盘不是进程内存。想要低驻留必须用 `sharded` / `mmap`
（且预算别开太大）。三后端输出在量化目录下仍彼此一致。

## 代价：有损，而且不承诺逐 token 一致

`quality` 用 12 个 seed、24 token 自回归实测：

| 格式 | 单专家输出 cos | greedy 首次分岔 | 采样一致率 | 分岔 seed |
|---|---:|---:|---:|---:|
| int8 / tensor | 0.99996 | 无 | 0.934 | 2/12 |
| int8 / channel | 0.99998 | 无 | 0.948 | 2/12 |
| int4 / tensor | 0.98751 | 第 23 步 | 0.448 | 12/12 |
| int4 / channel | 0.99438 | 第 21 步 | 0.549 | 11/12 |

int8 近似无损但**也不是 100%**。int4 明显有损：分岔后偶然回轨会让
「平均一致率」虚高（有 8 个 seed 出现回轨），所以分岔点分布比一致率可信。
**量化目录不能当成 fp32 的等价替代**，要精确就用 `--dtype int8`
或干脆留在 fp32 目录。

## 反直觉现象没复现，且不显著

评测主线里曾观察到「per-channel 权重误差更小，却在单轨迹第 3 步
突然崩掉」。这轮在产品路径上**没有复现**：per-channel 误差确实更小
（0.106 vs 0.162）、一致率更高（0.549 vs 0.448），但 greedy 分岔
更早（21 vs 23），方向互相矛盾。

对 12 个 seed 做配对：per-channel 更好 6 次、更差 6 次，
精确符号检验 **p=1.0000**，配对符号置换检验 **p=0.5532**。
**不显著，不能判定口径优劣**。两套量化方案不同（这里 b1/b2 不量化、
nibble 偏移编码、模型与词表也不同），所以这既不是推翻旧结论，
也不能外推——只说明**别凭一条轨迹下判断**。

## 延迟：单次「量化更快」是噪声

第一次单样本测到 fp32 55 ms、int8 27 ms、int4 32 ms，看着像量化
提速一倍。改成 15 次**交错随机顺序**重复、配对比较后：

- int4 − fp32 中位数 **+1.32 ms**，95% 区间 **[-12.1, 9.54]** 跨 0，
  15 次里 int4 只有 7 次更快 → **端到端延迟无可测改善**。
- 读盘字节降 5.7× 是真的，但反量化把省下的 I/O 吃回去了
  （一次 24 token 生成反量化约 108 次、6~9 ms）。
- HTTP 并发压测三次重复中位数（tok/s，32 请求/并发 8）：
  单进程 fp32 456 / int8 509 / int4 503；2 worker 池 877 / 933 / 977。
  波动区间重叠，**不当定论**。

结论：**量化省的是磁盘与驻留字节，不是算力也不是延迟**。
因为反量化回 fp32 后才做 GEMM，没有量化 GEMM 内核。

## 组合验证（没有回归）

- 量化目录 `int4/tensor` 三后端各 **32/32** 端到端通过
- `int8/channel` 单进程 **32/32**
- `int4/tensor` 2 worker 池 **17/17**（会话粘性、SSE 透传、级联退出）
- fp32 原目录回归 **32/32**；产品自检 **30/30**；主框架 **52/52**
- 从量化目录起服务，`health` 正确声明 `quant_dtype=int4`，
  生成结果与本地量化引擎逐 token 一致

## 新边界

- 量化**有损**；`b1/b2` 与 `scale` 仍 fp32；`resident` 省不了内存。
- 没有量化 GEMM 内核，反量化后仍走 fp32 matmul，**省存储不省算力**。
- 依然纯 CPU / numpy、无 GPU、无连续批处理；
  容器镜像仍未实构建；真实大尺寸 MoE 权重仍未接入。
- 压测与 RSS 数字来自 tiny / 随机合成权重，**不能外推 35B 实测**。

## 四轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核（1.5~2.0×） | ✅ |
| **int8/int4 量化，磁盘与驻留字节真降** | ✅ 有损，分后端 |
| 与 fp32 逐 token 等价 | ❌ 量化做不到 |
| GPU 内核 / 量化 GEMM / 连续批处理 / 分布式会话 | ❌ |
| 容器实构建 / 真实大模型权重 | ❌ |

现在它是**功能完整、能靠多进程吃多核、能用 int4 把专家驻留压到
极低、边界写清楚的轻量 CPU 推理服务**。仍不是生产级高吞吐推理栈。

---

# 第五轮：修掉「量化后 resident 仍不省内存」

第四轮自己写下的短板很明确：**`resident` 在加载时反量化一次、
常驻 fp32，省的是磁盘不是进程内存**（放大权重 35.38 MiB，
和 fp32 目录的 35.64 MiB 几乎一样）。这一轮把它修掉。

## 做法：打包权重常驻，用时临时展开

`PackedWeight` 只保存 int8/int4 编码字节 + scale，实现 `__array__`，
在被 `h @ W1` 使用时才临时反量化成 fp32、算完即弃。于是
`resident` 与 LRU 槽位里驻留的是**量化字节**而不是 fp32 权重。

关键是**数值逐 bit 一致**：展开走的是第四轮同一个
`dequantize_array`，没有新增任何近似。packed 与 fp32 展开在
三后端上 16 token 输出完全相同（产品自检实测）。

```bash
activamoe generate --model ./model_int4_tensor --weight-mode packed --stats
activamoe serve    --model ./model_int4_tensor --weight-mode auto
```

`--weight-mode`：`auto`（默认）/ `packed` / `fp32`。
`health` 与生成 `stats` 会带 `weight_mode_effective`、
`materialize_calls`、`materialize_fp32_bytes`。

## `auto` 不是拍脑袋，是按后端自适应

先量 RSS（放大权重 4 层/16 专家/32 MiB 分片，随机合成，
独立子进程测 `/proc/self/statm`，`packed_memory.json`）：

| 后端 | fp32 展开 | packed | 谁更好 |
|---|---:|---:|---|
| `resident` int8 | 35.09 MiB | **10.97 MiB** | packed 省 3.2× |
| `resident` int4 | 35.38 MiB | **6.88 MiB** | packed 省 5.1× |
| `sharded` int4 | **3.55 MiB** | 4.28 MiB | fp32 更低 |
| `mmap` int4 | 6.49 MiB | **6.27 MiB** | 基本持平 |

再量延迟（15 次交错随机顺序重复，配对差，`packed_latency_repeat.json`）：

| 后端 | fp32 中位 | packed 中位 | packed−fp32 中位 | 95% 区间 | packed 更快 |
|---|---:|---:|---:|---|---|
| `resident` | 12.51 ms | 17.58 ms | **+5.29 ms** | [1.6, 8.6] | **0/15** |
| `sharded` | 37.90 ms | 36.54 ms | −1.61 ms | [−14.0, 16.5] | 10/15 |
| `mmap` | 23.09 ms | 20.65 ms | −2.95 ms | [−8.1, 2.2] | 12/15 |

`resident` 上 packed **显著变慢约 42%**，15 次全慢，区间不跨 0；
`sharded`/`mmap` 上差异不显著且 packed 的 RSS 还略升——因为
它们本来只驻留少量热专家，存展开后的 fp32 反而避免每次 `@`
重复反量化。

所以 `auto` 定为：**`resident` → `packed`（省内存，认下 42% 延迟），
`sharded`/`mmap` → `fp32` 展开**。这条规则两组实测都支持，
不是凭直觉。最终 `auto` 下 RSS：resident 6.92 / sharded 3.73 /
mmap 6.52 MiB。

**真起 HTTP 服务也量了**（`packed_service_rss.json`，同一放大权重，
`resident` 后端发 12 个请求后读 RSS）：`auto` 24.7 MiB、
显式 `fp32` **53.1 MiB**，服务进程层面 2.15×。纯专家部分降得更多，
总 RSS 里有 dense 权重与 numpy 运行时这些固定开销。

## 组合验证（没有回归）

- 产品自检 **35/35**：packed/fp32 逐 token 一致、常驻字节
  8968B vs 66304B、auto 自适应、materialize 计数、健康声明
- 量化目录 `int4/tensor` 三后端各 **32/32** 端到端（auto 下
  resident 走 packed、另两个走 fp32，服务路径都覆盖）
- 显式 `--weight-mode fp32` **32/32**；量化目录 2 worker 池 **17/17**
- fp32 原目录回归 **32/32**；主框架 **52/52**
- 从干净目录安装的 wheel 独立跑 e2e 与池自检

## 边界：这是用时间换内存，不是又白拿一次加速

- `resident` 上 packed 用 **+42% 延迟**换 **5.1× 常驻下降**；
  要速度就显式 `--weight-mode fp32`，要内存就用默认 `auto`。
- 依然**没有量化 GEMM 内核**：展开后仍走 fp32 matmul，
  省的是常驻与磁盘字节，不是算力。
- `sharded`/`mmap` 上 packed 无收益，别手动强开。
- 量化本身有损（第四轮），与 fp32 **目录**不等价；
  packed 与量化目录的 fp32 **展开**才是逐 bit 一致。
- 放大权重是随机合成、tiny 是字符模型，RSS/tok/s 都不能外推 35B；
  容器镜像仍未实构建；仍是纯 CPU / numpy。

## 五轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核 1.5~2.0× | ✅ |
| int8/int4 量化，磁盘 3.9~7.6× | ✅ 有损 |
| **量化权重低常驻（含 resident）** | ✅ 6.9 MiB，代价 +42% 延迟 |
| GPU 内核 / 量化 GEMM / 连续批处理 / 分布式会话 | ❌ |
| 容器实构建 / 真实大模型权重 | ❌ |

现在它是**功能完整、能靠多进程吃多核、能用 int4 把专家常驻压到
个位数 MiB、并且把每处代价都量出来的轻量 CPU 推理服务**。
仍不是生产级高吞吐推理栈。

---

# 第六轮：把最后一块核心短板——批处理——补上

前五轮每个请求都独立跑一遍 MoE 前向。但服务端 MoE 真正省算力靠的是
**把 batch 内 token 按专家分组，每个专家只做一次 GEMM**。这一轮做进产品。

```bash
curl -s -X POST localhost:8080/v1/batch_generate \
  -H 'Content-Type: application/json' \
  -d '{"prompts":["ROMEO: ","JULIET: ","HAMLET: "],"max_new_tokens":16}'
activamoe bench-batch --model ./served_model --batch-size 8 --workers 1
```

## 先把两个前提量清楚（都是负面结论）

**整数 GEMM 在当前运行时不可用。** 探针实测：

| 路径 | 8×256×512 GEMM | 结果 |
|---|---:|---|
| fp32 `X@A` | 0.0485 ms | 基准 |
| `int8 @ int8`（numpy 原生） | 0.9689 ms | **dtype 仍是 int8，累加溢出** |
| `int8→int32 @ int8→int32` | 1.7699 ms | 慢 36× |

所以「没有量化 GEMM 内核」不是偷懒：**纯 numpy 下整数矩阵乘既溢出
又慢 20~36 倍**，要做必须写 C 扩展。此前几轮反复声明的
「量化省存储不省算力」，到这里才有了实测依据。

**数值边界**：`(1,d)@W` 与 `(d,)@W` 逐 bit 一致（差 0.0），
所以 B=1 可以直接走原路径；B>1 时 batched GEMM 与逐行差约
**2.15e-6**（BLAS kernel 不同），叠加到 logits 有理论分岔风险。
实测 48 token × 48 条轨迹**零分岔**，但仍提供 `strict=True`
退回逐请求串联，保证 100% 等价——不把「没观测到」写成「不会发生」。

## 内核怎么做

- 一层里逐请求要做 `B*k` 次专家 GEMM；这里按 `(layer, expert)`
  去重分组，最多 `E` 次。
- 变长 KV 用 **pad + mask** 拼成 `(B,T,d)`，一次 batched attention。
- 专家输出先按组算好，再**按 token、按 top-k 顺序**累加回 `Y`，
  让浮点加法顺序与逐请求循环完全一致，差异只来自 GEMM 本身。
- 采样模式下多个请求**共享一条随机流**，与「每请求独立 rng」
  不等价（如实写）；greedy 与 strict 模式与逐请求一致。

## 正确性：全一致，不是挑好看的报

| 检查 | 结果 |
|---|---|
| B = 1 / 2 / 4 / 8 | 逐 token 全一致 |
| B = 8 / 16 / 32 / 64（24 token） | 8/8、16/16、32/32、64/64 |
| GEMM 省比（B=8→64） | 79.7% → 89.2% → 94.5% → **97.0%** |
| 变长 prompt（1~36 字符） | 全一致 |
| 长轨迹 48 token × 48 条 | 零分岔 |
| int8/int4 × auto/packed/fp32 | 全一致 |
| `strict=True` + 采样 | 与逐请求一致 |

## 性能：分两层量，别把少发 HTTP 当成内核收益

**本地内核**（无 HTTP，9 次交错重复中位数，`batch_scaling.json`）：

| B | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| 相对串行 | 1.12× | 1.05× | 1.54× | 2.23× | 3.08× | **3.70×** |

**真 HTTP**（`activamoe bench-batch`，5 次交错，配对全部 5/5 更快）：

| 配置 | 串行 | 并发逐请求 | batch | vs 并发 | vs 串行 |
|---|---:|---:|---:|---:|---:|
| 1 worker / B=8 | 161 ms | 202 ms | **64 ms** | 3.15× | 2.52× |
| 1 worker / B=16 | 314 ms | 404 ms | **91 ms** | **4.45×** | 3.46× |
| 2 worker / B=8 | 164 ms | 97 ms | **63 ms** | 1.53× | 2.60× |
| 2 worker / B=16 | 327 ms | 198 ms | **87 ms** | 2.27× | 3.74× |

注意 1 worker 下**并发比串行还慢**（GIL，第三轮结论），所以
「vs 并发」那个 4.45× 里有一部分是绕开 GIL 争抢；真正干净的是
**2 worker / B=16 的 2.27×**——那时并发基线本身已被多进程拉满。

池把并发路径拉起来后，batch 优势从 3.15× 缩到 1.53×：
**多进程池与批处理是互补策略**，不是替代关系。

## 池感知拆分：叠加两者，代价也量了

`split:true` 让 master 把 batch 连续切成每 worker 一份、并发转发、
再合并。W=2/B=16 结果：客户端 wall **87.9 → 64.2 ms**，
配对中位 **−22.64 ms，9/9 更快**；但 GEMM 去重收益
**85.62% → 75.12%**（切成两个小 batch，专家集合变小）。
也就是**用更低的去重率换并发**，墙钟净赚，但不是白拿。默认不拆，
`split:true` 才开。

这里抓到一个**真 bug**：第一版用交错切块，合并结果顺序错乱，
自检只报 **5/16 一致**。改成连续分块后 16/16（W=2）、15/15（W=3）。
同时把 `wall_ms` 从「子任务最大值」改成「端到端聚合耗时」，
否则会把转发与合并开销藏掉。这种顺序错乱只有拿逐请求结果逐项比对
才暴露，单看「服务返回 200」发现不了。

## 组合验证

- 单进程 **39/39**（新增 batch B=1/B=4、变长 prompt、strict、
  GEMM 统计、5 类参数校验、health 声明）
- 量化 `int4/tensor` 三后端各 **39/39**
- 池 2 worker / 3 worker 各 **22/22**（转发、拆分顺序、workers_used、
  去重收益下降如实断言）
- 产品自检 **42/42**；主框架 **52/52**

## 新边界

- `batch_generate` **暂不支持 SSE 流式**，上限 64 prompts。
- 采样模式共享随机流，与逐请求独立 rng 不等价；greedy 一致。
- B>1 数值非 bit-identical（~2e-6），虽实测零分岔，仍保留 strict。
- batch 收益含「少发 HTTP 请求」，本地内核标度是分离后的数字。
- 仍**无量化 GEMM 内核**（本轮已证明纯 numpy 下不可行）、无 GPU、
  无连续批处理调度器（这里是显式 batch 接口，不是自动攒批）。
- tiny 字符模型 / 随机合成权重，tok/s 与 RSS 都不能外推 35B；
  容器镜像仍未实构建。

## 六轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核 1.5~2.0× | ✅ |
| int8/int4 量化 + 打包常驻（6.9 MiB） | ✅ 有损，+42% 延迟 |
| **MoE 分组专家批推理** | ✅ 相对并发 1.5~4.5×，GEMM 省至 97% |
| 池 + batch 拆分叠加 | ✅ 显式 `split:true`，有去重代价 |
| 量化 GEMM / GPU / 自动攒批调度 / 分布式会话 | ❌ |
| 容器实构建 / 真实大模型权重 | ❌ |

现在它是**功能完整、能吃多核、能把专家常驻压到个位数 MiB、
能按专家分组做批推理、且把每处代价和负面结论都量出来的
轻量 CPU 推理服务**。仍不是生产级高吞吐推理栈。

---

# 第七轮：把「显式 batch」变成「自动攒批」

第六轮做完了 MoE 分组专家批推理，但客户端必须主动调
`/v1/batch_generate`。真实流量仍是一个个 `/v1/generate` 各自跑一遍前向。
这一轮把攒批做进服务端内部，**对客户端完全透明**。

## 用法

```bash
activamoe serve --model ./served_model --port 8080
# 默认开启透明自动攒批；窗口 4 ms、单组上限 32
activamoe serve --model ./served_model --no-dynamic-batch   # 关闭
activamoe serve --model ./served_model --batch-window-ms 8 --batch-max 16
activamoe bench-dynamic --model ./served_model --concurrency 8 --repeats 9
```

窗口内到达的**无状态 / 非流式 / 非会话 / 非 strict** 单请求，按
`(max_new_tokens, temperature, top_k, top_p, repetition_penalty,
repetition_window)` 分组，交给 `BatchEngine` 跑一次，再把结果拆回各响应。
`health` 与 `/v1/metrics` 都暴露 `dynamic_batch` 统计
（组数、合并率、平均组大小、平均窗口等待、降级超时数）。

## 先修掉一个旧边界：采样不等价

第六轮写明「采样模式共享一条随机流，与逐请求独立 rng 不等价」。
这轮给 `BatchEngine` 加了 `seeds` 数组：每个请求用
`default_rng(seeds[i])` 独立采样，于是**不同 seed 也能安全合批**。

实测三档配置（temp 0.9/0.7/1.2、top_k 5/0/3，8 请求各带不同 seed）：

| 路径 | 与逐请求逐 token 一致 |
|---|---|
| 共享随机流（旧行为） | **0/8** |
| `seeds` 逐请求独立 rng | **8/8** |

显式 `/v1/batch_generate` 传 `seeds` 同样等价；**不传则保留旧行为**
（兼容性优先，没偷偷改语义）。自动攒批内部一律走逐请求独立 rng。

## 实测：吞吐真涨，代价也真有

真起开/关两个服务、交错随机顺序重复 9 次、每次并发 C 个
`/v1/generate`（16 token），结果 `dynamic_bench.json`：

| C | 开攒批 | 关攒批 | speedup | 配对中位差 | on 更快 | 逐 token 一致 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 24.80 ms | 23.44 ms | 0.95× | **+2.82 ms** | 1/9 | 9/9 |
| 4 | 49.71 ms | 106.55 ms | **2.14×** | −57.08 ms | 9/9 | 36/36 |
| 8 | 89.77 ms | 209.73 ms | **2.34×** | −116.81 ms | 9/9 | 72/72 |
| 16 | 141.37 ms | 1066.64 ms | **7.55×** | −923.16 ms | 9/9 | 144/144 |

**不要把 7.55× 当成纯分组 GEMM 收益**：关攒批时 16 个线程在单进程里
抢 GIL，1066 ms 主要是争抢开销；攒批把 16 个前向合成 1 个，
同时绕开了 GIL 和重复 GEMM。更可代表的稳定收益是 **C=4~8 的 2.1~2.3×**。

单请求代价单独量了：开 24.63 ms / 关 18.84 ms，配对中位 **+6.66 ms**
（另一次测量是 +2.82 ms）。窗口设的 4 ms，多出来的是调度波动。
**这是 continuous batching 固有的「延迟换吞吐」，不藏**：纯低延迟单请求
场景应该 `--no-dynamic-batch`。

池模式（2 worker / C=16）：开 107.64 ms / 关 213.54 ms，**1.98×**。
池下每个 worker 各自攒批，批次被切碎，所以显式
`/v1/batch_generate` + `split:true` 仍是最大吞吐路径——两者互补。

## 降级与分组规则都验了

| 检查 | 结果 |
|---|---|
| `--no-dynamic-batch` 的 health | `{"enabled": false}` |
| 攒批计数：基线 / 会话后 / SSE 后 / strict 后 / 普通后 | 0 / 0 / 0 / 0 / **1** |
| 8 个不同 `top_k` 并发 | 分 **8 组**，8/8 一致 |
| 8 个不同 seed、同参数并发 | 合 **2 组**（到达有先后），8/8 一致 |
| 采样三档 × 不同 seed 并发 | 24/24 一致 |
| `--max-concurrency 4` 下并发 8 | `[200×4, 429×4]` |

最后一条要说明：**限流会限制攒批组大小**，因为请求线程等结果时仍持有
信号量。这是限流语义，不是 bug，但配 `--max-concurrency` 时别指望攒满。

会话、SSE、strict 一律走原逐请求路径（KV 状态与流式语义不能合并）。
攒批器抛异常或等待超时会静默降级到逐请求，指标里记
`fallback_timeouts`（实测 0）。

## 一个容易踩的对比陷阱，已修

0.7.0 起服务默认开攒批，若还用旧脚本跑「显式 batch vs 并发逐请求」，
那个「逐请求」基线会被自动合并，speedup 凭空缩水。所以
`activamoe bench-batch` 启动时**显式加 `--no-dynamic-batch`** 固定基线，
结果 JSON 里也标了 `dynamic_batch: "off (fixed baseline)"`。

同理：**本报告第三、四、五、六轮的所有吞吐/延迟数字都是无攒批条件下
测的**，与 0.7.0 默认状态不能直接比。要复现历史基线，
给 `serve` 加 `--no-dynamic-batch`。

## 组合验证

- 单进程 **44/44**（新增：health 声明、并发 8 一致、采样不同 seed 一致、
  metrics 统计、会话/SSE/strict 降级计数）
- 量化 `int4/tensor` 三后端各 **44/44**
- 池 2 / 3 worker 各 **24/24**（声明每 worker 攒批、并发 8 一致）
- 产品自检 **46/46**（攒批器单元：同构合组、统计、不同 seed 采样等价、
  异构参数拆组）
- 主框架 **52/52**
- 从干净目录安装的 wheel 独立跑通两套 e2e

## 新边界

- 单请求多等 2.8~6.7 ms；配 `max-concurrency` 会限制组大小。
- 池下批次被 worker 数切碎，不自动跨 worker 合并。
- 显式 `/v1/batch_generate` **不传 `seeds` 时仍是共享随机流**，
  与逐请求不等价；要等价必须传 `seeds`。
- `batch_generate` 暂不支持 SSE 流式，上限 64。
- 仍无量化 GEMM 内核（第六轮已证明纯 numpy 下溢出且慢 20~36 倍）、
  无 GPU、无分布式会话、容器镜像未实构建、真实大模型权重未接入。
- tiny 字符模型与随机合成权重，tok/s / RSS 都不能外推 35B。

## 七轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核 1.5~2.0× | ✅ |
| int8/int4 量化 + 打包常驻 6.9 MiB | ✅ 有损，+42% 延迟 |
| 分组专家批推理（显式） | ✅ GEMM 省至 97% |
| **透明自动攒批（默认开）** | ✅ 2.1~2.3×，代价 +3~7 ms |
| 采样逐请求等价 | ✅ 提供 `seeds` 时，三档 24/24 |
| 量化 GEMM / GPU / 自动跨 worker 合批 / 分布式会话 | ❌ |
| batch SSE / 容器实构建 / 真实大模型权重 | ❌ |

现在它是**能吃多核、专家常驻个位数 MiB、显式与透明两条批推理路径、
采样可逐请求等价、每处代价都量出来的轻量 CPU 推理服务**。
仍不是生产级高吞吐推理栈。

---

# 第八轮：把最后一条硬约束真啃掉（结果是负面的），并补上 batch SSE

前七轮的边界表里一直挂着一行：**无量化 GEMM 内核**。第六轮还专门
量过——`numpy` 的 `int8 @ int8` dtype 仍是 int8（累加溢出），手工转
int32 又比 fp32 sgemm 慢 20~36 倍，结论是「要省算力必须写 C 扩展」。
这一轮真的把 C 扩展写出来了。

## 做了什么

`native/amoe_gemm.c`：

- `int8 × int8 → int32` 累加，**不溢出**；按 CPUID 分派 AVX2 / 标量两条路径；
- 一次调用融合 per-row 激活 scale、per-channel 权重 scale 与 bias，
  直接输出 fp32，不用把权重展开成 fp32 再乘；
- 无 BLAS / libm / `Python.h` 依赖，ctypes 直接吃 numpy buffer。

**wheel 仍是纯 Python 包**：只多带一份 `.c` 源码，运行时用 `cc` 现场
编译到 `ACTIVAMOE_NATIVE_CACHE`（按源码 hash 复用）。没编译器、编译失败、
`CDLL` 失败 → `load_native()` 返回 `None` → 自动退回 fp32 matmul。

```bash
activamoe generate --model ./model_int4_tensor --weight-mode packed \
  --gemm-backend int8 --stats          # 实验开关，默认 fp32
ACTIVAMOE_CC=clang activamoe serve --model ./model_int4_tensor \
  --gemm-backend int8
```

`health` 里 `gemm_backend` 与 `native`（含 `avx2` / `from_cache` /
`calls`）都如实暴露。

## 数值：完全站得住

| 检查 | 结果 |
|---|---|
| C 整数 GEMM vs int32 参考 | 逐元素一致，`max\|C\|` 78195（int8 会溢出，int32 不会） |
| 四种量化目录 × 1/8/24/48 token | 与**量化目录的 fp32 展开**逐 token 全一致 |
| 单专家输出 | cos 0.99998~0.99999，rel_err 0.0054~0.0071 |
| int4 / 12 seed × 48 token greedy | 平均一致率 **1.0**，分岔 0/12 |
| 无编译器降级 | `native=None`、服务正常、输出与 fp32 展开逐 token 一致 |

注意口径：这里比的是**量化目录的 fp32 展开**，不是 fp32 原模型。
量化本身有损（第四轮），C 路径只是忠实复现量化权重，额外引入的
激活量化误差很小。

## 性能：把「写 C 扩展就能省算力」证伪了

微基准（8 组 M/K/N，`native_microbench.json`）：

| 形状 | OpenBLAS fp32 | C 纯内核 | C 含激活量化 |
|---|---:|---:|---:|
| M=1 K=64 N=128 | 0.00158 ms | 0.00996 ms (**0.16×**) | 0.02743 ms (0.06×) |
| M=32 K=64 N=128 | 0.00727 ms | 0.02929 ms (0.25×) | 0.06669 ms (0.11×) |
| M=16 K=128 N=256 | 0.01244 ms | 0.03834 ms (0.32×) | 0.07825 ms (0.16×) |

端到端（15 次交错重复，配对，`native_e2e.json`）：

| 模型目录 | packed+fp32 | packed+int8(C) | fp32 展开常驻 |
|---|---:|---:|---:|
| int8/tensor | 18.34 ms | **26.99 ms (+8.53)** | 14.43 ms |
| int4/tensor | 18.87 ms | **24.10 ms (+5.57)** | 12.70 ms |

- `packed+int8` 比 `packed+fp32` **15/15 全慢**；
- 即便 C 路径省掉了每次 `materialize` 反量化成 fp32 的开销，也打不过；
- 而 `fp32 展开常驻` 又比 `packed+fp32` 快 3.72~5.77 ms，15/15 更快。

原因不神秘：OpenBLAS 0.3.34 是分块 + AVX512 FMA 的高度优化汇编，
手写循环没有分块、K/N 都很小，还要付 ctypes 调用与 Python 侧
`max/rint/clip/astype` 的开销。CPU 支持 AVX2/AVX512F 但**没有
AVX512-VNNI**，拿不到整数点积指令的吞吐优势。

**所以「量化省存储不省算力」到这里不再是托辞或推断，而是有完整
反证的实测结论：C 扩展写了、正确、可选、能降级，但在这台机器上
赢不了。** 默认仍是 `fp32`，`--gemm-backend int8` 作为实验开关保留，
供有 VNNI 的机器或更大 K/N 验证。没有把它包装成加速功能。

## 正向交付：batch SSE 流式

`POST /v1/batch_generate` 加 `stream:true`：每个 decode 步推一个
`batch.chunk` 事件（含该步**所有请求**的 token），结束推 `done`
（tail 带 `texts` / `steps` / `batch` 统计）与 `data: [DONE]`。

- 单进程：20 步事件、拼接与逐请求**逐 token 一致**、tail 文本一致；
- 2 worker 池：12 chunks、`[DONE]`、逐 token 一致（代理透传验过）；
- `stream` 与 `strict` 互斥，返回 400；
- `health.features` 新增 `batch_stream`。

这消掉了第六、七轮边界表里挂了两轮的「batch 暂不支持 SSE」。

## 组合验证

- 单进程 **48/48**（新增 SSE 事件流、拼接一致、tail 文本、能力声明；
  旧的「stream 返回 400」断言改成「strict+stream 互斥 400」）
- 量化 `int4/tensor` 三后端各 **48/48**
- 池 2 / 3 worker 各 **24/24**
- 产品自检 **57/57**（新增：C 整数 GEMM 逐元素、int8 路径逐 token 一致、
  health 声明、空缓存+假编译器降级、恢复后重新可用、`on_step` 回调）
- 主框架 **52/52**
- 从干净目录安装的 wheel 里 **C 源码随包分发并现场编译成功**

过程中修了一个真 bug：SSE 自检段用了局部变量 `j`，覆盖了后面
`top_k=1` 检查要用的主响应 `j`，导致 `KeyError('tokens')`。
是端到端自检把它抓出来的，单看「服务返回 200」发现不了。

## 新边界

- `--gemm-backend int8` **不是加速功能**，实测更慢；默认关闭。
- 启用需要本机 C 编译器；没有就自动降级，功能不受影响。
- int8 路径与 fp32 **原目录**不等价（激活也量化了），与量化目录等价。
- batch SSE 与 `strict` 互斥。
- 仍无 GPU / 分布式会话 / 容器实构建 / 真实大模型权重；
  tiny 字符模型与合成权重的数字不能外推 35B。

## 八轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核 1.5~2.0× | ✅ |
| int8/int4 量化 + 打包常驻 6.9 MiB | ✅ 有损，+42% 延迟 |
| 分组专家批推理（显式 + SSE） | ✅ GEMM 省至 97% |
| 透明自动攒批（默认开） | ✅ 2.1~2.3×，代价 +3~7 ms |
| 采样逐请求等价 | ✅ 提供 `seeds` 时 |
| **量化 GEMM 内核** | ✅ 做了 C 扩展、可选可降级；❌ 实测不省算力 |
| GPU / 自动跨 worker 合批 / 分布式会话 | ❌ |
| 容器实构建 / 真实大模型权重 | ❌ |

现在它是**能吃多核、专家常驻个位数 MiB、显式与透明两条批推理路径、
批量 SSE、采样可逐请求等价、连「写 C 扩展能否省算力」都实测证伪过的
轻量 CPU 推理服务**。仍不是生产级高吞吐推理栈。

---

# 第九轮：把静态攒批升级成迭代级连续批处理（含一个真 bug 的追查）

第七轮的透明自动攒批有个一直没挑明的硬限制：它是**静态批**。
窗口内按相同生成参数分组，一组请求同步跑完 `n` 步再拆回。所以
`max_new_tokens` 不同的请求一定被分到不同组，短请求必须陪长请求跑完，
新请求也不能中途插队。真实服务端推理靠的是**迭代级调度**：每步 decode
重新组批，完成的立即走，新的下一步就能加。这一轮把它做出来。

```bash
activamoe serve --model ./served_model --scheduler continuous
activamoe bench-scheduler --model ./served_model --case spread --repeats 7
activamoe selftest --model ./served_model --scheduler continuous
```

`--scheduler`：`dynamic`（默认，**没改**）/ `continuous` / `off`。

## 实现

`activamoe/continuous.py` 后台线程每个 decode iteration 重新组批。
直接复用 `BatchEngine._step_batch` 作为「一步前向」——它本来就接受
调用方持有的 KV `states` 并往里 append，所以每个任务只要长期持有自己的
KV，就能跨 iteration 复用。prefill 与 decode 分开调度（标准做法）：
新任务先按位置批量 prefill 拿到初始 logits，再进 decode 池。
达到各自 `n` 的任务立刻 `Event.set()` 返回，新提交的下一个 iteration
就能加入。采样用每任务独立 `default_rng(seed)`，所以与逐请求等价。

## 先追一个真 bug：iteration 精确翻倍

第一次跑混合长度（8 个 n=4 + 8 个 n=32）15 轮，**5 轮 wall 从
~160 ms 飙到 ~1100 ms**。逐轮记统计后发现异常轮的 `iterations` 是
**65~67，正好是正常 33 的两倍**，`prefill_batches` 也从 2 变成 3~5。

根因不是环境噪声：scheduler 线程一旦开始连续 decode，就一直占着 GIL
跑 Python 层循环（组批、采样、字典操作）。「同时并发提交」的 16 个请求
里有一半晚到几毫秒，它们的 HTTP 线程被饿住；等第一批 32 步跑完才被
处理，于是作为**第二波**加入，又跑 32 步 → 总步数翻倍。

修法两处：

- **冷启动静默期聚合**：第一波到达时 `cv.wait` 释放 GIL，每收到一个
  请求就重置 quiet 期限，直到安静 2 ms 才开跑；硬上限 20 ms 防止持续
  流量下无限等待（`--join-window-ms`）。
- **每个 iteration 末尾 `time.sleep(0.0002)`** 主动让出 GIL。

修完 15 轮：`iterations` 稳定 **32~33**、`prefill_batches` 1~2、
wall **157~185 ms**、**零长尾**。代价是中位从 165.5 → 176.9 ms
（+11.4 ms 固定开销）。

**没修干净的部分照写**：三服务同机并行压测、CPU 竞争更重时，
continuous 的 CI 上界仍偶现 ~1 s（mixed 1014 ms、spread 1057 ms）；
同期 `off` 的上界也到 1154 ms，而 `dynamic` 最稳。GIL 下「接收」与
「计算」耦合没有彻底解耦，这是纯 Python 线程模型的固有限制。

## 四类负载：不是全面超越，是各有主场

16 并发、7 次交错重复，**四类负载逐 token 一致全部 112/112**：

| 负载 | off | dynamic | continuous | c−d | c 更快 |
|---|---:|---:|---:|---:|---|
| 8 短 + 8 长 | 458.89 | **169.11** | 178.81 | **+15.79** | **0/7** |
| 全 16 | 444.12 | 140.50 | **131.58** | −10.54 | 7/7 |
| 长度 4~34 全不同 | 1103.95 | 396.36 | **184.57** | **−226.26** | 7/7 |
| 全 32 | 730.19 | **224.54** | 227.18 | +1.13 | 3/7 |

- **长度分散是 continuous 的主场**：16 个不同 `n` 在静态攒批下几乎
  无法合组（分组 key 含 n），continuous 每步动态进出，快 **57%**。
- **两档混合反而更慢**：静态攒批把 8 个短请求独立成组、4 步跑完就
  返回；continuous 让它们陪长请求同步前进，短请求 p50 从 **41.75 →
  64.92 ms**（涨 55%）。0/7 更快。
- **全 32 持平**，差异不显著（3/7）。

所以**默认仍是 `dynamic`**。`continuous` 是给长度参差流量用的可选模式，
没有包装成「全面升级」。`activamoe bench-scheduler --case all` 可一键
复现四组数字。

## 正确性

| 检查 | 结果 |
|---|---|
| 单元：8 短 + 8 长混批 | 16/16 逐 token 一致 |
| 单元：不同 seed 采样 + 混合 n | 8/8 |
| 单元：中途插队（长请求先发、短请求延迟发） | 全一致 |
| 真 HTTP：四类负载 × 7 次 × 16 请求 | 每类 112/112 |
| 池 2/3 worker 下 continuous | 24/24 自检通过 |

## 组合验证

- 单进程 `dynamic` **48/48**、`continuous` **52/52**（新增：不同 n 混批、
  中途插队、迭代统计、join 参数、会话/SSE 降级）
- 量化 `int4/tensor` 三后端各 **48/48**
- 池 2w / 3w，dynamic 与 continuous 各 **24/24**
- 产品自检 **62/62**（新增：调度器单元 5 项）
- 主框架 **52/52**（本轮开始时环境重置丢了 `autograd`/`safetensors`，
  已补回）
- 从干净目录安装的 wheel 独立跑通两套 e2e

过程中修了几处接线错误：`serve_pool` 漏接 `scheduler` 参数、
池 health 引用了未定义的 `scheduler` 变量、自检 `--scheduler` 参数
重复定义、`e2e.run` 签名替换没匹配上导致 `extra` 未定义。都是真起服务
才暴露的，单看 import 发现不了。

## 新边界

- 默认仍是 `dynamic`：continuous 在短长两档混合下更慢、短请求延迟更差。
- 聚合窗口带来中位 +11.4 ms 固定代价。
- 重 CPU 竞争下仍偶现 ~1 s 长尾，GIL 下接收/计算耦合未解耦。
- continuous 单步仍受 `max_batch` 限制，**不跨 worker 合并**；与显式
  `/v1/batch_generate` 是两条独立路径。
- 仍无 GPU / 分布式会话 / 容器实构建 / 真实大模型权重；
  tiny 字符模型，绝对数字不能外推 35B。

## 九轮之后

| | 状态 |
|---|---|
| 装/起服务/HTTP/SSE/会话/采样/护栏/指标 | ✅ |
| 多进程吃多核 1.5~2.0× | ✅ |
| int8/int4 量化 + 打包常驻 6.9 MiB | ✅ 有损，+42% 延迟 |
| 分组专家批推理（显式 + SSE） | ✅ GEMM 省至 97% |
| 静态透明攒批（默认） | ✅ 2.1~2.3×，代价 +3~7 ms |
| **迭代级连续批处理** | ✅ 可选，长度分散 −57%，有两档混合反例 |
| 采样逐请求等价 | ✅ 提供 `seeds` 时 |
| 量化 GEMM 内核 | ✅ 做了；❌ 实测不省算力 |
| GPU / 跨 worker 合批 / 分布式会话 | ❌ |
| 容器实构建 / 真实大模型权重 | ❌ |

---

# 第九轮（0.1α 研究完善）：五步最小实验全部跑完

> 版本仍为 **0.1α**（PEP 440 `0.1a0`），本轮**未升版本、未改推理路径默认行为**、
> 未做 GPU 实测、未加载真实大模型权重。全部数字是 (c) 类 CPU / tiny 观测。

上一轮交付的深度研究报告给出了五步最小实验清单，当时明确列了 4 项
「未做」。这一轮把它们全部做完，且**三项得到负面 / 降级结论**——这比
拿到好看数字更有用。完整数据与逐项口径见
**[research/借鉴引入.md](research/借鉴引入.md)**，一键复现
`python research/run_research.py` + `python research/run_phase2.py`。

| 步骤 | 结论 |
|---|---|
| 3 预取门控 + 注入延迟扫描 | **降级为形式验证**。门控是 `window/delay` 比值开关；「gated 比 off 少 67/268 ms」是解析模型恒等式，不是性能证据。上一轮「0.2ms 拐点」既未复现也未否证 |
| 4 跨请求 Jaccard 分组 | **否决接入**。命中 +0.00pp、GEMM 调用 +103%、wall 配对 +0.02ms（3/5 更慢），逐 token 8/8 一致 |
| 5a 量化 × 后端全因子 | 位宽影响**随后端反转**：int4 resident 比 fp32 慢约 45%（RSS 省 33%），但 int4 sharded/mmap 因读盘少 5.8× 反而略快 |
| 5b safetensors 偏移表 | **CPU 前置完成**：2 层 × 8 专家 = 16 条目、18 dense、完整性错误 0、与分片 16/16 逐字节一致。GGUF 未读未验证，真实大模型权重与 GPU 仍未碰 |

**两个必须写明的环境限制**：本机 `mincore` 对分片恒报 0 页驻留、
`fadvise(DONTNEED)` 无效，所以**所有冷/热页对照均失败**，三档页状态
实际等价；注入延迟是解析式仿真，不是设备实测。过程中还修了一个指标
口径错用（`batched_steps` 是步数不是 GEMM 调用数），以及第一版预取
结果把恒等式当成加速证据。

新增模块 `activamoe/research_exp.py`、`activamoe/offsets.py` 均为独立
实验工具，**默认不参与服务**。产出 4 份 JSON + 1 张图放在 `research/`。

**CPU 侧到此已到边界**：五步全齐，剩下的只有报告第十一章那 9 类
「必须等真实 GPU + 真实权重」的结论。迁移门槛不变——迁移后第一份
报告只回答一个同口径问题，不一次性对比全部系统。在跨过门槛前，
本仓库保持 0.1α 试验口径，不写「超越 / 领先 / 可用」。

---

# 第十轮（0.1α 收口）：研究成果进运行时，CPU 侧到此为止

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改**，没有 GPU 实测，
> 没有加载真实大模型权重。完整说明见
> [research/借鉴引入.md](research/借鉴引入.md) 第三轮与
> [research/repro_index.md](research/repro_index.md)。

上一轮五步实验的结论还停在 `research/` 脚本里，这一轮把两处缝隙补上：

**1. 缓存策略从离线模拟变成可开关能力。** 新增
`--cache-policy {lru,fifo,lfu_online,shallow_first,session_ttl_pin}`
（默认 `lru`，`health` 声明）；抽出 `VictimSelector` 让**运行时 store 与
离线 A/B 同源**。同 trace / 同预算下五种在线策略的运行时命中数与离线模拟
**逐一相等**（45/45、18/18、43/43、44/44、47/47），四种策略输出与默认
逐 token 一致。`lfu_oracle_pin` 含未来信息，只留离线侧。
**默认仍是 lru**——上一轮已判定收益有限，这个开关是可验证能力，
不是调优后的默认配置。

**2. 偏移表真参与一次端到端重建。** `build_model_from_offsets()` 只用
safetensors 头部 `(层,专家)` 偏移逐张量读取，**不调用
`safetensors.load_file`**；重建目录的分片与 converter 产物**逐字节相同**、
`verify` 16/16、三后端与参照**逐 token 一致 3/3**。
边界一步没挪：样本是 1.2 MB tiny safetensors，GGUF 未读未验证，
35B/671B 权重与 GPU 加载都没碰。

**3. 复现自检。** `python research/verify_all.py` → 16/16，检查六份 JSON
的口径字段是否还在（防止以后被误读成 GPU 实测）、策略是否仍同源、
往返是否仍一致；自动生成 `research/repro_index.md` 一页索引。

自检抓到两个真 bug：命中时 `move_to_end` 让运行时与离线的平局策略
选了不同 victim（移除后 5/5 同源）；`serve_pool` 漏传 `cache_policy`
导致 `Popen` 收到 bool、池直接起不来（修复后 2w/3w/量化 2w 各 24/24）。

**回归**：产品自检 70/70、主框架 52/52、单进程 48/48、量化三后端各
48/48、池 2w/3w 各 24/24、研究自检 16/16。

**CPU 侧到此收口**：五步实验、可开关能力、往返自检都齐了，继续在 CPU
侧加机制只会重复上一轮已否决的方向（分组、更聪明替换策略、预取门控
性能化）。报告第十一章那 9 类结论必须等真实 GPU + 真实权重；在门槛
跨过前，本仓库保持 0.1α 试验口径，不写「超越 / 领先 / 可用」。

---

# 第十一轮（0.1α 接入层）：命名适配、trace 敏感性、声明审计、GPU 施工图

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase3.py`；完整说明见
> [research/借鉴引入.md](research/借鉴引入.md) 第四轮与
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

上一轮「CPU 侧收口」指的是**机制层**。这一轮补三件确实还没做、
且是跨硬件门槛必要前置的事：

**1. 主流 MoE 命名适配。** `activamoe/naming.py` 支持 4 套约定
（Mixtral / Qwen3-MoE / Switch / 本仓库 tiny）的头部解析，自动识别
4/4 正确、完整性错误 0，用**合成零权重假头部**验证，未下载权重。
核心结论是 **7 项语义 gap**：`weights_directly_usable = false`。
G7 命名/dtype 解决了，但 G1 SwiGLU 计算图、G3 GPTQ/AWQ 量化打包、
G4 共享专家、G5 router、G6 RoPE 都未适配，只有 G2/G7 两项 CPU 可验。
**「能解析出 (层,专家) 偏移表」不等于「能加载真实 MoE 权重」**。

**2. 外部 trace 导入与敏感性。** 4 套**合成** profile 在同一套策略上
回放（JSON/JSONL 往返 4/4 一致）：高倾斜负载下在线 LFU 比 LRU 高
**+14.93pp**，而 tiny_like 是 +0.00pp。所以上一轮「策略收益有限」
是**负载依赖**结论，不能推广到真实模型；`--cache-policy` 默认 lru
的理由应改成「未针对目标负载验证」。另一个发现：静态热门 pin 在高
时间局部性负载下反而输给 LRU 20~33pp。过程中修了 `stride` 误判
（相邻 Jaccard 恒 0）与容量口径不可比两个测量 bug。

**3. 全仓声明审计。** 发现 4 份早期评测报告**顶部完全没有 0.1α 声明**，
正文却含 `26 MiB / 470 tok/s / 35B-A3B / 显存` 等易误读数字。已补统一
口径头（不改历史正文）并登记 **14 条声明-证据对照**；审计后无遗漏。

**4. GPU 迁移施工图**（不是实验结果）。把研究报告第十一章 9 类结论
拆成 **E1–E9 可执行实验**，逐项写清指标/判据/否决条件；明确 P4
（真实权重 + GPU + 同口径基线）与 P5（SwiGLU/真实反量化/RoPE）两道
硬门槛均**未满足**，E1–E9 **全部尚未执行**。

回归：复现自检 **31/31**（新增 15 项）、产品 70/70、主框架 52/52、
单进程 48/48、量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：CPU 侧机制、接入层、一致性全部齐备。剩下的不是「再优化
一轮」，而是 P4/P5 硬件与计算图门槛；跨过去之前保持 0.1α 试验口径，
不写「可用」「超越」，不做容量规划依据。

---

# 第十二轮（0.1α P5 内核）：计算图适配内核的 CPU 验证

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase5.py`；施工图状态见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

上一轮把 P5 整体标成「未满足」，这一轮把其中**内核逻辑本身**
在纯 CPU 上验实，并明确它不等于 gap 关闭。

**4 个内核与独立手写参考对拍全过**（`activamoe/kernels.py`，
合成随机权重）：BF16 RTN 位操作（位级再编码一致）、分组 int4
反量化（含 `group_size`/zero/scale/nibble 交错，0 误差）、
`swiglu_ffn`（4.47e-8）、`rope` rotate_half（1.49e-7）。
抓到并修正一个判定口径错误：BF16 **本来有损**（与 fp32 最大差
0.01367），不能用「与原值相等」判失败，应按位级再编码一致判定。

**合成 Qwen3 风格链路跑通，但精度结论是负面的**：量化输出相对 L2
误差 **0.2279**，`group_size` 4→16 时元数据 1024B→256B、
误差 0.175→0.279——省字节与保精度是硬权衡；BF16 再叠加 6.3e-4。
合成链路能跑通 ≠ 量化可用。

**7 项语义 gap 改成三态**：2 项完整 CPU 可验（G2/G7）、3 项仅内核
CPU 可验（G1/G3/G6）、**5 项仍需真实权重 + GPU 端到端对齐**
（真实 GPTQ actorder、共享专家路由、correction bias、MLA/GQA、
tokenizer 一个都没碰）。`weights_directly_usable` 仍为 **False**；
施工图 P5 改为「**部分推进：内核写对了，端到端没做**」。

回归：复现自检 **41/41**（新增 7 项）、产品 70/70、主框架 52/52、
单进程 48/48、量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：CPU 侧连「接真实权重需要哪几个内核、写对没有、还差哪几项
对齐」都写清了。剩下只有 P4（卡 + 真权重 + 同口径基线）与 P5 端到端
对接；跨过去之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第十三轮（0.1α 链路闭环）：合成 Qwen3-MoE 计算图 + 共享专家结构账

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase6.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

这一轮把第五轮那 4 个内核、命名/偏移读取、按 `(层,专家)` 连续分片、
`provider` 激活记账**拼成一条链**：头部偏移 → 只 `pread` 激活专家 →
打包 int4(zero/scale/group_size) 反量化 / BF16 往返 → SwiGLU →
router top-k → 加权残差 → greedy 出 token。

6 组变体硬检查 **6/6**：漏读 0、意外读 0、未激活专家磁盘字节区间
**零触碰**、LRU 只把 pread 从 16→13 / 24→13 而输出逐 token 不变、
首步激活集合与 fp32 参考一致。**项目从第一轮守到现在的「只加载激活
参数、不改计算」契约，在 SwiGLU 三矩阵 + 打包 int4 图下依然成立**
（此前只在 GELU 两矩阵 tiny 模型上验过）。

**新发现（比闭环本身更重要）**：量化误差经残差累积改变下一层 `h`，
进而改变 router top-k —— 首步激活一致、后续 `drift=[1,2]/[2,3]`。
即**激活轨迹随量化位宽漂移**，缓存/预取不能假定与 fp32 同轨迹，
前面基于 fp32/tiny 轨迹的局部性结论都要加位宽口径限定。int4 相对
fp32 逐 token 一致率 100% / 25%（有共享时第 1 步分岔），如实记录，
既没包装成 bug 也没包装成量化无损。

**G4 共享专家结构账**：每 token 恒定参与 → 必须常驻，省驻留上限
`1-k/E → 1-(k+1)/(E+1)`；实证 E=8/k=2 时 0.7500→0.6667
（4/16→6/18），E=256/k=8 仅降 0.3769pp。结构账 CPU 可验，
但路由局部性影响仍需真实模型 trace，gap 三态计数不变。

**边界**：自定义合成 int4 格式（非 GPTQ/AWQ）+ 固定 seed 随机权重；
无 attention / KV cache / tokenizer / 真实位置编码，只跑 MoE block +
线性 head；与 `runtime._step` 完全隔离，`weights_directly_usable` 仍
**False**。施工图 P5 改为「内核写对了 + 合成链路闭环，**真实权重
端到端没做**」。

回归：复现自检 **49/49**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：不引入真实权重或 GPU，CPU 侧已产生不了新的实证结论；
剩下只有 P4（卡 + 真权重 + 同口径基线）与 P5 端到端对接。

---

# 第十四轮（0.1α 源码核对）：命名约定对真实 transformers 契约的复核

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase7.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

前六轮的命名适配**只用自己造的假头部验证**。本轮取 GitHub raw 上
`transformers` 的 Qwen3-MoE / Mixtral / Qwen3MoeConfig 建模源码
（Apache-2.0，来源与 19 条关键行摘录存于
`research/real_spec/source_manifest.json`）；**再次尝试下载真实
checkpoint 仍被沙盒出网策略 403 拒绝**，所以是源码级核对。

**核心发现**：真实最新实现把专家权重存成 **3D 融合张量**
`mlp.experts.gate_up_proj (E,2*ff,d)` 与 `mlp.experts.down_proj (E,d,ff)`，
**没有 per-expert 独立名字**。把旧 4 套约定对真实 state_dict 名字跑一遍：
**expert 命中 0**（仅 `qwen3moe_hf` 的 router 正则碰巧对上 1 处）。
第四轮「4/4 自动识别全对 / G7 名字映射解决」只在自造假头部上成立，
**G7 从「已解决」下调为「部分解决」**。

新增 `qwen3moe_fused` / `mixtral_fused` 约定与 `parse_fused_offsets()`
（合成融合假头部验证：3 MoE 层 / 24 专家条目 / 错误 0 / 每专家 2 次
pread）。三条结构结论：

- 融合格式下激活专家 = 两个**不相邻**大张量各切一片 → **每专家至少
  2 次 pread**；第六轮「单连续 slot」是自定义格式便利，不是真实 HF
  契约，缓存槽位与预取粒度要按双张量切片重设。
- `decoder_sparse_step` / `mlp_only_layers` 决定 MoE 层：12 层 step=2
  时只有 **5 层** MoE，朴素 `max(layer)+1` 高估 7 层。
- 共享专家编码为 `one_hot(num_classes=E+1)` 的额外路由类，非独立张量名。

**gap 三态修订 2/3/5 → 1/4/6**：v5 文件已标记 historical；v7 互斥
分类 1 完整 CPU 可验 / 4 仅内核或约定 CPU 可验 / 2 直接需真实权重，
重叠视图 **6 项仍需真实权重 + GPU**。

回归：复现自检 **61/61**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：CPU 侧连「真实 HF 契约长什么样、我们此前假设差在哪」都
写清了，并修正了一处持续三轮的高估。剩下只有真实 checkpoint 与 GPU；
在此之前不写「可用」「超越」。

---

# 第十五轮（0.1α 融合闭环）：真实 HF 契约下的按需加载链路 + P4 接口化

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase8.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

第七轮只解析了融合偏移表，这轮把它接进实际 `pread` 路径：
`parse_fused_offsets` → 每专家 2 次 pread → BF16 反解 → gu/dn 切片 →
fused SwiGLU → softmax-topk router → RMSNorm 残差 → greedy。
**15 组变体逐 token 与内存参考一致**，漏读 0 / 意外读 0 /
未激活专家字节区间零触碰（BF16 同口径，隔离量化损失）。

**纠了两个语义偏差**：真实线性权重是 `(out,in)` 且 gate/up 沿
**输出维**拼接 `gu=(2*ff,d)`、`.chunk(2,dim=-1)` 切输出；真实 norm 是
**RMSNorm** 不减均值。第六轮自定义格式是 `(in,out)` + LayerNorm。
`gu=concat([gate.T,up.T])`、`dn=down.T` 交叉对拍：融合 vs 分立
**0 误差**、vs 独立参考 8.94e-8。

**缓存粒度预期被数据推翻**：单步激活 6 专家 / 18432 B。预算低于它时
成对缓存命中 0、纯做无用淘汰；独立缓存因 `down` 片只有 `gate_up`
一半大，12288 B 时反而省 7 次 pread（代价 7 次 half_paired）。
预算够时成对才起效（49152 B 省 36 次）。所以不是「必须成对」，
而是**预算 / 片大小相关的权衡**。布局对照：HF 双张量 48 次 pread /
73728 B，自定义单 slot 24 次 / **73728 B** —— 字节完全相同、
pread **2.0×**，省的是驻留不是字节。

**P4 接口化**：`activamoe/real_adapter.py` 给出 6 项要求、5 项 P5 子项、
15 种 dtype 表、`inspect_checkpoint()` 只读头部结构预检（权重数据区
**0 字节**）、`p4_status()` 机器可读状态。本沙盒 6 项里 **5 项未满足**；
预检唯一能跑通的对象是合成文件，返回 `synthetic_demo_only` /
`is_real=False`。**接口化了门槛，没有跨过门槛**。

回归：复现自检 **71/71**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：真实权重端到端仍没做；在那之前保持 0.1α 试验口径，
不写「可用」「超越」。

---

# 第十六轮（0.1α 鲁棒性）：历轮结论跨 seed 复验 + 结论修订账本

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase9.py`；账本见
> [research/claim_ledger.md](research/claim_ledger.md)。

前八轮几乎全部「发现」都来自固定 seed 的单条轨迹。本轮不新增机制，
把写进报告的结论拿去跨随机条件反复测：

- **缓存结论被加固**：8 seed × 3 拓扑 = 24 组，阈值结论 24/24、
  紧预算独立更优 24/24（方向一致、二项 p≈0）。**但预算档按 step_bytes
  比例构造，「首次起效落在 1.0×」部分内生于网格**，已在报告声明；
  独立依据是「成对槽位需 ≥ 单步激活字节才不被挤空」的容量论证。
  18432 B 不是常数，随拓扑为 18432 / 30720 / 36864 B。
- **抓到第六轮判据口径错误**：「首步所有层激活必然一致」跨 12 seed
  只有 **8/12**；真正必然的是**第 0 层 12/12**。已回写 `graph.py`，
  硬判据改为 `layer0_activation_identical`。漂移发生率 100% 成立，
  但 int4 vs fp32 逐 token 一致率跨 seed **0~100%（均值 54.17%）**，
  第六轮单轨迹的 100%/25% 不可外推。
- **第七轮高估结论需限定**：`step=1` 且无 `mlp_only_layers`
  （真实 Qwen3-MoE 默认配置）时朴素推断高估 **0**；「高估 7 层」只
  在稀疏步长>1 或有排除层时成立。
- **结论修订账本**：13 条历史判断里 **6 站得住 / 3 已降级 / 3 已推翻 /
  1 需限定**。引用任一历史数字前先查 `status` 与 `scope`。

回归：复现自检 **82/82**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：CPU 侧现在连「自己历史上说过什么、哪些还作数」都可查了。
真实权重端到端仍没做；在那之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第十七轮（0.1α 多分片）：静默漏报修复 + 真实公开元数据审计

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase10.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

前九轮所有偏移表与 `pread` 链路都隐含**单文件假设**。真实 30B+ 的
HF checkpoint 用 `model.safetensors.index.json` 的 `weight_map` 把张量
映射到 4~5 个分片 [citation:2][citation:4][citation:5]。

**修掉一个正确性 bug**：旧 `inspect_checkpoint` 逐 shard 单独解析再取
最大者，gu/dn 跨片时**静默报 0 个 MoE 层**；层分散时给出**非零但错误**
的层数。12 种布局里 **11 种给错、7 种是部分漏报**。审计判据自身也踩坑
（只判 `old==0` 会放过部分漏报；修好接口后必须显式复现历史逻辑），已修正。
改为按 `weight_map` 跨文件聚合 `(shard,start,end)` 二维偏移表，
9 组链路逐 token 一致、记账全干净、`total_size` 对账一致。

**第三次命名盲区**：真实 MLX 量化仓库用
`mlp.switch_mlp.{gate,up,down}_proj`，R7 六套约定对其专家张量命中 **0**；
新增 `mlx_switch_mlp` 约定。量化版 `.scales`/`.biases` 说明偏移表必须
区分权重与量化元数据。MLX-4bit 与 AWQ-4bit 的 `weight_map` 条目数差
**41.54×**，跨格式数字**不可横比** [citation:4][citation:5]。

**真实规模解析账**（`Qwen3-30B-A3B-Base` config，
[citation:1][citation:3]）：每专家 9.0 MiB、单步 384 专家 =
**3.375 GiB**、全量专家 54.0 GiB、理想驻留比 **6.25%**、成对缓存起效
阈值同为 **3.375 GiB**、48 层全 MoE / 朴素推断高估 0。缩尺模型的
18432 B **完全不可外推**；「极低显存」与成对缓存起效存在硬冲突。
该账只算专家三矩阵，不含 attn/dense/embed/KV/量化元数据，不是性能数字。

**边界**：真实元数据是**公开网页文本转述**，不是本沙盒下载的原始文件
（huggingface.co 仍 403，`weight_bytes_read=0`）；链路权重仍为合成
BF16；**完全未 GPU 实测、未下载或加载真实大模型权重**；
`weights_directly_usable` 仍是 **False**。

回归：复现自检 **94/94**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：接真实权重时「目录该怎么读」已修对，规模账也给了；但
真实权重端到端仍没做。在那之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第十八轮（0.1α 语义对齐）：真实计算图逐项核对 + 真实形状压测

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase11.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

直接 curl `transformers` main 的 `modeling_qwen3_moe.py`
（HTTP 200 / 30363 B）对 R8 链路逐行核对，**只提交 22 条关键行摘录**。

**推翻 R7 一条结论（第四次真实契约盲区）**：`one_hot(..., E+1)` 的
额外类不是共享专家，是 **mask padding 占位类**（L237-238 `continue`）；
真实 `Qwen3MoeSparseMoeBlock` 无 `shared_expert`，真实 config 也无
`shared_expert_intermediate_size`。→ **R6 的 shared 分支与其省驻留
结构账不适用于真实 Qwen3-30B-A3B**。

**4 处语义偏差**：累加顺序（真实 expert index 升序 + `index_add_`）、
乘权重点、`norm_topk_prob` 是开关且有权重 **BF16 回退**、softmax 显式
float32；`F.linear`/RMSNorm/输出维拼接/silu/bias=False 已对齐。

**缩尺口径掩盖真实行为**：k=2 时累加顺序误差 **0/12**（两项加法可
交换），真实 k=8 时 **12/12 非零**（~2.4e-7）；但多层自回归
**9/9 条件 token 全一致**，准确定性是「非逐 bit、token 级等价」。
第一版自回归探针固定 E=16 使 k/E=50%，与真实 6.25% 不同、结论方向
会反转，已修正。按真实比例：关掉 `norm_topk_prob` 后 **6/6 组第 0 步
激活翻转**、token 一致率 **25.69%**（缩尺 94.44%）。**BF16 回退在
4/9 组改变激活轨迹但 token 全一致** → 前面基于 fp32 路由权重的
激活轨迹/缓存局部性/预取结论**需加 dtype 口径限定**。

**真实形状 header-only 压测**：16 分片、194 张量、**6144/6144 专家
条目**、48 MoE 层、每专家 9.0 MiB、专家 54.0 GiB + dense 1.183 GiB
= 55.183 GiB；物理文件仅 **22.9 KiB**、**零权重字节读写**，
同片与故意跨片两种布局都对账一致、完整性错误 0。**接真实权重前可用
公开 config + index 名字做纯结构预检，无需下载任何权重字节。**

**边界**：权重全部合成 BF16；无 attention/KV/tokenizer/RoPE；`argmax`
走线性 head + 合成权重，不是真实语言模型输出；**完全未 GPU 实测、
未下载或加载真实大模型权重**；`weights_directly_usable` 仍 **False**。

回归：复现自检 **105/105**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：真实计算图该怎么算、真实形状下目录怎么读，CPU 侧已写清。
真实权重端到端仍没做；在那之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第十九轮（0.1α Attention 契约）：RoPE 内核证伪 + 完整常驻账 + HF 语义闭环

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase12.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

**第一个内核实现本身的 bug（第五次真实契约盲区）**：真实
`rotate_half` 是前后半分 `cat(-x[d/2:], x[:d/2])`（L53-55），
R5 `kernels.rope` 是交错式复数配对；60 组下最大差 **3.6219**、
平均 cos **0.5774**。而 R5 的「独立参考」也是交错式
（cos≈**1.0000**），属**两个同错实现互验**。已新增
`hf_rope` 等正确实现（与真独立参考 maxerr **2.38e-7**），旧实现
保留并标注**不适用于真实 Qwen3-MoE**，历史报告正文不改、只在账本
标为已推翻。

**真实 attention 语义**：q_norm/k_norm 是 **per-head**（head_dim=128，
非 hidden_size，误用平均差 0.4423）；GQA groups=8；
`scaling=head_dim**-0.5`；RMSNorm 与 cos/sin 都有 BF16 回退；
`step=1/mlp_only=[]` → **0 个 dense MLP 层**，
`intermediate_size=6144` 不产生参数。

**完整常驻账，修正 R11**：dense 由 **1.183 → 2.871 GiB**
（低估 **1.688**，漏了 attention 投影 / post_ln / qk_norm）；
专家 54.0 GiB + dense 2.871 = **30.53 B 参数**（与公开 30B-A3B
量级自校验）；KV **96 KiB/token**、32K = **3.0 GiB**。
**「极低显存」不可省下限 ≈ 9.246 GiB**（dense + KV + 单步专家
缓冲 3.375），**不是 `k/E × 全量`**；R10 的 6.25% 只是专家权重占比。
该账是解析值，不含激活值/临时 buffer/CUDA context/碎片。

**真实 HF 语义接入多分片链路**：`HFSemanticsRunner` 复用二维偏移表
与 pread，9 组全部逐 token 与同口径内存参考一致、记账全干净。
但完整 BF16 口径（router logits 也回退）下与 ours 口径只有
**6/9** 组一致 —— **收紧** R11 的「BF16 回退 token 全一致」结论。
**dtype→I/O 账**：仅权重回退 token 一致率 **100.0%**，连 logits
回退降到 **77.08%**；逐层 Jaccard **0.7995**、pread 差 **-2.333**、
命中差 **+1.167**、3/6 seed 变化 → 历史 fp32 轨迹的缓存/预取/去重
数字只能当**同量级估计**。

**边界**：源码只提交关键行摘录；权重全部合成 BF16；链路仍无
attention/KV/tokenizer/RoPE 接入；`argmax` 走线性 head + 合成权重；
**完全未 GPU 实测、未下载或加载真实大模型权重**；
`weights_directly_usable` 仍 **False**。

回归：复现自检 **117/117**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：真实 attention 该怎么算、整机显存下限是多少，CPU 侧已写清。
真实权重端到端仍没做；在那之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第二十轮（0.1α 契约收口）：元数据核对 + 上下文口径 + 量化打包契约

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重**。一键复现
> `python research/run_phase13.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

**首次逐字段核对元数据本身**：两份公开 `config.json` 快照（页面收录
文本、非 curl 原始文件）+ curl 到的 `Qwen3MoeConfig` 默认值三方对账
→ R10 已登记 **18 字段一致 / 0 错 / 1 快照分歧**
（`intermediate_size` 8192/6144，step=1 不产生参数）、**漏登记
15 字段**、**默认值陷阱 5 处**（层数 24/48、上下文 32768/40960、
norm_topk_prob、sliding、rope 字段迁移）。
**`head_dim` 不在 Config 类里**（建模 L129 getattr 兜底），真实
config 显式 **128**；照兜底 64 会 dense **2.871→2.027 GiB**、
总参数 **30.53→30.08 B**，与 HF 文档 30.5B 不符，反证 128 正确。
`tie_word_embeddings=false` 使 R12 的 embed/lm_head 两份账恰好正确。

**上下文口径**：KV **96 KiB/token** 线性涨；不可省下限 32K
**9.246** / 40960 **9.996** / 官方 128K（YaRN）**18.246 GiB**。
R12 的 9.246 只是其中一档。官方 128K 需 YaRN，与 config 40960
不同口径；只线性外推 KV，不宣称 128K 能正常工作。

**第六次真实契约盲区：自研 int4 是第三种量化格式**。MLX affine
4bit（uint32 / group 64 / `scales+biases` / `w=s·q-β`）、AWQ
（int32 columnwise + `AWQ_REVERSE_ORDER` / group 128 / `(q-z)·s`）、
自研（uint8 双 nibble / flatten / group 32 / `(q-z)·s`）在容器、
打包轴、重排、group、零点、张量名上全不同。8 seed 对拍：正确
反量化相对 L2 **0.089~0.145**，按自研规则误读 AWQ/MLX 爆到
**1.213 / 0.728** —— 不是精度差而是完全读错。**R7/R9 的量化
端到端闭环不能直读真实量化权重**，接真实权重前需 5 步转换。

**model 级边界**：真实 final norm 是学出来的（合成链路用 ones）、
lm_head 独立、causal mask、DynamicCache。前面所有 token / 轨迹 /
缓存结论都只适用于**合成 head + ones final norm** 链路，不外推
真实模型。

**边界**：config 快照非 curl 原始文件、源码只提交摘录；AWQ/MLX
打包是按公开契约**重建的模拟**而非内核复现；全部合成权重；
解析账不含激活值/临时 buffer/CUDA context/碎片，不能用于容量规划；
**完全未 GPU 实测、未下载或加载真实大模型权重**；
`weights_directly_usable` 仍 **False**。

回归：复现自检 **128/128**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：真实 config、上下文、量化格式、model 级边界，CPU 侧能
静态核对的都核对完了。真实权重端到端仍没做；在那之前保持 0.1α
试验口径，不写「可用」「超越」。

---

# 第二十一轮（0.1α 收口）：结构完整 decoder 参考链路 + 量化 5 步转换器

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重、无 tokenizer**。一键复现
> `python research/run_phase14.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

**首次跑通结构完整的合成参考链路**：`Qwen3MoeSpec` 落地 R13 核对
过的 **34 字段**（`head_dim` 显式 128、**拒绝** `getattr` 兜底 64、
5 处默认值陷阱护栏、tie=false）；`FullDecoder` 按真实
L331-350 / L496 / L587 / L639 接进 input_ln → q/k/v/o_proj +
per-head qk_norm + split-half RoPE + GQA + causal mask + KV cache
增量 → residual → post_ln → 真实 router + 激活专家 → residual →
**学出来的** final norm → **独立** lm_head → logits_to_keep。

**独立参考防同错**：`pure_python_decode_step` 逐元素纯 Python、
不调用任何 numpy 内核、不复用 `hf_rope`/`rmsnorm`/`softmax_topk`/
`fused_swiglu_ffn`，与向量化路径 maxerr **1.43e-6 ~ 3.10e-6**。
R5 的「两个同错实现互验」被方法论挡住。

**核心主张在完整结构下仍成立**：只算 top-k 专家 vs 全量 E 个专家
maxerr **0.00e+00**、KV cache 增量 vs 每步重算 prefix maxerr
**7.15e-7 ~ 1.91e-6**，3/3 seed 逐 token 全一致。但结构简化影响
被量化：`ones` final norm **83.33%**、tied head **0.0%**、
**R5 交错式 RoPE 33.33%** —— R12 的内核 bug 在完整链路里确实改输出。
I/O 账口径改定：每步 **17 类 dense 组件全参与且常驻**，expert 只读
k/E；R10 的 6.25% 只是 expert 权重占比。

**量化 5 步转换器可执行**：`awq_to_internal` / `internal_to_awq` /
`mlx_to_internal`。**AWQ group 对齐 128→128 可 byte-level 无损**
（相对 L2 0.143822 与原始同值、round-trip 同值）；跨 group 128→32
升到 **0.200838**；MLX 因 1D flatten group vs 自研 2D 按列分组
**轴不同必有损**（**0.16519**）；漏 AWQ order 逆重排爆到
**1.234716**。

**CPU 侧静态核对到此收口**：真实 config 三方对账、建模源码语义逐行
核对、结构完整合成参考链路、量化格式契约与转换器都已完成。剩余
三项 —— 真实权重下载（直连 403）、真实 tokenizer、真实 GPU 实测 ——
都不是本沙盒能静态补齐的。

**边界**：权重全部合成小尺寸、fp32 主算；无 tokenizer / 无真实
checkpoint / 无 GPU；这是结构参考实现**不是真实语言模型**，token
序列不是质量证据；AWQ/MLX 打包是重建模拟、非内核复现；
`weights_directly_usable` 仍 **False**。

回归：复现自检 **138/138**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：再往下不是「继续核对」，而是换工具 —— 真实权重、
tokenizer、GPU。在那之前保持 0.1α 试验口径，不写「可用」「超越」。

---

# 第二十二轮（0.1α 静态前置补完）

> 版本仍 **0.1α**（`0.1a0`）。**默认推理路径未改、没有 GPU 实测、
> 没有下载或加载任何真实大模型权重、无 tokenizer 文件**。一键复现
> `python research/run_phase15.py`；施工图见
> [research/GPU_MIGRATION.md](research/GPU_MIGRATION.md)。

上一轮「CPU 侧收口」指静态核对已无新方向；这轮把**接真实权重前
最后能静态做完的三件事**补完。

**完整 checkpoint 键清单（第七次契约盲区）**：从建模源码推导 HF
融合版应有 **531 键 = 每层 11 × 48 + 顶层 3**，**30.532 B 参数 /
56.871 GiB BF16**，与 R12 完整常驻账**独立自校验一致**。
**R11 的 header-only 探针每层只放 4 键、漏 336 个**，顶层漏
`model.norm.weight`，且把 `lm_head.weight` 写成 **`[d, V]`**
（真实 **`[V, d]`**，L587）—— 元素数相同所以解析账没发现，接权重
会**静默错位**。所有 `nn.Linear` 是 `(out,in)`，合成链路用
`(in,out)` → **q/k/v/o_proj 与 lm_head 接权重必须转置**。
`q_norm.weight` 是 `[128]` 不是 `[2048]`。vLLM recipe 的
**74 GB**（全量 BF16 常驻）与 **9.246 GiB**（按需加载解析下限）
是**两个部署口径**，不可混用。

**generation_config + 停止契约**：Base 是 `do_sample=false` /
`eos_token_id=151643` / `max_new_tokens=2048`；但 tokenizer 的
eos 是 **151645** —— GitHub issue **#1422** 官方 2025-05-20 确认
不一致并修复（生成停止失败、benchmark 解析报错）。Instruct-2507
则是 `do_sample=true` + `T=0.7/top_p=0.8/top_k=20` + eos 列表。
**R14 链路用 `argmax` 跑满固定步数、完全没检查 EOS**；前面所有
「逐 token 一致」都是贪心、跑满口径。确定性对照：缺席 eos 不误
触发、等效 eos 3/3 在预期位置停止、错 eos 改变长度。

**完整 decoder 的 BF16 复验（收紧 R12）**：R12 简化链路得
**77.08%**，结构完整 decoder 上 5/5 seed 全步 **100.0%**
（**相反**），logits maxerr 仍 **0.0696**。原因：top-1/top-2
间隔均值 **1.1581** 远大于扰动。**「BF16 会不会改 token」依赖
链路结构，不能从简化链路外推**。真实源码是混合精度（RMSNorm /
softmax / router 在 fp32 归约后回退）；`bf16_global` 是位级
近似模拟、非 GPU 内核复现。

**静态侧至此真的做完**：config 三方对账、建模源码语义、结构完整
参考链路、量化契约与转换器、完整键清单/轴契约、生成配置与停止
条件、完整 decoder 的 BF16 复验，七项全齐。剩余三项 —— 真实
权重下载（403）、真实 tokenizer 文件、真实 GPU 实测 —— 都不是
静态核对能补的。

**边界**：键清单是**推导的应有结构**而非读到的真实 `index.json`；
generation_config 是公开页面收录文本；权重全部合成小尺寸；真实
eos 超出合成词表，**只能验证停止机制存在与否**；
`weights_directly_usable` 仍 **False**。

回归：复现自检 **148/148**、产品 70/70、主框架 52/52、单进程 48/48、
量化三后端各 48/48、池 2w/3w 各 24/24。

**结论**：静态侧没有可补项了。再往下必须换资源 —— 可读取的真实
权重（或放开下载）、真实 tokenizer 文件、或 GPU 环境。在那之前
保持 0.1α 试验口径，不写「可用」「超越」。
