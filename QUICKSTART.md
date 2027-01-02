# ActivaMoE 快速上手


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


一个能装、能起服务、能通过 HTTP 真正生成文本的 MoE 推理引擎。
**运行时只依赖 numpy**（转换权重时才需要 safetensors）。

## 1. 安装

```bash
cd ActivaMoE
python -m pip install -e .
# 或用已构建好的标准 wheel
python -m pip install --no-deps dist/activamoe-0.1a0-py3-none-any.whl
activamoe --help
```

wheel 也可以自己重建：`python -m activamoe.build_wheel --out ./dist`。
wheel 内附 `LICENSE` 全文与 `METADATA` 许可证声明（MITNC-1.0，
**不是**纯 MIT）；版本、展示版本、许可证标识统一由
`activamoe/version.py` 一处给出，`--version` 与 `/v1/health` 都会上报。

## 1a. 版本、测试与 CI

```bash
activamoe --version                          # 版本号 + 许可证标识
python -m pytest -q tests                    # 424 项标准回归（或 python -m unittest discover -s tests）
python -m activamoe.cli verify --model ./served_model
python -m activamoe.cli selftest --model ./served_model   # 48 项真 HTTP 端到端自检
```

`.github/workflows/ci.yml` 在每次 push / PR 上对 Python 3.9 与 3.12
跑硬门禁：标准测试 → 三后端校验 → 真 HTTP 冒烟 → 构建 wheel →
**脱离源码树安装 wheel 再跑一遍 verify**；另一个作业跑完整的
48 项 HTTP 自检并保留 JSON 产物。所以「装得上、起得来、逐 token 一致」
是持续被守护的，不靠发版前手工记得跑；也不下载大模型权重。
Python 3.9 跑在 ubuntu-22.04 镜像上（自带工具缓存），与 3.12 一样
是正式门禁，用于守住 `requires-python >= 3.9` 的承诺。

跑本地自检需要 `requests`（`pip install -e ".[dev]"` 或
`pip install requests`）；运行时引擎本身仍只依赖 numpy。

## 2. 把真实权重转成可部署目录

仓库自带一份在 tinyshakespeare 上真训练出来的 safetensors 权重：

```bash
activamoe convert \
  --checkpoint real_assets/tiny_moe.safetensors \
  --config     real_assets/config.json \
  --corpus     tinyshakespeare.txt \
  --out        ./served_model
```

输出 `runtime_config.json` / `dense.npz` / `shards/L000.ash` / `manifest.json`。
接自己的模型：只要 checkpoint 的张量命名符合 `L{层}.E{专家}.W1/b1/W2/b2`
与 `L{层}.Wq/Wk/Wv/Wo/router/ln1.g/ln2.g` 这套 schema 即可。

## 3. 校验（分片 SHA256 + 三后端输出一致性）

```bash
activamoe verify --model ./served_model
```

## 3b. 可选：把专家压成 int8 / int4（有损）

```bash
activamoe quantize --model ./served_model --out ./model_int4 \
  --dtype int4 --axis tensor --report quant_int4.json --quality --seeds 12
activamoe verify  --model ./model_int4
activamoe quality --fp32 ./served_model --quant ./model_int4 --seeds 12
activamoe serve   --model ./model_int4 --backend mmap --budget 1
```

分片 68 → 20(int8) / 12(int4) KiB。**量化有损、不承诺与 fp32 目录
逐 token 一致**。

`quality` 会校验 `--fp32` 必须是 fp32 目录、`--quant` 必须是量化目录、
且两者 `runtime_config.json` 一致；误以前把 fp32 目录当 `--quant` 传会
输出 `cos=1.0` 的假「几乎无损」报告（其实在跟自己比），现在一律 exit 2
中文提示。`--seeds` 必须 ≥ 1（0 以前会触发 numpy 的 zero-size
reduction 报错），两个目录也走与 `--model` 同样的预检提示。
由 `tests/test_quality_guard.py` 守护。

`--weight-mode auto`（默认）让量化权重以 int8/int4 字节常驻、
做矩阵乘时临时展开：`resident` 后端常驻从 35.4 降到 **6.9 MiB**
（放大权重实测），代价是该路径约 **+42% 延迟**；`sharded`/`mmap`
会自动改用 fp32 展开，因为实测那里 packed 没收益。要速度就显式
`--weight-mode fp32`。省的是磁盘与驻留字节，**不是算力也不是延迟**。
细节见 `DEPLOYMENT.md` 第四、五轮。

## 4. 本地生成

```bash
activamoe generate --model ./served_model --prompt "ROMEO: " -n 16 --stats
# 流式
activamoe generate --model ./served_model --prompt "ROMEO: " -n 16 --stream
# 脚本化：单行 JSON（version / text / tokens / prompt / stats）
activamoe generate --model ./served_model --prompt "ROMEO: " -n 16 --json
```

非法参数（`-n -3`、`--temperature -1`、`--budget -1`）会明确报错退出 2，
不再被静默钳成 0；模型目录写错会给可操作的中文提示而不是 traceback。

## 4a. 停止条件（EOS / stop）

默认仍然跑满 `max_new_tokens`，`finish_reason` 为 `length`；显式给停止
条件后会提前停，返回 `finish_reason: "stop"`，OpenAI 兼容端点同样返回。

```bash
activamoe generate --model ./served_model --prompt "ROMEO: " -n 64 \
  --eos-token-id 1 --json          # 命中该 token 即停，且不输出它
activamoe generate --model ./served_model --prompt "ROMEO: " -n 64 \
  --stop "," --json                # 命中文本即截断（不含停止串本身）

curl -s -X POST http://127.0.0.1:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO: ","max_new_tokens":64,"eos_token_id":1}'
```

- HTTP 接受 `eos_token_id` / `eos_token_ids`（整数或整数数组）与
  `stop`（字符串或字符串数组），非法值一律 400。
- `runtime_config.json` 可选带 `eos_token_id` 作为模型默认；请求里显式
  传值会覆盖它，传空数组可关闭默认 EOS。
- **文本 `stop` 只作用于非流式**：SSE 已发出的 piece 无法撤回，流式请求
  带 `stop` 会明确返回 400，请用 `eos_token_id`（流式精确生效，
  `[DONE]` 前的 tail 事件带 `finish_reason`）。
- 带停止条件的请求会绕过透明自动攒批与连续批处理，避免条件被静默忽略；
  会话路径也支持，EOS 会推进 KV 但不进入文本，下一轮不会重复停在同一
  token 上。
- 批量接口 `/v1/batch_generate` 的停止条件走 `strict=true` 逐请求路径
  （`B=1` 会自动走该路径），结果里每条 `results[i]` 带 `finish_reason`，
  `usage.completion_tokens` 按实际生成数计；strict 路径的 GEMM 统计也按
  实际 token 数记账。批量前向所有请求同步推进 decode，无法逐请求提前
  收尾，所以**非 strict 且 B>1 时带停止条件明确返回 400**（以前静默
  忽略，`eos_token_id` 传了等于没传）；批量流式同样明确 400。
  `--workers` 池的 `split=true` 会自动给子请求启用 strict 并如实标记
  `batch.strict`，显式 `strict=false` 会 400。由 `tests/test_batch_stops.py`
  守护。

## 4b. 生产运维面（探针 / 指标 / 日志）

```bash
export ACTIVAMOE_API_KEY=sk-...     # 凭据不进命令行
activamoe serve --model ./served_model --port 8080 --log-json
curl -s localhost:8080/live         # liveness：进程活着
curl -s localhost:8080/ready        # readiness：能接流量；降级时 503
curl -s localhost:8080/metrics      # Prometheus 0.0.4 文本
```

- `/live` 只表示进程存活；`/ready` 检查模型与（池模式）worker 存活，
  **worker 全挂时返回 503**，同时 `/v1/health` 报 `degraded`、
  `activamoe_ready=0`，K8s / 负载均衡能真正摘掉僵尸服务。
- `/metrics` 免鉴权免限流（生产用 NetworkPolicy 隔离），输出
  `activamoe_ready`、`activamoe_requests_in_flight`（容量耗尽的主要信号）、
  `activamoe_tokens_total`、`activamoe_request_latency_ms` 等标准
  counter/gauge/summary；`/v1/metrics` 仍是 JSON，新增 `in_flight`、
  `ready`、`workers_alive/total` 字段。
- `--log-json` 一行一条结构化访问日志（method/path/status/duration_ms/
  request_id/tokens），**不记录 prompt、生成文本与鉴权头**。
- 全链路请求关联：可用 `X-Request-Id` 由网关透传（保守字符白名单、
  最长 128），服务端生成值兜底；**所有响应**都回带该头，错误体也带
  `request_id`，用户报错时贴出的 id 能直接对上日志行。池模式下同一个
  id 会传给 worker，master 与 worker 日志一致，生成响应的 `id` 也用它。
- `429` 带 `Retry-After`（按滑动窗口最老请求的过期余量算，至少 1 秒），
  客户端不用瞎猜重试间隔。由 `tests/test_request_identity.py` 守护。
- **断连取消**：SSE 客户端断开后服务端用 `MSG_PEEK` 非阻塞探测对端 FIN，
  立即停止生成，记 `activamoe_cancelled_total`（不计入 `errors`），已发出的
  token 仍如实计入；池 proxy 会同步断开到 worker 的连接，形成取消闭环，
  不再「幽灵生成」跑满 `max_new_tokens`。
- **SIGTERM 优雅排空**：`--shutdown-timeout`（默认 30s，0~3600）内先
  置 `draining`（`/ready` 返回 503 摘流量、新业务请求 503、探活与
  `/metrics` 仍可访问），等在途请求跑完再关服务/停 worker；超时不会死等。
  单进程与池口径一致。由 `tests/test_disconnect_and_drain.py` 守护。
- **worker 自动恢复**：池的后台 supervisor 每 0.5s 探活，worker 被
  `kill -9`/OOM 后按原启动参数重建并等就绪，同时解绑指向旧进程的粘性
  会话（旧 KV 已随进程消失，续写会明确 404 而不是卡住）。记
  `activamoe_worker_restarts_total` 与失败数；停机时先停 supervisor 再停
  worker，不会和 SIGTERM 拉锯。外部编排器（K8s 重启容器）接管时可用
  `--no-worker-supervisor` 关闭（响应性探测不受影响）。由
  `tests/test_worker_supervisor.py` 守护。
- **响应性就绪判据**：「进程活着」不等于「能接活」。后台每 0.5s 并发短
  超时探测 worker，`/ready` 每次再做一次实时探测，至少一个 worker 有响应
  才 200；SIGSTOP / 线程池打满 / 死锁会在 0.4s 内被摘流量，恢复后自动接回。
  `/v1/health`、`/v1/metrics`、`/v1/sessions`、`/v1/models`、`/v1/stats` 的
  worker 调用全部并发 + 短超时，轮询与转发也会跳过无响应的 worker，不再
  把请求挂到 90s。新增 `activamoe_workers_responsive` 指标与
  `worker_health[].probe_ms`。由 `tests/test_responsive_readiness.py` 守护。
- **会话流式生命周期**：长 SSE（尤其慢客户端）生成期间每一步都会给会话
  续期并刷新 LRU 位置，正在生成的会话不会被 TTL/LRU 回收；池 proxy 也会
  同步给 master 的粘性绑定续期。断连时显式关闭 generator 立即释放会话锁，
  且 `recent` / `pos` / KV 三者在 `yield` 之后一起推进，不会留下「算了但
  没发出」的 token 污染重复惩罚。会话另有 `active` 生成计数，从 generator
  首次迭代到 close 一直受 TTL/LRU 保护——服务端被 TCP 背压卡在写响应时
  `_touch_session` 不运行，仅靠时间戳会误判为闲置（CI 快机器上实测慢流
  期间被 LRU 淘汰）；`list_sessions` 会带出 `active`。注意空闲 TTL 仍从
  服务端生成结束起算：
  客户端慢慢读已缓冲完的 SSE 不算会话活动。由
  `tests/test_session_stream_lifecycle.py` 守护。
- **反代后的客户端身份**：默认限流键是 TCP 对端 IP，nginx / ingress 后面
  所有用户会共享一个桶（实测 `--rate-limit 2` 下第二个客户端就 429）。
  显式开 `--trust-proxy` 后按 `X-Forwarded-For` **从右往左第 N 跳**
  （`--trusted-proxy-hops`，默认 1）取客户端 IP，限流与结构化日志
  `client_ip` 字段共用同一口径；任一项非法、超长、过多跳就整体回退到
  对端 IP，不会因伪造头给攻击者新桶。内部 worker 转发不透传 XFF。
  ⚠️ 开启前必须保证服务端口只对可信反代可达（网络策略/防火墙），
  否则客户端直连时自己写的最后一跳仍可绕过限流。默认关闭即安全默认。
  由 `tests/test_proxy_client_ip.py` 守护。
- **内部探活不污染业务指标**：池 supervisor 每 0.5s 探活 worker，`/ready`
  还会实时探测，`/v1/health`、`/v1/metrics`、`/v1/sessions` 也会向 worker
  聚合——这些内部链路曾经全被计成业务请求（实测 6 秒静置每个 worker
  `requests` 净增 12，延迟 p50 被压到 0.45ms）。现在 master 给内部调用
  带一次性随机 token（经环境变量交给 worker，常量时间比对 + loopback
  校验），worker 完全不计入 requests/errors/延迟/日志；客户端自带同名头
  会在转发时被剥离，无法借此让业务请求「隐身」。
  **指标口径**：`requests` 仍是总 HTTP 请求数（保证 `error_rate` 分母），
  但 `latency_ms` 分位**只统计生成类请求**，探活、抓取、管理端点与
  4xx 都不混入。`activamoe_request_latency_ms` 的 HELP 已同步。
  由 `tests/test_internal_probe_metrics.py` 守护。
- **统一限流器**：单进程与池改用同一个 LRU 滑动窗口限流器。原清理逻辑
  在桶数超 4096 时，单进程会把刚创建的当前 IP 空桶 pop 掉、append 写进
  孤儿 deque，实测全新 IP 连发 3 次全 200（限流被绕过）；池则按插入顺序
  一刀切删前 2048 个，活跃老 IP 的额度被静默刷新，连发两次都 200。
  现在每次访问刷新 LRU 位置与最后访问时间（含被 429 的访问），只按空闲
  回收；容量满且无过期项时**拒绝新键**并计 `rate_limit.over_capacity`，
  绝不淘汰活跃桶。`/v1/metrics` 的 `rate_limit` 字段可看跟踪键数、回收数
  与容量拒绝数，不含任何 IP 字面量。由 `tests/test_ratelimit.py` 守护。
- **请求体边界与延迟窗口口径**：`Transfer-Encoding: chunked` 以前会被当成
  0 字节 body 返回 200，客户端参数被静默丢弃且 chunk 残留被解析成下一条
  请求；CL+TE 歧义、超大 CL 拒绝后同样会污染 keep-alive。现在单进程与池
  共用 `http_body.read_body_bytes`，明确拒绝 TE / CL+TE / 超大 CL / 短读，
  凡是请求体未读完就响应的分支都回 `Connection: close` 并断连；正常 POST
  的 keep-alive 不受影响（实测同连接两个请求均成功）。另外延迟样本只留
  最近 4000 个，而 `sum_ms` 以前累计全部历史，导致 Prometheus summary
  的 `_sum/_count` 口径错位（20 万次 × 10ms 后平均延迟被报成 500ms 且随
  运行时长线性增长）；现在改为窗口内滚动和，两者始终同属一个窗口。
  由 `tests/test_body_boundary_and_latency.py` 守护。
- **Prometheus 告警闭环与反代流式**：前面几轮加的信号只在 `/v1/metrics`
  JSON 里看得到，`/metrics` 抓取端完全缺失（实测 14 个 TYPE），其中
  `rate_limit.over_capacity` 是「限流正在拒绝新客户端」的关键告警却无法
  配置规则。现在 `render_prometheus` 展开嵌套 `rate_limit` 为扁平
  gauge/counter，补齐 `draining`、`sid_bindings`、
  `worker_restart_failures_total`，并让单进程/池的指标**形状完全一致**
  （23 个 TYPE，告警规则可复用），实测两边集合无差异。
  SSE 增加 `X-Accel-Buffering: no`：nginx 默认 `proxy_buffering on` 会把
  事件攒成一次性响应，客户端看不到逐 token 流，服务端断连探测也会因
  网关保持连接而失效；池 `_pipe` 原样透传且不重复。CORS
  `Allow-Methods` 补 HEAD 以支持预检。
  由 `tests/test_prometheus_coverage.py` 守护。
- **取消请求不进延迟 SLI**：客户端 SSE 断连的耗时取决于「它何时断开」，
  不是服务端生成能力。实测 5 个正常 64-token 请求建立基线后再发 5 个
  只读 1 个事件就断开的请求，池模式 `p50` 从 52.21ms 掉到 **7.91ms**，
  `latency_ms.count` 从 5 涨到 10，告警阈值随之失效。现在 token 累加拆成
  `note_tokens`（总是调用，已发 token 如实计入 `total_tokens`），延迟样本
  只在「生成类路径 + 未被取消」时记录；`requests` 分母与
  `cancelled_total` 口径不变，summary 的 `_sum/_count` 仍严格同窗口。
  `activamoe_request_latency_ms` 的 HELP 已写明「完成且未被取消」。
  由 `tests/test_cancelled_latency.py` 守护。
- **连接空闲超时**：`ThreadingHTTPServer` 每条连接一个线程，默认 socket 无
  超时。实测挂 10 个空闲 keep-alive + 10 个半截请求行（slowloris），线程
  4 → 24，等 12 秒不回收，只有客户端 close 才降回 4。现在
  `--connection-timeout`（默认 60s，1~600）让每条连接设读/写空闲超时；
  到期时安静断连，不是 HTTP 请求故不进 requests/errors、不打 traceback。
  ⚠️ 配套修复：socket 设 timeout 后 Python 的 `recv` 会走 select 等待，
  连 `MSG_PEEK|MSG_DONTWAIT` 也会卡满 timeout——短超时下 SSE 首个 token
  后就被误判「客户端已走」，返回 200 却一个事件都没有。现在 `peer_fin()`
  临时切回 blocking 模式窥探再恢复 timeout，单进程与池共用唯一口径；
  SSE 写超时归入取消而非错误。
  由 `tests/test_connection_idle_timeout.py` 守护。
- **请求定界头歧义（CL/CL、TE/TE）**：`email.message.get()` 只返回第一个
  同名头，前端代理若取最后一个就是经典 CL/CL 走私。实测双 `Content-Length`
  (5,9) 被静默按 5 处理；(9,5) 则让服务端按 9 读而客户端只发 5 字节，
  线程白等 30 秒无响应；`Transfer-Encoding: identity` + `chunked` 双头时
  只看到 identity，chunked 被忽略，又退化成「请求体静默丢弃、200 用默认
  参数生成」；HTTP/1.1 不带 Host 标准库也不校验直接 200。现在两个 handler
  在 `parse_request` 后统一过 `check_framing`，重复不同值 CL / 重复 TE /
  非 identity TE+CL / HTTP/1.1 缺 Host 一律 400 + `Connection: close`；
  RFC 7230 允许的「重复且完全相同的 CL」与 `identity` TE+CL 仍按历史
  契约正常处理。由 `tests/test_header_framing.py` 守护。
- **Expect: 100-continue 预检**：标准库 `handle_expect_100()` 默认无条件
  发 100；实测叠加重复 CL 时客户端先收到 `100 Continue` 再收到 `400`，
  等于先承诺接收 body 又反悔（RFC 7231 §5.1.1 明确要求打算拒绝时不发
  100）。现在两个 handler 覆盖该方法，在发 100 前跑一遍**不重复计数**的
  framing / 排空 / 鉴权预检，失败直接统一 JSON 错误 + `Connection: close`
  且不发 100；通过的 100 Continue 也带 `X-Request-Id`。限流与并发上限
  仍由 `_gate` 处理，避免一次请求消耗两次额度。
- **`/v1/health` 两种部署形态契约对齐**：池模式此前完全没有 `sessions`
  字段，`--workers` 下运维看不到活跃会话数/容量/TTL；也没有 `mode`。
  现在池从 `worker_health[]` 聚合 `active/limit/ttl_s`（实测 2 worker
  各 2/1 个会话时上报 3），单进程显式报 `mode=single-process`；
  `sticky-session` 作为真实部署能力差异保留在池的 features 里。
  由 `tests/test_expect_and_health_contract.py` 守护。
- **身份/凭证头的重复歧义（真实限流绕过）**：`--trust-proxy --rate-limit 2`
  下，客户端在**第一个** `X-Forwarded-For` 头伪造 `192.0.2.1/2/3`、可信代理
  把真实 `10.0.0.1` 追加到**第二个** XFF 头时（nginx 的实际行为），
  `client_ip()` 原先用 `headers.get()` 只看到第一个：三次请求全部 200，
  每换一个伪造 IP 就得到一个新限流桶，访问日志也全是伪造地址。现在按出现
  顺序合并所有 XFF 值为同一条 hop 链再取右侧第 N 跳，任一侧跳非法仍整体
  回退对端 IP；实测三次请求变成 `[200, 200, 429]`、日志记录真实 IP。
  同理，重复 `Authorization`（服务端按第一个鉴权、代理可能按最后一个）、
  重复 `Host`、重复 `X-Request-Id`（日志关联对不上）一律 400；framing
  预检失败时不回显有争议的上游 rid，改用服务端兜底 id。
  由 `tests/test_identity_headers.py` 守护。
- **流式失败可观测性与延迟分位口径收口**：`_stream` 生成期异常时 SSE
  响应头已是 200，但仍写 `data: {"error": ...}` 并让 `errors_total` +1
  ——访问日志却记 status=200/level=info，错误涨了却查不到对应行；池 master
  的 `_pipe` 只看 `r.status>=400`，worker 夹在 200 SSE 里的 error 事件它
  完全看不到。现在两边都把访问日志标成 500 + `error` 字段 + level=error
  （HTTP 层 200 是 SSE 协议要求，不变），池 master 同步 `note_error`。
  另外把延迟分位条件统一为「2xx 成功完成、未取消、无 error 事件」：
  此前 `/v1/generate` 的 400 参数错误也进样本，实测 5 个 0.22ms 的 400
  把 p50 从 null 拉到 0.22，与「401/404/429 不进分位」自相矛盾。
  `activamoe_request_latency_ms` 的 HELP 改为「成功完成且未被取消」。
  由 `tests/test_stream_failure_observability.py` 守护。
- **请求体媒体类型契约（415）**：实测 `POST /v1/generate` 带合法 JSON body
  但 `Content-Type` 写成 `text/plain` / `application/x-www-form-urlencoded`
  / 缺失时，单进程与池都返回 200 并把 body 当 JSON 解析——客户端声明与
  服务端解析不一致，前端按 CT 做的 WAF/过滤可被绕过。池更隐蔽：
  `_worker_call` 默认头是 `application/json`，master 会把客户端 CT
  静默重写后再转发，worker 根本看不到原始声明。现在有 body 的请求只接受
  `application/json`（大小写不敏感、允许 `; charset=...`），缺失/不符回
  415 + `Connection: close`（body 未消费，不留残留请求）；重复
  `Content-Type` 头按既有歧义口径回 400；无 body 的 GET/HEAD/OPTIONS
  不受约束。声明超大 CL 仍优先报「请求体过大」，不破坏既有错误契约。
  由 `tests/test_content_type_contract.py` 守护。
- **解析失败响应契约（状态行与断连）**：标准库把解析失败时的
  `request_version` 留成 `HTTP/0.9`，`send_response_only()` 因此**不发状态
  行**——实测畸形请求行只回一段裸 JSON body，urllib 直接 `BadStatusLine`。
  两词请求行 `GET /live\r\n\r\n` 被当 HTTP/0.9 放行到 `do_GET`，同样回
  裸 JSON。另外 `parse_request` 在版本解析成功后就把 `close_connection`
  置 False，而 431（超长头）发生在其后：70KB 残留被 keep-alive 循环当成
  下一条请求，实测第二个无状态行的 400 直接拼在第一个 body 后面。现在两个
  handler 的 `send_error` 强制 `request_version=protocol_version` 与断连，
  `parse_request` 成功后对 HTTP/0.9 明确回 505；400/414/431/501/505 一律
  完整 HTTP/1.1 状态行 + JSON 错误 + `Connection: close`。HTTP/1.0 客户端
  仍保持 200 兼容。由 `tests/test_malformed_request_status_line.py` 守护。
- **批量流式 B=1 的「零步却生成了文本」**：`batch_generate` 的
  `goes_strict = strict or B == 1` 分支完全不调用 `on_step`，实测
  `/v1/batch_generate` 带 `stream=true` 且单条 prompt 时 SSE 一个
  `batch.chunk` 都没有，只有 `done(steps=0, texts=["the "])` + `[DONE]`，
  `total_tokens` 也因 `emitted=0` 漏记；池模式同样复现。现在
  `ActivaMoE.generate` 增加可选的 `on_step(step, [token])`，在
  `stream_generate` 迭代中**逐 token 实时**回调（回调抛断连异常可立即
  中断生成，实测第 1 步就停、不是攒完补发），`strict` 分支在 B=1 时
  透传；B>1 且库 API 直接带回调时按最短长度补推。修后 B=1 得到 4 个
  chunk、`steps=4`、token 序列与非流式完全一致、total_tokens 如实入账；
  B>=2 的批量前向路径不变。顺带把批量流式失败补齐 `_status=500` /
  `_log_error`，与 `_stream` 同口径。由 `tests/test_batch_stream_strict.py`
  守护。
- **池聚合降级不得伪装成成功**：实测 `--workers 2`、两个 worker 各持 1 个
  会话再全部 `SIGSTOP` 时，`/v1/sessions` 把每个 worker 的超时异常吞成
  `None`，返回 `200 {"object":"list","data":[],"workers":2}`——明明有活跃
  会话却报「空列表且成功」；`/v1/metrics` 的 `per_worker` 两项都是
  `{"error":"timed out"}` 而 master 仍 `errors=0`，Prometheus 端无告警信号；
  `/v1/health` 的 `sessions.active` 只是「可见会话数」也易被误读成总数。
  现在全部 worker 不可用时 `/v1/sessions` 回统一 503（计入 errors），部分
  不可用时 200 但带 `degraded` / `unavailable_workers` / `workers_responded`
  且 data 只含成功 worker；`/v1/metrics` 带 `per_worker_unavailable` 与
  `aggregation_unavailable`；`/v1/health.sessions` 带 `partial`。新增
  `activamoe_aggregation_unavailable_total` counter（单进程恒 0，两种部署
  形态的 `/metrics` TYPE 集合仍一致），可对「查不到 worker」这类降级告警。
  正常态不出现任何降级标记，恢复后自动清除。由
  `tests/test_aggregation_degradation.py` 守护。
- **池上游断连不得破坏响应边界、也不得伪装成成功**：用假上游精确复现
  三类故障。非流式 worker 声明 `Content-Length: 100` 只发 6 字节就关闭时，
  `_pipe` 的 `send_response(200)` 已缓存状态行但未 flush，`r.read()` 抛
  `IncompleteRead` 后外层 502 又追加一条 —— 客户端实测收到
  `HTTP/1.1 200` 与 `HTTP/1.1 502` 拼在同一响应里，且 200 缺
  `Content-Length`，keep-alive 挂死。SSE worker 发 1 个 token 后提前关闭时
  `readline()` 只返回 EOF，master 记成 `errors=0 / cancelled=0 / status=200`，
  把上游故障伪装成成功。另外三处 `worker 不可用: {e}` 把
  `IncompleteRead(...)` 内部异常文本回给客户端。现在 `_pipe` 非流式读失败
  清 `_headers_buffer`；`end_headers` 后记 `_response_committed`，已提交的
  SSE 只补 error 事件、绝不写第二条状态行；SSE 缺 `data: [DONE]` 且非
  客户端取消时记 502；502 统一固定文案 + `Connection: close`，内部异常
  只在 verbose 下打服务端日志。
  顺带修掉**靠 GC 才关的探活连接**：`ping_worker` 超时时
  `HTTPConnection` 未 close，supervisor 每 0.5s × N 并发探测会持续产生
  `unclosed socket` 警告（非 CPython 上就是真 fd 泄漏）；`_worker_json`、
  `_pipe`、各聚合 `one()` 也统一 `try/finally` 关闭。由
  `tests/test_pool_upstream_disconnect.py` 守护（含「修复前 40 个未关闭
  socket、修复后 0 个」的回归断言）。
- **100 Continue 不能被当成「最终响应已提交」**：上一轮给池
  `end_headers` 加 `_response_committed` 时无条件置 True，而
  `handle_expect_100()` 也走 `end_headers()`。实测
  `Expect: 100-continue` + worker 不可用时，客户端只收到
  `HTTP/1.1 100 Continue` 再接一段裸 `data: {"error":...}`，**没有最终
  HTTP 状态行**（urllib 直接 BadStatusLine）。现在 `end_headers` 检查
  `_headers_buffer` 首行，100/102/103 这类中间响应不算提交；只有最终
  响应才置位。修后 Expect + 上游断连得到 `100 Continue` + 完整
  `502 Bad Gateway`（带 Content-Length 与 `Connection: close`）；
  Expect + SSE 上游断连仍是 `100` + `200` + error 事件，不追加第二条
  最终状态行；Expect + 正常生成两种部署形态都一次请求、零错误、延迟
  样本 +1。由 `tests/test_pool_upstream_disconnect.py` 的
  `TestExpect100FinalStatusLine` 守护（修复前该组第 1 项必失败）。
- **Expect 预检必须覆盖请求体大小与媒体类型**：实测
  `Expect: 100-continue` + `Content-Length: 99999999` 会先回
  `100 Continue` 再回 `400 请求体过大`，`Content-Type: text/plain` 会先回
  `100 Continue` 再回 `415` —— 服务端说「发吧」然后拒收，客户端可能已
  上传大段 body，违反 RFC 7231 §5.1.1，也与同一处已修好的「重复 CL /
  缺 Host / 错误 Bearer 不发 100」口径不一致。单进程与池均复现。现在
  `http_body.check_body_limits()` 是唯一的头级 body 限制入口（大小上限
  在媒体类型之前，声明超大 CL 仍优先报「请求体过大」），
  `read_body_bytes` 与两个 `_expect_reject_reason` 共用；预检顺序保持
  `framing → 排空 → 鉴权 → body 限制`，未鉴权请求仍先看到 401，不会由
  415 提前暴露请求体契约。修后上述请求都是**零个 100**、一条最终状态行
  + `Connection: close`，残留 body 不被 keep-alive 当成下一条请求；合法
  Expect 仍是 `100 + 200` 且计数不重复。由
  `tests/test_expect_body_preflight.py` 守护（换回旧预检时该组 8 个子
  用例失败）。
- **HEAD / OPTIONS 不得绕过准入闸门**：实测 `--rate-limit 2` 下连发 3 个
  `HEAD /v1/models` 全是 405、没有 429；`OPTIONS` 同理；开启 api_key 时也不
  校验，排空期也不返回 503。根因是 `do_HEAD` / `do_OPTIONS` 直接
  `send_response` → `end_headers`，完全不跑 `_gate`，而 do_GET / do_POST 都跑，
  前面建立的「限流唯一口径」被两个方法整体绕过。现在单进程 `_gate` 增加
  `require_auth` 参数，池新增 `_gate_common`：HEAD 完整检查，OPTIONS
  **免鉴权**（CORS 预检按规范不携带 Authorization，要求鉴权会让跨域调用
  全部失败）但限流与排空照常生效。配套两处：
  * HEAD 的错误响应按 HTTP 语义不带 body —— `_json` 在 `command == HEAD`
    时把 body 置空、`Content-Length: 0`，否则客户端不读残留字节会污染同一
    keep-alive 连接上的下一次响应解析；
  * `_cors` 加 `Access-Control-Max-Age: 600`，浏览器缓存预检结果，避免每次
    跨域请求都消耗一次限流额度。
  修后第 3 个 HEAD → 429 带 `Retry-After` 且无 body；OPTIONS 预检在开启
  api_key 时仍 204；HEAD 业务路径无凭证 → 401；探活路径连发 5 次不消耗额度；
  HEAD 错误后同连接 GET 正常解析。由 `tests/test_head_options_gate.py` 守护
  （移除 gate 时 6 项失败），`tests/test_http_methods.py` 的旧 HEAD 用例已
  同步到新鉴权契约。
- **标准库错误路径不得绕过限流**：实测 `--rate-limit 2` 下连发 5 个
  `PUT` 得到 5 个 501，畸形请求行得到 5 个 400，70KB 超长头得到 5 个
  431，两词请求行（HTTP/0.9）得到 5 个 505，重复 Content-Length 得到 5 个
  400 —— 一次 429 都没有。这些响应走 `BaseHTTPRequestHandler.send_error()`
  或在 `parse_request()` 里 `_err` 后 `return False`（标准库随后直接
  return，不会再调 send_error），完全不经过 do_* 方法，前面建立的「限流
  唯一口径」被整类错误请求绕过。现在 `ratelimit.check_error_path()` 是这类
  路径的唯一兜底：与业务路径共用 `client_ip()` 口径（含 `--trust-proxy`
  的 XFF 链）和同一个 `SlidingWindowLimiter` 实例，超限时返回与
  `_PoolState.gate` 同形的 `(429, message, retry_after)`。两个 handler 的
  `send_error` 与新增 `_early_error`（两个 parse_request 早退分支）都接它；
  429 带 `Retry-After`、`Connection: close`、`X-Request-Id`、JSON 错误体且
  只有一条状态行。`limit<=0` 表示不限流，由 `limiter.check` 自己决定，不
  重复语义；排空期这类请求直接 503。这里不豁免探活路径：无法可靠解析
  路径的畸形请求本就不该免费。修后五类入口都是「前两次原生错误、第 3 次
  429」，`--rate-limit 0` 时全部保持原生状态码；计数不重复（3 个错误请求
  → `requests+4` 含抓取、`errors+3`）；`--trust-proxy` 下不同 IP 各 1 次不
  误伤、同 IP 第 3 次 429。由 `tests/test_error_path_ratelimit.py` 守护
  （移除兜底时 14 项失败）。
- **准入闸门只能有一份实现**：实测 `--api-key SEC` 下
  `DELETE /live`、`/v1/health`、`/ready`、`/metrics` 在单进程返回 **404**
  （未知路径），在池返回 **401**。根因是池 `do_DELETE` 的鉴权写成
  `if st.api_key and not _auth_ok(...)`，漏了 `path not in HEALTH_PATHS`
  豁免，而 do_GET / do_POST / do_HEAD 都有；「探活端点免鉴权、免限流」
  的既有口径在池 DELETE 上被破坏。更麻烦的是 gate + 鉴权 +
  `Retry-After` 这段在池里被抄了 4 遍，每抄一次就可能漂一次。现在池
  `_ProxyHandler._gate_common(path, require_auth=True)` 是唯一入口，
  do_GET / do_POST / do_DELETE / do_HEAD / do_OPTIONS 全部调用；单进程继续
  用 `_gate`。修后两种形态一致：探活路径 DELETE 都是 404、不消耗额度，
  业务路径无凭证 401、带凭证 404，真实会话创建→删除→重复删除 404 与
  限流 429 + `Retry-After` 都不变。由
  `tests/test_delete_gate_contract.py` 守护，含源码级断言「四个 do_* 都走
  `_gate_common`」，换回旧写法时 6 项失败。
- **准入顺序与 Expect 预检的限流闭环**：三处实测（单进程与池对比复现）
  * `--api-key SEC --rate-limit 2` 下连发 3 个无凭证 POST：单进程
    `401/401/401` 且**完全不消耗额度**（`_gate` 把鉴权放在限流之前，401
    直接 return），随后 3 个带凭证请求仍 `200/200/429`；池 `401/401/429`。
    单进程等于对未认证洪泛不限流。现在单进程 `_gate` 与池
    `_gate_common`（`st.gate` 先于 auth）同序：**排空 → 限流 → 鉴权**。
  * `Expect: 100-continue` 叠加重复 CL / 错误 CT / 超大 CL / 错误 Bearer
    时，预检在 `handle_expect_100` 里直接拒绝并 `return False`，标准库不
    调用 do_*，`_gate` 永不运行 —— `--rate-limit 2` 下连发 5 次全是
    `400/401`，没有一次 429。现在拒绝分支过一遍 `check_error_path`。
  * 反过来，预检**通过**时服务端先发 `100 Continue` 承诺接收 body，
    客户端上传完才在 `_gate` 被限流（第 3 个合法 Expect 是 `100 + 429`），
    白费最多 1 MiB 上行，同样违反 RFC 7231 §5.1.1。现在通过分支也消耗
    一次额度，并用 `_expect_rate_checked` 让 `_gate` / `st.gate` 跳过重复
    扣减；排空与鉴权检查不受该标记影响。修后合法 Expect 是
    `100+200 / 100+200 / 429`（末次**不发 100**），拒绝型是
    `原生错误 / 原生错误 / 429`，429 都带 `Retry-After` 且只有一条状态行。
  `--rate-limit 20` 下 3 个合法 Expect 的 `requests+4`（含抓取）、
  `errors+0`、`latency_count+3`、`total_tokens+6`，证明每请求恰好一次额度、
  无双重计数。由 `tests/test_gate_order_and_expect_ratelimit.py` 守护。
- **JSON 非有限数值不得打穿 HTTP 层**：`1e999` 是合法 JSON 数字语法，
  但 `json.loads` 把它解析成 `float('inf')`，`_int_field` 里的
  `int(inf)` 抛 **OverflowError**（不是 ValueError 子类），绕过 do_POST
  的 `except (TypeError, ValueError)` 冒到 socketserver —— 单进程连接直接
  断开、零响应且打一屏 traceback，池里 worker 线程炸掉使 master 返回
  502 并误报「worker 不可用」。`Infinity` / `-Infinity` 字面量同理。
  原有 `math.isfinite` 检查放在 `int(raw)` **之后**，非有限值永远走不到
  那里。现在非有限值在 `int()` 之前拦下，异常兜底补 `OverflowError`。
  顺带统一整数字段类型契约：`max_new_tokens: "16"` 过去被宽松
  `int(str)` 接受（200），而同请求的 `seed: "1"` 被严格模式拒绝（400）；
  `max_new_tokens: null` 更被 `req.get()` 当成「字段没出现」静默用默认
  16 生成。现在 `_int_field` 用 sentinel 区分缺省与显式 null，只接受
  int / 有限 float（拒 bool、str、None、容器），与
  `SamplingParams.from_dict(strict=True)` 同口径；有限整值 float
  （16.0）、整数、别名与范围检查不变。全部 6 个调用点（普通生成、
  sessions、batch 的 n/seed/seeds、max_tokens 别名）在单进程与池下都
  返回 400 中文提示、无 traceback、后续请求正常。由
  `tests/test_json_numeric_contract.py` 守护，换回旧实现时 36 项失败。
- **畸形请求也必须写访问日志**：`--log-json` 下发一个畸形请求行
  （`GARBAGE`），客户端收到正常 400、`requests`/`errors` 也照常入账，
  但结构化日志**一行都没有**，stderr 反而多出一段
  `AttributeError: '_Handler' object has no attribute 'path'` 的
  traceback。根因是 `_finish_one` 里
  `getattr(self, "_log_path", self.path)` 与
  `getattr(self, "_method", self.command)` 的**默认参数会被立即求值**；
  标准库 `parse_request` 只在成功解析请求行后才设置 `path` / `command`，
  畸形行在设置之前就 `send_error(400)` 并 `return False`。异常点位于
  `end_request()` 之后、`access_log.log()` 之前，于是 `note_tokens`、
  延迟记账和访问日志整段被跳过。其它错误路径（HTTP/0.9、431、501、
  重复 CL）请求行解析成功过，反而都有日志，正好掩盖了唯一丢日志的
  入口，也与上一轮刚补的「标准库错误路径限流兜底」形成「计数有、
  日志无」的可观测性黑洞。现在两个 handler 都改成惰性安全取值，缺失
  时回退 `_begin()` 预置的 `/` 与 `-`。修后 6 类畸形请求各恰好 +1 行
  日志（status/method/path/request_id/level 正确）、零 traceback、
  `in_flight` 不泄漏、后续正常生成与延迟样本不受影响。由
  `tests/test_malformed_access_log.py` 守护，含源码级断言禁止再次出现
  `getattr(..., self.path)`；换回旧写法时 8 项失败。

  顺带用嵌入式稳定排空窗口做了一次 18 入口 × 两种部署形态的矩阵差分
  （`/live`、`/ready`、`/metrics`、`/v1/health`、未知方法、OPTIONS、
  DELETE、畸形行、HTTP/0.9、超长头、Expect 等），**零 DIFF**：
  `/ready` 503 摘流量、`/live` 与 `/metrics` 200、新业务请求 503、
  OPTIONS 预检 204、DELETE 探活 404，单进程与池完全一致。
- 凭据优先读 `ACTIVAMOE_API_KEY` 环境变量；显式 `--api-key` 仍兼容但
  会出现在 `ps` / 容器 inspect 里，不推荐。
- Docker / Compose / K8s 基线见 `Dockerfile`、`docker-compose.yml`、
  `deploy/k8s-production.yaml`；由 `tests/test_production_probes.py` 守护。

> 「运维面达标」不等于「引擎生产级」。未完成的硬门槛与验收标准见
> `PRODUCTION_READINESS.md`。

## 5. 起 HTTP 服务

```bash
activamoe serve --model ./served_model --port 8080 --backend mmap --budget 1

# 多进程池：绕开 GIL，让并发真正吃到多核（worker 数 ≤ CPU 核数）
activamoe serve --model ./served_model --workers 2 --port 8080
activamoe selftest-pool --model ./served_model --workers 2
activamoe bench --model ./served_model --workers 2 --requests 60 --concurrency 8
```

`--workers N` 会起 N 个独立 worker 进程，每个独占 BLAS 单线程；
无状态请求轮询分发，有状态会话按 `session_id` 粘性路由到同一
worker（KV 在进程内，不能随机分发）。会话绑定表在 master 内存里，
master/worker 重启即丢。

池模式与单进程共用同一套对外契约：`/v1/health` 也带 `version` /
`license` / 完整 `features`；`/v1/health`、`/health`、`/` 一律免鉴权
免限流；`stream` 等布尔字段只接受 JSON 布尔；`DELETE` 不存在的会话
返回 404；`requests` / `errors` / `error_rate` 口径一致；`--session-ttl`
与 `--session-limit` 会转发给每个 worker，`GET /v1/sessions` 聚合展示。
只有 worker 真的返回 `text/event-stream` 时 proxy 才按 SSE 透传，错误
响应始终带 `Content-Length` 正常返回。`serve_pool(blocking=False)` 的
`shutdown()` 会级联停掉 worker。

`/v1/health` 的 `worker_health[]` 带每个 worker 的 `pid`，便于运维
与故障注入精确定位进程。master 的粘性绑定表按最后访问时间惰性回收
（比 worker TTL 多留 1s 余量），worker 返回 404 或 `DELETE` 成功时
同步解绑，所以
`/v1/metrics` 的 `sid_bindings` 不会在会话过期后一直挂着；容量上限
不再一刀切删掉活跃绑定。由 `tests/test_pool_bindings.py` 守护。
池契约其它部分由 `tests/test_worker_pool.py` 与
`activamoe/e2e_pool.py` 的 24 项池自检守护。

```bash
curl -s http://127.0.0.1:8080/v1/health | python -m json.tool

curl -s -X POST http://127.0.0.1:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO: ","max_new_tokens":16}' | python -m json.tool

# SSE 流式
curl -N -X POST http://127.0.0.1:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO: ","max_new_tokens":8,"stream":true}'

# 多轮会话（复用 KV，不再重复 prefill）
SID=$(curl -s -X POST http://127.0.0.1:8080/v1/sessions -d '{}' \
      | python -c 'import sys,json;print(json.load(sys.stdin)["session_id"])')
curl -s -X POST http://127.0.0.1:8080/v1/generate \
  -d "{\"session_id\":\"$SID\",\"prompt\":\"ROMEO: \",\"max_new_tokens\":8}"

# 采样 + chat 兼容
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"ROMEO: "}],
       "max_new_tokens":8,"temperature":0.8,"top_p":0.9,"seed":7}'
```

**服务契约**：每个请求有唯一响应 id（普通 `gen-N`、chat `chatcmpl-N`，
并发下也不会重复）；`usage` 同时给 `prompt_chars`、`prompt_tokens`、
`completion_tokens`、`total_tokens`。`GET /v1/models` 会带
`engine_version` 与 `license`。`/v1/stats` 与 `/v1/metrics` 的 `requests`
是**总 HTTP 请求数**，`errors` 覆盖所有 4xx/5xx（含鉴权失败、未知路径、
并发/限流超限），所以 `error_rate` 始终在 0..1。`total_tokens` 也计入
SSE 流式与批量流式**实际发出**的 token（命中 EOS 提前停止时只算已发出的），
单进程与 `--workers` 池口径一致。5xx 只回通用错误文案，
内部异常仅在 `--quiet` 未开启时打服务端日志，不回传客户端。
`DELETE /v1/sessions/<id>` 删不存在的会话返回 404，成功返回
`{"deleted": true}`。这些由 `tests/test_service_contract.py` 守护。

护栏（可选）：`--api-key KEY`、`--rate-limit 120`、`--max-concurrency 16`。
鉴权用 `Authorization: Bearer KEY`（常量时间比较）；探活路径
`/v1/health`、`/health`、`/` 一律免检且不消耗限流额度，其余路径仍需鉴权。

`HEAD` 可用于这三个探活路径（200、无响应体），其余路径返回 405 并带
`Allow` 头。未知方法（PUT/PATCH/…）不再回标准库的 HTML 501，而是统一
的 JSON 错误 + CORS，并计入 `requests` / `errors`，所以错误率能看到它们。
`health.features` 列全了 `strict`、`split`、`batch_stream` 等实际能力。
由 `tests/test_http_methods.py` 守护。

**请求参数契约**：非法值一律返回 400 并带中文原因，不会静默钳制、
也不会漏成 500。`max_new_tokens`（或 `max_tokens`）范围 **1..1024**；
`seed` 为 0..2147483647；`temperature` 0..5、`top_p` 0..1、
`repetition_penalty` 1..3。`NaN` / `Infinity`、非整数小数、
布尔型整数、非 JSON 对象的请求体都会被拒绝。`session_id` 必须是
**非空字符串**（空串以前会被静默当成无状态请求），`/v1/batch_generate`
的 `split` 只接受 JSON 布尔值。

`BatchEngine.batch_generate` 库 API 同样不再静默钳制
`max_new_tokens`（统一要求 1..1024），`seeds` 会在进入任何路径之前
校验等长与元素取值，避免 `strict` 路径抛 `IndexError`。

CLI 的 `-n` / `--temperature` 与 HTTP 同范围（1..1024、0..5），越界
exit 2；`-n 0` 不再静默返回空文本。`eos_token_id` 无论来自 CLI、
HTTP 还是 `runtime_config.json` 都必须落在词表大小内，`stop` 不能含
空串——这两类值以前会被静默忽略，让客户端误以为设了停止条件。
由 `tests/test_cli_and_stop_bounds.py` 守护。

`temperature` / `top_p` / `repetition_penalty` 等数值字段只接受
**JSON 数字**：`true` 会被 `float(True)` 当成 1.0、字符串 `"0.8"` 会被
静默转换、`top_k: 2.7` 会被 `int()` 截成 2 —— 这些现在一律 400。
`top_k` / `repetition_window` / `seed` 还要求是整数。
内部/离线实验用的宽松模式（`strict=False`）仍保持历史钳制行为不变。

`stream` / `strict` 只接受 JSON 布尔值（字符串 `"false"` 会返回 400，
不会被当成 true）；chat `messages` 的 `role` / `content` 必须是字符串，
`POST /v1/sessions` 的 `seed` 同样严格校验。请求体声明
`Content-Length` 却不发完会安静收尾，不会挂住线程或在服务端打
traceback。这些由 `tests/test_http_validation.py` 与
`tests/test_request_hygiene.py` 在 CI 中守护。

## 4b. 会话生命周期与配置校验

会话是**进程内 KV 状态**，按 `session_id` 复用。空闲超过 TTL 的会话
会被回收，每次访问（含 `_get_session`）续期；`GET /v1/sessions` 报出的
`ttl_s` / `limit` 就是真实生效值。

```bash
activamoe serve --model ./served_model --session-ttl 300 --session-limit 32
```

- 默认 `ttl_s=600`、`limit=64`；超出上限按 LRU 淘汰最久未用的会话。
- `--workers > 1` 时同样转发给每个 worker，并靠 `session_id` 粘性路由。
- 过期后带该 `session_id` 生成会返回 404（错误文案不带引号）。
- 注意 `--cache-policy session_ttl_pin` 是**专家缓存替换策略**的名字，
  与这里的会话 TTL 无关。

`runtime_config.json` 在加载时做快速失败校验：缺字段会明确写出字段名
与可用别名；`vocab_size` 与 `chars` 长度不符、`chars` 重复、
`num_experts_per_tok > num_experts`、`eos_token_id` 越界等都会给出
可操作的中文错误（exit 2），不会等权重加载或前向时才炸，也不会打
traceback。

`manifest.json` 同样在加载时校验：顶层必须是对象、`slot_bytes` 合法、
`shards` 长度等于 `L × E`、每项 `sha256` 是 64 位十六进制且 `bytes`
为正整数；`verify` / `quantize` 还要求它必须存在。极短的分片文件会
明确报出「分片 LxEe 不完整」，而不是 `struct.error` / `IndexError`
traceback。这些由 `tests/test_manifest.py` 守护，新模块也随 wheel 分发。

`dense.npz` 也会在加载时按 `runtime_config.json` 逐张量核对形状
（`tok_emb`、`pos_emb`、`head`、各层 `Wq/Wk/Wv/Wo`、`router`、
`ln1.g/ln2.g`、`ln_f.g`）：畸形权重不再到前向才炸 `matmul` /
`IndexError`，也不会静默变成另一个词表或更少的专家数。以上由
`tests/test_sessions_and_config.py` 与
`tests/test_sampling_and_weights.py` 守护。

`shutdown()` 会先停调度器线程再关服务，`serve(blocking=False)` 嵌入式
用法不会留下 daemon 线程。

## 5a0. 透明自动攒批（默认开）

普通 `/v1/generate` 并发到达时，服务会在 4 ms 窗口内把同构请求自动
合成一个专家分组批次，结果再拆回各响应——**客户端什么都不用改**。
`health` / `/v1/metrics` 里可看 `dynamic_batch` 统计。

```bash
activamoe serve --model ./served_model --port 8080          # 默认开
activamoe serve --model ./served_model --no-dynamic-batch    # 纯低延迟单请求
activamoe serve --model ./served_model --batch-window-ms 8 --batch-max 16
activamoe bench-dynamic --model ./served_model --concurrency 8 --repeats 9
```

实测并发 4~8 请求约 **2.1~2.3×**、逐 token 全一致（含不同 seed 的采样）；
代价是单请求多等 **2.8~6.7 ms**。会话、SSE、`strict` 请求自动降级走原路径。
注意 `--max-concurrency` 会限制攒批组大小。历史吞吐数字都是无攒批条件下
测的，复现旧基线请加 `--no-dynamic-batch`。

`submit` 超时降级（`fallback_timeouts`）后，调度器会把没人等的任务标记
为放弃并在各阶段剔除，计入 `abandoned_dropped`，不再把它算到底也不把
它计进 `requests` / `completed`；`/v1/health` 的 `dynamic_batch` 可直接
看到这两个字段。continuous 的空转循环也不再虚增 `iterations`。
由 `tests/test_scheduler_abandon.py` 守护。

## 5a. 批推理（MoE 分组专家）

```bash
curl -s -X POST http://127.0.0.1:8080/v1/batch_generate \
  -H 'Content-Type: application/json' \
  -d '{"prompts":["ROMEO: ","JULIET: ","HAMLET: "],"max_new_tokens":16}'

activamoe bench-batch --model ./served_model --batch-size 8 --workers 1 \
  --out batch_bench.json
```

把 batch 内 token 按专家分组，每层最多 `E` 次 GEMM 而不是 `B*k` 次：
B=16 省 89%、B=64 省 97%。单 worker 下相对并发逐请求约 3~4.5×，
2 worker 池下约 1.5~2.3×（池已把并发基线拉满）。
`--workers N` 时加 `"split":true` 可把 batch 拆到多 worker，
墙钟再降约 23 ms，但 GEMM 去重收益会从 85.6% 降到 75.1%。

greedy 下与逐请求**逐 token 一致**；采样模式传 `seeds`（逐请求独立
随机流）也逐 token 一致，不传则共享随机流、不等价；
要严格一致用 `"strict":true`。加 `"stream":true` 走批量 SSE（每步一个
事件含所有请求 token，结尾 `[DONE]`），与 `strict` 互斥。上限 64 prompts。

## 5a1. 迭代级连续批处理（可选）

```bash
activamoe serve --model ./served_model --scheduler continuous
activamoe bench-scheduler --model ./served_model --case spread --repeats 7
```

`--scheduler`：`dynamic`（默认，静态攒批）/ `continuous`（迭代级）/
`off`（逐请求）。continuous 每步 decode 重新组批，**不同
`max_new_tokens` 的请求能混在同一批**，短请求达到自己的长度就立即返回，
新请求下一个 iteration 就能插队。

实测（16 并发、逐 token 全一致）：长度分散负载 402 → **186 ms**
（相对静态攒批 −54%）；全 16 token 负载 −10.5 ms、7/7 更快；
但「8 短 + 8 长」两档混合负载反而 **+15.8 ms、0/7 更快**，
短请求 p50 从 42 ms 涨到 65 ms。所以**默认仍是 dynamic**，
continuous 适合长度参差的流量，别当成全面升级。

`--join-window-ms`（默认 2，硬上限 20）是冷启动聚合静默期，
用来避免 scheduler 线程占着 GIL 把同时到达的请求饿成第二波。

## 5a2. 可选 C 整数 GEMM（实验，默认关）

```bash
activamoe generate --model ./model_int4_tensor --weight-mode packed \
  --gemm-backend int8 --stats
```

wheel 里带一份 `native/amoe_gemm.c`，运行时用 `cc` 现场编译（无编译器
自动退回 fp32）。它把 int8 权重直接在整数域乘加、不展开成 fp32，
数值与量化目录逐 token 一致——**但实测比 OpenBLAS fp32 还慢 30~47%**，
所以默认 `fp32`，这个开关只是给有 VNNI 的机器 / 更大矩阵做验证用。
别当成加速功能。详见 `DEPLOYMENT.md` 第八轮。

## 5a3. 可插拔缓存策略（0.1α 收口）

```bash
activamoe serve --model ./served_model --cache-policy lfu_online
```

可选 `lru`（默认）/ `fifo` / `lfu_online` / `shallow_first` /
`session_ttl_pin`，`health` 会声明当前值。它与 `research/policy_ab.json`
的离线 A/B **共用同一份替换决策**（`VictimSelector`），但上一轮 A/B 已
判定本负载下策略收益有限，所以**默认没变**；换策略只改驻留顺序，
输出与默认逐 token 一致。`lfu_oracle_pin` 含未来信息，仅离线可用。

## 5a4. 复现全部研究实验

```bash
python research/run_research.py     # trace 账本 + 六种策略 A/B
python research/run_phase2.py       # 门控 / 分组 / 全因子 / 偏移表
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
python research/verify_all.py       # 148 项口径 + 同源 + 往返 + 接入层 + 内核 + 链路 + 契约 + 融合 + 鲁棒性 + 分片 + 语义 + attn + 元数据 + 完整结构 + 静态前置自检
```

一页索引见 `research/repro_index.md`；**跨硬件门槛的施工图**见
`research/GPU_MIGRATION.md`（E1–E9 全部尚未执行）。

**全部是 CPU / tiny 模型的 (c) 类观测，没有 GPU 实测、没有下载或加载
真实大模型权重**；冷/热页对照在本容器失败、预取注入延迟是解析式仿真、
4 套命名用合成假头部验证、4 套敏感性 trace 全是合成、
第五轮 4 个内核用的是随机权重；第六轮链路是**自定义合成 int4 格式**
（非 GPTQ/AWQ）+ 固定 seed 随机权重，只跑 MoE block + 线性 head、
无 attention/KV/tokenizer，且**未接入默认推理路径**。两者都只证明
CPU 侧逻辑写对，不代表真实 checkpoint 可加载；
第七轮规范来自 **GitHub raw 上的 transformers 建模源码**（真实 checkpoint
下载仍被 403 拒绝），**没有解析或加载过任何真实权重文件**；且发现旧 4 套
命名约定对真实融合张量 **expert 命中 0**，G7 已下调。第八轮链路是
**合成 BF16 权重**（真实命名与 shape，非真实 checkpoint），无 attention /
KV / tokenizer；`inspect_checkpoint` 只读头部、权重数据区 0 字节，
P4 六项里五项仍未满足。第九轮全部是合成权重离线账；缓存预算档按
step_bytes 比例构造、阈值结论**部分内生于网格**；第六轮「首步激活必然
一致」硬判据已修正为第 0 层。**引用任一历史数字前先查
`research/claim_ledger.md`**。第十轮真实元数据来自**公开网页文本转述**
（非本沙盒下载的原始文件），不同量化格式的数字**不可横比**；
规模账是解析值、非 GPU 实测。第十一轮的建模源码**只提交关键行摘录**、
不提交源码副本；语义对拍的 `argmax` 走线性 head + 合成权重，
不是真实语言模型输出；`norm_topk_prob` / BF16 回退结论需加
dtype 口径限定。第十二轮**推翻了 R5 的 RoPE 内核结论**（旧实现是
交错式、不适用于真实模型），并**修正 R11 的 dense 账**；完整
常驻账是解析值、非 GPU 实测。第十三轮**首次逐字段核对元数据**
（18 一致 / 0 错 / 1 快照分歧 / 15 漏登记 / 5 处默认值陷阱），
并证伪「自研 int4 可直读真实量化权重」；上下文下限必须带口径
（32K 9.246 / 40960 9.996 / 128K 18.246 GiB）。引用历史数字前
务必查 `research/claim_ledger.md`。第十四轮是**收口轮**：首次跑通
结构完整 decoder 参考链路（attention/KV/RoPE/final norm/lm_head 全在），
核心主张「只加载激活专家不改输出」在完整结构下仍成立；量化 5 步
转换器可执行。它是**合成小尺寸权重的参考实现，不是真实语言模型**，
无 tokenizer / 无真实权重 / 无 GPU。第十五轮补完静态前置：
**完整 HF 融合版 531 键**（与 R12 30.53 B 自校验一致）、
R11 探针漏 337 键且 `lm_head.weight` 形状写反、所有 Linear 是
`(out,in)` 接权重须转置、**Base eos 151643 与 tokenizer 151645
冲突**（issue #1422）、R14 从没检查 EOS、**BF16 在完整 decoder
上 100% token 一致与 R12 的 77.08% 相反**。
详见 `research/借鉴引入.md`。

## 5b. 压测与产品自检

```bash
activamoe bench --model ./served_model --requests 60 --concurrency 12 \
                --tokens 8 --out bench_result.json
python -m activamoe.test_product \
  --checkpoint real_assets/tiny_moe.safetensors \
  --config real_assets/config.json --corpus tinyshakespeare.txt
```

接口：`GET /v1/health`、`GET /v1/models`、`GET /v1/stats`、
`GET /v1/metrics`、`GET|POST|DELETE /v1/sessions`、
`POST /v1/generate`、`POST /v1/completions`、
`POST /v1/chat/completions`（OpenAI chat 风格）。

## 6. 一键端到端自检（真起 HTTP 服务、真发网络请求）

```bash
activamoe selftest --model ./served_model --backend mmap
```

覆盖健康检查、非流式/流式生成、并发 8 请求、延迟指标、有状态会话、
采样器、chat 兼容、鉴权/限流、SIGTERM 退出；**三种后端各 32 项全过**。

## 7. 放大权重的内存探针（可选）

```bash
python -m activamoe.memory_probe make  --out ./big_src --layers 4 --experts 16
activamoe convert --checkpoint big_src/big.safetensors                   --config big_src/big_config.json --out ./big_model
python -m activamoe.memory_probe probe --model ./big_model --tokens 6
```

权重是**随机合成**的，只量三种后端的真实 RSS 结构，不代表模型质量。
默认探针产物不进交付包，需要时按上面命令现场生成。

## 8. Python API

```python
from activamoe import ActivaMoE

m = ActivaMoE.from_pretrained("./served_model", backend="mmap", budget_mib=1)
r = m.generate("ROMEO: ", max_new_tokens=16)
print(r.text, r.stats)

# 流式
it, done = m.stream_generate("ROMEO: ", max_new_tokens=16)
for ch in it:
    print(ch.piece, end="", flush=True)
print(done())

m.close()
```

## 三种后端

| backend | 专家权重在哪 | 适用 |
|---|---|---|
| `mmap` | 磁盘只读映射，内核按页调页（推荐） | 部署：堆里没有专家副本 |
| `sharded` | 磁盘，按真实 router 激活 `os.pread` | 统计/对照，读盘账最清晰 |
| `resident` | 全部常驻内存 | 对照、模型很小时 |

三者共用同一个前向函数，输出逐 token 一致（见 `verify`）。

## 边界（必须先读）

- **纯 CPU / numpy，没有 GPU 内核**。这是能真跑、能起服务的引擎，
  不是高吞吐生产推理栈；不支持 CUDA、量化内核、连续批处理。
- 自带模型是 2 层 / 64 维 / 8 专家的字符级 tiny MoE，仅用于验证链路，
  生成文本没有语言质量。要跑真模型，需要把它转换成上述张量 schema。
- 上下文受 `max_position_embeddings` 限制，超出时按滑动窗口丢弃最早 KV。
- 服务无鉴权、无 TLS、无速率限制；生产部署请放在网关后面。
- `mmap` 的"省内存"是**进程堆**层面：页缓存由内核管理，
  整机内存占用不等于 0。
- **单进程里并发不扩展**（GIL + BLAS 争抢，相对串行 0.67~0.87×）；
  **`--workers N` 多进程池可以扩展**，三次重复中位数 1.5~2.0×，
  但受 CPU 核数约束，且内存近线性增长（每 worker 一份运行时 +
  稠密权重）。压测绝对数字是 tiny 模型实测，不能外推。
- 会话等价性只在累计位置 < `max_position_embeddings` 时成立；
  超窗后 KV 有界且会标记 `window_truncated`，仍可继续生成，
  但输出与「拼接历史重新生成」不再一致。
- 多进程会话绑定非分布式；容器镜像未实构建；仍是纯 CPU numpy，
  无 GPU / 分布式会话；量化为有损。C 整数 GEMM 内核已补上（可选、
  无编译器自动降级），但实测**不省算力**，默认仍走 fp32 matmul。
- 完整的可用性证据、三轮迭代与工程边界见 `DEPLOYMENT.md`。
