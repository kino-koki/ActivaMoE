"""ActivaMoE 全局配置与解析式硬件代价模型。

所有时间均由带宽/算力模型解析计算，而不是 wall-clock：这样不同加载策略
可以在完全相同的硬件假设下公平对比，且结果可复现。
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- 模型结构：一个真实可前向的小规模 MoE ----
    layers: int = 12
    experts: int = 256
    topk: int = 4
    d_model: int = 128
    d_ffn: int = 256
    vocab: int = 512

    # ---- 设备侧槽位池：每层常驻槽位数，与专家总数解耦 ----
    slots_per_layer: int = 8
    pin_hot: int = 0                 # 静态 pin 的热专家数（对照用），默认纯动态重映射

    # ---- 槽位作用域 ----
    # per_layer = 每层独立槽位池，驻留 O(layers × slots)
    # global    = 单一共享槽位池服务所有层，驻留 O(slots)，与层数/专家数都无关
    slot_scope: str = "per_layer"
    global_slots: int = 12

    # ---- 精度档 ----
    fp16_bytes_per_param: int = 2
    int4_bytes_per_param: float = 0.5

    # 常驻稠密部分：embed / attention / router / head / KV（估算）
    dense_resident_bytes: int = 8 * 1024 * 1024

    # ---- 硬件带宽 / 有效算力 ----
    bw_pcie_gbs: float = 22.0       # DRAM -> GPU 有效带宽 (GB/s)
    bw_ssd_gbs: float = 2.4         # NVMe -> GPU (GB/s)
    bw_hbm_gbs: float = 2000.0      # GPU 内槽位读取 (GB/s)
    compute_gflops: float = 5.0     # 小 batch 下有效算力 (GFLOP/s，memory-bound 时利用率低)
    cold_tier: str = "dram"         # dram | ssd

    # ---- 预取 ----
    prefetch_tau: float = 0.75      # 置信度累积阈值：动态决定预取预算
    prefetch_max_extra: int = 2
    prefetch_depth: int = 2         # 提前几层发起预取（重叠窗口）

    # ---- 运行时自适应预算（AIMD）----
    aimd_add_bytes: float = 0.15 * 192 * 1024     # 加性增步长
    aimd_mul: float = 0.75                        # 乘性减系数
    aimd_late_target: float = 0.10                # 可容忍的预取迟到比例
    aimd_init_scale: float = 0.9

    # ---- 批处理 / 服务 ----
    batch_alpha: float = 0.12      # 每增加一个并发请求，attention 侧计算增量
    expert_reuse: float = 1.0      # 同一专家服务多个 token 时权重只读一次

    # ---- 质量评测 ----
    quality_samples: int = 128

    seed: int = 7
    cache_dir: str = "/data/workspace/ActivaMoE/.weights"

    # ---------------------------------------------------------------
    @property
    def expert_bytes(self) -> int:
        """单个专家 W1/Wg (F,D) + W2 (D,F) 的 fp16 字节数。"""
        return 3 * self.d_model * self.d_ffn * self.fp16_bytes_per_param

    @property
    def int4_expert_bytes(self) -> int:
        return int(3 * self.d_model * self.d_ffn * self.int4_bytes_per_param)

    @property
    def all_expert_bytes(self) -> int:
        return self.layers * self.experts * self.expert_bytes

    @property
    def slot_bytes(self) -> int:
        """设备侧预分配槽位池的字节数（保守按 fp16 满载计）。"""
        n = (self.global_slots if self.slot_scope == "global"
             else self.layers * self.slots_per_layer)
        return n * self.expert_bytes

    @property
    def bw_gbs(self) -> float:
        return self.bw_pcie_gbs if self.cold_tier == "dram" else self.bw_ssd_gbs

    def io_ms(self, nbytes: float) -> float:
        """冷层 -> GPU 搬运时间 (ms)。"""
        return nbytes / (self.bw_gbs * 1e9) * 1e3

    def hbm_ms(self, nbytes: float) -> float:
        """槽位命中后从 HBM 读入 SRAM 的时间 (ms)。"""
        return nbytes / (self.bw_hbm_gbs * 1e9) * 1e3

    @property
    def attn_ms(self) -> float:
        flops = 2 * 2 * self.d_model ** 2
        return flops / (self.compute_gflops * 1e9) * 1e3

    @property
    def expert_ms(self) -> float:
        flops = 2 * self.topk * 3 * self.d_model * self.d_ffn
        return flops / (self.compute_gflops * 1e9) * 1e3

    @property
    def compute_ms_per_layer(self) -> float:
        """单层计算：attention + topk 个专家 FFN。"""
        return self.attn_ms + self.expert_ms

    def compute_ms_layer(self, batch: int = 1, n_unique_experts: int | None = None):
        """一个 decode step 某层的计算时间。

        权重按去重专家集合只读一次，但每个专家要服务 batch 内落到它上面的
        所有 token，因此计算量随 batch 增长、权重访存不随 batch 增长——
        这正是 prefill 比 decode 快的原因。
        """
        b = max(batch, 1)
        # attention 每 token 都要算；FFN 计算量随 token 数线性增长，
        # 但权重 I/O 只按去重专家集合付一次（在 serve.py 里计入 stall）。
        return self.attn_ms * (1.0 + self.batch_alpha * (b - 1)) + self.expert_ms * b

    @property
    def prefetch_window_ms(self) -> float:
        """预取可与之重叠的计算窗口 = 提前层数 × 单层计算时间。"""
        return self.prefetch_depth * self.compute_ms_per_layer
