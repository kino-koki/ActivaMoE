"""生成停止条件：EOS token 与文本 stop 串。

默认推理路径原先无条件跑满 ``max_new_tokens``，``finish_reason`` 永远是
``length``，OpenAI 兼容端点也不会返回 ``stop``。本模块把停止判定收敛到
一处，并保证「不传停止条件时行为逐 token 完全不变」。

两种条件：
- ``eos_token_id`` / ``eos_token_ids``：token 级，命中即停，**该 token 不
  进入输出文本**（与主流推理服务一致），可在流式路径上精确实现。
- ``stop``：字符串或字符串数组，文本级，命中处截断且不含停止串本身；
  因 SSE 已发出的 piece 无法撤回，文本 stop 只作用于非流式路径。

模型目录的 ``runtime_config.json`` 可选带 ``eos_token_id`` 作为默认值，
请求里的显式值会覆盖它（传空数组可关闭默认 EOS）。
"""
from __future__ import annotations

from dataclasses import dataclass


def _parse_eos(raw, field="eos_token_id", vocab_size=None):
    if raw is None:
        return ()
    vals = raw if isinstance(raw, (list, tuple)) else [raw]
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError(f"{field} 必须是整数或整数数组（当前 {v!r}）")
        try:
            i = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"{field} 必须是整数或整数数组（当前 {v!r}）") from None
        if isinstance(v, float) and (v != i):
            raise ValueError(f"{field} 必须是整数（当前 {v!r}）")
        if i < 0:
            raise ValueError(f"{field} 不能为负（当前 {i}）")
        if vocab_size is not None and i >= vocab_size:
            # 越界 id 永不命中，会静默变成「没有停止条件」
            raise ValueError(
                f"{field} 超出词表大小 {vocab_size}（当前 {i}）")
        out.append(i)
    return tuple(sorted(set(out)))


def _parse_stop(raw):
    if raw is None:
        return ()
    vals = raw if isinstance(raw, (list, tuple)) else [raw]
    out = []
    for v in vals:
        if not isinstance(v, str):
            raise ValueError(f"stop 必须是字符串或字符串数组（当前 {v!r}）")
        if not v:
            # 空串永不匹配（或处处匹配），以前被静默丢弃，客户端以为设了
            raise ValueError("stop 不能是空字符串")
        out.append(v)
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class StopCondition:
    eos_ids: tuple = ()
    stop_strings: tuple = ()

    @property
    def empty(self):
        return not self.eos_ids and not self.stop_strings

    @classmethod
    def from_dict(cls, d: dict, cfg=None):
        """从请求字典构造；非法值抛 ValueError 由 HTTP 层转 400。"""
        raw_eos = d.get("eos_token_id", d.get("eos_token_ids"))
        if raw_eos is None and cfg is not None:
            raw_eos = getattr(cfg, "eos_token_id", None)
        vocab = getattr(cfg, "vocab_size", None)
        return cls(eos_ids=_parse_eos(raw_eos, vocab_size=vocab),
                   stop_strings=_parse_stop(d.get("stop")))

    @classmethod
    def from_cli(cls, eos_ids=(), stops=(), vocab_size=None):
        return cls(eos_ids=_parse_eos(list(eos_ids),
                                     vocab_size=vocab_size),
                   stop_strings=_parse_stop(list(stops)))

    def hit_eos(self, token: int) -> bool:
        return int(token) in self.eos_ids

    def match_text(self, text: str):
        """返回文本里最早的停止串起点，未命中返回 None。"""
        best = None
        for s in self.stop_strings:
            i = text.find(s)
            if i >= 0 and (best is None or i < best):
                best = i
        return best

    def apply(self, text: str, tokens: list, pieces: list):
        """非流式后处理：在停止串处截断 text / tokens。

        按每个 token 的真实 piece 长度回退到最后一个完整落在截断区内的
        token，字符级词表下二者等长，多字符 piece 也不会切坏 token。
        返回 ``(text, tokens, finish_reason, matched_stop)``。
        """
        idx = self.match_text(text)
        if idx is None:
            return text, tokens, "length", None
        return self._cut(text, tokens, idx, pieces)

    def _cut(self, text, tokens, idx, pieces):
        keep, acc = 0, 0
        for p in pieces:
            if acc + len(p) > idx:
                break
            acc += len(p)
            keep += 1
        matched = next((s for s in self.stop_strings
                        if text.find(s) == idx), None)
        return text[:acc], tokens[:keep], "stop", matched
