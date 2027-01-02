"""反代后面的客户端 IP 解析（限流与访问日志共用的唯一口径）。

生产部署几乎都在 nginx / ingress / LB 后面，TCP 对端 IP 恒为网关地址。
若直接用 ``client_address[0]`` 做限流键，所有用户共享一个桶：一个人
刷满额度，全体 429，而且访问日志里全是同一个网关 IP，无法排障。

但盲目信任 ``X-Forwarded-For`` 更危险——客户端可以随意伪造请求头，
每换一个值就得到一个全新的限流桶，限流形同虚设。因此：

* 启用前提：服务端口**必须只对可信反代可达**（网络策略 / 防火墙 /
  绑定内网地址）。否则客户端直连时自己写的最右一跳就是它伪造的值，
  限流仍可被绕过——这是任何 XFF 信任模型的固有限制，不能靠代码消除；
* 默认**不**解析 XFF，只用 TCP 对端地址（安全默认）；
* 只有显式 ``--trust-proxy`` 才启用，且只取**从右往左数第 N 个**
  （默认 N=1，即最近一跳、由直接可信代理追加的那个地址）。左侧是
  客户端可伪造的部分，绝不作为身份依据；
* 每一项都用 ``ipaddress`` 严格校验（IPv4/IPv6），拒绝端口、空白、
  非法文本、超长头与过多跳；任何异常一律回退到 TCP 对端地址，
  绝不因伪造头而给攻击者新的限流桶；
* 限流键与访问日志必须调用同一个函数，避免两处口径漂移。
"""
from __future__ import annotations

import ipaddress

from .http_body import all_header_values

XFF_HEADER = "X-Forwarded-For"
MAX_XFF_LEN = 1024
MAX_XFF_HOPS = 32


def _valid_ip(text):
    """严格解析 IP 字面量，返回规范化的字符串；非法返回 None。"""
    if not text or len(text) > 64:
        return None
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return None


def client_ip(headers, peer, trust_proxy=False, trusted_hops=1):
    """返回用于限流/日志的客户端 IP 字符串。

    ``headers`` 需支持 ``.get(name)``（http.client / email.message 均可）。
    ``peer`` 是 TCP 对端地址字符串。
    """
    peer_s = _valid_ip(str(peer)) if peer is not None else None
    if peer_s is None:
        peer_s = str(peer) if peer is not None else "unknown"
    if not trust_proxy or headers is None:
        return peer_s
    # 必须合并 XFF 的**所有出现值**：nginx 等代理会把真实客户端 IP
    # 追加到最后一个 XFF 头，而 headers.get() 只返回第一个。实测
    # --trust-proxy --rate-limit 2 下，客户端在第一个 XFF 里伪造
    # 192.0.2.1/2/3、代理把 10.0.0.1 追加到第二个 XFF 时，三次请求
    # 全部 200（每换一个伪造 IP 就得到新限流桶），访问日志也记成
    # 伪造地址。按出现顺序把所有头的值拼成同一条 hop 链再取右侧第 N 跳。
    values = all_header_values(headers, XFF_HEADER)
    if not values:
        return peer_s
    raw = ",".join(values)
    if len(raw) > MAX_XFF_LEN:
        return peer_s
    parts = [p.strip() for p in raw.split(",")]
    if not parts or len(parts) > MAX_XFF_HOPS:
        return peer_s
    # 从右往左第 N 个；任一项非法就整体回退，不做「跳过坏的取好的」，
    # 否则攻击者可以用非法项把索引推到左边自己伪造的值上。
    idx = len(parts) - int(trusted_hops)
    if idx < 0:
        return peer_s
    for p in parts[idx:]:
        if _valid_ip(p) is None:
            return peer_s
    return _valid_ip(parts[idx]) or peer_s
