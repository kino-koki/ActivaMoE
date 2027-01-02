"""单进程与池共用的请求体读取：明确拒绝不支持的传输编码与歧义。

标准库 BaseHTTPRequestHandler 不解析 Transfer-Encoding: chunked，
但也不会报错：它把请求体当成 0 字节，直接走 handle_one_request。
实测 POST /v1/generate 带 chunked 的合法 JSON 会返回 200，客户端传的
prompt / temperature 全部被静默丢弃、改用默认参数生成，而 chunk 字节
还留在 rfile 里，可能被当成下一条请求行解析（请求边界混淆）。

同理，Content-Length 与 Transfer-Encoding 同时出现是经典的 CL/TE
走私歧义；声明超大 Content-Length 被拒绝后若不关闭连接，未读的 body
会被 keep-alive 循环解析成下一个请求，实测一次会产生两条错误响应。

本模块提供唯一的读取入口：
* 任何 Transfer-Encoding（除 identity）明确 400；
* CL+TE 同时存在明确 400（不猜测谁优先）；
* CL 严格校验、1 MiB 上限、读取超时与短读检查；
* 调用方在失败时必须关闭连接，避免残留字节污染下一次请求解析。
"""
from __future__ import annotations

MAX_BODY_BYTES = 1 << 20
BODY_READ_TIMEOUT = 30.0


class BodyError(ValueError):
    """请求体边界/格式错误；调用方应关闭连接。"""


class UnsupportedMediaType(BodyError):
    """请求体媒体类型不被支持；调用方应回 415。"""


def all_header_values(headers, name):
    """取某个头的全部出现值（email.message.Message.get_all）。

    ``headers.get()`` 只返回第一个同名头，前端代理可能读最后一个或把
    值追加到最后一个头里；身份 / 定界 / 凭证类头必须用这个口径才不会
    出现「客户端与服务端看到不同值」的分歧。
    """
    getter = getattr(headers, "get_all", None)
    if getter is not None:
        return [str(v).strip() for v in (getter(name) or [])]
    v = headers.get(name)
    return [] if v is None else [str(v).strip()]


def check_framing(headers, request_version=None):
    """校验请求定界相关的头，拒绝一切可被代理/服务端解释不一致的形态。

    实测过的真实问题：
    * 两个 Content-Length 头（5 和 9）：email.message.get() 只返回第一个，
      前端代理若取最后一个就是经典 CL/CL 请求走私；双 CL(9,5) 还会让
      服务端按 9 读、客户端只发 5 字节，线程白等 30 秒。
      仅当所有重复值完全一致时才按单值处理（RFC 7230 允许合并）。
    * 两个 Transfer-Encoding 头（identity + chunked）：get() 只看到
      identity，chunked 被完全忽略，又退化成「chunked 请求体被静默丢弃、
      返回 200 用默认参数生成」。
    * HTTP/1.1 缺 Host：标准库 BaseHTTPRequestHandler 不校验，直接 200。

    返回规范化的 Content-Length 整数，供 read_body_bytes 复用。
    """
    cls = all_header_values(headers, "Content-Length")
    tes = all_header_values(headers, "Transfer-Encoding")
    if len(set(cls)) > 1:
        raise BodyError("重复的 Content-Length 且取值不一致")
    if len(tes) > 1:
        raise BodyError("重复的 Transfer-Encoding")
    te = tes[0] if tes else ""
    if te and te.lower() != "identity":
        if cls:
            raise BodyError("Content-Length 与 Transfer-Encoding 不能同时存在")
        raise BodyError(
            f"不支持 Transfer-Encoding: {te}，请使用 Content-Length")
    # identity 表示「无传输编码」，与 Content-Length 并存不产生定界歧义，
    # 保持历史契约（旧版 check_transfer_encoding 即如此）。
    hosts = all_header_values(headers, "Host")
    if len(hosts) > 1:
        raise BodyError("重复的 Host 头")
    for name, msg in (("Authorization", "重复的 Authorization 头"),
                      ("X-Request-Id", "重复的 X-Request-Id 头"),
                      ("Content-Type", "重复的 Content-Type 头")):
        if len(all_header_values(headers, name)) > 1:
            raise BodyError(msg)
    if request_version and str(request_version).upper() == "HTTP/1.1" \
            and not hosts:
        raise BodyError("HTTP/1.1 请求必须带 Host 头")
    try:
        n = int(cls[0]) if cls and cls[0] else 0
    except (TypeError, ValueError):
        raise BodyError("Content-Length 必须是非负整数") from None
    return n


def check_media_type(headers, body_len):
    """有请求体时，声明的媒体类型必须与实际解析方式一致。

    实测：POST /v1/generate 带合法 JSON body，但 Content-Type 写成
    text/plain、application/x-www-form-urlencoded 或干脆不写，单进程与
    池都返回 200 并把 body 当 JSON 解析——客户端声明与服务端解析不一致，
    前端按 Content-Type 做的 WAF/过滤可被绕过。池更隐蔽：_worker_call
    默认头是 application/json，master 会把客户端的 CT 静默重写后再转发，
    worker 根本看不到原始声明。

    只接受 application/json（允许 ; charset=... 等参数），大小写不敏感。
    无 body 的请求不受约束（GET/HEAD/OPTIONS 没有请求体）。
    """
    values = all_header_values(headers, "Content-Type")
    if len(values) > 1:
        raise BodyError("重复的 Content-Type 头")
    if body_len <= 0:
        return
    media = (values[0].split(";", 1)[0].strip().lower()
             if values else "")
    if media != "application/json":
        raise UnsupportedMediaType("需要 Content-Type: application/json")


def check_transfer_encoding(headers):
    """兼容旧调用名：只做 framing 头校验，返回规范化 CL。"""
    return check_framing(headers)


def check_body_preflight(headers, request_version=None):
    """只靠请求头就能判定「注定会被拒绝」的全部条件，不发 100。

    Expect: 100-continue 的语义是「服务端愿意接收 body 再发」。实测
    旧预检只跑 check_framing()，大小和媒体类型的校验发生在
    read_body_bytes() 里（100 之后）：声明 99MB CL 或
    Content-Type: text/plain 时，服务端先回 100 Continue 再回
    400/415，等于「说发吧」然后拒收，客户端可能已经上传大段 body。
    RFC 7231 §5.1.1 要求打算拒绝时不应发 100。

    返回规范化的 Content-Length；抛 BodyError（400）或
    UnsupportedMediaType（415）。顺序与 read_body_bytes 完全一致：
    大小上限在媒体类型之前，声明超大 CL 仍报「请求体过大」。
    """
    return check_body_limits(
        headers, check_framing(headers, request_version))


def check_body_limits(headers, n):
    """只查「规范化 Content-Length 已知」后的大小上限与媒体类型。

    拆出来是为了让 Expect 预检能保持既有优先级：framing → 排空 →
    鉴权 → body 限制。未鉴权的调用方仍应先看到 401，而不是由 415
    提前暴露请求体契约。
    """
    if n < 0:
        raise BodyError("Content-Length 不能为负")
    if n > MAX_BODY_BYTES:
        raise BodyError("请求体过大（上限 1 MiB）")
    # 放在大小上限之后：声明超大 CL 的请求仍报「请求体过大」，
    # 不会先因为缺 Content-Type 变成 415，保持既有错误契约。
    check_media_type(headers, n)
    return n


def read_body_bytes(headers, rfile, connection):
    """读取并返回请求体字节；失败抛 BodyError。"""
    n = check_body_preflight(headers)
    if n == 0:
        return b""
    prev = connection.gettimeout()
    connection.settimeout(BODY_READ_TIMEOUT)
    try:
        data = rfile.read(n)
    except (TimeoutError, OSError):
        raise BodyError("请求体读取超时或不完整") from None
    finally:
        connection.settimeout(prev)
    if len(data) != n:
        raise BodyError("请求体不完整")
    return data
