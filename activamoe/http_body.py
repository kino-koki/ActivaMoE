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


def check_transfer_encoding(headers):
    te = (headers.get("Transfer-Encoding") or "").strip()
    if te and te.lower() != "identity":
        if headers.get("Content-Length") is not None:
            raise BodyError("Content-Length 与 Transfer-Encoding 不能同时存在")
        raise BodyError(
            f"不支持 Transfer-Encoding: {te}，请使用 Content-Length")


def read_body_bytes(headers, rfile, connection):
    """读取并返回请求体字节；失败抛 BodyError。"""
    check_transfer_encoding(headers)
    try:
        n = int(headers.get("Content-Length", "0") or 0)
    except (TypeError, ValueError):
        raise BodyError("Content-Length 必须是非负整数") from None
    if n < 0:
        raise BodyError("Content-Length 不能为负")
    if n == 0:
        return b""
    if n > MAX_BODY_BYTES:
        raise BodyError("请求体过大（上限 1 MiB）")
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
