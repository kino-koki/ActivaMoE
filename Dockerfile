# ActivaMoE 最小运行镜像（纯 CPU，无需 CUDA）
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/app/model \
    PORT=8080

RUN python -m pip install --no-cache-dir "numpy>=1.23"

COPY dist/activamoe-0.1a0-py3-none-any.whl /tmp/activamoe.whl
RUN python -m pip install --no-cache-dir /tmp/activamoe.whl \
    && rm -f /tmp/activamoe.whl

WORKDIR /app
COPY served_model/ /app/model/
COPY real_assets/ /app/real_assets/
COPY tinyshakespeare.txt /app/

# 非 root 运行；分片只读即可
RUN useradd -m -u 10001 amoe 2>/dev/null || true \
    && chown -R 10001:10001 /app
USER 10001

EXPOSE 8080
# readiness 用 /ready（降级时 503，编排层可摘流量）；liveness 用 /live
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,os,sys;sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/ready',timeout=2).status==200 else sys.exit(1)"

ENTRYPOINT ["sh","-c","activamoe serve --model ${MODEL_DIR} --host 0.0.0.0 --port ${PORT} --backend mmap --budget 1 ${EXTRA_ARGS}"]
