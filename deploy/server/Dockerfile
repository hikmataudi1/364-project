FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 TORCH_THREADS=1
WORKDIR /home/user/app

COPY --chown=user deploy/server/requirements.txt deploy/server/requirements.txt
RUN pip install --no-cache-dir --user -r deploy/server/requirements.txt

COPY --chown=user config config
COPY --chown=user scripts scripts
COPY --chown=user results results
COPY --chown=user deploy deploy

EXPOSE 10000
CMD ["sh", "-c", "uvicorn deploy.server.app:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips='*'"]
