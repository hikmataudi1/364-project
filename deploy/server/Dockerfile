FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user

ARG REPO_URL=https://github.com/hikmataudi1/364-project.git
ARG REPO_REF=main

USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user

RUN git clone --depth 1 --branch ${REPO_REF} ${REPO_URL} app
RUN pip install --no-cache-dir --user -r app/deploy/server/requirements.txt

WORKDIR /home/user/app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn deploy.server.app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]
