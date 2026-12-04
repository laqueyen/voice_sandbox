# .NETとの複合環境になることを想定して一旦Ubuntuで
#FROM python:3.10.11
FROM ubuntu:24.04

ENV LC_ALL=C
ENV TZ=Asia/Tokyo
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl \
    tzdata \
    ca-certificates \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/* \
 && update-ca-certificates

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /bin/

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH"

# #専用ツール化用（恒久）
# COPY pyproject.toml uv.lock .
# # pythonバージョンはpyproject.tomlで指定
# RUN uv sync --locked --no-dev

# 既存環境継続用（一時）
COPY ./server/Style-Bert-VITS2/requirements-infer.txt requirements.txt
# python導入（--seedでpipも導入）
RUN uv venv --python 3.10.11 --seed \
 && uv pip install "setuptools<82" \
 && uv pip install -r requirements.txt \
 && rm requirements.txt

COPY ./entrypoint.sh .

EXPOSE 5000

ENTRYPOINT ["/app/entrypoint.sh"]
