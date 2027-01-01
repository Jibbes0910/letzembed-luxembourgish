FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml build_backend.py README.md LICENSE NOTICE.md ./
COPY LICENSES/ LICENSES/
COPY data/UNICODE-LICENSE.txt data/UNICODE-LICENSE.txt
COPY src/ src/
COPY embeddings/lod.safetensors embeddings/lod.safetensors
RUN python -m pip install --no-cache-dir ".[web]" && python -m pip check

USER 10001:10001
ENV LETZEMBED_HOME=/models PYTHONDONTWRITEBYTECODE=1
EXPOSE 8765
ENTRYPOINT ["letzembed", "serve", "--container"]
