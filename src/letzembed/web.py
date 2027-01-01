"""Loopback explorer and JSON API for one explicitly selected index."""

import base64
import secrets
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import Encoder, Index


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    row: int | None = Field(default=None, ge=0)
    text: str | None = Field(default=None, min_length=1, max_length=2048)
    k: int = Field(default=6, ge=1, le=25)


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    first: str = Field(min_length=1, max_length=2048)
    second: str = Field(min_length=1, max_length=2048)


class Text(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=2048)


def create_app(index, port, password=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    authorization = None
    if password is not None:
        if len(password) < 24 or not password.isascii() or not password.isprintable():
            raise ValueError("Provide at least 24 printable ASCII characters")
        authorization = b"Basic " + base64.b64encode(("letzembed:" + password).encode())
    lock = Lock()
    encoder = index.encoder
    page = Path(__file__).with_name("explore.html").read_text(encoding="utf-8")

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host")
        if (
            host not in hosts
            or request.headers.get("origin", f"http://{host}") != f"http://{host}"
        ):
            return Response(status_code=403)
        if authorization is not None and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), authorization
        ):
            return Response(
                status_code=401, headers={"WWW-Authenticate": 'Basic realm="LetzEmbed"'}
            )
        if request.method == "POST":
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return Response(status_code=415)
            length = request.headers.get("content-length", "")
            if (
                not length.isascii()
                or not length.isdigit()
                or len(length) > 5
                or int(length) > 32768
                or "transfer-encoding" in request.headers
            ):
                return Response(status_code=413)
        request.state.nonce = secrets.token_urlsafe(24)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'nonce-{request.state.nonce}'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return Response("Check the row, input text and token limit.", status_code=422)

    @app.get("/")
    def home(request: Request):
        return HTMLResponse(
            page.replace("<script>", f'<script nonce="{request.state.nonce}">')
        )

    @app.get("/info")
    def info():
        return dict(
            rows=len(index.texts),
            dimensions=index.vectors.shape[1],
            encode=encoder is not None,
        )

    def require_encoder():
        if encoder is None:
            raise HTTPException(409, "Restart with --encode after model setup")

    @app.post("/search")
    def search(q: Query):
        if (q.row is None) == (q.text is None):
            raise HTTPException(422, "Choose either row or text")
        with lock:
            if q.row is not None:
                if q.row >= len(index.texts):
                    raise HTTPException(422, "Row outside index")
                hits = index.neighbors(q.row, q.k)
                return dict(query=index.texts[q.row], hits=hits)
            require_encoder()
            return dict(query=q.text, hits=index.search(q.text, q.k))

    @app.post("/compare")
    def compare(pair: Pair):
        require_encoder()
        with lock:
            a, b = encoder.encode([pair.first, pair.second])
            return dict(cosine=float(a @ b))

    @app.post("/encode")
    def encode(item: Text):
        require_encoder()
        with lock:
            return dict(
                vector=encoder.encode([item.text])[0].tolist(),
                fingerprint=encoder.fingerprint,
            )

    return app


def serve(path, port, encode, container):
    import uvicorn

    if not 1024 <= port <= 65535:
        raise ValueError("Choose a port between 1024 and 65535")
    index = Index.load(Encoder(), path) if encode else Index.open_vectors(path)
    password = (
        Path("/run/secrets/letzembed").read_text(encoding="ascii").strip()
        if container
        else None
    )
    uvicorn.run(
        create_app(index, port, password),
        host="0.0.0.0" if container else "127.0.0.1",
        port=port,
        access_log=False,
        proxy_headers=False,
        limit_concurrency=16,
    )
