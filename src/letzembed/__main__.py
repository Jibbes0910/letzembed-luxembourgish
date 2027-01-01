"""Offline multilingual search and paraphrase ranking."""

import argparse
import json
from pathlib import Path

from . import Encoder, Index, Reranker, LargeEncoder
from .inference import setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("setup", help="Download and verify model assets")
    fetch.add_argument(
        "--rerank", action="store_true", help="Also install the pair classifier"
    )
    fetch.add_argument(
        "--full", action="store_true", help="Use PyTorch classifier instead of ONNX"
    )
    build = sub.add_parser(
        "index", help="Index a UTF-8 file with one document per line"
    )
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--replace", action="store_true")
    rebuild = sub.add_parser(
        "rebuild", help="Re-encode the stored texts locally into a new index"
    )
    rebuild.add_argument("index", type=Path)
    rebuild.add_argument("output", type=Path)
    nearby = sub.add_parser(
        "neighbors", help="Find similar rows without downloading a model"
    )
    nearby.add_argument("index", type=Path)
    nearby.add_argument("row", type=int)
    nearby.add_argument("-k", type=int, default=5)
    search = sub.add_parser("search", help="Search an existing index")
    search.add_argument("index", type=Path)
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument(
        "--rerank",
        action="store_true",
        help="Rank equivalent sentences among k nearest distinct alternatives",
    )
    rank = sub.add_parser(
        "rank", help="Compare two or more paraphrase candidates directly"
    )
    rank.add_argument("query")
    rank.add_argument("candidates", nargs="+")
    for p in (search, rank):
        p.add_argument("--full", action="store_true")
    embed = sub.add_parser("encode", help="Output normalized vectors as JSON")
    embed.add_argument("texts", nargs="+")
    for p in (fetch, build, rebuild, search, embed):
        p.add_argument(
            "--large",
            action="store_true",
            help="Use the optional 2,816-dimensional model (requires torch extra)",
        )
    for p in (build, search, embed):
        p.add_argument("--projection", choices=["retrieval"], default="retrieval")
    server = sub.add_parser("serve", help="Run the optional local explorer and API")
    server.add_argument(
        "index",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "collections" / "lod.safetensors",
    )
    server.add_argument(
        "--encode", action="store_true", help="Enable free-text queries after setup"
    )
    server.add_argument("--port", type=int, default=8765)
    server.add_argument(
        "--container",
        action="store_true",
        help="Bind all interfaces inside an isolated container only",
    )
    args = parser.parse_args()
    if args.action == "search" and args.k < (2 if args.rerank else 1):
        parser.error("Use positive k and at least two alternatives when reranking")
    try:
        if args.action == "serve":
            try:
                from .web import serve
            except ImportError:
                parser.error(
                    'Install the web extra with python -m pip install ".[web]"'
                )
            return serve(args.index, args.port, args.encode, args.container)
        if getattr(args, "full", False):
            from transformers.models.deberta_v2.modeling_deberta_v2 import (
                DebertaV2ForSequenceClassification,
            )

            if DebertaV2ForSequenceClassification is None:
                raise ImportError("Install letzembed[torch]")
        if args.action == "setup":
            if args.large:
                LargeEncoder(fetch=True)
            else:
                Encoder(fetch=True)
            if args.rerank or args.full:
                setup(fetch=True, quantized=not args.full)
            result = {"ready": True}
        elif args.action == "rebuild":
            if args.output.exists() or args.output.is_symlink():
                parser.error("Choose a new output file")
            source = Index.open_vectors(args.index)
            index = Index(LargeEncoder() if args.large else Encoder(), source.texts)
            index.save(args.output)
            result = {"rows": len(index.texts)}
        elif args.action == "neighbors":
            index = Index.open_vectors(args.index)
            hits = index.neighbors(args.row, args.k)
            result = {"query": index.texts[args.row], "neighbors": hits}
        elif args.action == "rank":
            result = Reranker(quantized=not args.full).rank(args.query, args.candidates)
        else:
            encoder = LargeEncoder() if args.large else Encoder(args.projection)
            if args.action == "index":
                if args.output.resolve() == args.source.resolve() or (
                    args.output.exists() and args.output.samefile(args.source)
                ):
                    parser.error("Use a separate output file")
                if args.output.is_dir() or args.output.is_symlink():
                    parser.error("Choose a regular output file")
                if args.output.exists() and not args.replace:
                    parser.error("Output exists. Use --replace to overwrite it.")
                lines = []
                with args.source.open(encoding="utf-8-sig") as source:
                    for n, line in enumerate(source, 1):
                        if not line.strip():
                            parser.error(f"Empty document on line {n}")
                        lines.append(line.rstrip("\n"))
                index = Index(encoder, lines)
                index.save(args.output, replace=args.replace)
                result = {"rows": len(index.texts)}
            elif args.action == "search":
                if args.full and not args.rerank:
                    parser.error("--full requires --rerank for search")
                index = Index.load(encoder, args.index)
                result = (
                    index.paraphrase(
                        args.query, Reranker(quantized=not args.full), args.k
                    )
                    if args.rerank
                    else index.search(args.query, args.k)
                )
            else:
                result = encoder.encode(args.texts).tolist()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
