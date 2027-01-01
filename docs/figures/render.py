"""Generate accessible static charts from the recorded experiment and dictionary vectors."""

import json
import os
from html import escape
from pathlib import Path

from letzembed import Index

OUT = Path(__file__).parent
ROOT = OUT.parents[1]


def write(name, title, subtitle, body, h):
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{h}" viewBox="0 0 920 {h}" role="img" aria-labelledby="title detail">
<title id="title">{escape(title)}</title><desc id="detail">{escape(subtitle)}</desc>
<rect width="920" height="{h}" rx="14" fill="#f3f7fa"/>
<g font-family="system-ui, sans-serif" fill="#132f46">
<text x="32" y="42" font-size="24" font-weight="700">{escape(title)}</text>
<text x="32" y="72" font-size="17">{escape(subtitle)}</text>
{body}
</g></svg>"""
    (OUT / (name + ".svg")).write_text(svg, encoding="utf-8")


index = Index.open_vectors(ROOT / "embeddings/lod.safetensors")
body = ""
for i, hit in enumerate(index.neighbors(892, 4)):
    y = 103 + i * 46
    color = "#007c70" if not i else "#507ba1"
    body += f'<text x="32" y="{y + 17}" font-size="17">{escape(hit["text"])}</text><rect x="440" y="{y}" width="350" height="21" rx="4" fill="#dce6ee"/><rect x="440" y="{y}" width="{350 * hit["cosine"]:.2f}" height="21" rx="4" fill="{color}"/><text x="812" y="{y + 17}" font-size="17">{hit["cosine"]:.3f}</text>\n'
# Keep the recorded illustration reproducible without the optional full archive.
# With the full vectors available, verify the rows, ranking and rounded score.
pair = (
    "dee Klengen huet sech um Steier vum Knuppauto d'Zänn ausgeschloen",
    "dee Klengen huet sech un der Renkel vum Knuppauto d'Zänn ausgeschloen",
)
score = 0.964
full_path = Path(
    os.environ.get("LETZEMBED_FULL_LOD", ROOT / "embeddings/lod-full.safetensors")
)
if full_path.exists():
    full = Index.open_vectors(full_path)
    for row, text in enumerate(pair, 16885):
        hit = full.neighbors(row, 1)[0]
        if (
            full.texts[row] != text
            or hit["row"] != (16886 if row == 16885 else 16885)
            or round(hit["cosine"], 3) != score
        ):
            raise ValueError("Full LOD example changed")
body += '<path d="M32 291 H888" stroke="#bfd1de"/>'
body += '<text x="32" y="327" font-size="20" font-weight="700">Steier ↔ Renkel</text><text x="230" y="327" font-size="16">Mutual nearest neighbors in the full collection of 56,240 examples</text>'
for y, text, term in [(365, pair[0], "um Steier"), (396, pair[1], "un der Renkel")]:
    marked = escape(text).replace(
        term, f'<tspan font-weight="700" fill="#00685f">{term}</tspan>'
    )
    body += f'<text x="32" y="{y}" font-size="18">{marked}</text>'
body += f'<rect x="440" y="420" width="350" height="21" rx="4" fill="#dce6ee"/><rect x="440" y="420" width="{350 * score:.2f}" height="21" rx="4" fill="#007c70"/><text x="812" y="437" font-size="17">{score:.3f}</text>'
write(
    "neighbors",
    "Which sentences are closest?",
    f"“{index.texts[892]}”   ·   Cosine similarity among 4,868 dictionary examples",
    body,
    469,
)
data = json.loads(
    (ROOT / "src/letzembed/retrieval/training.json").read_text(encoding="utf-8")
)
hist = [r["metrics"] for r in data["history"] if r["trial"] in ("base", "joint_soft")]
body = ""
for tick in (76, 78, 80, 82, 84):
    y = 285 - (tick - 76) * 21
    body += f'<path d="M92 {y}H852" stroke="#cfdae2"/><text x="36" y="{y + 6}" font-size="16">{tick}%</text>'
pts = []
for i, item in enumerate(hist):
    x = 114 + i * 118
    val = item["gloss"] * 100
    y = 285 - (val - 76) * 21
    pts.append(f"{x},{y:.2f}")
    body += f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="#007c70"/><text text-anchor="middle" x="{x}" y="{y - 13:.2f}" font-size="16">{val:.1f}</text><text x="{x}" y="318" font-size="16" text-anchor="middle">{i or "Base"}</text>'
body += f'<polyline points="{" ".join(pts)}" fill="none" stroke="#007c70" stroke-width="3"/>'
write(
    "learning",
    "Matching examples to dictionary explanations",
    "Development set   ·   Mean top-1 accuracy in both directions   ·   226 pairs per epoch",
    body,
    346,
)
