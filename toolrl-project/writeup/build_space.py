"""Render WRITEUP.md to a static Hugging Face Space (space/index.html + space/README.md). Needs `pip install markdown`."""
from pathlib import Path

import markdown

here = Path(__file__).parent
body = markdown.markdown((here / "WRITEUP.md").read_text(), extensions=["tables", "fenced_code"])
css = """body{font:16px/1.6 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1b1b1b}
table{border-collapse:collapse;width:100%;font-size:14px;margin:1rem 0;display:block;overflow-x:auto}
th,td{border:1px solid #ddd;padding:6px 8px;text-align:left}th{background:#f5f5f5}
code,pre{background:#f6f8fa;border-radius:4px;font-size:13px}pre{padding:10px;overflow-x:auto}code{padding:1px 4px}pre code{padding:0}
h1{font-size:1.7rem}h2{margin-top:2rem;border-bottom:1px solid #eee;padding-bottom:4px}"""
html = f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Halo ToolRL writeup</title><style>{css}</style></head><body>{body}</body></html>"
out = here / "space"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(html)
(out / "README.md").write_text("---\ntitle: Halo ToolRL writeup\nemoji: 🛠️\ncolorFrom: blue\ncolorTo: indigo\nsdk: static\npinned: false\n---\n\nWriteup for the White Circle Halo Competition entry `ft-hf` (Qwen3-4B tool calling, SFT then GRPO with Halo). Open `index.html`.\n")
print("wrote", out)
