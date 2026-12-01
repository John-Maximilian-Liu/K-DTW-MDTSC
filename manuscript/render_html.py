#!/usr/bin/env python3
"""Minimal HTML render of the markdown manuscript (no LaTeX toolchain)."""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
md = (ROOT / "electronics_kdtw_mdtsc.md").read_text()
out_lines = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<title>Shared vs Independent MDTW Clustering (Electronics draft)</title>",
    "<style>body{font-family:Georgia,serif;max-width:820px;margin:2rem auto;",
    "line-height:1.5;padding:0 1rem;color:#222}",
    "h1,h2,h3{font-family:Helvetica,Arial,sans-serif}",
    "code,pre{font-family:Menlo,Consolas,monospace;font-size:0.9em}",
    "pre{background:#f6f6f6;padding:0.75rem;overflow:auto}</style></head><body>",
]
in_code = False
for line in md.splitlines():
    if line.startswith("```"):
        if not in_code:
            out_lines.append("<pre>")
            in_code = True
        else:
            out_lines.append("</pre>")
            in_code = False
        continue
    if in_code:
        out_lines.append(html.escape(line))
        continue
    if line.startswith("# "):
        out_lines.append(f"<h1>{html.escape(line[2:])}</h1>")
    elif line.startswith("## "):
        out_lines.append(f"<h2>{html.escape(line[3:])}</h2>")
    elif line.startswith("### "):
        out_lines.append(f"<h3>{html.escape(line[4:])}</h3>")
    elif re.match(r"^\s*[-*]\s+", line):
        out_lines.append(f"<li>{html.escape(re.sub(r'^\\s*[-*]\\s+', '', line))}</li>")
    elif not line.strip():
        out_lines.append("<br/>")
    else:
        # bold ** **
        esc = html.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
        out_lines.append(f"<p>{esc}</p>")
out_lines.append("</body></html>")
(ROOT / "electronics_kdtw_mdtsc.html").write_text("\n".join(out_lines))
print("Wrote", ROOT / "electronics_kdtw_mdtsc.html")
