"""Generate the README logo and workflow SVGs (light and dark variants).

Usage: python scripts/make_readme_svgs.py [OUTPUT_DIR]  (default: docs/assets)
"""
import math
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "assets"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": dict(
        ink="#1d3557", accent="#c0392b", muted="#57606a", strand="#1d3557", back="#8aa4c4",
        rung="#b8c4d4", unmeth="#2f6fb3", node_bg="#f3f6fa", node_line="#d0d9e4", arrow="#9aa8b8",
        icon="#1d3557", cmd="#c0392b",
    ),
    "dark": dict(
        ink="#e6edf3", accent="#ff7b72", muted="#9da7b3", strand="#c9d6e8", back="#5b7090",
        rung="#3d4a5c", unmeth="#79b8ff", node_bg="#161b22", node_line="#30363d", arrow="#6e7681",
        icon="#c9d6e8", cmd="#ff7b72",
    ),
}


def helix(c, x0, x1, yc, amp, period, end_len):
    """Double helix with CpG rungs; the terminal end is highlighted."""
    def pts(phase, a, b):
        out = []
        x = a
        while x <= b + 1e-6:
            out.append((x, yc + amp * math.sin(2 * math.pi * (x - x0) / period + phase)))
            x += 1.5
        return out

    def path(p):
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in p)

    split = x1 - end_len
    parts = []
    # back strand first
    parts.append(f'<path d="{path(pts(math.pi, x0, split))}" fill="none" stroke="{c["back"]}" stroke-width="5" stroke-linecap="round"/>')
    parts.append(f'<path d="{path(pts(math.pi, split, x1))}" fill="none" stroke="{c["accent"]}" stroke-opacity="0.55" stroke-width="5" stroke-linecap="round"/>')
    # rungs
    half = period / 2
    cpg = {2: "m", 4: "u", 6: "m", 9: "m", 11: "u"}
    i = 0
    k = 0
    while True:
        base = x0 + k * half
        if base >= x1:
            break
        for frac in (0.3, 0.5, 0.7):
            x = base + frac * half
            if x >= x1 - 4:
                continue
            ya = yc + amp * math.sin(2 * math.pi * (x - x0) / period)
            yb = yc + amp * math.sin(2 * math.pi * (x - x0) / period + math.pi)
            kind = cpg.get(i)
            colour = c["rung"]
            parts.append(f'<line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" stroke="{colour}" stroke-width="3.2" stroke-linecap="round"/>')
            if kind == "m":
                parts.append(f'<circle cx="{x:.1f}" cy="{yc:.1f}" r="6.2" fill="{c["accent"]}"/>')
            elif kind == "u":
                parts.append(f'<circle cx="{x:.1f}" cy="{yc:.1f}" r="5.2" fill="{c["node_bg"]}" stroke="{c["unmeth"]}" stroke-width="2.4"/>')
            i += 1
        k += 1
    # front strand
    parts.append(f'<path d="{path(pts(0, x0, split))}" fill="none" stroke="{c["strand"]}" stroke-width="6" stroke-linecap="round"/>')
    parts.append(f'<path d="{path(pts(0, split, x1))}" fill="none" stroke="{c["accent"]}" stroke-width="6" stroke-linecap="round"/>')
    return "\n  ".join(parts)


def logo(theme):
    c = THEMES[theme]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 190" width="900" height="190" role="img" aria-label="ctDNA-BERT">
  <title>ctDNA-BERT</title>
  {helix(c, 24, 250, 95, 30, 120, 34)}
  <text x="290" y="104" font-family="{FONT}" font-size="66" font-weight="700" letter-spacing="-1" fill="{c["ink"]}">ctDNA<tspan fill="{c["accent"]}">-BERT</tspan></text>
  <text x="293" y="142" font-family="{FONT}" font-size="19" fill="{c["muted"]}">Read-level cfDNA modelling with CpG methylation,</text>
  <text x="293" y="166" font-family="{FONT}" font-size="19" fill="{c["muted"]}">nucleotide context and fragment-end features</text>
</svg>
'''


# ---- workflow strip ------------------------------------------------------

def icon_files(c, cx, cy):
    s = c["icon"]
    return f'''<g fill="none" stroke="{s}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round">
    <path d="M{cx-11},{cy-16} h15 l8,8 v24 h-23 z"/><path d="M{cx+4},{cy-16} v8 h8"/>
    <path d="M{cx-17},{cy-10} v26 h19" stroke-opacity="0.55"/>
    <path d="M{cx-6},{cy+1} h12 M{cx-6},{cy+7} h8" />
  </g>'''


def icon_tokens(c, cx, cy):
    s = c["icon"]
    a = c["accent"]
    return f'''<g stroke-width="2.4" stroke-linejoin="round">
    <rect x="{cx-21}" y="{cy-13}" width="12" height="11" rx="2.5" fill="none" stroke="{s}"/>
    <rect x="{cx-6}" y="{cy-13}" width="12" height="11" rx="2.5" fill="{a}" stroke="{a}"/>
    <rect x="{cx+9}" y="{cy-13}" width="12" height="11" rx="2.5" fill="none" stroke="{s}"/>
    <rect x="{cx-21}" y="{cy+3}" width="12" height="11" rx="2.5" fill="none" stroke="{s}"/>
    <rect x="{cx-6}" y="{cy+3}" width="12" height="11" rx="2.5" fill="none" stroke="{s}"/>
    <rect x="{cx+9}" y="{cy+3}" width="12" height="11" rx="2.5" fill="{a}" fill-opacity="0.35" stroke="{a}"/>
  </g>'''


def icon_model(c, cx, cy):
    s = c["icon"]
    a = c["accent"]
    nodes_l = [cy - 12, cy, cy + 12]
    nodes_r = [cy - 6, cy + 6]
    lines = "".join(
        f'<line x1="{cx-12}" y1="{yl}" x2="{cx+12}" y2="{yr}"/>' for yl in nodes_l for yr in nodes_r
    )
    circles = "".join(f'<circle cx="{cx-12}" cy="{y}" r="4.2" fill="{c["node_bg"]}"/>' for y in nodes_l)
    circles += "".join(f'<circle cx="{cx+12}" cy="{y}" r="4.2" fill="{a}" stroke="{a}"/>' for y in nodes_r)
    return f'<g stroke="{s}" stroke-width="2">{lines}{circles}</g>'


def icon_score(c, cx, cy):
    s = c["icon"]
    a = c["accent"]
    bars = [(-16, 10), (-6, 18), (4, 7), (14, 26)]
    rects = "".join(
        f'<rect x="{cx+x}" y="{cy+15-h}" width="7" height="{h}" rx="1.5" fill="{a if h == 26 else s}" fill-opacity="{1 if h == 26 else 0.75}"/>'
        for x, h in bars
    )
    return f'<g>{rects}<line x1="{cx-20}" y1="{cy+16.5}" x2="{cx+24}" y2="{cy+16.5}" stroke="{s}" stroke-width="2.2" stroke-linecap="round"/></g>'


def icon_samples(c, cx, cy):
    s = c["icon"]
    a = c["accent"]
    return f'''<g fill="none" stroke="{s}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
    <path d="M{cx-19},{cy-16} v32 h38"/>
    <path d="M{cx-14},{cy+8} C{cx-6},{cy+6} {cx-2},{cy-14} {cx+16},{cy-14}" stroke="{a}"/>
    <path d="M{cx-14},{cy+8} L{cx+16},{cy-14}" stroke-dasharray="2 4" stroke-opacity="0.6"/>
  </g>'''


STEPS = [
    ("Inputs", "BAM · MHAPX · table", icon_files),
    ("Encode reads", "build-dataset", icon_tokens),
    ("Train BERT", "pretrain · finetune", icon_model),
    ("Score reads", "register · score", icon_score),
    ("Sample analysis", "aggregate · stage-i", icon_samples),
]


def workflow(theme):
    c = THEMES[theme]
    w, h = 900, 150
    n = len(STEPS)
    slot = w / n
    parts = []
    for i, (title, cmd, icon) in enumerate(STEPS):
        cx = slot * i + slot / 2
        cy = 42
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy}" r="34" fill="{c["node_bg"]}" stroke="{c["node_line"]}" stroke-width="1.5"/>')
        parts.append(icon(c, cx, cy))
        parts.append(f'<text x="{cx:.1f}" y="104" text-anchor="middle" font-family="{FONT}" font-size="16" font-weight="600" fill="{c["ink"]}">{title}</text>')
        parts.append(f'<text x="{cx:.1f}" y="127" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{c["cmd"]}">{cmd}</text>')
        if i < n - 1:
            x_a = cx + 46
            x_b = cx + slot - 46
            parts.append(f'<line x1="{x_a:.1f}" y1="{cy}" x2="{x_b - 4:.1f}" y2="{cy}" stroke="{c["arrow"]}" stroke-width="2" stroke-dasharray="4 4"/>')
            parts.append(f'<path d="M{x_b - 8:.1f},{cy-5} L{x_b:.1f},{cy} L{x_b - 8:.1f},{cy+5}" fill="none" stroke="{c["arrow"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    body = "\n  ".join(parts)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="ctDNA-BERT workflow: inputs, encode reads, train BERT, score reads, sample analysis">
  <title>ctDNA-BERT workflow</title>
  {body}
</svg>
'''


for theme in THEMES:
    (OUT / f"ctdna-bert-logo-{theme}.svg").write_text(logo(theme))
    (OUT / f"ctdna-bert-workflow-{theme}.svg").write_text(workflow(theme))
print("written to", OUT)
