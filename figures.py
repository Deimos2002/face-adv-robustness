"""Figures for docs/report.md, as plain SVG (no plotting dependency): python figures.py -> docs/figures/*.svg.

Reads results/attack_*.csv and results/baseline_*.json; the exact numbers are in the README tables.
"""
import csv
import json
from pathlib import Path

# Categorical slots 1-5 in fixed order; validated (CVD, normal vision) on white. Lines get direct labels and
# distinct marker shapes because slots 2-5 sit below 3:1 contrast on white.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SHAPES = ["circle", "square", "triangle", "diamond", "circle"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def rate(name, mode, eps):
    path = Path(f"results/attack_{name}.csv")
    for row in csv.DictReader(open(path)):
        if row["mode"] == mode and float(row["eps_255"]) == eps:
            return 100 * float(row["success_rate"])
    raise KeyError(f"{path}: no {mode} row at eps {eps}")


def tar(model):
    return 100 * json.loads(Path(f"results/baseline_{model}.json").read_text())["tar_at_equal_test_far"]


def marker(shape, x, y, color):
    ring = f'fill="{color}" stroke="#ffffff" stroke-width="2"'
    if shape == "square":
        return f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="1" {ring}/>'
    if shape == "triangle":
        return f'<polygon points="{x:.1f},{y - 6:.1f} {x + 6:.1f},{y + 5:.1f} {x - 6:.1f},{y + 5:.1f}" {ring}/>'
    if shape == "diamond":
        return f'<polygon points="{x:.1f},{y - 6:.1f} {x + 6:.1f},{y:.1f} {x:.1f},{y + 6:.1f} {x - 6:.1f},{y:.1f}" {ring}/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" {ring}/>'


def chart(path, title, xlabel, ylabel, series, xticks, xrange, yrange=(0, 100), point_labels=True, end_labels=True):
    """series: [(name, [(x, y, label)], connect)]; label is None, text, or (text, dx, dy). One y-axis, legend, direct labels."""
    w, h, left, right, top, bottom = 760, 460, 64, 190, 72, 56
    px = lambda x: left + (x - xrange[0]) / (xrange[1] - xrange[0]) * (w - left - right)
    py = lambda y: h - bottom - (y - yrange[0]) / (yrange[1] - yrange[0]) * (h - top - bottom)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="{left}" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    for y in range(yrange[0], yrange[1] + 1, 20):
        out += [f'<line x1="{left}" x2="{w - right}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="{GRID}"/>',
                f'<text x="{left - 8}" y="{py(y) + 4:.1f}" text-anchor="end" fill="{INK2}">{y} %</text>']
    for x, label in xticks:
        out.append(f'<text x="{px(x):.1f}" y="{h - bottom + 18}" text-anchor="middle" fill="{INK2}">{label}</text>')
    out += [f'<text x="{(left + w - right) / 2}" y="{h - 12}" text-anchor="middle" fill="{INK2}">{xlabel}</text>',
            f'<text transform="translate(16 {(top + h - bottom) / 2}) rotate(-90)" text-anchor="middle" fill="{INK2}">{ylabel}</text>']
    # legend (always present for >= 2 series), one row under the title
    cx = left
    for i, (name, _, _) in enumerate(series):
        out += [marker(SHAPES[i], cx + 6, 44, COLORS[i]), f'<text x="{cx + 16}" y="48" fill="{INK}">{name}</text>']
        cx += 30 + 6.5 * len(name)
    ends = []
    for i, (name, points, connect) in enumerate(series):
        if connect and len(points) > 1:
            d = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y, _ in points)
            out.append(f'<polyline points="{d}" fill="none" stroke="{COLORS[i]}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, label in points:
            out.append(marker(SHAPES[i], px(x), py(y), COLORS[i]))
            if point_labels and label:
                text, dx, dy = label if isinstance(label, tuple) else (label, -34, -8)
                out.append(f'<text x="{px(x) + dx:.1f}" y="{py(y) + dy:.1f}" fill="{INK2}" font-size="11">{text}</text>')
        x, y, _ = points[-1]
        ends.append([py(y), name, px(x), py(y)])
    # direct labels right of the plot, nudged apart so they never overlap, with a thin leader to the last point
    ends = sorted(ends) if end_labels else []
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 15)
    for ly, name, x, y in ends:
        out += [f'<line x1="{x + 8:.1f}" x2="{w - right + 10}" y1="{y:.1f}" y2="{ly:.1f}" stroke="{GRID}"/>',
                f'<text x="{w - right + 14}" y="{ly + 4:.1f}" fill="{INK}">{name}</text>']
    out.append("</svg>")
    Path(path).write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path}")


Path("docs/figures").mkdir(parents=True, exist_ok=True)

# 1. Robustness dial: clean cost (TAR at an equal 1 % test FAR) against white-box/adaptive impersonation at 8/255.
dial = [(tar(m), rate(f"{m}_to_{m}", "impersonation", 8), lbl) for m, lbl in [
    ("facenet-vggface2", ("0 %", -4, 20)), ("facenet-vggface2-at25", "25 %"), ("facenet-vggface2-at50", "50 %"),
    ("facenet-vggface2-at75", "75 %"), ("facenet-vggface2-at90", "90 %"), ("facenet-vggface2-at", "100 %")]]
jpeg = [(tar("facenet-vggface2-jpeg10"), rate("facenet-vggface2-jpeg10_to_facenet-vggface2-jpeg10", "impersonation", 8), ("JPEG 10 + BPDA", -40, -12))]
chart("docs/figures/dial.svg", "Clean accuracy against robustness: WiSE-FT dial vs JPEG 10",
      "clean TAR at an equal 1 % test FAR (higher is better)", "impersonation success at 8/255 (lower is better)",
      [("WiSE-FT dial (% of the way to AT)", dial, True), ("JPEG 10 + BPDA", jpeg, False)],
      [(x, f"{x} %") for x in range(75, 101, 5)], (74, 101), end_labels=False)

# 2. Transfer to ArcFace, impersonation, by budget (x positions: log2 of eps).
LOG2 = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}


def curve(name, eps_list):
    return [(LOG2[e], rate(name, "impersonation", e), None) for e in eps_list]


FULL, SHORT = [1, 2, 4, 8, 16], [8, 16]
chart("docs/figures/transfer_arcface.svg", "Transfer to ArcFace (black box): impersonation success",
      "L-inf budget eps (/255)", "impersonation success",
      [("PGD", curve("facenet-vggface2_to_arcface-r50", FULL), True),
       ("PGD, 2 surrogates", curve("facenet-vggface2+facenet-casia_to_arcface-r50", FULL), True),
       ("PGD, 50 % dial surrogate", curve("facenet-vggface2-at50_to_arcface-r50", SHORT), True),
       ("MI + DI, 2 surrogates", curve("facenet-vggface2+facenet-casia_to_arcface-r50_mi1_di0.5", SHORT), True),
       ("MI + DI, 50 % dial + casia", curve("facenet-vggface2-at50+facenet-casia_to_arcface-r50_mi1_di0.5", SHORT), True)],
      [(v, str(k)) for k, v in LOG2.items()], (-0.2, 4.2), (0, 80), point_labels=False)

# 3. Each dial point as a plain-PGD transfer surrogate against ArcFace at 16/255: transfer peaks in the middle.
DIAL = [(0, "facenet-vggface2"), (25, "facenet-vggface2-at25"), (40, "facenet-vggface2-at40"), (50, "facenet-vggface2-at50"),
        (60, "facenet-vggface2-at60"), (75, "facenet-vggface2-at75"), (100, "facenet-vggface2-at")]
chart("docs/figures/dial_surrogate.svg", "Dial points as transfer surrogates: PGD to ArcFace at 16/255",
      "surrogate weights, % of the way from the original to the AT model", "success on ArcFace",
      [(mode, [(pct, rate(f"{m}_to_arcface-r50", mode, 16), None) for pct, m in DIAL], True) for mode in ("dodging", "impersonation")],
      [(x, f"{x} %") for x in (0, 25, 50, 75, 100)], (-3, 103), (0, 80), point_labels=False)
