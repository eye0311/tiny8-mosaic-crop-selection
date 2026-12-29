"""Vector data graphic for the separate graphical abstract upload."""
from statistics import mean

import io
import json
import os
from uuid import uuid4

os.environ["MPLBACKEND"] = "Agg"
from PIL import Image
from matplotlib.text import Text
from pypdf import PdfReader

if __package__:
    from . import nature_style as ns
    from .manifest import digest, load, parser, publish
    from .palette import Abstract as pal
else:
    import nature_style as ns
    from manifest import digest, load, parser, publish
    from palette import Abstract as pal

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.font_manager import findfont, FontProperties


def graphical_abstract(e, dpi):
    probe, sim = e["s4_probe"], e["s3_all_sim"]["strategies"]
    test, plan = e["s5_test"], e["s5_plan"]
    low = sim["e01_640"]["config"]["load_imgsz"]
    high = sim["e16_default"]["config"]["load_imgsz"]
    config = sim["M2-Tiny8"]["config"]
    budget, tau = config["K_m2"], config["tiny_thr"]
    n = probe["batches"] * probe["batch"]
    a, c, tiny = [probe["protocol_B"][m]["last"]["hit_pct"] for m in ("A", "C", "Tiny8")]
    replay_n = e["s3_sim"]["protocol"]["n_mosaic_samples"]
    before, after = [sim[k]["s1_bins"][f"le{tau:g}"]["survival_rate_pct"]
                     for k in ("e16_default", "M2-Tiny8")]
    groups = [g for g in plan["group_order"] if g.startswith("P2_")]
    factors = plan["froc"]["factors"]
    primary = next(b for b in factors if b == 1)
    endpoint = f"{primary:.2f}x \u2264{tau:g}"
    fppi = mean(test["anchors"][g] for g in groups) / test["n_images"]
    gains = [test["ci95"][g]["Tiny8-C"][endpoint]["delta_pp"] for g in groups]
    ap = {method: mean(test["models"][g][method][str(high)]["native"]["map5095"]
                       for g in groups) for method in test["models"][groups[0]]}
    duration = e["s4_val"]["ratios"]["mean"]["Tiny8"]["time_pct"]
    batches = [probe["protocol_A"][m]["batch"] for m in ("Tiny8", "Full960")]
    for g in groups:
        ci = test["ci95"][g]
        full = ci["Tiny8-Full960"]
        comparisons = [f"AP{low}"] + [f"{b:.2f}x \u2264{tau:g}" for b in factors]
        if min(full[k]["low"] for k in comparisons) <= 0 or ci["Tiny8-C"][endpoint]["low"] <= 0:
            raise ValueError("Check the tiny-recall and guard comparisons")
        density = ci["Tiny8-All8"][endpoint]
        if not density["low"] <= 0 <= density["high"]:
            raise ValueError("Check the density comparison")
    if max(ap, key=ap.get) != "Rand8" or not c < a < tiny or not before < after:
        raise ValueError("Check abstract direction")

    width, height = 2656, 1062
    w, h = width * 72 / dpi, height * 72 / dpi
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    for weight in ("normal", "bold"):
        findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
    ink, slate, rule = pal.INK, pal.MUTED, pal.RULE
    native, green, blue = (pal.METHOD[m] for m in ("A", "C", "Tiny8"))
    full = pal.METHOD["Full960"]

    def text(x, y, value, size=10.5, color=ink, bold=False, align="center"):
        return ax.text(x, y, value, fontsize=size, fontfamily="Arial", color=color,
                weight="bold" if bold else "normal", ha=align, va="center")

    def rect(x, y, dx, dy, fill, edge="none", lw=.8):
        return ax.add_patch(Rectangle((x, y), dx, dy, facecolor=fill, edgecolor=edge, linewidth=lw, alpha=1))

    def arrow(x, end, y, color):
        rect(x, y-.85, end-x-5, 1.7, color)
        ax.add_patch(Polygon([(end-6, y-3.7), (end, y), (end-6, y+3.7)], color=color))

    # Schematic windows, independent of any sampled photograph or benchmark instance.
    def canvas(x, y, side):
        for i, color in enumerate(pal.MOSAIC):
            rect(x + i%2 * side/2, y + i//2 * side/2, side/2, side/2, color, "white", .5)
        for u, v in ((.13, .14), (.13, .35), (.31, .35), (.56, .13), (.76, .27),
                     (.26, .72), (.58, .57), (.73, .57), (.58, .74), (.73, .74)):
            rect(x + u*side, y + v*side, side*.086, side*.108, "white", ink, .72)

    # A continuous left-to-right visual path, with one shared trade-off strip.
    left, mid, right = 96, 302, 524
    rect(193, 11, .7, 195, rule)
    rect(411, 11, .7, 195, rule)
    for x in (193, 411):
        rect(x-5, 63, 11, 15, "white")
        arrow(x-6, x+7, 70, slate)

    text(left, 15, "Tiny coverage falls", 13.5, ink, True)
    text(left, 34, f"Fixed {low} \u00d7 {low} input")
    # A wider image footprint leaves fewer objects inside a crop of fixed size.
    for x, load, label, color in [(51, low, "A", native), (141, high, "C", green)]:
        scale = load/low
        rect(x-31, 48, 62, 39, pal.PANEL)
        for u, v in ((-14, -10), (-14, 9), (0, -4), (0, 6), (14, -8), (14, 10)):
            cx, cy = x+u*scale, 67+v*scale
            inside = abs(cx-x)+2*scale < 18 and abs(cy-67)+2.5*scale < 18
            rect(cx-2*scale, cy-2.5*scale, 4*scale, 5*scale,
                 "white", color if inside else pal.LOSS, 1)
        rect(x-18, 49, 36, 36, "none", color, 1.45)
        text(x, 97, f"{label} loads {load}", 10.5, color, True)
    arrow(87, 105, 67, slate)
    text(left, 119, "Tiny GTs with positives", 10.5, ink, True)
    for y, tag, pct, color in [(141, "A", a, native), (163, "C", c, green)]:
        text(17, y, tag, 11, color, True)
        rect(29, y-4.6, 90*pct/a, 9.2, color)
        text(181, y, f"{pct:.2f}%", 14, color, True, "right")
    text(left, 185, f"{c-a:.2f} pp".replace("-", "\u2212"), 15, pal.LOSS, True)
    text(left, 201, f"Probe of {n} Mosaics", 10, slate)

    text(mid, 15, "Tiny8 at training time", 13.5, blue, True)
    text(mid, 34, f"Score {budget} shifts on boxes in parallel")
    canvas(209, 48, 40)
    rect(209, 48, 40, 40, "none", blue, 1.6)
    arrow(255, 271, 68, blue)
    canvas(279, 46, 44)
    for i in range(budget-1):
        rect(280+(i*13 % 21), 47+(i*8 % 21), 22, 22, "none", slate, .55)
    rect(300, 66, 22, 22, "none", blue, 1.9)
    arrow(330, 346, 68, blue)
    rect(355, 48, 40, 40, pal.TINY_BAND, blue, 1.6)
    for u in (362, 375):
        for v in (55, 70):
            rect(u, v, 7, 9, "white", blue, 1.25)
    text(229, 100, f"{high} Mosaic", 10, slate)
    text(301, 100, f"K = {budget}", 10, blue, True)
    text(375, 100, "Warp once", 10, blue, True)
    # Use an explicit Arial subscript to preserve the 9.5 pt minimum in the PDF.
    renderer = fig.canvas.get_renderer()

    def width_pt(value, prop):
        return renderer.get_text_width_height_descent(value, prop, False)[0] * 72 / dpi

    runs = [("Maximize survivors with s", 12.4, 119), ("ref", 9.6, 121.8), (f" ≤ {tau:g} px", 12.4, 119)]
    widths = [width_pt(value, FontProperties(family="Arial", size=size)) for value, size, _ in runs]
    gap = .75
    x = mid - sum(widths) / 2 - gap
    for (value, size, y), length in zip(runs, widths, strict=True):
        text(x, y, value, size, align="left")
        x += length + gap
    text(207, 142, "Tiny GT coverage", 10.5, ink, True, "left")
    text(397, 142, f"{tiny:.2f}%", 15.5, blue, True, "right")
    text(mid, 164, f"Survival in replay ({replay_n:,} Mosaics)", 10, slate)
    text(mid, 181, f"{before:.2f}%  \u2192  {after:.2f}%", 13.5, blue, True)
    text(mid, 201, "Unchanged inference graph", 10.5, ink, True)

    text(right, 15, "VisDrone test-dev", 13.5, ink, True)
    text(right, 34, f"Blind test  \u00b7  {len(groups)} seeds  \u00b7  {primary:g}\u00d7 \u2248 {fppi:.0f} FP/img")
    text(right, 58, f"Tiny recall gain over C at {primary:g}\u00d7", 11, ink, True)
    for x, group, delta in zip((473, 575), groups, gains, strict=True):
        text(x, 81, f"+{delta:.2f} pp", 15, blue, True)
        text(x, 99, group.split("_")[1], 10, slate)
    rect(425, 111, 198, .7, rule)
    duration_label = ax.text(487, 135, f"{duration:.1f}%", family="Arial", size=15.5, weight="bold", color=blue, ha="right")
    ax.text(490, 135, "of Full960 training time", family="Arial", size=10.5, weight="bold", color=full)
    rect(425, 144, 198, 6, pal.GRID)
    progress = rect(425, 144, 198*duration/100, 6, blue)
    pal.verify(progress.get_facecolor(), pal.METHOD["Tiny8"], progress)
    pal.verify(duration_label.get_color(), pal.METHOD["Tiny8"], duration_label)
    text(right, 161, f"Batch size {batches[0]} vs. {batches[1]}", 10, slate)
    text(right, 182, f"Higher AP{low} vs. Full960", 10.5, full, True)
    text(right, 198, f"Tiny recall up at all {len(factors)} FP budgets", 10.5, ink, True)

    rect(0, 216, w, h-216, pal.CAVEAT)
    divider = .53 * w
    # Center the complete contrast, with one natural word space between coloured runs.
    parts = [(f"Rand8 leads mean AP{high}", pal.METHOD["Rand8"]),
             (f"({ap['Rand8']:.2f}% vs.", ink), (f"{ap['Tiny8']:.2f}% for Tiny8)", blue)]
    prop = FontProperties(family="Arial", weight="bold", size=10.5)
    space = width_pt(" ", prop)
    x = (divider - sum(width_pt(v, prop) for v, _ in parts) - 2*space) / 2
    for value, color in parts:
        text(x, 235, value, 10.5, color, True, "left")
        x += width_pt(value, prop) + space
    rect(divider - .45, 226, .9, 18, pal.RULE)
    text((divider + w) / 2, 235, "Total box density (All8) remains a competing factor.", 10.5, pal.METHOD["All8"])

    return fig, dict(font="Arial", coverage_pct=[a, c, tiny], change_pp=c-a, probe_mosaics=n,
                     replay_mosaics=replay_n, survival_pct=[before, after], translations=budget,
                     reference_px=tau, primary_deltas_pp=gains, fp_per_image=fppi,
                     time_pct=duration, batch_sizes=batches, budgets=factors,
                     mean_ap={m: ap[m] for m in ("Rand8", "Tiny8")})


def build(folder):
    folder.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"pdf.fonttype": 42, "savefig.bbox": None})
    fig, report = graphical_abstract(load()["evidence"], 300)
    # Preserve the 2656 x 1062 artwork at a 140.55 mm print width, including strokes.
    dpi = 480
    ratio = 300 / dpi
    fig.set_size_inches(2656 / dpi, 1062 / dpi)
    fig.set_dpi(dpi)
    for ax in fig.axes:
        for artist in ax.texts:
            artist.set_fontsize(artist.get_fontsize() * ratio)
        for patch in ax.patches:
            patch.set_linewidth(patch.get_linewidth() * ratio)
    fig.canvas.draw()
    bounds = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent(fig.canvas.get_renderer())
            if not (fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max)):
                raise ValueError(f"Clipped text: {t}")
            if any(b.overlaps(previous) for previous in bounds):
                raise ValueError(f"Overlapping text: {t}")
            bounds.append(b)
    pdf, png, tiff = io.BytesIO(), io.BytesIO(), io.BytesIO()
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, format="png", dpi=dpi)
    with Image.open(png) as im:
        if im.size != (2656, 1062):
            raise ValueError(im.size)
        im.convert("RGB").save(tiff, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    scratch = folder / f"{uuid4().hex}.pdf"
    scratch.write_bytes(pdf.getvalue())
    try:
        audit, failures = ns.audit_figure(fig, pdf_path=scratch, width_mm=2656 * 25.4 / dpi, verbose=False)
    finally:
        scratch.unlink()
    plt.close(fig)
    doc = PdfReader(pdf, strict=True)
    if failures or len(doc.pages) != 1 or doc.pages[0].images:
        raise ValueError(audit)
    files = {"Graphical_Abstract." + ext: stream.getvalue()
             for ext, stream in [("pdf", pdf), ("png", png), ("tif", tiff)]}
    report.update(nature_audit=audit, dpi=dpi, text_boxes_checked=len(bounds),
                  sha256={k: digest(v) for k, v in files.items()})
    files["abstract_audit.json"] = json.dumps(report, indent=2, allow_nan=False).encode()
    publish(folder, files)
    print("Graphical abstract: 2656 x 1062,", len(bounds), "text boxes,", failures, "violations")


if __name__ == "__main__":
    build(parser(__doc__).parse_args().out)
