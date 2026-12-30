"""Vector data graphic for the separate graphical abstract upload."""
import io
import json
import os
from statistics import mean

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Polygon, Rectangle
from pypdf import PdfReader

if __package__:
    from . import palette as p
    from .manifest import digest, load, parser, publish
else:
    import palette as p
    from manifest import digest, load, parser, publish

HAIR = "#D8E0E8"
ZERO, GAP = 173.2, 1.3  # Time axis in mm, with a shared scale of 6 mm/h.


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
    hours = [mean(e["s4_val"]["models"][m][g.split("_")[1]]["h"] for g in groups)
             for m in ("Tiny8", "Full960")]
    gap = mean(test["models"][g]["Full960"][str(high)]["coco"][">24"][1]
               - test["models"][g]["Tiny8"][str(high)]["coco"][">24"][1] for g in groups)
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
    if gap <= 0 or hours[0]/hours[1]*100 != duration:
        raise ValueError("Check training time and large-object AP")
    if max(ap, key=ap.get) != "Rand8" or not c < a < tiny or not before < after:
        raise ValueError("Check abstract direction")

    width, height = 2656, 1062
    w, h = width * 25.4 / dpi, height * 25.4 / dpi
    for weight in ("normal", "bold"):
        findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=p.WHITE)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")

    def text(x, y, label, size, color=p.INK, ha="center", bold=False):
        return ax.text(x, y, label, fontsize=size, fontfamily="Arial", color=color, ha=ha, va="center", alpha=1.0,
                       weight="bold" if bold else "normal", parse_math=False)

    def rect(x, y, w, h, fill="none", edge="none", lw=0.8, **kw):
        return ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, alpha=1.0, **kw))

    def line(xs, ys, color=HAIR, lw=0.5, **kw):
        return ax.plot(xs, ys, color=color, lw=lw, alpha=1.0, solid_capstyle="butt", **kw)[0]

    def arrow(x, end, y, color=p.MUTED):
        line([x, end-2], [y, y], color, 1)
        ax.add_patch(Polygon([(end-2.2, y-1.2), (end, y), (end-2.2, y+1.2)],
                             fc=color, ec="none", alpha=1.0))

    def mosaic(x, y, w, h, cx, cy, lw):
        rect(x, y, w, h, p.WHITE)
        rect(cx, y, x+w-cx, cy-y, p.GRID)
        rect(x, cy, cx-x, y+h-cy, p.GRID)
        line([cx, cx], [y, y+h], p.WHITE, 0.6, zorder=1)
        line([x, x+w], [cy, cy], p.WHITE, 0.6, zorder=1)
        rect(x, y, w, h, edge=p.OTHER, lw=lw)

    def targets(positions, w, h, color, lw):
        for x, y in positions:
            rect(x, y, w, h, p.WHITE, color, lw, zorder=4)

    for x in (74.25, 150.75):
        arrow(x-2.25, x+2.25, 28.5)
        line([x, x], [45, 75.5])
    rect(12, 21.5, 20, 14, p.GRID, p.OTHER, 0.6)
    rect(15.5, 22, 13, 13, edge=p.OTHER, lw=1.2)
    targets([(16.7, 23.2), (21.1, 24.4), (25.5, 23.6), (18, 29.4), (22.3, 31.7),
             (25.4, 28.3)], 1.6, 2, p.OTHER, 0.8)
    arrow(34.5, 41.5, 28.5)
    rect(45, 21.5, 20, 14, p.GRID, p.OTHER, 0.6)
    rect(42.2, 21.5, 2.8, 14, edge=p.LOSS, lw=0.85, ls=(0, (2, 1.4)))
    r = 3.6 * 25.4 / 144
    for cy in (25, 31.7):
        for dy in (-r, r):
            line([43.6-r, 43.6+r], [cy-dy, cy+dy], p.LOSS, 1)
    rect(48.5, 22, 13, 13, edge=p.C, lw=1.3)
    targets([(50.7, 24.2), (56.9, 30.2)], 2.2, 2.6, p.C, 0.9)
    line([14.5, 14.5], [52.2, 66.2])
    rect(14.5, 53.4, a*34/22, 4.2, p.OTHER)
    rect(14.5, 60.9, c*34/22, 4.2, p.C)

    mosaic(80.5, 21, 15, 15, 88, 28.5, 0.9)
    targets([(82.2, 22.5), (85.6, 25.1), (91.5, 23.5), (83.6, 31),
             (89.2, 29.5), (92.5, 29.8), (89.6, 33), (92.8, 32.9)], 1.2, 1.5, p.INK, 0.7)
    arrow(97, 102.5, 28.5)
    mosaic(104.5, 20.5, 16, 16, 112.5, 28.5, 0.9)
    for x, y in ((105.1, 21.1), (112.1, 21.1), (105.1, 28.1)):
        rect(x, y, 7.8, 7.8, edge=p.OTHER, lw=0.6, ls=(0, (2, 1.5)))
    rect(112, 28, 7.8, 7.8, p.HIGHLIGHT_ROW, p.TINY8, 1.6)
    arrow(122, 127.5, 28.5, p.TINY8)
    rect(129.5, 21, 15, 15, p.HIGHLIGHT_ROW, p.TINY8, 1.4)
    targets([(132, 23.1), (138.6, 23.7), (132.8, 30.1), (139.2, 29.9)], 2.4, 2.8, p.TINY8, 1)
    rect(81, 52.5, 63, 15, p.HIGHLIGHT_ROW, zorder=0)
    rect(156.5, 19.5, 59.875, 22, p.HIGHLIGHT_ROW, zorder=0)
    line([ZERO, ZERO], [52.2, 66.2])
    rect(ZERO, 53.4, 6*hours[0], 4.2, p.TINY8)
    rect(ZERO, 60.9, 6*hours[1], 4.2, p.FULL960)
    line([6, 218.875], [80.5, 80.5], lw=0.6)

    text(38.5, 7.5, "Tiny coverage falls", 11.5, bold=True)
    text(38.5, 13.5, f"{low}×{low} input", 8.5, p.MUTED)
    text(22, 40, f"A ({low})", 8.5)
    text(55, 40, f"C ({high})", 8.5, p.C)
    text(38.5, 48, f"Positive coverage ({n} Mosaics)", 9.5)
    text(12.5, 55.5, "A", 9.5, ha="right")
    text(44, 55.5, f"{a:.2f}%", 9.5, ha="left")
    text(12.5, 63, "C", 9.5, p.C, "right")
    text(37.5, 63, f"{c:.2f}%", 9.5, p.C, "left")
    text(51.5, 63, f"{c-a:+.2f} pp".replace("-", "−"), 9.5, p.C, "left")
    text(38.5, 74, "Border crops lose tiny GTs", 8.5)
    text(112.5, 7.5, "Tiny8 selection", 11.5, p.TINY8, bold=True)
    text(112.5, 13.5, f"{budget} box-only shifts", 8.5, p.MUTED)
    text(88, 40, f"{high} Mosaic", 8.5, p.MUTED)
    text(112.5, 40, f"K={budget}", 8.5, p.TINY8)
    text(137, 40, "Warp once", 8.5, p.TINY8)

    runs = [("Maximize s", 9.5, 48), ("ref", 8.5, 48.9), (f" ≤ {tau:g} px", 9.5, 48)]
    renderer = ax.figure.canvas.get_renderer()
    widths = [renderer.get_text_width_height_descent(s, FontProperties(family="Arial", size=size),
                                                      ismath=False)[0]*25.4/dpi for s, size, _ in runs]
    x = 112.5 - (sum(widths)+0.5)/2
    for (s, size, y), width in zip(runs, widths):
        text(x, y, s, size, ha="left")
        x += width + 0.25

    text(96.7, 60, "Tiny8 coverage", 9.5)
    text(126.5, 57.2, f"{tiny:.2f}%", 13.5, p.TINY8, bold=True)
    text(126.5, 63.25, f"({tiny-c:+.2f} pp vs C)", 9.5, p.TINY8, bold=True)
    text(112.5, 74, "0 inference overhead", 8.5)
    text(186.44, 7.5, "VisDrone test-dev", 11.5, bold=True)
    text(186.44, 13.5, f"Blind · {len(groups)} seeds · ~{fppi:.0f} FP/img", 8.5, p.MUTED)
    text(186.44, 23, "Tiny recall vs C", 9.5)
    for x, group, gain in zip((171.5, 201.4), groups, gains, strict=True):
        text(x, 31.5, f"{gain:+.2f} pp", 13.5, p.TINY8, bold=True)
        text(x, 38.5, group.split("_")[1], 8.5, p.MUTED)
    # Center the three runs together, keeping both parentheses in the heading ink.
    title = [("Training time (", p.INK), (f"−{100-duration:.1f}%", p.TINY8), (")", p.INK)]
    font = FontProperties(family="Arial", size=9.5)
    widths = [renderer.get_text_width_height_descent(s, font, ismath=False)[0]*25.4/dpi for s, _ in title]
    x = 186.44 - (sum(widths)+0.04)/2
    for (s, color), width in zip(title, widths):
        text(x, 48, s, 9.5, color, "left")
        x += width + 0.02

    text(ZERO-GAP, 55.5, f"Tiny8 (b={batches[0]})", 8.5, p.TINY8, "right", True)
    text(ZERO+6*hours[0]+GAP, 55.5, f"{hours[0]:.2f} h", 9.5, p.TINY8, "left")
    text(ZERO-GAP, 63, f"Full960 (b={batches[1]})", 8.5, p.FULL960, "right")
    text(ZERO+6*hours[1]+GAP, 63, f"{hours[1]:.2f} h", 9.5, p.FULL960, "left")
    text(186.44, 74, f"Higher AP{low} · {len(factors)}/{len(factors)} FP budgets", 8.5)
    text(112.44, 85.2, f"Trade-offs: Rand8 led AP{high} ({ap['Rand8']:.2f}% vs {ap['Tiny8']:.2f}%); "
         f"Full960 led >24 px (+{gap:.2f} pp); "
         "All8 shares high tiny density.", 8.5, p.MUTED)

    return fig, dict(font="Arial", coverage_pct=[a, c, tiny], change_pp=c-a, probe_mosaics=n,
                     replay_mosaics=replay_n, survival_pct=[before, after], translations=budget,
                     reference_px=tau, primary_deltas_pp=gains, fp_per_image=fppi,
                     time_pct=duration, batch_sizes=batches, budgets=factors,
                     training_hours=hours, full960_gt24_lead_pp=gap,
                     mean_ap={m: ap[m] for m in ("Rand8", "Tiny8")})


def build(folder):
    dpi = 300
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "savefig.bbox": None,
                         "path.simplify": False, "lines.scale_dashes": False, "image.composite_image": False})
    fig, report = graphical_abstract(load()["evidence"], dpi)
    fig.canvas.draw()
    bounds = []
    for t in fig.axes[0].texts:
        b = t.get_window_extent(fig.canvas.get_renderer())
        if not (fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max)):
            raise ValueError(f"Clipped text: {t}")
        if any(b.overlaps(previous) for previous in bounds):
            raise ValueError(f"Overlapping text: {t}")
        bounds.append(b)

    pdf, png, tiff = io.BytesIO(), io.BytesIO(), io.BytesIO()
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    if rgba.shape != (1062, 2656, 4) or not (rgba[:, :, 3] == 255).all():
        raise ValueError("Unexpected canvas size or opacity")
    # Avoid retired inks produced by antialiasing, changing blue by one level at those edges.
    pixels = rgba.view(">u4").reshape(rgba.shape[:2])
    for code in (p.Abstract.TINY_BAND, p.Abstract.PANEL, "#FAFCFC"):
        rgba[:, :, 2][pixels == int(code[1:] + "FF", 16)] -= 1
    image = Image.fromarray(rgba).convert("RGB")
    image.save(png, format="PNG", dpi=(dpi, dpi))
    image.save(tiff, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    # libtiff leaves the alignment byte after the last strip unspecified.
    with Image.open(tiff) as tif:
        end = tif.tag_v2[273][-1] + tif.tag_v2[279][-1]
    with tiff.getbuffer() as raw:
        ifd = int.from_bytes(raw[4:8], "little")
        if raw[:4] != b"II*\0" or ifd-end not in (0, 1):
            raise ValueError("Unexpected TIFF strip layout")
        raw[end:ifd] = bytes(ifd-end)

    # This standalone upload has its own physical dimensions and four type sizes.
    doc = PdfReader(pdf, strict=True)
    page = doc.pages[0]
    size = [float(page.mediabox.width), float(page.mediabox.height)]
    sizes = sorted({float(args[1]) for args, op in page.get_contents().operations if op == b"Tf"})
    if len(doc.pages) != 1 or size != [637.44, 254.88] or page.images or sizes != [8.5, 9.5, 11.5, 13.5]:
        raise ValueError(f"Unexpected abstract page or type sizes: {size}, {sizes}")
    fonts = []
    for ref in page["/Resources"]["/Font"].values():
        font = ref.get_object()
        child = font["/DescendantFonts"][0].get_object()
        if child["/Subtype"] != "/CIDFontType2" or not child["/FontDescriptor"]["/FontFile2"].get_data():
            raise ValueError("Expected embedded TrueType fonts")
        fonts.append(font["/BaseFont"].split("+")[-1])
    if sorted(fonts) != ["Arial-BoldMT", "ArialMT"]:
        raise ValueError(fonts)
    files = {"Graphical_Abstract." + ext: stream.getvalue()
             for ext, stream in [("pdf", pdf), ("png", png), ("tif", tiff)]}
    report.update(pdf_audit=dict(page_size_pt=size, font_sizes_pt=sizes, embedded=sorted(fonts)),
                  dpi=dpi, text_boxes_checked=len(bounds), sha256={k: digest(v) for k, v in files.items()})
    files["abstract_audit.json"] = json.dumps(report, indent=2, allow_nan=False).encode()
    publish(folder, files)
    print("Graphical abstract: 2656 x 1062,", len(bounds), "text boxes, 300 dpi")


if __name__ == "__main__":
    build(parser(__doc__).parse_args().out)
