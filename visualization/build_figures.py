"""Build the five non-photographic figures without weights or datasets."""
import io
import json
import math
import os
import re
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

os.environ["MPLBACKEND"] = "Agg"
from pypdf import PdfReader
from matplotlib.lines import Line2D
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from PIL import Image
import numpy as np

if __package__:
    from . import palette as p, nature_style as ns
    from .manifest import digest, load, parser, publish
else:
    import palette as p
    import nature_style as ns
    from manifest import digest, load, parser, publish

MANIFEST = load()
DPI = 300
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": p.INK,
    "axes.labelcolor": p.INK, "axes.edgecolor": "#ACBAC4", "axes.linewidth": .6,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "xtick.color": p.MUTED, "ytick.color": p.MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "grid.color": p.GRID, "grid.linewidth": .55,
    "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": DPI, "savefig.dpi": DPI,
})
plt.rcParams.update({"xtick.color": "#526475", "ytick.color": "#526475",
                     "font.family": "Arial", "pdf.fonttype": 42, "image.composite_image": False,
                     "lines.scale_dashes": False, "savefig.bbox": None, "path.simplify": False})

F2 = "F2_method_mosaic_selection"
F6 = "F6_training_cost_accuracy"
F7 = "F7_qualitative_val_scenes"
METHODS = ("Tiny8", "Full960", "C", "All8", "Rand8")
METRICS = ("h", "recall_le4", "ap640", "ap960")
F1 = "F1_loading_geometry_cost"
F3 = "F3_assigner_tiny_coverage"
F4 = "F4_budget_threshold_sensitivity"
F5 = "F5_froc_recall_ci"
E = MANIFEST["evidence"]
CONFIG = E["s3_all_sim"]["strategies"]
BASE = E["s2_diag"]["part1b"]
SIDE = BASE["aug_hyperparams_verified"]["imgsz"]
TINY = CONFIG["M2-Tiny8"]["config"]
STAGES = {"Survived": p.C, "Mosaic border": p.LOSS, "RandomPerspective": "#9BA8B4",
          "Post-warp filter": p.REST}
COVERAGE_INKS = {"A": p.OTHER, "C": p.C, "All8": p.OTHER, "Tiny8": p.TINY8}
OCHRE = "#A86E2E"
SEEDS = {"Seed 0": ("#2E6F7E", "o"), "Seed 1": (OCHRE, "s")}

K, TAU = TINY["K_m2"], TINY["tiny_thr"]
T1 = MANIFEST["tables"]["T1"]
FROC = T1["protocol"]["froc"]
TINY_GT = E["s1_factorial"]["seeds"]["s0"]["unified_fp_primary"]["size_table"]["le4"]["n_gt"]
TINY_BIN = FROC["bins"][0]
HP = E["s2_diag"]["part1b"]["aug_hyperparams_verified"]
SIZE = HP["imgsz"]


def signature(record):
    return digest(json.dumps(record, sort_keys=True).encode())




def check(ok, what):
    if not ok:
        raise ValueError(what)


def cost_data():
    table = MANIFEST["tables"]["T2"]
    val = MANIFEST["evidence"]["s4_val"]
    test = MANIFEST["evidence"]["s5_test"]["models"]
    aliases = {"Select": "Select-Mosaic", "Kim": "Kim-SAM", "MultiScale": "Multi-Scale"}
    if len(table) != 10 or not set(METHODS) <= table.keys():
        raise ValueError("T2 method set")
    values, errors = {}, {"time": [], "testdev": []}
    seeds = ("s0", "s1", "mean")
    for key in METRICS:
        col = values[key] = {}
        timing = key == "h"
        diffs = errors["time" if timing else "testdev"]
        for name, run in table.items():
            triplet = col[name] = {s: run["val" if timing else "testdev"][s][key] for s in seeds}
            for seed in seeds[:2]:
                if timing:
                    expected = val["models"][aliases.get(name, name)][seed]["h"]
                else:
                    row = test["P2_" + seed][name]
                    expected = (row["froc"]["1.0"]["recalls"]["≤4"] if key == "recall_le4"
                                else row[key[2:]]["native"]["map5095"])
                diffs.append(abs(triplet[seed] - expected))
            diffs.append(abs(triplet["mean"] - (triplet["s0"] + triplet["s1"]) / 2))
    counts = {k: len(v) for k, v in errors.items()}
    if counts != {"time": 30, "testdev": 90} or any(d != 0 for seq in errors.values() for d in seq):
        raise ValueError("T2, run records or means disagree")
    ratio = val["ratios"]["mean"]["Tiny8"]["time_pct"]
    relative = 100 * values["h"]["Tiny8"]["mean"] / values["h"]["Full960"]["mean"]
    rows = {m: [values[k][m]["mean"] for k in METRICS] for m in METHODS}
    check(relative == ratio, "T2 time ratio")
    winners = [max(rows, key=lambda m: rows[m][i]) for i in range(1, 4)]
    check(winners == ["Tiny8", "Tiny8", "Rand8"], "T2 winners")
    return dict(columns=METRICS, rows=rows, highest=winners, reduction_pct=100-ratio,
                values_checked=sum(counts.values()), source="tables/T2/val and tables/T2/testdev",
                checks=["evidence/s4_val/models", "evidence/s5_test/models", "arithmetic means"], batch={m: E["s4_probe"]["protocol_A"][m]["batch"]
                                                    for m in ("Tiny8", "Full960")})


def sheet(height):
    fig, spec = ns.new_figure(width=162.0, height_mm=height, preset="readable",
                              constrained=False, tick_direction="out")
    plt.rcParams.update({"svg.hashsalt": "visdrone-v4", "image.composite_image": False,
                         "grid.alpha": 1, "grid.color": p.GRID, "axes.labelcolor": p.INK,
                         "text.color": p.INK, "axes.edgecolor": p.MUTED})
    return fig, spec


def photo(ax, pixels):
    n = pixels.shape[0]
    check(pixels.shape == (n, n, 3), "Square photo")
    ax.imshow(pixels, extent=(0, n, n, 0), interpolation="lanczos", alpha=1)
    ax.set_axis_off()
    ax.set_autoscale_on(False)


def heading(ax, value, ink=p.INK, below=False):
    ax.annotate(value, (.5, 0 if below else 1), xycoords="axes fraction",
                xytext=(0, -4 if below else 4), textcoords="offset points",
                va="top" if below else "bottom", ha="center", color=ink,
                fontsize=8.5, weight="bold" if ink == p.TINY8 else "normal", alpha=1)


def outline(ax, x, y, w, h, ink, lw, halo=p.WHITE, extra=.8, dash=None):
    if halo:
        outline(ax, x, y, w, h, halo, lw+extra, halo=None)
    r = ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=lw,
                               clip_on=False, linestyle=(0, dash) if dash else "-", alpha=1, zorder=3))
    p.verify(r.get_edgecolor(), ink, r)


def method(canvas, crops, info):
    fig, spec = sheet(134)
    # The top 61 mm spans the mosaic and the plot with its x labels.
    gs = fig.add_gridspec(4, 3, left=1/162, right=161/162, top=129/134, bottom=7/134,
                          width_ratios=[61, 14, 85], height_ratios=[53.7, 7.3, 61-154/3, 154/3],
                          wspace=0, hspace=0)
    a = fig.add_subplot(gs[:2, 0])
    photo(a, canvas)
    for i, ((x, y), ink) in enumerate(zip(info["origins"], (p.C, p.OTHER, p.TINY8))):
        outline(a, x, y, info["side"], info["side"], ink, [1.3, 1.25, 1.8][i],
                extra=1.15, dash=(4, 2.2) if i == 1 else None)
        a.annotate(("C", "All8", "Tiny8")[i], (x, y), xytext=(3.5, -3.5), textcoords="offset points",
                   color=p.MUTED if i == 1 else ink, weight="bold", ha="left", va="top",
                   bbox=dict(fc=p.WHITE, ec="none", alpha=1, pad=.8), alpha=1)

    b = fig.add_subplot(gs[0, 2])
    ns.clean_axes(b, grid_axis="y")
    b.grid(axis="y", color=p.GRID, alpha=1, ls="--", lw=.4)
    total, tiny = np.array(info["counts_all"]), np.array(info["counts_tiny"])
    x = np.arange(len(total))
    b.set(xlim=(-.62, 7.62), ylim=(0, 104), xticks=x, yticks=[0, 20, 40, 60, 80],
          xlabel="Candidate window", ylabel="Surviving boxes")
    b.tick_params(pad=2)
    b.xaxis.labelpad = 2
    b.yaxis.labelpad = 3
    for heights, base, ink in [(tiny, np.zeros_like(tiny), p.TINY8), (total-tiny, tiny, p.REST)]:
        bars = b.bar(x, heights, bottom=base, color=ink, width=.73, lw=0, alpha=1)
        for bar, h, lo in zip(bars, heights, base):
            check(bar.get_height() == h and bar.get_y() == lo, "Stacked counts")
            p.verify(bar.get_facecolor(), ink, bar)
    for k, name, ink, mid, y in [(0, "C", p.C, .37, 27), (4, "All8", p.MUTED, 4, 99),
                                 (2, "Tiny8", p.TINY8, 2, 57)]:
        b.plot([k, mid], [total[k]+1, y-13], color=ink, lw=.72, alpha=1)
        b.text(mid, y, name, ha="center", va="center", weight="bold", color=ink, alpha=1)
        text = f"{tiny[k]} tiny" if k == 2 else f"{total[k]} total, {tiny[k]} tiny"
        b.text(mid, y-7.7, text, ha="center", va="center", color=ink, fontsize=8, alpha=1)
    for k in np.flatnonzero(tiny):
        b.text(k, tiny[k]/2, str(tiny[k]), color=p.WHITE, ha="center", va="center", alpha=1)
    slot = gs[0, 2].subgridspec(2, 2, height_ratios=[13, 40.7], width_ratios=[35, 50], hspace=0, wspace=0)
    ax_leg = fig.add_subplot(slot[0, 0])
    handles = [Rectangle((0,0), 1, 1, facecolor=c, edgecolor="none", alpha=1) for c in (p.TINY8, p.REST)]
    ns.shared_legend(fig, handles, [r"Tiny ($s_{\mathrm{ref}}$ ≤ 4 px)", "Other boxes"],
                     ax=ax_leg, ncol=1, handlelength=1.15, frameon=False, borderpad=0)
    row = gs[-1, :].subgridspec(1, 3, wspace=3/(154/3))
    bottom = []
    for i, (pixels, boxes) in enumerate(crops):
        ax = fig.add_subplot(row[i])
        bottom.append(ax)
        photo(ax, pixels)
        k = info["windows"][i]
        ink = (p.C, p.MUTED, p.TINY8)[i]
        heading(ax, ("Default C", "All8", "Tiny8")[i]+f" (W{k})", ink)
        heading(ax, f"{tiny[k]} tiny / {total[k]} total", p.TINY8 if i==2 else p.INK, below=True)
        for x0, y0, x1, y1 in boxes:
            outline(ax, x0, y0, x1-x0, y1-y0, p.GOLD, .65, p.TINY8, .9)
    ns.label_panels(fig, [a, b, bottom[0]], dy_mm=1.1)
    # Include the tick and axis labels in the physical height of panel b.
    lower_edge = b.get_tightbbox(fig.canvas.get_renderer()).y0
    check(abs(a.bbox.y0-lower_edge)*25.4/DPI < .75, "Mosaic and chart baseline")
    return fig, spec


def cost(rows, winners, reduction):
    fig, spec = sheet(60)
    # Positions in mm across the sheet. The training axis uses hours directly.
    left, width = 17, 74
    ax = fig.add_axes([left/162, 6/60, width/162, 47/60], xlim=(0, 6.5), ylim=(54, 7))
    ns.clean_axes(ax, grid_axis=None)
    ax.spines["left"].set_visible(False)
    ax.set(xticks=[0, 2, 4, 6], yticks=[])
    ax.tick_params(pad=2)
    cols = [105, 128, 151]
    def cell(x, y, value, color=p.INK, bold=False, align="left"):
        fig.text(x/162, 1-y/60, value, ha=align, va="center", fontsize=8.5, alpha=1,
                 weight="bold" if bold else "normal", color=color)

    cell(1.5, 3.5, "Method", bold=True)
    cell(left, 3.5, "Training time (h)", bold=True)
    for x, header in zip(cols, ("1× R≤4 (%)", "AP640 (%)", "AP960 (%)")):
        cell(x, 3.5, header, bold=True, align="center")
    ys = (11.5, 20.5, 31.4, 40.4, 49.4)
    band = Rectangle((.6/162, 1-(ys[0]+4.3)/60), 160.8/162, 8.6/60,
                     fc=p.HIGHLIGHT_ROW, ec="none", alpha=1, zorder=-1, transform=fig.transFigure)
    fig.add_artist(band)
    ax.patch.set_visible(False)
    for name, y in zip(METHODS, ys):
        h, *scores = rows[name]
        ink = p.METHOD[name]
        cell(1.5, y, name, p.MUTED if ink == p.OTHER else ink, name == "Tiny8")
        bar = ax.barh(y, h, height=5.85, color=ink, alpha=1, lw=0)[0]
        p.verify(bar.get_facecolor(), ink, bar)
        check(bar.get_width() == h and bar.get_x() == 0, "Training time")
        ax.text(h-.15, y, f"{h:.3f} h", color=p.WHITE, va="center", ha="right", alpha=1)
        for x, score, best in zip(cols, scores, winners):
            color = p.TINY8 if best == name == "Tiny8" else p.INK
            cell(x+4.65, y, f"{score:.3f}", color, name == best, "right")
    lo, hi = rows["Tiny8"][0], rows["Full960"][0]
    # Here one vertical axis unit is one mm, increasing downwards.
    y = ax.patches[1].get_y() - 1.55
    ax.plot([lo, lo, hi, hi], [y+1.2, y, y, y+1.2], color=p.TINY8, lw=.8, alpha=1)
    ax.text((lo+hi)/2, y-3, f"{reduction:.1f}% less training time", color=p.TINY8,
            va="center", ha="center", weight="bold", alpha=1)
    return fig, spec


STATES = {"matched": (p.C, 1.05, None), "missed": (p.LOSS, 1.05, (1.75, .8)),
          "same": (p.RULE, .30, None)}


def qualitative(scenes):
    fig, spec = sheet(128)
    side = 154/3
    gs = fig.add_gridspec(5, 3, left=1/162, right=161/162, top=127/128, bottom=(127-22-2*side)/128,
                          height_ratios=[7, 6, side, 9, side], hspace=0, wspace=3/side)
    ax_leg = fig.add_subplot(gs[0, :])
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=c if c!=p.RULE else p.OTHER,
                         lw=.95 if c!=p.RULE else .55, ls=(0, dash) if dash else "-", alpha=1)
               for c, lw, dash in STATES.values()]
    ns.shared_legend(fig, handles, ["Matched here only", "Missed here only", "Same outcome"],
                     ax=ax_leg, ncol=3, columnspacing=3, frameon=False)
    context = []
    for row, (image, d) in enumerate(scenes):
        x0, y0, x1, y1 = d["roi_xyxy"]
        cx, cy, right, bottom = d["context_xyxy"]
        slot = 2+row*2
        ctx = fig.add_subplot(gs[slot, 0])
        context.append(ctx)
        photo(ctx, image[cy:bottom, cx:right])
        heading(ctx, "Context")
        outline(ctx, x0-cx, y0-cy, x1-x0, y1-y0, p.WHITE, 1.15, p.INK, 1.35)
        for j, m in enumerate(("C", "Tiny8"), 1):
            ax = fig.add_subplot(gs[slot, j])
            photo(ax, image[y0:y1, x0:x1])
            title = "Default C" if m == "C" else m
            delta = f" ({d['delta']:+d})".replace("-", "−") if m == "Tiny8" else ""
            heading(ax, f"{title} · {d[m]}/{d['n']}{delta}", p.METHOD[m])
            for t in sorted(d["targets"], key=lambda t: t["C"] != t["Tiny8"]):
                x, y, u, v = t["xyxy"]
                same = t["C"] == t["Tiny8"]
                ink, lw, dash = STATES["same" if same else ("matched" if t[m] else "missed")]
                outline(ax, x, y, u-x, v-y, ink, lw, p.MUTED if same else p.WHITE,
                        .22 if same else .56, dash)
    ns.label_panels(fig, context, dy_mm=1.1)
    return fig, spec


def render(name, result, expected_photos, folder):
    fig, spec = result
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds, sizes = [], []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        box = t.get_window_extent(renderer)
        check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Clipped {t}")
        for previous, title in bounds:
            check(not previous.overlaps(box), f"Text collision: {title} and {t.get_text()}")
        bounds.append((box, t.get_text()))
        sizes.append(t.get_fontsize())
        check(t.get_fontname()=="Arial" and not set("★☆*↑↓").intersection(t.get_text()), str(t))
        check(t.get_alpha() in (None, 1), "Text opacity")
    check(set(sizes) <= {8, 8.5, 9.5}, "Typography")
    images = []
    for ax in fig.axes:
        images.extend(ax.images)
        for artist in [*ax.images, *ax.patches, *ax.lines]:
            b = artist.get_window_extent(renderer)
            check(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max), f"Clipping: {artist}")
            check(artist.get_alpha() == 1, "Opacity")
        check(all(l.get_marker() in {"None", "o", "x", "s", "_"} for l in ax.lines)
              and not ax.collections, "Unexpected markers")
    photos = [a.axes.get_position().bounds for a in images]
    if name == F7:
        sizes_mm = [(w*162, h*spec.height_mm) for _,_,w,h in photos]
        check(np.allclose(sizes_mm, 154/3), "Unequal crops")
    png, pdf, svg = io.BytesIO(), io.BytesIO(), io.BytesIO()
    dpi = math.ceil(DPI/.0254)*.0254
    fig.savefig(png, format="png", dpi=DPI, bbox_inches=None, pil_kwargs={"dpi": (dpi, dpi)})
    with Image.open(png) as im:
        im.verify()
    with Image.open(png) as im:
        check(im.size == fig.canvas.get_width_height() and all(abs(v-DPI)<.03 for v in im.info["dpi"]),
              "PNG page size or density")
        check(im.getchannel("A").getextrema() == (255, 255), "Non-opaque PNG")
        pixels, density = im.size, im.info["dpi"]
    for image in images:
        image.set_interpolation("none")
    fig.savefig(pdf, format="pdf", bbox_inches=None, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(svg, format="svg", bbox_inches=None, metadata={"Date": None})
    xml = ElementTree.fromstring(svg.getvalue())
    check(len(xml.findall(".//{*}text")) == len(bounds), "SVG editable text")
    check(len(xml.findall(".//{*}image")) == expected_photos, "SVG photos")
    # Audit the actual PDF bytes before publishing, including on Windows.
    from uuid import uuid4
    scratch = folder / f"{uuid4().hex}.pdf"
    scratch.write_bytes(pdf.getvalue())
    try:
        quality, violations = ns.audit_figure(fig, spec, pdf_path=scratch, verbose=False)
    finally:
        scratch.unlink()
    plt.close(fig)
    check(not violations and quality["uniform_ticks"] and quality["uniform_labels"]
          and np.allclose(quality["pdf_mm"], [162, spec.height_mm]), f"Physical audit: {quality}")
    doc = PdfReader(pdf, strict=True)
    sheet = doc.pages[0]
    content = "".join(sheet.extract_text().split())
    check(len(doc.pages) == 1 and all("".join(s.split()) in content for _, s in bounds if "$" not in s),
          "PDF labels")
    embedded = []
    for ref in sheet["/Resources"]["/Font"].values():
        font = ref.get_object()
        desc = font["/DescendantFonts"][0].get_object()
        check(desc["/Subtype"] == "/CIDFontType2" and "/FontFile2" in desc["/FontDescriptor"],
              "Non-embedded TrueType")
        embedded.append(str(font["/BaseFont"]))
    pts = sorted({float(a[1]) for a, op in sheet.get_contents().operations if op == b"Tf"})
    check(embedded and min(pts)>=5 and max(pts)<=10, "PDF type bounds")
    check(pdf.getvalue().count(b"/Subtype /Image") == expected_photos == len(images), "PDF photos")
    files = {name+".png": png.getvalue(), name+".pdf": pdf.getvalue(), name+".svg": svg.getvalue()}
    return files, dict(nature_audit=quality, pdf_font_pt=pts, embedded_truetype=embedded, pixels=pixels,
                       dpi=density, print_min_pt=min(sizes), print_max_pt=max(sizes),
                       photo_ppi=[im.get_array().shape[1]*25.4/(w*162) for im, (_,_,w,_) in zip(images,photos)],
                       text_boxes_checked=len(bounds), pdf_images=len(images), text_collisions=0,
                       clipped_text=0, all_data_alpha_1=True, no_star_markers=True, vector_text=True)


def axes_style(ax, grid):
    ns.clean_axes(ax, grid_axis=grid)
    ax.grid(axis=grid, color=p.GRID, alpha=1, ls="--", lw=.4)
    ax.tick_params(pad=2)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 3


def panel_headings(fig, axes, titles, dx_mm, dy_mm):
    letters = ns.label_panels(fig, axes, dx_mm=dx_mm, dy_mm=dy_mm, size=9.5)
    for label, title in zip(letters, titles, strict=True):
        x, y = label.get_position()
        fig.text(x+5/162, y, title, fontsize=8.5, color=p.INK, weight="bold", va="bottom")


def geometry_panel(ax, loads):
    """One illustrative source in the upper left. All distances on this panel are mm."""
    ax.set(xlim=(0, 72), ylim=(70, 0))
    ax.set_axis_off()
    edge = 31
    unit = edge / (2*SIDE)
    # Same join and normalized object centres. a=1, t0=(320,320) for this example.
    join = np.array([1.25, 1.15625])*SIDE
    uv = np.array([[.08, .30], [.39, .61], [.75, .44]])
    symbols = {"In crop": ("o", p.C, p.C), "Outside crop": ("o", p.TINY8, p.WHITE),
               "Lost at border": ("x", p.LOSS, p.LOSS)}
    examples = {}
    top = 11.5
    for x, (name, load) in zip((.8, 40.2), loads.items()):
        ax.text(x+edge/2, 5.8, f"Path {name} · {load} loading", ha="center", va="center", weight="bold")
        w, h = load, load*9/16
        start = join - [w, h]
        sx, sy = [x, top] + start*unit
        jx, jy = [x, top] + join*unit
        ax.plot([jx, jx], [top, top+edge], color=p.RULE, lw=.55, alpha=1, zorder=0)
        ax.plot([x, x+edge], [jy, jy], color=p.RULE, lw=.55, alpha=1, zorder=0)
        if sx < x:
            ax.add_patch(Rectangle((sx, sy), x-sx, h*unit, fill=False, ec=p.LOSS,
                                   ls=(0, (2, 1.5)), lw=.8, alpha=1))
        ax.add_patch(Rectangle((max(x, sx), sy), jx-max(x, sx), h*unit,
                               fc=p.REST, ec=p.OTHER, lw=.7, alpha=1))
        ax.add_patch(Rectangle((x, top), edge, edge, fill=False, ec=p.INK, lw=.85, alpha=1))
        ax.add_patch(Rectangle((x+edge/4, top+edge/4), edge/2, edge/2, fill=False,
                               ec=p.INK, ls=(0, (3.2, 2)), lw=.85, alpha=1))
        examples[name] = []
        for xy in start + uv*[w, h]:
            if (xy < 0).any():
                status = "Lost at border"
            elif (abs(xy-SIDE) > SIDE/2).any():
                status = "Outside crop"
            else:
                status = "In crop"
            marker, ink, face = symbols[status]
            ax.plot(*([x, top]+xy*unit), marker=marker, mec=ink, mfc=face, mew=1.2,
                    ms=5.1, ls="none", zorder=4, alpha=1)
            examples[name].append(dict(xy=xy.tolist(), outcome=status))
    check([r["outcome"] for r in examples["C"]] == list(reversed(symbols)), "Schematic outcomes")
    key_y = 51  # Move both rows down 3 mm, near the baseline of the stacked plot.
    ax.add_patch(Rectangle((6, key_y-1.4), 4.7, 2.9, fc=p.REST, ec=p.OTHER, lw=.7, alpha=1))
    ax.text(12.5, key_y, "Source frame", va="center", fontsize=8)
    ax.add_patch(Rectangle((34, key_y-1.4), 4.7, 2.9, fill=False, ec=p.INK, lw=.8,
                           ls=(0, (3, 1.5)), alpha=1))
    ax.text(40.5, key_y, f"Default crop ({SIDE} × {SIDE})", va="center", fontsize=8)
    for x, (label, (mark, ink, face)) in zip((4.4, 21.8, 45.5), symbols.items()):
        ax.plot(x, key_y+6.6, marker=mark, mec=ink, mfc=face, mew=1.2, ms=5.1, ls="none", alpha=1)
        ax.text(x+2.5, key_y+6.6, label, fontsize=8, va="center")
    return dict(illustration_only=True, canvas=2*SIDE, join=join.tolist(), aspect="16:9",
                scale=1, t0=[SIDE/2]*2, target_centres=examples)


def loading():
    fig, spec = sheet(76)
    gs = fig.add_gridspec(3, 3, left=1/162, right=159/162, top=70.5/76, bottom=.5/76,
                          width_ratios=[72, 6, 80], height_ratios=[14.5, 45, 10.5],
                          hspace=0, wspace=0)
    a = fig.add_subplot(gs[:, 0])
    slot = fig.add_subplot(gs[0, 2])
    b = fig.add_subplot(gs[1, 2])
    paths = {"A": ("e01", "e01_640"), "C": ("e16", "e16_default")}
    loads = {k: CONFIG[key]["config"]["load_imgsz"] for k, (_, key) in paths.items()}
    scheme = geometry_panel(a, loads)
    axes_style(b, "x")
    b.set(xlim=(0, 100), ylim=(45, 0), yticks=[], xticks=range(0, 101, 20),
          xlabel="Share of raw tiny exposures (%)")
    b.spines["left"].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="none", alpha=1) for c in STAGES.values()]
    ns.shared_legend(fig, handles, list(STAGES), ax=slot, ncol=2, columnspacing=2.2,
                     handletextpad=.55, handlelength=1.45, labelspacing=.75, borderpad=0)
    rows = {}
    n = BASE["e01"]["table_b1"]["le4"]["n_exposures"]
    keys = ["survival_rate", "mosaic_clipped_out", "rp_cropped_out", "filtered_total"]
    for y, (name, (key, sim)) in zip([11, 33], paths.items()):
        r = BASE[key]["table_b1"]["le4"]
        c = r["counts"]
        counts = [c["survived_intact"] + c["survived_truncated"], *(c[k] for k in keys[1:])]
        shares = [r[k+"_pct"] for k in keys]
        check(n == r["n_exposures"] == sum(counts) and counts[0] == r["n_survived"]
              == CONFIG[sim]["s1_bins"]["le4"]["n_surv"], "Tiny exposure totals")
        check(shares == [100*v/n for v in counts], "Exposure shares")
        rows[name] = dict(source=f"evidence/s2_diag/part1b/{key}/table_b1/le4", load=loads[name],
                          n=n, counts=dict(zip(STAGES, counts)), percent=dict(zip(STAGES, shares)),
                          median_s_in_px=r["s_in_median"])
        b.text(0, y-8.6, f"Path {name} ({loads[name]})", va="center", weight="bold")
        b.text(100, y-8.6, rf"Median survivor $s_{{\mathrm{{in}}}}$  {r['s_in_median']:.2f} px",
               color=p.C, ha="right", va="center", fontsize=8)
        start = 0
        for j, (ink, value) in enumerate(zip(STAGES.values(), shares)):
            bar = b.add_patch(Rectangle((start, y-4.55), value, 9.1, fc=ink, alpha=1, lw=0))
            check(bar.get_width() == value and bar.get_x() == start, "Stack geometry")
            p.verify(bar.get_facecolor(), ink, bar)
            mid = start+value/2
            start += value
            if j==0:
                b.plot([start, start], [y-4.55, y+4.55], color=p.WHITE, lw=.6, alpha=1)
            if value < 14:
                tx = min(mid, 94)
                b.plot([mid, mid, tx], [y+4.6, y+5.7, y+6.9], lw=.65,
                       color=p.LOSS if j == 1 else p.MUTED, alpha=1)
                b.text(tx, y+9, f"{value:.2f}%", color=p.LOSS if j==1 else p.INK,
                       weight="bold" if j==1 else "normal", ha="center", va="center", fontsize=8)
            else:
                b.text(mid, y, f"{value:.2f}%", color=p.WHITE if j<2 else p.INK, ha="center",
                       va="center", weight="bold" if j<2 else "normal", fontsize=8)
    ratio = rows["C"]["counts"]["Mosaic border"]/rows["A"]["counts"]["Mosaic border"]
    center = rows["C"]["percent"]["Survived"] + rows["C"]["percent"]["Mosaic border"]/2
    b.plot([center, center], [37.6, 39.9], color=p.LOSS, lw=.65, alpha=1)
    b.text(center, 42, f"{ratio:.1f}× vs A", color=p.LOSS, ha="center", va="center", fontsize=8,
           bbox=dict(fc=p.WHITE, ec="none", pad=.35, alpha=1))
    panel_headings(fig, [a, slot], [f"{2*SIDE} × {2*SIDE} Mosaic", f"{n:,} tiny exposures per path"],
                   dx_mm=0, dy_mm=.95)
    return (fig, spec), dict(schematic=scheme, paths=rows, border_loss_ratio=ratio,
                             legend_shift_mm=3, path_B_in_figure=False)


def coverage():
    fig, spec = sheet(58)
    ax = fig.add_axes([13/162, 10.5/58, 126/162, 47/58])
    axes_style(ax, "x")
    ax.set(xlim=(0, 35), ylim=(3.52, -.52), xticks=[0, 10, 20, 30, 35],
           yticks=range(4), yticklabels=list(COVERAGE_INKS),
           xlabel="Tiny objects receiving ≥1 positive assignment (%)")
    ax.tick_params(axis="y", length=0, pad=5)
    survey = E["s4_probe"]
    probe = survey["protocol_B"]
    n = probe["A"]["last"]["original_tiny"]
    rates, hits, deltas = {}, {}, {}
    for i, ((name, ink), tick) in enumerate(zip(COVERAGE_INKS.items(), ax.get_yticklabels())):
        r = probe[name]["last"]
        hits[name] = r["hit"]
        rates[name] = value = r["hit_pct"]
        check(n == r["original_tiny"] == sum(r["histogram"]) and n-r["histogram"][0] == r["hit"]
              and value == 100*r["hit"]/n, "Coverage denominator")
        weight = "bold" if name == "Tiny8" else "normal"
        color = ink if name in ("C", "Tiny8") else p.INK
        tick.set_color(color)
        tick.set_weight(weight)
        bar = ax.barh(i, value, height=.59, color=ink, lw=0, alpha=1)[0]
        p.verify(bar.get_facecolor(), ink, bar)
        check(bar.get_x() == 0 and bar.get_width() == value, "Assigner coverage")
        ax.annotate(f"{value:.2f}%", (value, i), xytext=(4, 0), textcoords="offset points",
                    color=color, weight=weight, va="center", alpha=1,
                    bbox=dict(fc=p.WHITE, ec="none", pad=.35, alpha=1))
        if name in ("C", "Tiny8"):
            base = "A" if name=="C" else "C"
            delta = value-rates[base]
            deltas[f"{name}-{base}"] = delta
            label = f"{delta:+.2f} pp vs {base}".replace("-", "−")
            ax.annotate(label, (value, i), xytext=(39, 0), textcoords="offset points",
                        color=p.LOSS if name=="C" else p.TINY8, weight=weight,
                        va="center", alpha=1, bbox=dict(fc=p.WHITE, ec="none", pad=.35, alpha=1))
    return (fig, spec), dict(source="evidence/s4_probe/protocol_B/{method}/last", seed=0,
                             mosaics=survey["batch"]*survey["batches"], raw_tiny=n, hits=hits,
                             hit_pct=rates, differences_pp=deltas)


def sensitivity():
    sweep = E["s4_gate"]["sweep"]
    krows, trows = sweep["k_curve"], sweep["tau_curve"]
    ks = [r["k"] for r in krows]
    taus = [r["tau"] for r in trows]
    k, tau = TINY["K_m2"], TINY["tiny_thr"]
    observed = [r["gain"] for r in krows]
    expected = [r["expected"] for r in krows]
    n = sweep["n"]
    check(ks == [1, 2, 4, 8, 16, 32] and taus == [2, 3, 4, 6, 8]
          and all(r["n_images"]==n for r in krows+trows), "Replay grid")
    check(observed == [(r["ref4"]-krows[0]["ref4"])/n for r in krows], "Replay gain")
    check(max(abs(r["error"]) for r in krows)==sweep["max_abs_error"], "Frozen pilot residual")
    fig, spec = sheet(68)
    gs = fig.add_gridspec(1, 2, left=7/162, right=155/162, top=61.8/68, bottom=10/68,
                          wspace=12/68)
    a, b = [fig.add_subplot(gs[j]) for j in (0, 1)]
    for ax in (a, b):
        axes_style(ax, "y")
    a.set_xscale("log", base=2)
    a.set(xlim=(2**-.22, 2**5.22), ylim=(-.5, 9.85), yticks=[0, 2, 4, 6, 8],
          xlabel=r"Candidate windows, $K$")
    a.set_xticks(ks, [str(x) for x in ks])
    a.minorticks_off()
    a.axvline(k, color=p.RULE, ls=(0, (2.5, 2)), lw=.7, alpha=1, zorder=0)
    # Nearly coincident data. Layer dashes over solid ink, then crosses over open circles.
    handles = []
    for values, label, ink, style, mark, size in [
            (observed, "Observed", p.TINY8, "-", "o", 6),
            (expected, "Expected", OCHRE, (0, (3.5, 3)), "x", 3)]:
        stroke = dict(color=ink, lw=1.1, ls=style, alpha=1)
        symbol = dict(marker=mark, mfc=p.WHITE, mec=ink, mew=1, ms=size)
        line, = a.plot(ks, values, **stroke)
        dots, = a.plot(ks, values, ls="none", zorder=3, alpha=1, **symbol)
        handles.append(Line2D([], [], label=label, **stroke, **symbol))
        for artist in (line, dots):
            check(np.array_equal(artist.get_xdata(), ks) and np.array_equal(artist.get_ydata(), values),
                  "K curve coordinates")
    gain = observed[ks.index(k)]
    a.annotate(rf"$K$ = {k} (+{gain:.2f})", (k, gain), xytext=(6, -9), textcoords="offset points",
               color=p.TINY8, fontsize=8, va="top", weight="bold", alpha=1)
    a.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.25,
             borderpad=.35, labelspacing=.65)

    b.set(xlim=(1.65, 8.35), ylim=(38000, 87000), xticks=taus,
          xlabel=r"Scoring threshold, $\tau$ (px)")
    ticks = range(40000, 80001, 10000)
    b.set_yticks(ticks, [f"{v//1000}k" for v in ticks])
    curves = {}
    for field, sub, ink, marker, style in [("ref4", "ref", OCHRE, "s", (0, (4, 2.5))),
                                            ("in4", "in", p.TINY8, "o", "-")]:
        values = curves[field] = [r[field] for r in trows]
        peak = max(values)
        check(values.index(peak)==taus.index(tau) and peak==krows[ks.index(k)][field],
              "Shared K and threshold operating point")
        label = rf"$s_{{\mathrm{{{sub}}}}}$ ≤ {tau:g} px"
        line, = b.plot(taus, values, ls=style, lw=1.15, marker=marker, ms=4.2, mew=.45,
                       color=ink, mec=p.WHITE, label=label, alpha=1)
        check(np.array_equal(line.get_xdata(), taus) and np.array_equal(line.get_ydata(), values),
              "Threshold curve coordinates")
        b.annotate(f"{peak:,}", (tau, peak), xytext=(0, 5), textcoords="offset points",
                   va="bottom", ha="center", color=ink, fontsize=8, weight="bold", alpha=1)
    b.legend(loc="upper center", ncol=2, borderpad=.15, handlelength=1.85, columnspacing=1.3,
             frameon=False)
    titles = ["Extra tiny boxes per Mosaic", "Surviving tiny boxes"]
    panel_headings(fig, [a, b], titles, dx_mm=-5, dy_mm=1.6)
    fig.canvas.draw()
    gaps = [round((t.get_window_extent().y0-ax.bbox.y1)*25.4/fig.dpi, 4)
            for t, ax in zip(fig.texts[-2:], (a,b))]
    check(all(1.5 <= gap <= 2 for gap in gaps), "F4 title-to-plot clearance")
    return (fig, spec), dict(source="evidence/s4_gate/sweep", mosaics=n, pilot_draws=sweep["pilot_draws"],
                             K=ks, observed=observed, expected=expected, tau_px=taus, survivors=curves,
                             settings=dict(K=k, tau_px=tau), observed_expected_max_gap=sweep["max_abs_error"],
                             panel_titles=titles, title_gap_mm=gaps)


def intervals():
    protocol = E["s5_plan"]["froc"]
    budgets = protocol["factors"]
    bootstrap = E["s5_test"]["bootstrap"]
    check(budgets == MANIFEST["tables"]["T1"]["protocol"]["froc"]["factors"]
          and len(budgets)==6 and bootstrap["percentiles"]==[2.5, 97.5], "CI protocol")
    # Only separate the seed glyphs horizontally. Vertical coordinates are the three
    # frozen values verbatim, with no round trip through asymmetric error lengths.
    dodge = min(np.diff(budgets))*.16
    height = 152
    fig, spec = sheet(height)
    gs = fig.add_gridspec(4, 2, left=8.5/162, right=153.5/162, top=128/height, bottom=11/height,
                          hspace=8/23.25, wspace=7/69)
    slot = fig.add_axes([0, 1-7/height, 1, 7/height])
    handles = [Line2D([], [], marker=mark, color=ink, ms=5, ls="none", alpha=1)
               for ink, mark in SEEDS.values()]
    legend = ns.shared_legend(fig, handles, list(SEEDS), ax=slot, ncol=2, handlelength=.95,
                              columnspacing=2.1, handletextpad=.45, borderpad=0)
    subtitle = fig.text(.5, 1-9/height, "Recall difference (pp)", fontsize=8, weight="normal",
                        color=p.MUTED, ha="center", va="center")
    xlabel = fig.text(.5, 3/height, "False-positive budget (× FP anchor)",
                      fontsize=8, ha="center", va="center")
    titles, panels, axes = [], {}, []
    total = 0
    for row, method in enumerate(("C", "Full960", "Select", "All8")):
        pair = "Tiny8-"+method
        for col, (size, label) in enumerate([("≤4", "Tiny objects"), (">24", "Large objects")]):
            ax = fig.add_subplot(gs[row, col])
            axes.append(ax)
            pos = ax.get_position()
            if row==0:
                fig.text((pos.x0+pos.x1)/2, 1-15/height, f"{label} ({size} px)",
                         weight="bold", ha="center", va="center")
            if col==0:
                titles.append(fig.text(.5, pos.y1+3.3/height, f"Tiny8 − {method}",
                                       weight="bold", va="center", ha="center"))
            axes_style(ax, "y")
            ax.set_xlim(budgets[0]-.14, budgets[-1]+.14)
            ax.set_ylim(-1.35, 3.25)
            ax.set_yticks([-1, 0, 1, 2, 3], ["−1", "0", "1", "2", "3"])
            ax.set_xticks(budgets, [f"{x:.2f}" for x in budgets])
            ax.tick_params(labelleft=col==0, left=col==0, labelbottom=row==3, bottom=row==3)
            ax.spines["left"].set_visible(col==0)
            ax.spines["bottom"].set_visible(row==3)
            ax.axvspan(1-2*dodge, 1+2*dodge, fc=p.HIGHLIGHT_ROW, ec="none", alpha=1, zorder=0)
            ax.axhline(0, color=p.MUTED, ls=(0, (3.5, 2.5)), lw=.75, alpha=1)
            panel = panels[f"{pair} {size}"] = {}
            for i, (ink, marker) in enumerate(SEEDS.values()):
                group = f"P2_s{i}"
                records = E["s5_test"]["ci95"][group][pair]
                keys = [f"{f:.2f}x {size}" for f in budgets]
                check(set(keys)=={k for k in records if k.endswith("x "+size)}, "Incomplete budgets")
                series = [records[key] for key in keys]
                if method=="C" and col==0:
                    primary = MANIFEST["tables"]["T3"]["primary"]["rows"][f"s{i}"]
                    check(series[budgets.index(1.)]==primary["1.00x ≤4"], "T3 primary interval")
                xs = np.array(budgets)+(2*i-1)*dodge
                yy = [r["delta_pp"] for r in series]
                for x, r in zip(xs, series):
                    ends = [r["low"], r["high"]]
                    check(ax.get_ylim()[0]<ends[0]<=r["delta_pp"]<=ends[1]<ax.get_ylim()[1], "CI bounds")
                    stem, = ax.plot([x, x], ends, marker="_", ms=4, mew=.87, color=ink,
                                    lw=.9, alpha=1, zorder=3)
                    check(np.array_equal(stem.get_ydata(), ends), "CI endpoints")
                    total += 1
                points, = ax.plot(xs, yy, marker=marker, ms=4.3, ls="none", color=ink,
                                  mec=p.WHITE, mew=.48, alpha=1, zorder=4)
                check(np.array_equal(points.get_ydata(), yy) and points.get_marker()==marker,
                      "Seed point coordinates")
                p.verify(points.get_markerfacecolor(), ink, points)
                panel[group] = dict(source=f"evidence/s5_test/ci95/{group}/{pair}",
                                    display_x=xs.tolist(), estimates=dict(zip(keys, series)))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    centers = {"grid": (axes[0].bbox.x0 + axes[1].bbox.x1)/2}
    items = dict(legend=legend, xlabel=xlabel, subtitle=subtitle)
    items.update({f"row_{i+1}": title for i, title in enumerate(titles)})
    # Measure the two bottom spines together, excluding the left-side tick labels.
    grid_y = axes[-1].bbox.y0
    bands = {"grid": (grid_y-2, grid_y+2)}
    for key, artist in items.items():
        box = artist.get_window_extent(renderer)
        centers[key] = (box.x0+box.x1)/2
        bands[key] = (box.y0, box.y1)
    offsets = {k: round((x-fig.bbox.width/2)*25.4/fig.dpi, 6) for k,x in centers.items()}
    # Visible ink can be slightly asymmetric within centred font and marker bounds.
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    h, w = rgb.shape[:2]
    ink_offsets = {}
    for label, (bottom, top) in bands.items():
        band = rgb[h-round(top)-1:h-round(bottom)+1]
        cols = np.flatnonzero((band < 196).any(axis=(0, 2)))
        ink_offsets[label] = round(float((cols[0]+cols[-1]+1-w)*81/w), 4)
    check(total==96 and max(map(abs, [*offsets.values(), *ink_offsets.values()]))<=.5,
          "F5 intervals or alignment")
    return (fig, spec), dict(split="VisDrone test-dev", intervals_checked=total, bootstrap=bootstrap,
                             budgets=budgets, panels=panels,
                             visual_center_offset_mm=offsets, ink_center_offset_mm=ink_offsets,
                             canvas_center_mm=81,
                             left_margin_mm=axes[0].bbox.x0*25.4/fig.dpi)


def time_comparison():
    data = cost_data()
    fig, spec = cost(data["rows"], data["highest"], data["reduction_pct"])
    fig.canvas.draw()
    ax = fig.axes[0]
    bracket = ax.lines[0]
    lo, hi = ax.patches[:2]
    xs, ys = bracket.get_data()
    gap = (ax.transData.transform((xs[1], ys[1]))[1]-hi.get_window_extent().y1)*25.4/fig.dpi
    check(1.5<=gap<=2 and np.array_equal(xs, [lo.get_width()]*2+[hi.get_width()]*2)
          and ax.texts[-1].get_position()[0] == (xs[1]+xs[2])/2, "F6 bracket placement")
    data.update(bracket_gap_mm=round(gap, 6), bracket_endpoints_h=[float(xs[1]), float(xs[2])])
    return (fig, spec), data



def export(drawings, folder, audit_name):
    folder.mkdir(exist_ok=True, parents=True)
    output, figures = {}, {}
    for name, draw, photos in drawings:
        result, detail = draw()
        rotated = [t for t in result[0].findobj(Text) if t.get_visible() and t.get_text() and t.get_rotation()]
        check(len(rotated) == int(name == F2), name+" rotated text")
        files, audit = render(name, result, photos, folder)
        svg = ElementTree.fromstring(files[name+".svg"])
        labels = {"".join(t.itertext()).strip(): t for t in svg.findall(".//{*}text")}
        if name == F1:
            check("4.2× vs A" in labels and not any("Path B" in t for t in labels), "F1 wording")
        elif name == F4:
            left, right = [labels[t] for t in detail["panel_titles"]]
            delta = abs(float(left.attrib["y"])-float(right.attrib["y"]))*25.4/72
            check(delta <= .2, "F4 title baselines")
            detail["title_baseline_diff_mm"] = delta
        elif name == F5:
            check("Recall difference (pp)" in labels and not any("Positive values" in t for t in labels),
                  "F5 shared label")
        files.pop(name + ".svg")
        output.update(files)
        figures[name] = dict(**detail, **audit, rotated_text_count=len(rotated))
        print(name, audit["pixels"], audit["text_boxes_checked"], "text boxes checked", flush=True)
    report = dict(figures=figures, sha256={k: digest(v) for k, v in output.items()})
    output[audit_name] = json.dumps(report, indent=2, allow_nan=False).encode()
    publish(folder, output)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    export([(F1, loading, 0), (F3, coverage, 0), (F4, sensitivity, 0),
            (F5, intervals, 0), (F6, time_comparison, 0)], args.out, "figure_audit.json")
