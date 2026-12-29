"""Build the four submission tables from the frozen manifest."""

import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
if __package__:
    from .manifest import EXPECTED, SOURCE, load
else:
    from manifest import EXPECTED, SOURCE, load

TITLE = "Improving Tiny-Object Recall via Budgeted Mosaic Crop Selection in Aerial Detection"
SPLITS = {"val": "Validation", "testdev": "Test-dev"}
METHODS = ("A", "B", "C", "Rand8", "All8", "Tiny8", "Full960", "Select", "Kim", "MultiScale")
METRICS = {
    "ap960": "AP960", "official": "Official", "ap640": "AP640",
    "coco_le4": "COCO ≤4", "coco_gt24": "COCO >24", "recall_le4": "1× R≤4",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_frozen():
    return load(parse_float=Decimal)


@dataclass
class Block:
    heading: str
    headers: list[str]
    rows: list[list[str]]
    left: int = 1


@dataclass
class Table:
    filename: str
    caption: str
    blocks: list[Block]
    notes: list[str]


# Keep data tokens separate from metric names until both renderers receive the same cells.
TOKEN = re.compile(r"@(\d+)@")
LABELS = re.compile(
    r"Full960|Tiny8|Rand8|All8|YOLO11s|P2|s[01]|r1|Stage 1|Wave 2|AP960|AP640|OD v2|"
    r"95%|1×|≤4|>24|>15 s|>5 s"
)


class Evidence:
    def __init__(self, manifest):
        self.data = manifest
        self.cells = []
        self.fields = []
        self.metadata = {}
        self.used = set()
        self.winners = {}
        self.decisions = {}

    def get(self, path):
        obj = self.data
        for key in path.split("/"):
            obj = obj[int(key)] if isinstance(obj, list) else obj[key]
        return obj

    def token(self, text):
        self.fields.append(text)
        return f"@{len(self.fields) - 1}@"

    def number(self, path, places=3, signed=False):
        value = self.get(path)
        if value is None:
            return "--"
        original = Decimal(value)
        step = Decimal(1).scaleb(-places)
        rounded = original.quantize(step, rounding=ROUND_HALF_UP)
        shown = format(rounded, "+f" if signed else "f")
        error = abs(Decimal(shown) - original)
        limit = step / 2 if places else Decimal(0)
        if error > limit:
            raise ValueError(f"Rounding error at {path}")
        self.cells.append(dict(source=path, displayed=shown, abs_error=str(error), limit=str(limit)))
        return self.token(shown)

    def field(self, path, sep=None):
        text = self.get(path)
        self.metadata[path] = text.rsplit(sep, 1)[-1] if sep else text
        return self.token(self.metadata[path])

    def interval(self, path):
        item = self.get(path)
        if item is None:
            return "--"
        lo, hi = ("0", "1") if isinstance(item, list) else ("low", "high")
        if self.get(f"{path}/{lo}") > self.get(f"{path}/{hi}"):
            raise ValueError(f"Reversed CI at {path}")
        return f"[{self.number(f'{path}/{lo}')}, {self.number(f'{path}/{hi}')}]"

    def resolve(self, text):
        # Allow identifiers and protocol labels, never a free-standing measurement.
        if re.search(r"\d", LABELS.sub("", TOKEN.sub("", text))):
            raise ValueError(f"Untraced numeral in table: {text}")
        self.used.update(map(int, TOKEN.findall(text)))
        return TOKEN.sub(lambda m: self.fields[int(m[1])], text)


def protocol(src):
    base = "tables/T1"
    n = src.number
    inventory, offsets = [], []
    for split, label in SPLITS.items():
        prefix = f"{base}/{split}"
        counts = [n(f"{prefix}/{key}", 0) for key in ("images", "gt", "igr_gt")]
        anchors = [n(f"{prefix}/anchors/{key}", 0) for key in ("P2_s0", "P2_s1", "nop2_s0")]
        inventory.append([label, *counts, *anchors])
        offset_key = "test-dev" if split == "testdev" else split
        for index, size in sorted(enumerate(src.get(f"{base}/protocol/scales")), key=lambda pair: pair[1]):
            path = f"{base}/offsets/{offset_key}/{size}"
            ratio = n(path + "/affected", 0) + "/" + n(path + "/images", 0)
            offsets.append([label, n(f"{base}/protocol/scales/{index}", 0), ratio,
                            n(path + "/max_px", 8), n(path + "/bound_px", 8)])
    env = base + "/environment_stage1/"
    add = base + "/technical_addendum"
    export = base + "/protocol/export"
    froc = base + "/protocol/froc"
    official_cap = src.field(base + "/protocol/official/protocol", "top")
    anchor_score = src.field(froc + "/anchor", ">= ")
    notes = [
        "GT and IGR GT count valid objects before and after ignored-region filtering. Each anchor counts false positives "
        f"(FP) from A at input {n(froc + '/scale', 0)}, score ≥{anchor_score} "
        f"and IoU {n(froc + '/iou', 2)} within the same split, architecture and seed.",
        f"Exports used last.pt, batch {n(export + '/batch', 0)}, rectangular half-precision inference, "
        f"score cutoff {n(export + '/conf')}, NMS IoU {n(export + '/iou', 1)} and at most "
        f"{n(export + '/max_det', 0)} detections per image. Native and COCO metrics use the top "
        f"{n(base + '/protocol/native/cap', 0)}. The official protocol filters IGR before retaining the top "
        f"{official_cap} detections.",
        "Rounding the resized dimensions can produce unequal axis gains. The exporter divided both axes "
        "by the height gain. Offsets compare exported horizontal edges with axis-specific restoration.",
        f"The initial GT check stopped after export. Revision r1 projected raw GT only for verification "
        f"(maximum residual {n(add + '/max_gt_residual_px', 13)} px, tolerance {n(add + '/atol_px', 2)} px). "
        "The original predictions were scored once against raw GT, with no new inference or retest.",
        f"Stage 1 recorded {src.field(env + 'gpu_name')}, {src.field(env + 'platform')}, "
        f"PyTorch {src.field(env + 'torch_version')}, CUDA {src.field(env + 'cuda_version')} "
        f"and Ultralytics {src.field(env + 'ultralytics_version')}. "
        f"The Wave 2 probe independently recorded {src.field(base + '/gpu_probe')}. "
        "Software versions refer to the Stage 1 measurement.",
    ]
    return Table("T1_protocol_offsets.tex", "VisDrone evaluation protocol and horizontal coordinate offsets.",
                 [Block("Panel A. Image and ground-truth counts with FP anchors",
                        ["Split", "Images", "GT", "IGR GT", "P2 s0", "P2 s1", "No P2 s0"], inventory),
                  Block("Panel B. Horizontal offsets by input size",
                        ["Split", "Input", "Affected / images", "Maximum (px)", "Bound (px)"], offsets)], notes)


def main_visdrone(src):
    data = src.get("tables/T2")
    blocks = []
    for panel, (split, label) in zip("AB", SPLITS.items(), strict=True):
        winners = {}
        for metric in METRICS:
            values = {name: data[name][split]["mean"][metric] for name in METHODS}
            maximum = max(v for v in values.values() if v is not None)
            winners[metric] = [name for name, value in values.items() if value == maximum]
        src.winners[split] = winners
        rows = []
        for name in METHODS:
            row = [name]
            for metric in METRICS:
                values = [src.number(f"tables/T2/{name}/{split}/{key}/{metric}")
                          for key in ("s0", "s1", "mean")]
                if name in winners[metric]:
                    values[-1] = "**" + values[-1] + "**"
                row.append(" / ".join(values))
            rows.append(row)
        blocks.append(Block(f"Panel {panel}. {label}", ["Method", *METRICS.values()], rows))
    for seed in ("s0", "s1"):
        ci = src.get(f"evidence/s5_test/ci95/P2_{seed}/Tiny8-All8/1.00x ≤4")
        if not ci["low"] <= 0 <= ci["high"]:
            raise ValueError("The Tiny8 versus All8 note conflicts with the frozen intervals")
    if src.get("evidence/s4_gate/gate/verdict") != "GATE_FAIL":
        raise ValueError("The density-control note conflicts with the manifest")
    training = "evidence/s4_val/training/"
    small = src.number(training + "stage4_p0_multiscale_s0/batch", 0)
    regular = src.number(training + "stage4_p0_select_mosaic_s0/batch", 0)
    return Table("T2_main_visdrone.tex", "Detection accuracy and recall on VisDrone with YOLO11s-P2 (%).",
                 blocks, [
        "Each cell lists s0 and s1 followed by their arithmetic mean. Bold marks the highest unrounded mean in each column "
        "within each split. Native AP and official AP are ranked independently.",
        "Official reports a local Python reproduction of the VisDrone protocol with IGR filtering and "
        "evalClass weighting. No scores were submitted to the leaderboard.",
        f"Official AP, COCO AP by size and matched-FP recall use input {src.number('tables/T1/protocol/froc/scale', 0)}. "
        "Size bins use the shorter box side in pixels after rescaling the "
        f"long image edge to {src.number('tables/T1/protocol/scales/1', 0)} pixels.",
        "Select adapts Select-Mosaic by matching image density to quadrant area. Kim adapts only "
        "the scale-aware Mosaic augmentation with online anchor quotas and the original detection loss. "
        f"Full960 and native MultiScale used batch {small}. Other methods used batch {regular}.",
        "The density control did not isolate the contribution of tiny-object scoring. Both seed-specific "
        "intervals for Tiny8 − All8 at 1× R≤4 include zero on test-dev.",
    ])


def preregistered(src):
    groups = {"primary": "Primary", "guard": "Guard", "full_tiny": "Full, tiny",
              "select_tiny": "Select, tiny", "select_large": "Select, large"}
    rows = []
    for key, label in groups.items():
        path = f"tables/T3/{key}"
        group = src.get(path)
        seeds = group["rows"]
        if seeds["s0"].keys() != seeds["s1"].keys():
            raise ValueError(f"Unpaired endpoints in {key}")
        entries = [v for seed in seeds.values() for v in seed.values()]
        positive = sum(v["low"] > 0 for v in entries)
        confirmed = positive == len(entries)
        if (positive, len(entries), confirmed) != (group["positive"], group["total"], group["confirmed"]):
            raise ValueError(f"Frozen decision mismatch in {key}")
        src.decisions[key] = dict(positive=positive, total=len(entries), confirmed=confirmed)
        ratio = src.number(path + "/positive", 0) + "/" + src.number(path + "/total", 0)
        for endpoint in seeds["s0"]:
            results = []
            for seed in ("s0", "s1"):
                cell = f"{path}/rows/{seed}/{endpoint}"
                results.append(src.number(cell + "/delta_pp", signed=True) + " " + src.interval(cell))
            contrast = group["contrast"].replace("-", " − ")
            name = src.token(endpoint.replace("x ", "× R"))
            status = "Yes" if group["confirmed"] else "No"
            rows.append([label, contrast, name, *results, ratio, status])
    draws = src.number("tables/T1/protocol/bootstrap/draws", 0)
    return Table("T3_preregistered_ci.tex", "Preregistered paired comparisons on VisDrone test-dev with YOLO11s-P2.",
                 [Block("", ["Group", "Contrast", "Endpoint", "s0", "s1", "Positive", "Confirmed"], rows, 3)], [
        "Entries give the first method minus the second in percentage points (pp), followed by the "
        "pointwise 95% confidence interval (CI). Multipliers scale the FP anchor. R denotes recall.",
        f"Each seed uses {draws} paired image bootstrap draws. The anchor and score thresholds are "
        "re-estimated in each draw. Intervals cover image sampling only, without multiplicity adjustment.",
        "Positive gives the group count of seed-specific intervals with a strictly positive lower bound, "
        "evaluated before rounding. "
        "Confirmation requires every endpoint in the group to pass. A CI spanning zero leaves the "
        "effect unresolved.",
    ])


def boundaries(src):
    n = src.number
    base = "tables/T4/nop2_s0"
    scores, contrasts = [], []
    for split, label in SPLITS.items():
        for method in ("A", "C", "Tiny8"):
            path = f"{base}/{split}/{method}"
            row = [n(f"{path}/{key}") if key in src.get(path) else "--" for key in METRICS]
            scores.append([label, method, *row, n(path + "/recall_gt24")])
        for a, b in (("C", "A"), ("Tiny8", "C"), ("Tiny8", "A")):
            if split == "val":
                prefix = f"{base}/val_ci/{a} − {b}"
                guard = f"{base}/val_guard/{a} - {b}/AP640/ci95_pp"
                factor = "1.00×"
            else:
                prefix = f"{base}/testdev_ci/{a}-{b}"
                guard = prefix + "/AP640"
                factor = "1.00x"
            cells = []
            for ci in (prefix + "/AP960", guard, f"{prefix}/{factor} ≤4", f"{prefix}/{factor} >24"):
                record = ci.removesuffix("/ci95_pp")
                delta = "--" if isinstance(src.get(record), list) else n(record + "/delta_pp", signed=True)
                cells.append(delta + " " + src.interval(ci))
            contrasts.append([label, f"{a} − {b}", *cells])

    sea = "tables/T4/sds_s0"
    subsets = {"val": "Full val", "video_val": "Video val", "video_gt5s": ">5 s", "video_gt15s": ">15 s"}
    paired, intervals = [], []
    for key, label in subsets.items():
        path = f"{sea}/subsets/{key}"
        counts = [n(f"{path}/counts/{k}", 0) for k in ("images", "videos", "gt")]
        values = []
        for metric in ("ap960", "ap640", "coco_le4", "recall/≤4", "macro4/AP960"):
            values.append(" / ".join(n(f"{path}/models/{method}/{metric}") for method in ("C", "Tiny8")))
        paired.append([label, *counts, *values, n(path + "/life_share_pct")])
        for metric, scope in (("AP960", "Five"), ("AP960_4", "Four")):
            ci = f"{path}/ci/Tiny8-C/{metric}"
            item = src.get(ci)
            limits = [src.interval(f"{ci}/{unit}") if unit in item else "--"
                      for unit in ("image95", "cluster95")]
            valid = n(ci + "/valid", 0) if "valid" in item else "--"
            intervals.append([label, scope, n(ci + "/delta_pp", signed=True), *limits, valid])

    swimmers = []
    for method in ("A", "C", "Tiny8"):
        local = f"{sea}/swimmer_gt24_fp/{method}"
        swimmers.append([method, n(local + "/1×/threshold", 5), n(local + "/1×/fp", 0),
                         n(local + "/固定 0.5/threshold", 1), n(local + "/固定 0.5/fp", 0)])
    return Table("T4_nop2_sds_boundaries.tex", "Single-seed checks without P2 and on SeaDronesSee-OD v2 (s0).",
                 [
        Block("Panel A. VisDrone without P2, point estimates (%)",
              ["Split", "Method", *METRICS.values(), "1× R>24"], scores, 2),
        Block("Differences and paired image CIs without P2 (pp)",
              ["Split", "Contrast", "AP960", "AP640", "1× R≤4", "1× R>24"], contrasts, 2),
        Block("Panel B. SeaDronesSee, C / Tiny8 (%)",
              ["Subset", "Images", "Videos", "GT", "AP960", "AP640", "COCO ≤4", "1× R≤4",
               "AP960 (four)", "Life share"], paired),
        Block("SeaDronesSee, Tiny8 − C in AP960 (pp)",
              ["Subset", "Classes", "Difference", "Image CI", "Video cluster CI", "Valid draws"], intervals, 2),
        Block("Full validation set, local swimmer FP counts for reference short sides >24 px",
              ["Method", "1× threshold", "FP at 1×", "Fixed score", "FP at fixed score"], swimmers),
    ], [
        "Only seed s0 was evaluated. A dash (--) marks an unavailable or inapplicable value. "
        "Some validation contrasts have interval limits only.",
        f"Full validation includes photographs. All {n(sea + '/shared_videos', 0)} of "
        f"{n(sea + '/videos/val', 0)} validation videos also occur in training. Time subsets exclude "
        "photographs and require a gap above the stated cutoff to the nearest training frame in the same video.",
        f"Video CIs resample whole videos. Valid draws count samples containing every specified class "
        f"out of {n(sea + '/bootstrap/draws', 0)} paired bootstrap draws. Image and video CIs are "
        "pointwise 95% intervals. Full validation has no video CI.",
        "Four-class AP excludes life-saving appliances. Life share is the AP gain for that class divided "
        "by five times the overall AP960 gain, expressed as a percentage. Local swimmer FP counts use "
        f"COCO matching at IoU {n('tables/T1/protocol/froc/iou', 2)}.",
    ])


TEX_SYMBOLS = str.maketrans({
    "%": r"\%", "_": r"\_", "&": r"\&", "≤": r"\(\leq\)", "≥": r"\(\geq\)",
    ">": r"\(>\)", "×": r"\(\times\)", "−": r"\(-\)",
})


def tex_text(text):
    text = text.translate(TEX_SYMBOLS)
    text = re.sub(r"(?<!\S)-(?=\d)|(?<=\[)-(?=\d)", r"\\(-\\)", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", text)


def tex_cell(text):
    # Stack the mean below the two seeds to keep all six metrics legible.
    if text.count(" / ") == 2:
        pair, mean = text.rsplit(" / ", 1)
        return r"\shortstack{" + tex_text(pair) + r"\\" + tex_text(mean) + "}"
    return tex_text(text)


def render(table, src):
    tag = table.filename.split("_")[0]
    caption = src.resolve(table.caption)
    font = r"\scriptsize" if tag in ("T2", "T4") else r"\footnotesize"
    tex = [r"\begin{table*}[tp]", r"\centering", r"\caption{" + tex_text(caption) + "}",
           r"\label{tab:" + tag.lower() + "}", font, r"\setlength{\tabcolsep}{3pt}"]
    md = [f"## {tag}. {caption}", ""]
    for block in table.blocks:
        if block.heading:
            heading = src.resolve(block.heading)
            tex.append(r"\par\smallskip\noindent\textbf{" + tex_text(heading) + r"}\par\smallskip")
            md.extend([f"### {heading}", ""])
        width = len(block.headers)
        align = "l" * block.left + ("c" if tag == "T2" else "r") * (width - block.left)
        tex.extend([r"\sbox{0}{\begin{tabular}{@{}" + align + "@{}}", r"\toprule"])
        for i, row in enumerate([block.headers, *block.rows]):
            if len(row) != width:
                raise ValueError(f"Column count in {tag}, {block.heading}, row {i}")
            cells = [src.resolve(text) for text in row]
            tex.append(" & ".join(map(tex_cell, cells)) + r" \\")
            md.append("| " + " | ".join(cells) + " |")
            if i == 0:
                tex.append(r"\midrule")
                md.append("|" + "|".join({"l": ":---", "r": "---:", "c": ":---:"}[a] for a in align) + "|")
        # Width limiting uses graphicx, which elsarticle loads. Never enlarge a narrow block.
        tex.extend([r"\bottomrule", r"\end{tabular}}",
                    r"\ifdim\wd0>\linewidth\relax\resizebox{\linewidth}{!}{\usebox{0}}\else\usebox{0}\fi\par"])
        md.append("")
    tex.extend([r"\smallskip", r"\begin{minipage}{\linewidth}", font + r"\raggedright",
                r"\textit{Notes.}"])
    md.extend(["**Notes**", ""])
    for note in table.notes:
        text = src.resolve(note)
        tex.append(tex_text(text) + r"\par")
        md.append("- " + text)
    tex.extend([r"\end{minipage}", r"\end{table*}", ""])
    return "\n".join(tex), "\n".join(md)


def check_tex(text, table):
    stack = []
    for action, name in re.findall(r"\\(begin|end)\{([^}]+)\}", text):
        if action == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            raise ValueError(f"Mismatched environment: {name}")
    if stack or re.search(r"(?<!\\)[%_]", text):
        raise ValueError(f"Environment or escape error: {table.filename}")
    braces = 0
    for char in text:
        braces += (char == "{") - (char == "}")
        if braces < 0:
            raise ValueError("Unexpected closing brace")
    if braces or text.count(r"\(") != text.count(r"\)") or text.count(r"\ifdim") != text.count(r"\fi"):
        raise ValueError(f"Unbalanced LaTeX: {table.filename}")
    blocks = re.findall(r"\\toprule\n(.*?)\\bottomrule", text, re.S)
    for body, block in zip(blocks, table.blocks, strict=True):
        rows = [line for line in body.splitlines() if line.endswith(r"\\")]
        if (len(rows) != len(block.rows) + 1 or body.count(r"\midrule") != 1
                or any(row.count(" & ") + 1 != len(block.headers) for row in rows)):
            raise ValueError(f"Malformed tabular: {table.filename}")
    return dict(environments_balanced=True, escapes_checked=True, braces_balanced=True,
                booktabs_blocks=len(blocks), data_rows=sum(len(b.rows) for b in table.blocks))


def build():
    src = Evidence(load_frozen())
    files = {}
    validation = {}
    for make_table in (protocol, main_visdrone, preregistered, boundaries):
        table = make_table(src)
        tex, _ = render(table, src)
        validation[table.filename] = check_tex(tex, table)
        files[table.filename] = tex.encode("utf-8")
    if len(src.used) != len(src.fields):
        raise ValueError("Unrendered evidence token")
    for name, data in files.items():
        if re.search(rb"\b(?:nan|inf|infinity)\b", data, re.I):
            raise ValueError(f"Non-finite value in {name}")

    audit = dict(
        manifest=SOURCE.name, manifest_sha256=EXPECTED, discrepancies=[],
        generator_sha256=sha(Path(__file__).read_bytes()),
        sha256={name: sha(data) for name, data in files.items()},
        nonfinite=0, orphan_numbers=0, latex=validation, text_fields=src.metadata,
        t2_best_unrounded=src.winners, t3_unrounded=src.decisions,
        t3_endpoints=sum(g["total"] for g in src.decisions.values()),
        rounding=dict(mode="ROUND_HALF_UP", checked=len(src.cells),
                      max_abs_error=str(max(Decimal(c["abs_error"]) for c in src.cells)),
                      violations=0, cells=src.cells),
    )
    return files, audit
