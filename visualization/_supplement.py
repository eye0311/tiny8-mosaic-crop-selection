"""Build and check appendix rows against the indexed JSON fields."""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
if __package__:
    from ._main import METHODS
else:
    from _main import METHODS
if __package__:
    from .manifest import load
else:
    from manifest import load

NOTES = defaultdict(list)
TITLES = {
    "A": "Motivation and inference cost",
    "B": "Image geometry and crop selection",
    "C": "Validation results and changes across splits",
    "D": "Checkpoint sensitivity and training resources",
    "E": "Single-seed checks without P2 and on SeaDronesSee",
    "F": "Blind evaluation protocol and coordinate audit",
    "G": "Complete paired contrasts on VisDrone test-dev",
    "H": "Size, false-positive budgets and calibration",
}


class Count(int):
    """Preserve separate source identities even for equal, small JSON integers."""


def load_source():
    m = load(parse_int=Count, parse_float=Decimal)
    if [k[0] for k in m["appendices"]] != list(TITLES):
        raise ValueError("Unexpected appendix index")
    origins = {}

    def index(item, path):
        if isinstance(item, (dict, list)):
            pairs = item.items() if isinstance(item, dict) else enumerate(item)
            for key, value in pairs:
                part = str(key).replace("~", "~0").replace("/", "~1")
                index(value, f"{path}/{part}")
        elif isinstance(item, (Count, Decimal)):
            if not Decimal(item).is_finite():
                raise ValueError(f"Non-finite input at {path}")
            origins[id(item)] = path

    index(m, "")
    return m, origins


def record(letter, text):
    NOTES[letter].append(text)


@dataclass(frozen=True)
class Measure:
    value: Decimal | int
    places: int
    formula: str = ""
    operands: tuple = ()

    def display(self):
        unit = Decimal(1).scaleb(-self.places)
        rounded = Decimal(self.value).quantize(unit, rounding=ROUND_HALF_UP)
        return format(rounded, "f")


def num(value, places=4):
    return None if value is None else Measure(value, places)


def derived(value, formula, places=4):
    return Measure(value, places, formula)


def difference(a, b):
    return Measure(a-b, 4, "difference", (a, b))


def ci(bounds, places=4):
    if bounds is None:
        return None
    lo, hi = bounds
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"Reversed interval {bounds}")
    return (num(lo, places), num(hi, places))


def cell(value):
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, Decimal)):
        return num(value, 0 if isinstance(value, int) else 4)
    return value


def display(value):
    if value is None:
        return "--"
    if isinstance(value, Measure):
        return value.display()
    if isinstance(value, tuple):
        return "[" + ", ".join(map(display, value)) + "]"
    if not isinstance(value, str) or not value.strip() or "\n" in value:
        raise ValueError(f"Invalid cell {value!r}")
    return value


def appendix_ab(m, table):
    e = m["evidence"]
    audit = e["s0_audit"]
    checks = audit["checks"]
    csv = audit["checkpoint_csv_check"]
    audit_fields = {"A_gt_provenance": "Ground-truth provenance", "B_score_normalization": "Score normalization",
                    "C_result_existence": "Result availability", "D_metric_execution": "Metric execution",
                    "E_scope": "Scope", "F_evaluation_type": "Evaluation type"}
    table("A", "Stage 0 audit by criterion", "Criterion|Status",
          [[title, checks[key]["status"]] for key, title in audit_fields.items()],
          "Code checks cover the versions available at audit time. Initialization and historical provenance "
          "remain uncertain. These comparisons motivate the study.")
    table("A", "Stage 0 integrity audit", "Scope|Status|Checked|Matched|Columns|Epochs",
          [["Checkpoint vs. CSV", checks["C_result_existence"]["status"], csv["checked"],
            csv["matched"], csv["columns"], csv["epochs"]]],
          f"Overall verdict {audit['verdict']}. The checkpoint comparison covers stored training histories.")
    table("A", "Stage 0 validation AP (%) from the historical training logs",
          "Model|Seed|Best ep.|Best|Last|Tail|Peak ep.|Peak",
          [[v[k] for k in ("model", "seed", "best_epoch", "best_map50_95", "last_map50_95",
                           "tail20_map50_95", "peak_epoch", "peak_map50_95")] for v in audit["results"]],
          "Tail means cover the final 20 epochs. The selected best epoch may differ from the AP peak.")
    misses = []
    for run, data in e["s0_miss"].items():
        for size, v in data.items():
            if size == "extra":
                continue
            outcomes = [v[k] for k in ("命中", "被邻近占用", "低分候选", "类别错", "定位偏", "无候选")]
            if sum(outcomes) != v["gt"]:
                raise ValueError(f"Unbalanced Stage 0 counts at {run}/{size}")
            misses.append([run.split("_")[0], size, v["gt"], *outcomes])
    table("A", "Stage 0 assignments and missed objects by short side, s1",
          "Model|px|GT|Hit|Taken|Low|Class|Loc.|None", misses,
          "P2 uses the original run and DetailFusion the repaired run. Misses denote a candidate taken "
          "by a neighbor, low score, class error, localization error or no candidate in the retained set.")

    fact = e["s1_factorial"]
    cells, interactions = [], []
    for seed, run in fact["seeds"].items():
        op = run["unified_fp_primary"]
        for key, row in op["cells"].items():
            ap = run["ap"]["cells"][key]
            cells.append([seed, key, ap["map5095"], ap["map50"], op["fp_budget"], row["fp"],
                          num(row["thr"], 6), op["size_table"]["le4"][key+"_rec"]])
        boot = fact["bootstrap"][seed]
        for key, row in boot["rec_interaction"].items():
            interactions.append([seed, "R "+e["s2_abc"]["size_2seed"][key]["label"],
                                 boot["rec_delta_full"][key]["point"], boot["rec_delta_tile"][key]["point"],
                                 row["point"], ci(row["ci95"])])
        ap = boot["ap_interaction"]
        interactions.append([seed, "AP", boot["ap_delta_full"]["point"], boot["ap_delta_tile"]["point"],
                             ap["point"], ci(ap["ci95"])])
    table("A", "Stage 1 factorial cells on validation, last.pt", "Seed|Cell|AP|AP50|FP cap|FP|Score|R≤4",
          cells, "AP and recall are percentages. The FP budget comes from e01 at full 960 within each seed. "
          "The tiled condition uses two overlapping views.")
    table("A", "Stage 1 paired contrasts and interactions (pp)",
          "Seed|Metric|Full Δ|Tile Δ|Interaction|95% CI", interactions,
          "Each contrast takes e16 minus e01. Interaction is the tiled contrast minus the full-frame contrast. "
          + fact["protocol"]["bootstrap"].split(" (")[0] + ". These intervals describe image sampling within each seed.")
    costs = e["s1_cost"]
    perf = []
    for key, v in costs.items():
        model = key.split("_")[1].removesuffix("s0")
        pixels, latency, vram = v["input_cost"], v["latency_e2e_ms"], v["vram_mib"]
        view = v["mode"].replace("_batched", " B").replace("_", " ").replace("x", "×")
        perf.append([model, view, num(v["protocol"]["conf"], 3), v["protocol"]["max_det"],
                     num(pixels["mean_input_px"], 0),
                     num(pixels["mean_network_calls"], 0), latency["median"],
                     latency["fps_from_mean"], vram["peak_allocated"], vram["peak_reserved"]])
    gpu = costs["eval_e16s0_full960"]["protocol"]["gpu_name"]
    table("A", f"Stage 1 inference cost on {gpu}, s0",
          "Run|View|Conf.|Max det.|Pixels|Calls|ms|FPS|Alloc.|Res.", perf,
          "Max det. is the detection limit at inference. Pixels and network calls include all views per image. "
          "B batches both tiles. Latency is the end-to-end median, FPS uses the mean, and peak memory is in MiB.")
    record("A", "s0_miss supplies only the original P2 and repaired DetailFusion runs on s1. "
           "Stage 1 costs use s0. Size labels map to the corresponding s2_abc/size_2seed keys.")

    replay = e["s2_diag"]["part1b"]
    survival, migration = [], []
    for tag in ("e01", "e16"):
        for v in replay[tag]["table_b1"].values():
            survival.append([tag, v["label"], v["n_raw_gt"], v["n_exposures"],
                             v["mosaic_clipped_out_pct"], v["rp_cropped_out_pct"],
                             v["filtered_total_pct"], v["survival_rate_pct"]])
        for v in replay[tag]["table_b2"]["bins"].values():
            migration.append([tag, v["label"], v["count"], v["share_pct"],
                              v["from_raw_le4"], v["from_raw_4_8"], v["from_raw_gt8"]])
    table("B", "CPU replay by original reference short side",
          "Load|Bin|GT|Exposures|Clip|Crop|Filter|Survive", survival,
          "The e01 and e16 loading rules correspond to A and C. The last four columns are percentages "
          "of raw exposures in the row. Clip and crop denote losses at Mosaic stitching "
          "and affine cropping. The cumulative tiny bin overlaps its component rows.")
    table("B", "Composition of surviving boxes by final input short side",
          "Load|Input|Count|Share (%)|Ref. ≤4|Ref. (4,8]|Ref. >8", migration,
          "The final columns count the original reference sizes of the surviving boxes.")
    abc = e["s2_abc"]
    decomp = []
    ap_fields = ("A_map5095", "B_map5095", "C_map5095", "delta_geom_map5095", "delta_detail_map5095",
                 "delta_total_map5095")
    rec_fields = ("A_rec", "B_rec", "C_rec", "delta_geom_pp", "delta_detail_pp", "delta_total_pp")
    metrics = [("AP960", abc["overall_960"], ap_fields), ("AP640", abc["overall_640"], ap_fields)]
    metrics.extend(("R "+v["label"], v, rec_fields) for v in abc["size_2seed"].values())
    for metric, data, fields in metrics:
        for seed in ("s0", "s1", "mean"):
            decomp.append([metric, seed, *(data[k][seed] for k in fields)])
    table("B", "Image loading on validation, AP and matched-FP recall",
          "Metric|Seed|A|B|C|B − A|C − B|C − A", decomp,
          "AP and recall use percentages and contrasts use pp. Geometry and image detail are operational "
          "comparisons. The validation contrasts do not establish fixed contributions across splits.")
    strategies = []
    for source, name in (("s3_sim", "Screen"), ("s3_all_sim", "Paired")):
        for method, v in e[source]["strategies"].items():
            tiny = v["s1_bins"]["le4"]
            strategies.append([name, method, tiny["n_exp"], tiny["n_surv"], tiny["survival_rate_pct"],
                               v["s2_bins"]["le4"]["count"], v["boxes_per_img"]["mean"],
                               num(v["selection_overhead_ms_per_img"], 6)])
    table("B", "CPU strategy screen and common candidate replay",
          "Replay|Method|Exposed|Ref4|Rate (%)|In4|Boxes/img|ms/img", strategies,
          "Ref4 counts surviving reference-tiny exposures and In4 counts boxes tiny at input. "
          "Boxes/img includes all sizes. Timings cover CPU selection only. Replay identifiers follow the frozen runs.")
    sim = e["s3_all_sim"]
    labels = {"全部": "All", "四图原始含≤4": "Tiny in source images", "Mosaic裁后含≤4": "Tiny after stitching"}
    table("B", "All8 and Tiny8 window agreement", "Subset|Images|Same|Different|Same (%)|Different (%)",
          [[labels[key], v["n"], v["same"], v["different"], v["same_pct"], v["different_pct"]]
           for key, v in sim["agreement"].items()], "Subsets overlap. Agreement compares selected candidate indices.")
    choices = sim["chosen_idx"]
    n = sim["agreement"]["全部"]["n"]
    if (sum(i != j for i, j in zip(choices["M2-All8"], choices["M2-Tiny8"], strict=True))
            != sim["agreement"]["全部"]["different"]):
        raise ValueError("Window indices disagree with the frozen paired count")
    defaults = []
    for key, indices in choices.items():
        if len(indices) != n:
            raise ValueError("Candidate count differs from the paired sample")
        path = "evidence/s3_all_sim/chosen_idx/"+key
        count = indices.count(0)
        defaults.append([key, n, derived(count, path+" count(index=0)", 0),
                         derived(Decimal(count)*100/n, path+" count(index=0) / length × 100")])
    table("B", "Default-window retention", "Method|Mosaics|Index 0|Index 0 (%)", defaults,
          "Window zero includes ties resolved by the first maximum.")
    gate = e["s4_gate"]["gate"]
    tests = [[q["tolerance"], q["policy"], q["n_match"], q["match_pct"], q["whole"]["ref4_drop_pct"],
              q["whole"]["in4_drop_pct"], "Pass" if q["passed"] else "Fail"] for q in gate["tests"]]
    table("B", "Density matching across all tolerances and policies",
          "Tol.|Policy|Matched|Match (%)|Ref4 drop (%)|In4 drop (%)|Result", tests,
          "Tolerances are absolute box counts unless marked %. Drops use the whole sample for both definitions.")
    criteria = gate["criteria"]
    table("B", "Density-match decision", "Min. match (%)|Min. drop (%)|Best match (%)|Verdict",
          [[criteria["min_match_pct"], criteria["min_drop_pct"], max(q["match_pct"] for q in gate["tests"]),
            gate["verdict"]]], "Coverage falls short. Total object density remains a confounder.")
    sweep = e["s4_gate"]["sweep"]
    table("B", "Candidate budget and order-statistic approximation",
          "K|Ref4|In4|Gain|Expected|Error|MC SE|MC z",
          [[q[k] for k in ("k", "ref4", "in4", "gain", "expected", "error", "mc_se", "mc_z")]
           for q in sweep["k_curve"]],
          "Error is observed minus expected gain in reference-tiny survivors per image. "
          "Only extra translations are conditionally independent given the Mosaic and shared scale.")
    table("B", "CPU sensitivity to the scoring threshold",
          "τ (px)|Images|Boxes|Ref4|In4|In4 (%)|Empty (%)|Diff. (%)",
          [[q[k] for k in ("tau", "n_images", "boxes", "ref4", "in4", "in4_share_pct",
                           "empty_pct", "vs_tiny8_disagreement_pct")] for q in sweep["tau_curve"]],
          "Diff. measures disagreement with Tiny8. Counts describe geometric survival before assignment.")
    record("B", "Default frequencies are counts of index zero in s3_all_sim/chosen_idx. "
           "Gate drops use whole, not matched. The screen and paired replay retain their own timings.")


def appendix_c(m, table):
    e, main = m["evidence"], m["tables"]["T2"]
    val, wave, plan = e["s4_val"], e["s4_wave"], e["s5_plan"]
    seeds = ("s0", "s1")
    runs = {(w["method"], w["group"][-2:]): w["run"] for w in plan["weights"]
            if w["group"].startswith("P2_")}
    aliases = m["provenance"]["val_aliases"]
    raw_names = {long: short for short, long in aliases.items()}
    for name, archived in e["s3_all"]["models"].items():
        for seed in seeds:
            points = main[name.removeprefix("M2_")]["val"][seed]
            if any(points[k] != x for k, x in archived[seed].items()):
                raise ValueError(f"Inconsistent validation estimate for {name} {seed}")
    for scale in ("960", "640"):
        if e["s4_full"]["models"]["Full960"][scale] != wave["models"][runs["Full960", "s0"]][scale]["native"]:
            raise ValueError(f"Full960 s0 validation archive mismatch at {scale}")
    metrics = {"ap960": "AP960", "ap50": "AP50", "ap640": "AP640", "official": "Official",
               "macro10": "Macro10", "coco_le4": "AP≤4", "coco_le8": "AP≤8", "coco_gt24": "AP>24",
               "recall_le4": "R≤4", "recall_le8": "R≤8", "recall_gt24": "R>24",
               "recall_all": "R all", "ece": "ECE", "tiny_ece": "Tiny ECE"}
    for title, keys, note in (
            ("P2 validation AP (%)", list(metrics)[:5],
             "AP50 uses input 960. Official and equal-weight macro10 use the local VisDrone reproduction."),
            ("P2 validation COCO AP (%) and calibration", [*list(metrics)[5:8], "ece", "tiny_ece"],
             "COCO bins use the reference short side. ECE uses the unit interval and includes false positives."),
            ("P2 validation recall (%) at the reference FP budget", list(metrics)[8:12],
             "The anchor comes from A within each seed. Means carry no pooled image interval.")):
        table("C", title, "Method|Seed|"+"|".join(metrics[k] for k in keys),
              [[name, seed, *[main[name]["val"][seed][k] for k in keys]]
               for name in METHODS for seed in (*seeds, "mean")], note)

    classes = list(wave["models"][runs["A", "s0"]]["960"]["native"]["per_class_map5095"])
    official = {(r["model"].removeprefix("M2_"), f"s{r['seed']}"): r
                for r in e["s4_gate"]["evaluation"]["official_results"]}
    official["All8", "s1"] = val["all8_s1_official_replay"]
    by_class = []
    for name in METHODS:
        for seed in seeds:
            run = runs[name, seed]
            if run in wave["models"]:
                model = wave["models"][run]
                native, guard = (model[z]["native"] for z in ("960", "640"))
                off, off640 = (model[z]["official"] for z in ("960", "640"))
            else:
                old = e["s3_all"+seed[-1]]["models"]
                if name == "B":
                    native = e["s3_diag"+seed[-1]]["models"][name]["native"]
                    guard = {}
                else:
                    model = old["M2_"+name]
                    native, guard = model["960"], model["640"]
                off, off640 = official[name, seed], {}
            if (list(native["per_class_map5095"]) != classes
                    or off["AP"] != main[name]["val"][seed]["official"]
                    or native["map5095"] != main[name]["val"][seed]["ap960"]):
                raise ValueError(f"Validation class or method mismatch for {run}")
            for i, category in enumerate(classes):
                by_class.append([name, seed, category, native["per_class_map5095"][category],
                                 native["per_class_map50"][category], off["AP_per_class"][i],
                                 guard.get("per_class_map5095", {}).get(category),
                                 guard.get("per_class_map50", {}).get(category),
                                 off640["AP_per_class"][i] if off640 else None])
    table("C", "Validation results by category and evaluation scale (%)",
          "Method|Seed|Class|AP960|50@960|Off.960|AP640|50@640|Off.640", by_class,
          "AP and 50 denote native AP and AP50. Off. denotes AP after ignore filtering. "
          "Some 640 exports retain aggregate scores only.")
    record("C", "Validation categories use the frozen native class order for the official AP vectors. "
           "Native class scores at 640 are absent for B and Rand8 s1. Official class scores at 640 "
           "are absent for B, Rand8 and All8. Official AP at 960 also uses s4_gate/evaluation and "
           "s4_val/all8_s1_official_replay.")

    pairs = plan["contrasts"]["P2_s0"]
    if pairs != plan["contrasts"]["P2_s1"] or len(pairs) != 13:
        raise ValueError("P2 contrast lists differ across seeds or are incomplete")
    signs = []
    for a, b in pairs:
        for key, title in metrics.items():
            row = [a+"−"+b, title]
            for seed in (*seeds, "mean"):
                delta = [main[a][split][seed][key]-main[b][split][seed][key]
                         for split in ("val", "testdev")]
                if seed == "mean":
                    row.extend(difference(main[a][split][seed][key], main[b][split][seed][key])
                               for split in ("val", "testdev"))
                    row.append(delta[0]*delta[1] < 0)
                else:
                    row.append("/".join("+" if d > 0 else "−" if d < 0 else "tie" for d in delta))
            signs.append(row)
    table("C", "P2 contrasts across validation and test-dev",
          "Contrast|Metric|s0|s1|Val Δ|Test Δ|Flip", signs,
          "Signs are ordered as validation/test-dev. We subtract the second method's two-seed mean "
          "from the first (pp or raw ECE units). Flip requires strictly opposite signs before rounding. "
          "Lower ECE is better. Sign changes alone do not establish significance.")
    record("C", f"{len(pairs)} P2 contrasts and {len(metrics)} common T2 metrics give "
           f"{sum(r[-1] for r in signs)} strict mean sign reversals in {len(signs)} comparisons.")

    early = []
    for seed in seeds:
        boot = e["s3_tiny"+seed[-1]]["bootstrap"]
        for key, title in (("ap5095", "AP960"), ("ap50", "AP50@960")):
            r = boot[key]["rand_minus_C"]
            if r["point"] != e["s3_main"]["overall_960"]["rand_minus_C_m"+key][seed]:
                raise ValueError(f"Rand8 minus C audit mismatch at {key} for {seed}")
            early.append([seed, title, r["point"], ci(r["ci95"])])
        for key, size in zip(("le4", "b4_8", "le8", "gt24", "all"), plan["froc"]["bins"], strict=True):
            r = boot["unified_fp_recall"][key]["rand_minus_C"]
            early.append([seed, "R "+size, r["point"], ci(r["ci95"])])
    table("C", "Random selection versus the default window on validation (pp)",
          "Seed|Metric|Rand8−C|95% CI", early,
          "Both methods use direct high-resolution loading. Recall uses the reference FP budget.")

    # Keep the validation orientation in the audit summary. Augment it from the earlier
    # paired archives, whose keys encode scale, budget and interval in different ways.
    intervals = defaultdict(dict)
    for contrast, data in val["contrasts"].items():
        pair = tuple(raw_names.get(k, k) for k in contrast.split(" - "))
        if all(k in METHODS for k in pair):
            for seed, values in data.items():
                for key, r in values.items():
                    intervals[pair][seed, key] = r["delta_pp"], [r["low"], r["high"]]
    for seed in seeds:
        for a, b in (("Full960", "A"), ("C", "Full960"), ("Select", "C"), ("Kim", "C"), ("MultiScale", "C")):
            for key, r in wave["ci"][runs[a, seed]+" minus "+runs[b, seed]].items():
                intervals[a, b][seed, key] = r["delta_pp"], [r["low"], r["high"]]
        boot = e["s3_diag"+seed[-1]]["bootstrap"]
        for control, factor, size, diff, lo, hi in boot["rows"]:
            if control == "M2_Rand8":
                intervals["Tiny8", "Rand8"][seed, f"{factor:.2f}x {size}"] = diff, [lo, hi]
        for contrast, guards in e["s3_guard"]["seeds"][seed]["comparisons"].items():
            a, b = [k.removeprefix("M2_") for k in contrast.split(" - ")]
            for key, r in guards.items():
                intervals[a, b][seed, key] = r["delta_pp"], r["ci95_pp"]
            for label, bounds in e["s3_all"+seed[-1]]["ci95"][contrast].items():
                if label in ("AP", "AP50"):
                    key, metric = ("AP960", "ap960") if label == "AP" else ("AP50@960", "ap50")
                    diff = difference(main[a]["val"][seed][metric], main[b]["val"][seed][metric])
                else:
                    factor, size = label.split("x ")
                    key = f"{Decimal(factor):.2f}x {size}"
                    x, y = (val["froc"][runs[k, seed]][factor]["recalls"][size] for k in (a, b))
                    diff = difference(x, y)
                intervals[a, b][seed, key] = diff, bounds
    for r in e["s4_gate"]["evaluation"]["ci"]:
        if r["control"] == "M2_Rand8" and r["added"]:
            key = f"{r['factor']:.2f}x {r['size']}"
            intervals["Tiny8", "Rand8"][f"s{r['seed']}", key] = r["delta_pp"], [r["low"], r["high"]]
    for label, r in e["s4_full_ci"]["comparisons"]["M2_All8"].items():
        key = label.replace("AP50_960", "AP50@960").replace("×", "x")
        intervals["All8", "Full960"]["s0", key] = r["delta_pp"], r["ci95_pp"]
    record("C", "Validation CIs combine s4_val/contrasts with s4_wave/ci, s3_diag0/1, "
           "s4_gate/evaluation/ci additions, s3_all0/1, s3_guard and s4_full_ci. "
           "All8 bounds without point fields use the paired T2 or s4_val/froc difference. "
           "The original x and multiplication-sign budget labels share a two-decimal display.")

    ap_rows, recall_rows = [], []
    froc = plan["froc"]
    keys = ["AP960", "AP50@960", "AP640", "AP50@640"]
    keys.extend(f"{f:.2f}x {size}" for f in froc["factors"] for size in froc["bins"])
    for (a, b), values in intervals.items():
        for key in keys:
            row = [a+"−"+b, key.replace("x ", "× ")]
            for seed in seeds:
                diff, bounds = values.get((seed, key), (None, None))
                row.extend((diff, ci(bounds)))
            (ap_rows if key.startswith("AP") else recall_rows).append(row)
    columns = "Contrast|Metric|Δ s0|95% CI s0|Δ s1|95% CI s1"
    table("C", "Validation AP and guard contrasts (pp)", columns, ap_rows,
          "Intervals use paired images within each seed. Dashes denote unavailable paired endpoints "
          "even where individual model estimates exist. All8 versus Full960 was archived only for s0.")
    table("C", "Validation recall contrasts by FP budget and size (pp)", columns, recall_rows,
          "Multipliers scale the seed-specific FP anchor. Pointwise image intervals retain negative and "
          "zero-spanning results. The All8 s0 archive lacks the 0.75× and 1.25× budgets.")
    counts = val["froc_CI_counts"]
    table("C", "Validation evidence for Tiny8 across budget groups",
          "Control or group|Points|Δ > 0|Low > 0|Min Δ|Max Δ|Min low",
          [[raw_names.get(k, k), r["n"], r["positive"], r["ci_positive"], *r["delta_range"], r["min_lower"]]
           for k, r in counts.items()],
          "The method rows use recall at ≤4 px across available budgets. The final Select groups isolate "
          "low to medium budgets at ≤4 px and high budgets at >24 px. Deltas and lower bounds are in pp.")


def appendix_de(m, table):
    e = m["evidence"]
    best, val, wave = e["s4_best"], e["s4_val"], e["s4_wave"]
    models = val["models"]
    ranks = [[r["model"], f"s{r['seed']}", r["size"], r["best"], r["last"], r["delta_pp"],
              r["best_rank"], r["last_rank"], r["rank_gain"]] for r in best["rows"]]
    if len(ranks) != 26 or any(row[:2] == ["All8", "s1"] for row in ranks):
        raise ValueError("Unexpected best checkpoint coverage")
    for size in dict.fromkeys(row["size"] for row in best["rows"]):
        ranks.append(["All8", "s1", size, None, models["All8"]["s1"][f"ap{size}"], None, None, None, None])
    table("D", "Checkpoint sensitivity on VisDrone validation",
          "Model|Seed|Input|Best|Last|Δ AP|Rank B|Rank L|Gain", ranks,
          "AP in %. Differences are best minus last in pp. Gain is last rank minus best rank. "
          "Ranks compare only runs with both exports within each seed and scale. "
          "All8 s1 has last AP only and is excluded from these rankings.")
    record("D", "s4_best/rows has 26 measured rows. Two All8 s1 placeholders use only last AP from s4_val/models.")
    runs = {r["run"]: (r["method"], r["group"].split("_")[-1])
            for r in e["s5_plan"]["weights"] if r["group"].startswith("P2_")}
    for run, training in val["training"].items():
        if run not in runs:
            runs[run] = training["key"].rsplit("_", 1)
    curves = {**best["curves"], **wave["costs"]}
    closing = []
    for run, (name, seed) in runs.items():
        row = curves.get(run, {})
        closing.append([name, seed, row.get("peak_epoch"), row.get("peak"), row.get("ep90"),
                        row.get("ep100"), row.get("delta_pp"), row.get("median_s")])
    table("D", "Training curves across Mosaic closure",
          "Model|Seed|Peak epoch|Peak|Ep. 90|Ep. 100|Δ (pp)|Med. s", closing,
          "CSV validation AP (%) at the training evaluation scale. Change is epoch 100 minus epoch 90. "
          "Med. s is median training time per epoch. All8 s1 has no curve in these sources.")
    table("D", "Candidate budget and threshold sensitivity on validation, s0",
          "Model|Hours|AP960|AP640|Official|AP ≤4|R ≤4|AP >24",
          [[name, *[models[name]["s0"][key] for key in
                    ("h", "ap960", "ap640", "official", "coco_le4", "recall_le4", "coco_gt24")]]
           for name in ("Tiny4", "Tiny8", "Tiny16", "Tiny8_tau8")],
          "Tiny suffixes encode K. The default threshold is 4 px and tau8 uses 8 px. "
          "Size AP uses COCO and recall uses the 1× anchor at 960. Accuracy is in %. This scan is descriptive.")
    table("D", "Training cost and validation gain relative to Full960",
          "Seed|Model|Hours|Full960 h|Time %|Native gain %|Official gain %",
          [[seed, name, models[name][seed]["h"], models["Full960"][seed]["h"], r["time_pct"],
            r["native_gain_pct"], r["official_gain_pct"]]
           for seed, group in val["ratios"].items() for name, r in group.items()],
          "Time uses cumulative CSV hours. Gain divides each AP960 improvement over A by the Full960 improvement over A. "
          "Ratios of means use the original two-seed means.")
    sahi = e["s4_sahi"]
    table("D", "SAHI-style inference on VisDrone validation, s0",
          "Model|Sliced AP|AP50|Official|Macro10|R ≤4|Δ vs 640|Δ vs 960",
          [[name, r["sliced"]["native"]["map5095"], r["sliced"]["native"]["map50"],
            r["sliced"]["official"]["AP"], r["sliced"]["official"]["macro10_AP"],
            r["froc"]["1.0"]["recalls"]["≤4"], val["SAHI_s0"][name]["delta_vs_640"],
            val["SAHI_s0"][name]["delta_vs_960"]] for name, r in sahi["models"].items()],
          "Full image plus tiles at 640. Accuracy and 1× recall are in %. "
          "Differences are sliced AP minus whole-image AP at each input in pp.")
    table("D", "SAHI-style inference cost on VisDrone validation, s0",
          "Model|Views|Median|P95|No disk|Allocated|Reserved",
          [[name, r["mean_views"], r["median_ms"], r["p95_ms"], r["median_no_disk_ms"],
            r["peak_allocated_MiB"], r["peak_reserved_MiB"]] for name, r in sahi["cost"].items()],
          "Mean views per image, latency in ms including the no-disk median, and peak memory in MiB.")
    timing = m["checks"]["timing_windows"]
    resources = []
    for run, (name, seed) in runs.items():
        if run in wave["costs"]:
            mem = wave["costs"][run].get("resources", {})
        elif run in timing:
            mem = e["s4_full"]["models"][name]["resources"]
        else:
            continue
        window = timing.get(run, {})
        csv = window["csv_s"] if window else val["training"][run]["seconds"]
        resources.append([name, seed, csv, window.get("callback_s"), window.get("callback_minus_csv_s"),
                          mem.get("peak_allocated_MiB"), mem.get("peak_reserved_MiB")])
    table("D", "Training timing windows and recorded memory peaks",
          "Model|Seed|CSV (s)|Callback (s)|Δ (s)|Allocated|Reserved", resources,
          "Callback minus CSV in seconds. Peaks in MiB cover training callbacks and need not capture validation. "
          "Runs without callbacks have no measured peaks. Full960 assigner fallback to CPU is hardware dependent.")
    record("D", "Full960 s0 peaks use s4_full/models/Full960/resources. Wave 2 peaks use s4_wave/costs. "
                "Timing differences use checks/timing_windows. Runs are linked through s5_plan/weights.")
    probe = e["s4_probe"]
    table("D", "Protocol A short-window memory probe",
          "Model|Input|Batch|Warm-up|Steps|Updates|Allocated|Reserved",
          [[name, r["imgsz"], r["batch"], r["warmup"], r["steps"], r["optimizer_updates"],
            r["peak_allocated_MiB"], r["peak_reserved_MiB"]] for name, r in probe["protocol_A"].items()],
          "Allocated and reserved memory in MiB are short-window peaks only. Full-run peaks cannot be inferred.")
    hits, heads = [], []
    for name, run in probe["protocol_B"].items():
        for stage in ("init", "last"):
            r = run[stage]
            hits.append([name, stage, r["original_tiny"], r["surviving_tiny"], r["hit"], r["hit_pct"],
                         r["hit_surv_pct"], r["tiny_share_pct"]])
            heads.append([name, stage, *r["heads_tiny"], r["pos_tiny"], r["pos_total"]])
    table("D", "Protocol B task-aligned assignment coverage, s0",
          "Model|State|Raw|Kept|Hit|Hit/raw %|Hit/kept %|Share %", hits,
          f"Each method uses {probe['batches']} batches of {probe['batch']} mosaics. "
          "Raw counts all tiny GT exposures, including those cropped out. Hits have a positive assignment. "
          "Share measures the fraction of all foreground assignments assigned to tiny objects.")
    table("D", "Protocol B tiny assignments by detection head, s0",
          "Model|State|" + "|".join(probe["heads"]) + "|Tiny|All", heads,
          "Tiny sums assignments across the heads. All includes positive assignments at every object size.")

    t4 = m["tables"]["T4"]
    nop2 = t4["nop2_s0"]
    points, sizes = [], []
    for key, label in (("val", "Val"), ("testdev", "Test-dev")):
        for name, r in nop2[key].items():
            ap50_640 = (e["s4_nop2"]["models"][name]["640"] if key == "val"
                        else e["s5_test"]["models"]["nop2_s0"][name]["640"]["native"])["map50"]
            points.append([label, name, r["ap960"], r["ap50"], r["ap640"], ap50_640,
                           r.get("official"), r.get("macro10")])
            sizes.append([label, name, r["coco_le4"], r["coco_le8"], r["coco_gt24"],
                          r["recall_le4"], r["recall_le8"], r["recall_gt24"], r["recall_all"]])
    table("E", "VisDrone without P2, s0 only",
          "Split|Model|AP960|AP50/960|AP640|AP50/640|Official|Macro10", points,
          "Scores in %. Local official aggregates at 960 are unavailable for validation in this comparison.")
    table("E", "Size-specific performance at 960 without P2, s0",
          "Split|Model|AP ≤4|AP ≤8|AP >24|R ≤4|R ≤8|R >24|R all", sizes,
          "COCO size AP and recall at the 1× anchor in %. Size groups use reference short sides in pixels.")
    intervals = []
    for pair, endpoints in nop2["testdev_ci"].items():
        guard = e["s4_guard"]["seeds"]["s0"]["comparisons"][pair.replace("-", " - ")]
        validation = e["s4_nop2"]["ci95"][pair.replace("-", " − ")]
        for endpoint, estimate in endpoints.items():
            metric = endpoint.replace("x ", "× ")
            extra = guard.get(metric, {})
            limits = extra.get("ci95_pp", validation.get(metric))
            intervals.append([pair, metric, extra.get("delta_pp"), ci(limits) if limits else None,
                              estimate["delta_pp"], ci([estimate["low"], estimate["high"]])])
    table("E", "Paired VisDrone differences without P2, s0",
          "Contrast|Metric|Val Δ|Val 95% CI|Test Δ|Test 95% CI", intervals,
          "All values are pp. Test denotes test-dev. Validation has four recall budgets and often only interval "
          "limits. AP640 and AP50 at 640 use the separate guard analysis. No cross-architecture claim follows.")
    record("E", "No-P2 validation uses s4_nop2/ci95 and s4_guard/seeds/s0/comparisons. "
                "Normalized contrast separators and budget suffixes to match T4/nop2_s0/testdev_ci. "
                "No validation estimates inferred from interval limits.")

    sea, sds, cluster = e["s4_sea_sim"], e["s4_sds"], e["s4_cluster"]
    overlap, boundary = sea["overlap"], cluster["boundary_check"]
    table("E", "SeaDronesSee official splits and video overlap",
          "Split|Images|Frames|Photos|Videos|Shared|Raw GT|Unique GT",
          [[key, r["images"], overlap["video_frames"][key], overlap["photos"][key], overlap["videos"][key],
            overlap["shared_videos"], r["gt"], r["unique_gt"]] for key, r in sea["integrity"].items()],
          "Shared counts videos common to both splits. All validation videos also occur in training. "
          "Unique GT removes exact within-image class and box duplicates.")
    table("E", "Distance to the nearest training frame in each validation video",
          "Video|Train|Val|Min frame gap|Min s|Within 1 s",
          [[r["key"][2], r["train"], r["val"], r["nearest"]["frames"], num(r["nearest"]["seconds"], 6),
            r["within_1s"]] for r in overlap["per_video"]],
          "Video identity includes drone, folder, file and date. Train and Val count frames. "
          "The minimum gap identifies the closest pair. The last column counts validation frames.")
    frame_limits = ", ".join(k.removeprefix("le_") for k in overlap["nearest_frames"])
    time_limits = ", ".join(k.removeprefix("le_") for k in overlap["nearest_seconds"])
    table("E", "Nearest-neighbour gaps over validation video frames",
          "Unit|Min|Median|Limit A|Limit B|Limit C|Limit D",
          [[unit, overlap["min_"+unit], overlap["median_"+unit], *overlap["nearest_"+unit].values()]
           for unit in ("frames", "seconds")],
          f"Cumulative counts at limits A through D. Frame limits are {frame_limits}. "
          f"Time limits are {time_limits} seconds. Still photographs are excluded.")
    table("E", "SeaDronesSee training objects at the 4 px boundary",
          "Unique ≤4|Exactly 4|Replay ≤4|Float32 ≤4",
          [[boundary[k] for k in ("unique_coco_le4", "exactly_4", "simulator_le4", "training_float32_le4")]],
          "The CPU replay and float32 training path differ at the exact reference short-side boundary.")
    labels = {"val": "Full", "video_val": "Video", "video_gt5s": ">5 s", "video_gt15s": ">15 s"}
    groups = cluster["subsets"]
    counts, class_ap, image_ci, ap_ci, reduced_ci, life = [], [], [], [], [], []
    for key, subset in groups.items():
        short = labels[key]
        points = subset["models"]
        if key in sds["subsets"]:
            original = sds["subsets"][key]
            if (original["images"], original["gt"], original["anchor_fp"]) != (
                    subset["images"], subset["distribution"]["All"]["gt"], subset["anchor_fp"]):
                raise ValueError(f"SeaDronesSee source mismatch for {key}")
        if list(points) != ["A", "B", "C", "Tiny8"]:
            raise ValueError(f"Unexpected method order for {key}")
        for name, r in subset["distribution"].items():
            display_class = "Life" if name == "life_saving_appliances" else name
            counts.append([short, display_class, r["gt"], r["images"], r["videos"],
                           *[r["bins"][k] for k in ("≤4", "(4,8]", "(8,24]", ">24")]])
            for size in points["A"]:
                if size not in ("960", "640"):
                    continue
                values = [row[size]["map5095"] if name == "All" else row[size]["per_class_map5095"][name]
                          for row in points.values()]
                class_ap.append([short, display_class, "AP" + size, *values])
        for contrast, estimates in subset["comparisons"].items():
            pair = "-".join(cluster["bootstrap"]["pairs"][contrast])
            metrics = ("AP960", "AP50_960", "AP640")
            image_ci.append([short, pair, *[ci(estimates[code].get("image95")) for code in metrics]])
            for code in metrics:
                r = estimates[code]
                ap_ci.append([short, pair, code, r["delta_pp"], ci(r.get("cluster95")),
                              r.get("valid"), ci(r.get("present_class95"))])
            for code in ("AP960_4", "AP50_960_4", "AP640_4"):
                r = estimates[code]
                reduced_ci.append([short, pair, code.removesuffix("_4"), r["delta_pp"],
                                   ci(r.get("image95")), ci(r.get("cluster95")), r.get("valid")])
        summary = t4["sds_s0"]["subsets"][key]
        life.append([short, points["C"]["macro4"]["AP960"], points["Tiny8"]["macro4"]["AP960"],
                     subset["comparisons"]["Tiny8-C"]["AP960"]["delta_pp"],
                     subset["comparisons"]["Tiny8-C"]["AP960_4"]["delta_pp"],
                     summary["life_contribution_pp"], summary["life_share_pct"]])
    table("E", "SeaDronesSee validation support by class and reference short side",
          "Subset|Class|GT|Images|Videos|≤4|(4,8]|(8,24]|>24", counts,
          "Life denotes life-saving appliances. Full includes photographs. Video excludes photographs. "
          "Gap subsets require strictly more than the stated time to the nearest training frame in the same video. "
          "They retain shared video sources.")
    table("E", "SeaDronesSee native AP by class and input, s0 (%)",
          "Subset|Class|Metric|A|B|C|Tiny8", class_ap,
          "Life denotes life-saving appliances. All is the five-class macro average.")
    table("E", "SeaDronesSee paired image intervals for AP differences, s0 (pp)",
          "Subset|Pair|AP960|AP50 at 960|AP640", image_ci,
          "Pointwise 95% image intervals. Video frames in a shared cluster may be correlated.")
    table("E", "SeaDronesSee AP contrasts and 95% video intervals, s0 (pp)",
          "Subset|Pair|Metric|Δ|Fixed|Valid|Present", ap_ci,
          "Fixed resamples whole videos and retains draws with all five classes. Valid counts retained draws. "
          f"Present averages over observed classes in all {cluster['bootstrap']['draws']} draws. "
          "Full validation has image intervals only.")
    table("E", "AP contrasts excluding life-saving appliances, s0 (pp)",
          "Subset|Pair|Metric|Δ|Image 95% CI|Video 95% CI|Valid", reduced_ci,
          "AP50_960 uses IoU 0.50 at input 960. The fixed four-class video intervals require all four classes. "
          "Image intervals are shown only where available.")
    table("E", "Contribution of life-saving appliances to the Tiny8 minus C difference, s0",
          "Subset|C (4)|Tiny8 (4)|Δ five|Δ four|Life (pp)|Share %", life,
          "Four-class AP960 (%) excludes life-saving appliances. Differences are pp. Life equals one fifth "
          "of the class AP960 difference. Share divides this contribution by the five-class difference.")
    table("E", "Large swimmer detections on SeaDronesSee full validation, s0",
          "Model|Setting|Score|TP|FP|Precision %",
          [[name, "1×" if key == "1×" else "Fixed", num(r["threshold"], 5), r["tp"], r["fp"],
            num(r["precision_pct"], 5)] for name, model in e["swimmer"].items() for key, r in model.items()],
          "Local COCO matching at IoU 0.50 excludes ignored detections in the >24 px bin. "
          "The 1× thresholds are method specific. The fixed score is shared. Global FROC counts do not determine these FP.")
    record("E", "s4_cluster supplies video_val absent from s4_sds. T4/sds_s0 supplies life contribution and share. "
                "Full validation has no cluster intervals. Only stored four-class image intervals are shown. "
                "evidence/swimmer uses the 1× and fixed-score records as exported.")


def appendix_fg(m, table):
    e = m["evidence"]
    plan, test, t1 = e["s5_plan"], e["s5_test"], m["tables"]["T1"]
    weights = plan["weights"]
    if (len(weights) != t1["weight_count"]
            or len({(w["group"], w["method"]) for w in weights}) != len(weights)
            or any(not w["weight"].endswith("/last.pt") or
                   not re.fullmatch("[0-9a-f]{64}", w["sha256"]) for w in weights)):
        raise ValueError("Unexpected checkpoint inventory")
    table("F", "Locked last.pt checkpoints", "Group|Method|SHA-256",
          [[w["group"], w["method"], w["sha256"]] for w in weights],
          "A single evaluation required prior authorization and explicit confirmation. "
          "An exclusive start marker prevented a second run. Automatic retries and changes to models "
          "or thresholds were prohibited.")
    exports = []
    for w in weights:
        model = test["models"][w["group"]][w["method"]]
        for size in plan["scales"]:
            item = model[str(size)]
            cleanup = item["export_cleanup"]
            exports.append([w["group"], w["run"], size, test["n_images"],
                            cleanup["degenerate"], cleanup["duplicates"]])
    table("F", "Test-dev export inventory by run and input size",
          "Group|Run|Input|Images|Degenerate|Duplicate", exports,
          "The last two columns count removals from the exported GT copy during identity checks.")
    cfg, boot = plan["export"], plan["bootstrap"]
    table("F", "Frozen export and evaluation settings", "Setting|Value", [
        ["Checkpoint count", t1["weight_count"]],
        ["Export count", derived(len(exports), "len(s5_plan.weights) * len(s5_plan.scales)", 0)],
        ["Batch size", cfg["batch"]], ["Workers", cfg["workers"]],
        ["Rectangular batches", cfg["rect"]], ["FP16", cfg["half"]],
        ["Augmented inference", cfg["augment"]], ["Class-agnostic NMS", cfg["agnostic_nms"]],
        ["Score cutoff", cfg["conf"]], ["NMS IoU", cfg["iou"]],
        ["Maximum detections", cfg["max_det"]], ["Native and COCO cap", plan["native"]["cap"]],
        ["Official protocol", plan["official"]["protocol"]], ["Native IoU grid", plan["native"]["AP"]],
        ["FROC anchor", plan["froc"]["anchor"].replace(">=", "≥")], ["FROC matching IoU", plan["froc"]["iou"]],
        ["Paired draws", boot["draws"]], ["Random seed", boot["seed"]],
        ["Lower percentile", boot["percentiles"][0]], ["Upper percentile", boot["percentiles"][1]],
    ], "Each draw uses shared image multiplicities and re-estimates FP anchors and score thresholds. "
       "The reference score stays fixed for A at the anchor.")
    table("F", "Valid objects and false-positive anchors",
          "Split|Images|GT|After IGR|P2 s0|P2 s1|No P2 s0",
          [[name, t1[k]["images"], t1[k]["gt"], t1[k]["igr_gt"],
            *(t1[k]["anchors"][g] for g in plan["group_order"])]
           for k, name in (("val", "Val"), ("testdev", "Test-dev"))],
          "Native metrics retain valid GT before ignored-region (IGR) filtering. "
          "The local Python reproduction filters GT and detections before the official cap. "
          "No leaderboard submission was made.")
    names = list(test["models"]["P2_s0"]["A"]["960"]["native"]["per_class_map5095"])
    inventories = [e["s4_wave"]["official_inventory"], test["official_inventory"]]
    table("F", "Official class counts after IGR filtering",
          "Category|Val GT|Val images|Test-dev GT|Test-dev images",
          [[name, *(inv[field][i] for inv in inventories for field in ("gt_by_class", "evalClass_multiplicity"))]
           for i, name in enumerate(names)],
          "evalClass weights each category by the number of images containing it. "
          "Macro10 gives each category equal weight.")
    scale_keys = {str(z): z for z in plan["scales"]}
    table("F", "Horizontal coordinate offsets after integer resize rounding",
          "Split|Input|Affected|Images|Max (px)|Bound (px)",
          [[split, scale_keys[size], r["affected"], r["images"], num(r["max_px"], 8), num(r["bound_px"], 8)]
           for split, scales in e["offsets"].items() for size, r in scales.items()],
          "ops.scale_boxes removes padding and divides both axes by the height gain rh. "
          "Offsets compare horizontal edges against restoration with the width gain rw. "
          "Shared geometry does not imply identical errors across models.")
    fix = test["technical_addendum"]
    table("F", "Ground-truth identity check", "Quantity|Value",
          [["Test-dev images", test["n_images"]], ["Valid GT", test["n_gt"]],
           ["Image-model-scale checks", derived(len(exports)*test["n_images"],
                                               "export count * s5_test.n_images", 0)],
           ["Maximum residual (px)", num(fix["max_gt_residual_px"], 13)],
           ["Tolerance (px)", num(fix["atol_px"], 2)]],
          "The original check_gt stopped after export when raw and exported GT coordinates differed. "
          "Only the r1 check projects raw GT to (clip(x × rw/rh, 0, W), clip(y, 0, H)) and aligns classes and boxes. "
          "CPU scoring used raw GT and unchanged predictions. No inference, threshold selection or test was repeated.")
    table("F", "Frozen protocol and analysis script digests", "Artifact|SHA-256",
          [["Protocol", test["protocol_sha256"]], ["Initial script", fix["original_sha256"]],
           ["Revision r1", fix["r1_sha256"]]],
          "The revision retained the checkpoints, metric definitions and paired resampling protocol.")
    record("F", "Single-use lock in s5_plan/once: " + plan["once"])
    record("F", "The inventory enumerates each locked weight at each planned scale with its recorded "
           "s5_test.models export cleanup. The s5_plan status predates authorization.")

    if test["disclosure"] != plan["disclosure"]:
        raise ValueError("Blind disclosure differs from the frozen plan")
    endpoints = plan["native"]["metrics"] + [
        f"{f:.2f}x {size}" for f in plan["froc"]["factors"] for size in plan["froc"]["bins"]]
    counts = {}
    for group in plan["group_order"]:
        observed = test["ci95"][group]
        contrasts = ["-".join(pair) for pair in plan["contrasts"][group]]
        if set(observed) != set(contrasts):
            raise ValueError(f"Unexpected contrasts in {group}")
        entries = []
        for contrast in contrasts:
            if set(observed[contrast]) != set(endpoints):
                raise ValueError(f"Endpoint grid mismatch in {group}/{contrast}")
            for key in endpoints:
                r = observed[contrast][key]
                lo, hi = r["low"], r["high"]
                if lo > hi:
                    raise ValueError(f"Inverted interval in {group}/{contrast}/{key}")
                entries.append([group, contrast.replace("-", " − "), key.replace("x ", "× "),
                                r["delta_pp"], lo, hi, lo <= 0 <= hi])
        counts[group] = len(entries)
        table("G", f"Test-dev paired differences for {group} (pp)",
              "Group|Contrast|Endpoint|Δ|Low|High|Zero?", entries,
              "Differences are first minus second. Budget labels denote recall at the given FP multiplier "
              "and reference size. The last column indicates whether the unrounded pointwise 95% CI includes zero.")
    if counts != {"P2_s0": 442, "P2_s1": 442, "nop2_s0": 102} or sum(counts.values()) != m["checks"]["blind_intervals"]:
        raise ValueError(f"Incomplete blind archive {counts}")
    record("G", "English disclosure follows all four frozen s5_test/disclosure clauses, "
           "checked against s5_plan/disclosure. CI membership uses unrounded values.")


def appendix_h(m, table):
    e = m["evidence"]
    plan, validation = e["s5_plan"], e["s4_val"]
    evaluation = e["s4_gate"]["evaluation"]
    wave = e["s4_wave"]["models"]
    official = {(str(x["seed"]), x["model"]): x for x in evaluation["official_results"]}
    fppi = defaultdict(dict)
    for x in evaluation["fppi"]:
        fppi[str(x["seed"]), x["model"]][str(x["fppi"])] = x

    def val_model(group, name, run):
        seed = group[-1]
        key = "M2_" + name if name in ("All8", "Rand8") else name
        if run in wave:
            model = wave[run]
        else:
            # Earlier validation reports store size AP and calibration at 960 only.
            if group.startswith("nop2"):
                raw = e["s4_nop2"]["models"][name]
                small, large = raw["640"], raw["960"]
            elif name == "All8":
                raw = e["s3_all"+seed]["models"][key]
                small, large = raw["640"], raw["960"]
            else:
                raw = e["s3_diag"+seed]["models"][key]
                large = raw["native"]
                small = e["s3_all"+seed]["models"][key]["640"] if name == "Rand8" else {}
            off = official.get((seed, key), {}) if group.startswith("P2") else {}
            if name == "All8" and seed == "1":
                off = validation["all8_s1_official_replay"]
            model = {"640": {"native": small, "official": {}, "coco": {}},
                     "960": {"native": large, "official": off, "coco": raw["coco"]},
                     "all_pred": raw["all_pred"], "tiny_pred": raw["tiny_pred"],
                     "fppi": fppi.get((seed, key), {}) if group.startswith("P2") else {},
                     "froc": raw["froc"]}
        if group.startswith("P2"):
            model = dict(model, froc=validation["froc"][run])
        return model

    frozen = [(w["group"], w["method"], w["run"]) for w in plan["weights"]]
    sweep = [("Sweep_s0", key, f"stage4_p0_{key}_s0") for key in ("Tiny4", "Tiny16", "Tiny8_tau8")]
    bins, sizes = plan["coco"]["bins"], plan["froc"]["bins"]
    for split, inventory in (("Val", frozen + sweep), ("Test-dev", frozen)):
        ap, calibration, froc, fixed = [], [], [], []
        size_ap = {label: [] for label in plan["coco"]["order"]}
        for group, name, run in inventory:
            model = (val_model(group, name, run) if split == "Val" else
                     e["s5_test"]["models"][group][name])
            for z in plan["scales"]:
                item = model[str(z)]
                native, off = item["native"], item["official"]
                if z == plan["froc"]["scale"] and group.startswith("P2"):
                    key = "val" if split == "Val" else "testdev"
                    ref = m["tables"]["T2"][name][key][group[-2:]]
                    if (native["map50"], off["AP"], off["macro10_AP"], model["all_pred"]["ece"],
                        model["tiny_pred"]["ece"]) != tuple(ref[x] for x in
                                                          ("ap50", "official", "macro10", "ece", "tiny_ece")):
                        raise ValueError(f"AP or ECE mismatch for {group}/{name}/{split}")
                ap.append([group, name, z, native.get("map50"), off.get("AP50"),
                           off.get("AP"), off.get("macro10_AP")])
                for j, store in enumerate(size_ap.values()):
                    store.append([group, name, z, *(item["coco"][b][j] if b in item["coco"] else None
                                                    for b in bins)])
            for source, budgets, store in (("froc", plan["froc"]["factors"], froc),
                                           ("fppi", plan["froc"]["descriptive_fppi"], fixed)):
                for budget in budgets:
                    row = model[source].get(str(budget), {})
                    recalls = row.get("recalls", {})
                    if source == "fppi" and split == "Val" and run in validation["tiny_fppi"]:
                        if recalls["≤4"] != validation["tiny_fppi"][run][str(budget)]:
                            raise ValueError(f"FPPI mismatch for {run} at {budget}")
                    store.append([group, name, num(budget, 2 if source == "froc" else 0),
                                  num(row.get("thr", row.get("threshold")), 7), num(row.get("fp"), 0),
                                  *(recalls.get(b) for b in sizes)])
            all_pred, tiny = model["all_pred"], model["tiny_pred"]
            calibration.append([group, name, all_pred["n"], num(all_pred["ece"], 6),
                                tiny["n"], num(tiny["ece"], 6)])
        table("H", f"{split} native AP50 and official AP (%)",
              "Group|Method|Input|Native AP50|IGR AP50|IGR AP|Macro10", ap,
              "IGR columns use the local evalClass reproduction. Macro10 averages the category APs equally.")
        for metric, store in size_ap.items():
            table("H", f"{split} COCO {metric} by reference short side (%)",
                  "Group|Method|Input|" + "|".join(bins), store,
                  "COCOeval uses the reference short side in pixels for range filtering. "
                  "The cumulative and disjoint ranges overlap by design.")
        for title, unit, store, note in (
                ("FROC operating points", "×", froc,
                 "The multiplier applies to the FP anchor of A in the same split, architecture and seed."
                 + (" Validation sweeps use the P2 s0 anchor." if split == "Val" else "")),
                ("fixed FPPI operating points", "FP/img", fixed,
                 "These descriptive budgets cap false positives per image averaged over the split.")):
            table("H", f"{split} {title} at input 960",
                  f"Group|Method|{unit}|Score|FP|" + "|".join(sizes), store,
                  note + " FP is the actual total. The remaining columns give recall (%) by GT size. "
                  "A tied score group is never split.")
        table("H", f"{split} false-positive-inclusive calibration at input 960",
              "Group|Method|All n|All ECE|Tiny n|Tiny ECE", calibration,
              "ECE is on the unit scale. Nine bins of width 0.1 include scores from 0.1 through 1. "
              "Tiny predictions have reference short side ≤4 px. Calibration is descriptive.")
    record("H", "Validation combines s4_wave/models, s4_gate/evaluation, s4_val/froc and tiny_fppi "
           "with s3_diag0/1, s3_all0/1, s4_nop2 and the All8 s1 official replay. "
           "threshold and thr both denote the score cutoff. No missing size or budget is interpolated.")
    record("H", "Val B lacks native AP50 at 640. Older runs lack some 640 COCO and official results. "
           "No-P2 val lacks (8,24] COCO AP at 960, official scores and FPPI. All8 s1 lacks val FPPI.")


DISCLOSURE = (
    "The primary comparison is Tiny8 minus C at the reference FP budget for objects of at most 4 px. "
    "Both P2 seeds must have strictly positive lower limits. A nonpositive estimate breaks directional "
    "replication. A negative upper limit supports the opposite direction. Other cases remain unresolved.",
    "Separate checks cover AP640 and all six tiny-object budgets against Full960, the four lower budgets "
    "for tiny objects against Select and the two higher budgets for objects above 24 px against Select. "
    "Every lower limit in a group must be positive. No subrange replaces the complete group. "
    "The check without P2 covers s0 only.",
    "All controls, including All8, negative differences, zero-spanning intervals and missing values "
    "are retained. A zero-spanning interval establishes neither equivalence nor non-inferiority. "
    "Intervals cover image sampling within a seed, without multiplicity adjustment or training variance.",
    "Both seeds and all prespecified contrasts are reported. FPPI and calibration are descriptive. "
    "Test-dev results cannot guide checkpoint selection, tuning, threshold changes, removal of controls, "
    "further training or retesting. Technical failures retain their records and reasons without automatic retries.",
)


@dataclass
class Table:
    key: str
    title: str
    headers: list
    rows: list
    note: str


def collect_tables(m):
    sections = {letter: [] for letter in TITLES}

    def add(letter, title, headers, rows, note):
        key = f"{letter}.{len(sections[letter])+1}"
        headers = headers.split("|")
        data = [[cell(v) for v in row] for row in rows]
        if not data or any(len(row) != len(headers) for row in data):
            raise ValueError(f"Invalid table shape in {key}")
        if any(display(v) == "--" for row in data for v in row):
            note += " A dash (--) denotes an unavailable or inapplicable entry."
        sections[letter].append(Table(key, title, headers, data, note))

    for build in (appendix_ab, appendix_c, appendix_de, appendix_fg, appendix_h):
        build(m, add)
    return sections


ESCAPES = str.maketrans({
    **{c: "\\" + c for c in "%_&#{}$"},
    "\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "≤": r"\(\leq\)", "≥": r"\(\geq\)", ">": r"\(>\)", "<": r"\(<\)", "−": r"\(-\)",
    "×": r"\(\times\)", "Δ": r"\(\Delta\)", "τ": r"\(\tau\)", "–": "--",
})


def tex(text):
    return text.translate(ESCAPES)


def typeset(value):
    text = display(value)
    if isinstance(value, (Measure, tuple)):
        return re.sub(r"-(?=\d)", lambda _: r"\(-\)", text)
    if re.fullmatch("[a-f0-9]{64}", text):
        return r"\texttt{" + text + "}"
    return tex(text)


def render_table(t):
    columns = list(zip(*t.rows))
    alignment = "".join("r" if any(isinstance(v, (Measure, tuple)) for v in col) else "l"
                        for col in columns)
    width = sum(max(len(h), max(len(display(v)) for v in col))
                for h, col in zip(t.headers, columns))
    pt = 7 if width > 61 else 8 if width > 45 else 9
    label = r"\label{tab:supp-" + t.key + "}"
    spec = "{@{}" + alignment + "@{}}"
    head = [r"\toprule", " & ".join(map(tex, t.headers)) + r" \\", r"\midrule"]
    body = [" & ".join(map(typeset, r)) + r" \\" for r in t.rows]
    setup = [r"\begingroup", rf"\fontsize{{{pt}}}{{{pt+2}}}\selectfont",
             r"\setlength{\tabcolsep}{2.6pt}", r"\renewcommand{\arraystretch}{1.14}"]
    notes = r"\noindent\textit{Note.} " + tex(t.note) + r"\par"
    if len(body) > 14:
        lines = [*setup, r"\setlength{\LTcapwidth}{\linewidth}", r"\begin{longtable}"+spec,
                 r"\caption{" + tex(t.title) + "}" + label + r" \\", *head, r"\endfirsthead",
                 rf"\multicolumn{{{len(columns)}}}{{@{{}}l}}{{\textit{{Table \thetable\ continued}}}} \\",
                 *head, r"\endhead", r"\midrule", r"\endfoot", r"\bottomrule", r"\endlastfoot",
                 *body, r"\end{longtable}", r"\nopagebreak", notes, r"\endgroup"]
    else:
        # Keep short tables and notes together, in order with non-floating longtables.
        lines = [*setup, r"\par\medskip\noindent\begin{minipage}{\linewidth}",
                 r"\refstepcounter{table}" + label, r"\centering",
                 r"\textbf{Table \thetable.} " + tex(t.title) + r"\par\smallskip",
                 r"\begin{tabular}"+spec, *head, *body, r"\bottomrule", r"\end{tabular}",
                 r"\par\smallskip\raggedright", notes, r"\end{minipage}\par\medskip", r"\endgroup"]
    return "\n".join(lines)


def render_section(letter, tables):
    lines = [r"\clearpage", r"\section{" + tex(TITLES[letter]) + "}",
             r"\label{app:" + letter + "}", r"\begingroup",
             r"\setcounter{table}{0}", rf"\renewcommand{{\thetable}}{{{letter}.\arabic{{table}}}}",
             rf"\ifdefined\theHtable\renewcommand{{\theHtable}}{{supp.{letter}.\arabic{{table}}}}\fi"]
    if letter == "G":
        lines.extend([r"\subsection*{Frozen decision rules}", *[tex(x) + r"\par" for x in DISCLOSURE]])
    lines.extend(render_table(t) for t in tables)
    return "\n\n".join(lines) + "\n\n" + r"\endgroup" + "\n"


def check_structure(text, tables):
    if not text.isascii() or re.search(r"(?<!\\)[%_#]|\b(?:nan|inf)\b", text, re.I):
        raise ValueError(f"Unescaped or invalid content in {tables[0].key}")
    # Only data rows and the first and repeated headers may contain alignment tabs.
    expected = [len(t.headers)-1 for t in tables for _ in range(len(t.rows)+1+(len(t.rows) > 14))]
    actual = [len(tabs) for line in text.splitlines() if (tabs := re.findall(r"(?<!\\)&", line))]
    if actual != expected:
        raise ValueError(f"Misplaced alignment tab or unescaped ampersand in {tables[0].key}")
    stack = []
    for token in re.findall(r"\\(?:begin|end)\{\w+\}|\\(?:begin|end)group|(?<!\\)[{}]|\\[()]", text):
        if token in ("{", r"\(") or token.startswith(r"\begin"):
            stack.append({"{": "}", r"\(": r"\)"}.get(token, token.replace("begin", "end")))
        elif not stack or stack.pop() != token:
            raise ValueError(f"Unbalanced TeX near {token}")
    long = sum(len(t.rows) > 14 for t in tables)
    short = len(tables)-long
    counts = {"begin{tabular}": short, "begin{longtable}": long, "endfirsthead": long,
              "endhead": long, "endfoot": long, "endlastfoot": long,
              "toprule": short+2*long, "midrule": short+3*long, "bottomrule": len(tables)}
    if stack or any(text.count("\\"+k) != n for k, n in counts.items()):
        raise ValueError("Table, header or booktabs count mismatch")
    return dict(tabular=short, longtable=long, balanced=True, booktabs=True, repeated_headers=True,
                special_characters_escaped=True, alignment_rows_checked=len(actual))


def lookup(m, pointer):
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        m = m[int(key)] if isinstance(m, list) else m[key]
    return m


def verify_section(text, tables, m, origins):
    """Read back every body row and compare numbers with the original JSON pointers."""
    structure = check_structure(text, tables)
    blocks = re.findall(r"\\begin\{(tabular|longtable)\}.*?\n(.*?)\\end\{\1\}", text, re.S)
    audits = {}
    for t, (env, block) in zip(tables, blocks, strict=True):
        head = "\\toprule\n" + " & ".join(map(tex, t.headers)) + " \\\\\n\\midrule"
        if block.count(head) != (2 if env == "longtable" else 1):
            raise ValueError(f"Incorrect column headers in {t.key}")
        if env == "longtable" and not all(head+"\n\\"+end in block for end in ("endfirsthead", "endhead")):
            raise ValueError(f"Incorrect continuation header in {t.key}")
        body = (block.split("\\endlastfoot\n")[1] if env == "longtable" else
                block.split("\\midrule\n")[1].split("\\bottomrule")[0])
        checked, absent, maximum = [], [], Decimal(0)
        for i, (line, row) in enumerate(zip(body.splitlines(), t.rows, strict=True), 1):
            if not line.endswith(r" \\"):
                raise ValueError(f"Invalid row terminator at {t.key}/{i}")
            fields = line[:-3].split(" & ")
            for j, (actual, expected) in enumerate(zip(fields, row, strict=True), 1):
                pos = f"{i}.{j}"
                if actual != typeset(expected):
                    raise ValueError(f"Cell mismatch at {t.key}/{pos}")
                if actual == "--":
                    absent.append([i, j])
                    continue
                if not isinstance(expected, (Measure, tuple)):
                    continue
                values = expected if isinstance(expected, tuple) else (expected,)
                tokens = actual.replace(r"\(-\)", "-").strip("[]").split(", ")
                for value, token in zip(values, tokens, strict=True):
                    if value is None:
                        absent.append([i, j])
                        continue
                    if value.operands:
                        a, b = (origins[id(x)] for x in value.operands)
                        path = a + " minus " + b
                        original = lookup(m, a) - lookup(m, b)
                    elif value.formula:
                        path = value.formula
                        original = value.value  # Counts are independently verified in verify_claims.
                    else:
                        path = origins[id(value.value)]
                        original = lookup(m, path)
                    error = abs(Decimal(token) - Decimal(original))
                    limit = Decimal(1).scaleb(-value.places)/2 if value.places else Decimal(0)
                    if error > limit:
                        raise ValueError(f"Numeric read-back error at {t.key}/{pos} from {path}")
                    maximum = max(maximum, error)
                    checked.append([pos, path, token, str(error)])
        audits[t.key] = dict(title=t.title, headers=t.headers, rows=len(t.rows),
                             cells=len(t.rows)*len(t.headers), missing=absent,
                             max_abs_error=str(maximum), numeric_fields=len(checked), readback=checked)
    return dict(structure=structure, tables=audits, rows=sum(len(t.rows) for t in tables),
                missing=sum(len(x["missing"]) for x in audits.values()),
                fields=sum(x["numeric_fields"] for x in audits.values()))


def verify_claims(m, sections):
    for method, total, count, percent in sections["B"][5].rows:
        picks = m["evidence"]["s3_all_sim"]["chosen_idx"][method]
        n = sum(i == 0 for i in picks)
        if total.value != len(picks) or count.value != n or percent.value != Decimal(100*n)/len(picks):
            raise ValueError(f"Default-window share mismatch for {method}")
    exports = sections["F"][1].rows
    if (sections["F"][2].rows[1][1].value != len(exports)
            or sections["F"][6].rows[2][1].value != sum(r[3].value for r in exports)):
        raise ValueError("Unexpected number of export checks")
    clusters = m["evidence"]["s4_cluster"]["subsets"]
    for key, subset in m["tables"]["T4"]["sds_s0"]["subsets"].items():
        r = clusters[key]["comparisons"]["Tiny8-C"]["AP960"]
        t4 = subset["ci"]["Tiny8-C"]["AP960"]
        if any(r.get(field) != t4.get(field) for field in ("cluster95", "valid", "image95", "delta_pp")):
            raise ValueError(f"Cluster comparison mismatch for {key}")
    test = m["evidence"]["s5_test"]["ci95"]
    groups = {}
    for name, result in m["tables"]["T3"].items():
        intervals = []
        for seed, endpoints in result["rows"].items():
            pair = test["P2_"+seed][result["contrast"]]
            for key, row in endpoints.items():
                if any(row[field] != pair[key][field] for field in ("delta_pp", "low", "high")):
                    raise ValueError(f"Main table and appendix conflict at {name}/{seed}/{key}")
                intervals.append(row)
        positive = sum(r["low"] > 0 for r in intervals)
        if (positive, len(intervals), positive == len(intervals)) != (
                result["positive"], result["total"], result["confirmed"]):
            raise ValueError(f"Unrounded group decision mismatch for {name}")
        groups[name] = dict(contrast=result["contrast"], positive=positive, total=len(intervals),
                            confirmed=result["confirmed"])
    blind = {}
    for t in sections["G"]:
        group = t.rows[0][0]
        grid = test[group]
        by_endpoint = {(a, key): r for a, data in grid.items() for key, r in data.items()}
        seen = set()
        for _, contrast, endpoint, delta, low, high, zero in t.rows:
            key = contrast.replace(" − ", "-"), endpoint.replace("× ", "x ")
            r = by_endpoint[key]
            if ((delta.value, low.value, high.value) != (r["delta_pp"], r["low"], r["high"])
                    or (zero == "Yes") != (r["low"] <= 0 <= r["high"])):
                raise ValueError(f"CI mismatch in {group}/{key}")
            seen.add(key)
        if seen != by_endpoint.keys() or len(seen) != len(t.rows):
            raise ValueError(f"Duplicate or missing blind endpoint in {group}")
        blind[group] = dict(contrasts=len(grid), rows=len(seen),
                            includes_zero=sum(row[-1] == "Yes" for row in t.rows))
    flips = sections["C"][4].rows
    seed_flips = {seed: sum(row[j] in ("+/−", "−/+") for row in flips)
                  for j, seed in enumerate(("s0", "s1"), 2)}
    all8 = [r for r in sections["C"][7].rows if r[0] == "Tiny8−All8"]
    for _, label, delta, bounds, other_delta, other_bounds in all8:
        missing = label.startswith(("0.75×", "1.25×"))
        if ((delta is None) != missing or (bounds is None) != missing
                or other_delta is None or other_bounds is None):
            raise ValueError(f"All8 validation coverage differs at {label}")
    if len(all8) != len(m["evidence"]["s5_plan"]["froc"]["bins"])*len(m["evidence"]["s5_plan"]["froc"]["factors"]):
        raise ValueError("Incomplete All8 validation grid")
    return dict(blind_groups=blind, blind_pairs=sum(b["contrasts"] for b in blind.values()),
                blind_intervals=sum(b["rows"] for b in blind.values()),
                preregistered=groups, direction_checks=len(flips), seed_sign_reversals=seed_flips,
                mean_sign_reversals=sum(row[-1] == "Yes" for row in flips))
