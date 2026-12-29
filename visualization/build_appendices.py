"""Render the 74 supplementary tables with published display names."""
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

if __package__:
    from . import _main as mt, _supplement as ap
    from .manifest import parser, publish
else:
    import _main as mt
    import _supplement as ap
    from manifest import parser, publish

LE, TIMES, TAU = "\u2264", "\u00d7", "\u03c4"
SCALE = f"1.00{TIMES} {LE}4"
FP_NOTE = (f"For P2 on test-dev, 1{TIMES} is approximately 16.0 FP/image and 0.50{TIMES} approximately "
           "8.0 FP/image. These are global ceilings, not per-image limits.")
LIFE = "Life (life-saving appliances) occurs in only 3 validation videos."
SCRIPT = mt.sha(Path(__file__).read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(report):
    return (json.dumps(report, ensure_ascii=True, allow_nan=False, indent=1) + "\n").encode("ascii")


def historical(t, e):
    for i in range(3, 8):
        tab = t[f"A.{i}"]
        tab.title = tab.title.replace("Stage 0", "Historical").replace("Stage 1", "Preliminary")
    a = t["A.1"]
    a.title, a.headers[1] = "Scope of historical comparisons", "Evidence"
    for row in a.rows:
        row[1] = {"PASS": "Verified in available records", "WARN": "Limited provenance"}[row[1]]
    a = t["A.2"]
    a.title, a.headers[1] = "Agreement of stored training histories", "Finding"
    a.rows[0][1] = "Consistent"
    a.note = "Agreement between stored histories does not establish identical initialization."
    t["A.4"].note = (
        "P2 uses the original run and DetailFusion the repaired run. Apply the following categories in order "
        "to post-NMS predictions (score \u22650.001, maximum 300). Hit is a one-to-one same-class match at "
        "IoU \u22650.50 and score \u22650.25. Taken means another GT claimed a qualifying detection. Low means "
        "all same-class candidates at IoU \u22650.50 score below 0.25. Class means only other classes reach "
        "IoU 0.50. Loc. means the best IoU lies in [0.10, 0.50). None means no retained box reaches IoU 0.10.")
    t["A.5"].note = ("AP and recall are percentages. Preliminary 640 (e01) and 960 (e16) indicate loading "
                     "resolution. Training entry points and initialization procedures differed. These runs are "
                     "distinct from the controlled A and C runs. Each seed uses the full-frame e01 FP anchor "
                     "at input 960. Tiled inference uses two overlapping views.")
    a = t["A.6"]
    a.headers[-1] = "Interaction CI"
    a.headers.insert(3, "Full CI")
    for i, row in enumerate(a.rows):
        block = e["s1_factorial"]["bootstrap"][row[0]]
        metric = ("le4", "b4_8", "le8", "b8_24", "gt24", "all", "AP")[i % 7]
        rec = block["ap_delta_full"] if metric == "AP" else block["rec_delta_full"][metric]
        require(abs(row[2].value - rec["point"]) < Decimal("1e-8"), "A.6 contrast")
        row.insert(3, ap.ci(rec["ci95"]))
    a.note += " Full CI and Interaction CI are pointwise 95% intervals for the respective contrasts."
    t["B.4"].note = (
        "Ref4 counts surviving reference-tiny exposures and In4 counts boxes tiny at input. Boxes/img covers "
        "all sizes. M1 selects the stitching offset, M2 the post-stitch translation, and M3 selects both in "
        "sequence (4 + 4 for budget 8). M2 changes one stage and costs less CPU selection time than M3. "
        "Timing excludes image warping. The K = 4 screen has a separate random stream from the nested prefixes "
        "in B.9. In paired replay, Tiny8 and All8 share candidate pools. Rand8 uses the same distribution "
        "with a separate random sequence.")
    t["B.5"].headers[1] = "Mosaic samples"
    for row in t["B.7"].rows:
        if row[1] == "min_ref4":
            row[1] = "Minimize Ref4"
        require(row[-1] == "Fail", "B.7 result")
        row[-1] = "Not met"
    t["B.8"].rows[0][-1] = "Not met"
    b = t["B.9"]
    require(b.rows[0][0].value == 1 and all(x.value == 0 for x in b.rows[0][-3:]), "K=1")
    b.rows[0][-1] = None
    b.note += " For K = 1, both residual and standard error vanish. MC z is undefined (0/0), shown as --."


def sensitivity(t, sections, e):
    for k, count in (("C.7", 16), ("C.8", 10)):
        tab = t[k]
        old = len(tab.rows)
        tab.rows = [r for r in tab.rows if any(x is not None for x in r[2:])]
        require(old - len(tab.rows) == count, k)
    t["C.7"].note += (" Rows lacking both seeds are omitted in C.7 and C.8. The paired archive has no "
                      "AP50 at 640 for the omitted pairs and no AP640 for Tiny8 versus Rand8. "
                      f"All8 versus Full960 has no 0.75{TIMES} or 1.25{TIMES} recall intervals.")
    for r in t["C.9"].rows:
        r[0] = {"select_low_mid": "Select, low to mid", "select_high_large": "Select, high"}.get(r[0], r[0])
    rows = []
    for model in ("Tiny4", "Tiny16", "Tiny8_tau8"):
        pair = e["s4_wave"]["ci"][f"stage4_p0_{model}_s0 minus stage3_M2_Tiny8_s0"]
        opposite = e["s4_val"]["contrasts"]["Tiny8 - "+model]["s0"]
        row = [model.replace("_tau8", f" ({TAU}=8)")]
        for key in ("AP960", f"2.00x {LE}4"):
            v, rev = pair[key], opposite[key]
            for x, y in (("delta_pp", "delta_pp"), ("low", "high"), ("high", "low")):
                require(abs(v[x]+rev[y]) < Decimal("1e-10"), model + key)
            row.extend([ap.num(v["delta_pp"]), ap.ci([v["low"], v["high"]])])
        rows.append(row)
    sections["C"].append(ap.Table(
        "C.10", f"Candidate budget K and threshold {TAU} on validation, s0 (pp)",
        ["Variant", "AP960", "95% CI", f"2{TIMES} R{LE}4", "95% CI"], rows,
        f"Each row is the variant minus Tiny8 (K = 8, {TAU} = 4 px), reversing the direction in C.9. "
        f"Tiny4 and Tiny16 retain {TAU} = 4 px. Intervals use 1000 paired image bootstrap draws."))
    for k in ("D.1", "D.2"):
        t[k].note = t[k].note.split("All8 s1")[0] + (
            "All8 s1 was outside the historical seven-method paired best.pt export set. "
            + ("Only last.pt is tabulated for this run." if k == "D.1" else
               "Its curve was not tabulated in the historical summary.") +
            " Dashes indicate unavailable entries in these comparisons.")
    t["D.4"].note += " These descriptive ratios do not establish equivalence or non-inferiority."
    t["D.8"].title = "Memory probe over short training windows"
    t["D.9"].title = "Assignment probe for task-aligned coverage, s0"
    t["D.10"].title = "Assignment probe for tiny positives by detection head, s0"


def transfer_and_protocol(t, e):
    groups = e["s4_cluster"]["subsets"]
    require(all(v["distribution"]["life_saving_appliances"]["videos"] == 3 for v in groups.values()), "Life")
    t["E.8"].note += " " + LIFE
    tab = t["E.11"]
    tab.title = "SeaDronesSee paired AP and tiny-recall differences, s0 (pp)"
    tab.headers = ["Subset", "Pair", "Metric", "Delta", "Video CI", "Valid", "Present CI", "Image CI"]
    # Reuse the AP image intervals from E.10. No change to its numbering or original columns.
    ids = {"Full": "val", "Video": "video_val", ">5 s": "video_gt5s", ">15 s": "video_gt15s"}
    for row in tab.rows:
        name, pair, metric = row[:3]
        key = {"B-A": "geom", "C-B": "detail"}.get(pair, pair)
        row.append(ap.ci(groups[ids[name]]["comparisons"][key][metric].get("image95")))
    for key in ("E.11", "E.12"):
        for row in t[key].rows:
            row[2] = row[2].replace("AP50_960", "AP50@960")
        t[key].note = t[key].note.replace("AP50_960", "AP50@960")
    for label, subset in ids.items():
        rec = groups[subset]["comparisons"]["Tiny8-C"][SCALE]
        if label != "Full":
            require(rec["valid"] == 1000, label)
        tab.rows.append([label, "Tiny8-C", f"1{TIMES} R{LE}4", ap.num(rec["delta_pp"]),
                         ap.ci(rec.get("cluster95")), ap.cell(rec.get("valid")), None, ap.ci(rec["image95"])])
    tab.note = ("Pointwise 95% intervals resample images or entire videos. Full validation includes still "
                "images and has no video interval. For five-class AP, Video CI uses draws containing all classes "
                "(962, 972 and 970 valid draws in subset order). Present CI uses classes present in each of "
                f"1000 draws. At 1{TIMES} R{LE}4, all 1000 draws are valid per video subset. Dashes denote "
                "unavailable or inapplicable intervals. " + LIFE)
    t["F.1"].note = ("The manifest and weight checksums were verified before a single-use execution lock "
                     "was acquired. The lock prevented a second evaluation or automatic retry.")
    inventory = {(r["group"], r["run"]): r["method"] for r in e["s5_plan"]["weights"]}
    t["F.2"].title = "Test-dev export inventory by method and input size"
    t["F.2"].headers[1] = "Method"
    for row in t["F.2"].rows:
        row[1] = inventory[row[0], row[1]]
    t["F.3"].rows.extend([["Training loader seed stride", "1000003"],
                          ["P2 Detect input layers", "[25, 16, 19, 22]"]])
    t["F.3"].note += (" For paired training, the loader generator seed was 6148914691236517205 "
                      "+ seed times 1000003 + rank. P2 layer indices are zero-based.")
    t["F.7"].note = ("The initial GT check stopped after export. A verification-only correction projected "
                     "raw GT to (clip(x times rw/rh, 0, W), clip(y, 0, H)) for coordinate comparison. "
                     "Scoring used raw GT and unmodified predictions. Inference was not repeated and the "
                     "threshold-selection procedure was unchanged.")
    t["F.8"].rows[-1][0] = "GT check correction"


def appendices():
    m, origins = ap.load_source()
    e = m["evidence"]
    sections = ap.collect_tables(m)
    t = {tab.key: tab for group in sections.values() for tab in group}
    historical(t, e)
    sensitivity(t, sections, e)
    transfer_and_protocol(t, e)
    claims = ap.verify_claims(m, sections)
    intros = {
        "G": "Comparison guide. G.1 and G.2 report P2 s0 and s1. Within each, blocks 1--3 compare loading "
             "paths, 4--7 compare Tiny8 with A, C, Rand8 and All8, 8--11 compare Tiny8 with Full960, Select, "
             "Kim and MultiScale, and 12--13 compare All8 and Select with C. G.3 covers s0 without P2. "
             "Each block contains four AP and thirty recall contrasts.",
        "H": "Coverage. Dashes in H.1--H.6 reflect historical validation exports or incomplete evaluation grids. "
             "H.7--H.12 have no missing test-dev cells. " + FP_NOTE}
    files, audits = {}, {}
    for entry in m["appendices"]:
        letter = entry[0]
        tabs = sections[letter]
        text = ap.render_section(letter, tabs)
        if letter in intros:
            text = text.replace(r"\label{app:" + letter + "}", r"\label{app:" + letter +
                                "}\n\\noindent " + ap.tex(intros[letter]) + "\\par", 1)
        require(not re.search(r"WARN|GATE\\_FAIL|Stage [01]|Protocol [AB]|Revision r1", text), entry)
        audits[letter] = ap.verify_section(text, tabs, m, origins)
        files["App_" + entry + ".tex"] = text.encode("ascii")
    require(not any(v["missing"] for k, v in audits["H"]["tables"].items() if int(k[2:]) >= 7), "H coverage")
    def ledger(sections):
        return Counter((k, path, token) for group in sections.values() for k, tab in group["tables"].items()
                       for _, path, token, _ in tab["readback"])
    current = ledger(audits)
    all_tables = [v for group in audits.values() for v in group["tables"].values()]
    totals = dict(tables=len(all_tables), rows=sum(x["rows"] for x in all_tables),
                  cells=sum(x["cells"] for x in all_tables), missing=sum(len(x["missing"]) for x in all_tables),
                  numeric_fields=current.total(), max_abs_error=str(max(Decimal(x["max_abs_error"]) for x in all_tables)),
                  outside_tolerance=0)
    require(totals["tables"] == 74 and totals["numeric_fields"] == 17575, "Appendix coverage")
    for name, data in files.items():
        text = data.decode("ascii")
        for old, new in [
            ("640 (e01) and 960 (e16)", "640 and 960"),
            (r"e01\_960", "640 full"), (r"e16\_960", "960 full"),
            (r"e01\_tile", "640 tiled"), (r"e16\_tile", "960 tiled"),
            (r"e01\_640", "640 load"), (r"e16\_default", "960 default"),
            (r"Tiny8\_tau8", r"Tiny8 (\(\tau\)=8)"),
            (r"nop2\_s0", "No P2 s0"), (r"Sweep\_s0", "Sweep s0"),
            (r"P2\_s0", "P2 s0"), (r"P2\_s1", "P2 s1"),
        ]:
            text = text.replace(old, new)
        text = re.sub(r"\be01\b", "640", text)
        text = re.sub(r"\be16\b", "960", text)
        data = text.encode("ascii")
        files[name] = data
    report = dict(manifest_sha256=mt.EXPECTED, generator_sha256=SCRIPT,
                  reproduction_fields={"F.3": {"loader_stride": 1000003, "p2_detect": [25, 16, 19, 22]}},
                  legacy_exception={"B.9/1.8": "MC z at K=1 is undefined. The archived zero sentinel is a dash."},
                  parent_generator_sha256=mt.sha(Path(ap.__file__).read_bytes()), totals=totals,
                  checks=claims, appendix_index=list(m["appendices"]), appendices=audits,
                  rounding="Decimal half up; intervals count both endpoints. Coordinates are one based.",
                  sha256={name: mt.sha(v) for name, v in files.items()})
    files["appendices_audit.json"] = encode(report)
    return files, totals


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    files, totals = appendices()
    publish(args.out, files)
    print(totals)
