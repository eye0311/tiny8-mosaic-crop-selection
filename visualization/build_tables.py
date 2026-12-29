"""Render T1 to T4 and verify every displayed number."""
import json
import re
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


def main_tables():
    files, audit = mt.build()
    files = {k: v for k, v in files.items() if k.endswith(".tex")}
    for name, raw in files.items():
        text = raw.decode("ascii")
        if name.startswith("T1"):
            text = (text.replace("Stage 1 recorded", "The preliminary benchmark recorded")
                    .replace("Stage 1 measurement", "preliminary benchmark")
                    .replace("Wave 2 probe independently", "independent hardware probe")
                    .replace("Revision r1 projected raw GT only for verification",
                             "The verification-only check projected raw GT"))
            text = text.replace("Exports used", ap.tex(FP_NOTE) + " The threshold-selection rule was fixed in advance. "
                                "Operating thresholds were determined separately within each split. "
                                "Exports used")
        elif name.startswith("T2"):
            text = "".join(line + "\\addlinespace[2.5pt]\n"
                           if r"& \shortstack{" in line and not line.startswith("MultiScale &")
                           else line for line in text.splitlines(keepends=True))
            require(text.count("addlinespace") == 18, name)
        elif name.startswith("T4"):
            text = text.replace("Four-class AP excludes", LIFE +
                                r" Table E.11 reports video-cluster intervals for 1\(\times\) R\(\leq\)4. "
                                "Four-class AP excludes")
        files[name] = text.encode("ascii")
        require([r for r in text.splitlines() if " & " in r] ==
                [r for r in raw.decode().splitlines() if " & " in r], name)
        require(not re.search(r"Stage 1|Wave 2|Revision r1", text), name)
    evidence = mt.Evidence(mt.load_frozen())
    for make in (mt.protocol, mt.main_visdrone, mt.preregistered, mt.boundaries):
        tab = make(evidence)
        mt.render(tab, evidence)
        audit["latex"][tab.filename] = mt.check_tex(files[tab.filename].decode(), tab)
    test = mt.load_frozen()["tables"]["T1"]["testdev"]
    rates = [test["anchors"][k]/test["images"] for k in ("P2_s0", "P2_s1")]
    require(round(sum(rates)/2, 1) == 16.0, "P2 FP/image")
    audit.update(generator_sha256=SCRIPT, parent_generator_sha256=audit["generator_sha256"],
                 sha256={k: mt.sha(v) for k, v in files.items()}, identical_body_rows=True,
                 t2_gaps=18, fppi_by_seed=rates)
    files["tables_audit.json"] = encode(audit)
    return files, audit["rounding"]["checked"]


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    files, count = main_tables()
    require(count == 712, "Unexpected table coverage")
    publish(args.out, files)
    print(f"T1-T4: {count} fields checked")
