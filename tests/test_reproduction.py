"""Regression checks against the published table bytes and selected outcomes."""
import hashlib
import json
import re
import unittest
from pathlib import Path

from visualization import build_tables, build_appendices

ROOT = Path(__file__).resolve().parents[1]
TABLE_HASHES = {
  "App_A_motivation.tex": "a2a0b962666382e84cfda9a237bfe14ffe29c42317bca9a5eadf0e25e7023892",
  "App_B_geometry.tex": "c18669efe98ff1253e9d67964dd2e177128bfcce7c1f8ba4aee5c0a66fcac547",
  "App_C_val_main.tex": "a5c9be160e52732c85cbbdad204e253a0820cfad9b7f140fd7d016565a8101f6",
  "App_D_sensitivity_cost.tex": "68d70a73c0cb6462ddc3933d27ef3998451e54da67069d11bd5e085bd150b074",
  "App_E_nop2_sds.tex": "a20a04f49c9613bb6c7a4cce07c43a3c112f92edc5fdf336b4b7db4181caddfb",
  "App_F_protocol.tex": "7a0d3fdb3c891f7f9aac5401c3f883927c6f54225feb13de51d9000306a5799a",
  "App_G_blind_all_986.tex": "fa4933bec2df9c93ca24fc908b335576685216399e6a915f32bad6e240beef22",
  "App_H_size_FROC_FPPI_ECE.tex": "3cde4d2efe946deadde5a67b57ad865b98f5e942268a3b004075818cad450e61",
  "T1_protocol_offsets.tex": "da3203a6e1aea747afa1180de1a85aef65f05245622786a5f205781783d1b568",
  "T2_main_visdrone.tex": "14353f5bed7f6459a4f73980e4f32e54b741870e6a0689e010f6b0937844da8d",
  "T3_preregistered_ci.tex": "3a79bf5aeb327bffc3f6a585a82760eaea2c21310776a13810b7c029788f595a",
  "T4_nop2_sds_boundaries.tex": "2eb66c9414ef71c07ffdede2900f01329d72d039d7d267eb89500a7ae06aedb2"
}


class ReproductionTests(unittest.TestCase):
    def test_tables(self):
        tables, count = build_tables.main_tables()
        supplements, totals = build_appendices.appendices()
        self.assertEqual((count, totals["tables"], totals["numeric_fields"]), (712, 74, 17575))
        generated = {name: hashlib.sha256(data).hexdigest()
                     for name, data in (tables | supplements).items() if name.endswith(".tex")}
        self.assertEqual(generated, TABLE_HASHES)

    def test_cases(self):
        cases = json.loads((ROOT / "evidence" / "qualitative_examples.json").read_bytes())
        f2 = cases["F2"]
        self.assertEqual((f2["sample_zero_based"], f2["windows"]), (5327, [0, 4, 2]))
        self.assertEqual([f2["counts_tiny"][k] for k in f2["windows"]], [0, 0, 27])
        for scene, expected in zip(cases["F7"]["scenes"], [(23, 7, 11), (14, 10, 6)], strict=True):
            t = scene["targets"]
            self.assertEqual((len(t), sum(b["C"] for b in t), sum(b["Tiny8"] for b in t)), expected)

    def test_public_tree(self):
        private = re.compile(
            r"(?i)(?:\b[a-z]:[\\/]|/(?:home|Users)/[^/\s]+/|"
            r"\b(?:agent|verdict)_id\b|\breviewer_\w+|\breview_(?:independence)\b|"
            r"\b(?:audit_(?:skill)|trace_(?:path))\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
            r"(?:gh[pousr]_|sk-)[A-Za-z0-9_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
        )
        for path in ROOT.rglob("*"):
            relative = path.relative_to(ROOT)
            if {".git", "__pycache__", ".pytest_cache", ".venv", "outputs"} & set(relative.parts):
                continue
            if path.is_file():
                self.assertIn(path.suffix.lower(), {"", ".py", ".md", ".txt", ".cff", ".json", ".yaml"})
                match = private.search(relative.as_posix() + "\n" + path.read_text("utf-8"))
                self.assertIsNone(match, f"Private data in {relative}")
