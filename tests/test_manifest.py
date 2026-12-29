"""Integrity of the public record, including the status of negative controls."""
import json
import unittest
from decimal import Decimal

from visualization import manifest


def leaves(x):
    if isinstance(x, dict):
        for item in x.values():
            yield from leaves(item)
    elif isinstance(x, list):
        for item in x:
            yield from leaves(item)
    elif isinstance(x, (int, Decimal)):
        yield x


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate key")
    return obj


class EvidenceTests(unittest.TestCase):
    def test_record(self):
        record = manifest.load(parse_float=Decimal, object_pairs_hook=unique)
        provenance = json.loads(manifest.SOURCE.with_name("PROVENANCE.json").read_bytes())
        self.assertEqual(provenance["public_sha256"], manifest.EXPECTED)
        self.assertNotEqual(provenance["private_sha256"], manifest.EXPECTED)
        self.assertEqual(record["sources"], provenance["sources"])
        self.assertEqual(sum(1 for _ in leaves(record)), 80861)
        self.assertEqual(record["checks"]["blind_intervals"], 986)
        self.assertEqual(record["evidence"]["s0_audit"]["verdict"], "WARN")

    def test_prespecified_contrasts(self):
        e = manifest.load()["evidence"]
        for seed, delta in enumerate([0.919, 0.857]):
            ci = e["s5_test"]["ci95"][f"P2_s{seed}"]
            primary = ci["Tiny8-C"]["1.00x ≤4"]
            self.assertAlmostEqual(primary["delta_pp"], delta, places=3)
            self.assertGreater(primary["low"], 0)
            density = ci["Tiny8-All8"]["1.00x ≤4"]
            self.assertLessEqual(density["low"], 0)
            self.assertGreaterEqual(density["high"], 0)
