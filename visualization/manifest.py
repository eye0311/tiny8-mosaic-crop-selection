"""Pinned public evidence and output handling for the independent renderers."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "evidence" / "FROZEN_EVIDENCE_MANIFEST.json"
EXPECTED = "1aa0ddad8191b9024025d206024916aa49f9ed31a0cbfb1d1b451a797905a903"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def load(**options):
    raw = SOURCE.read_bytes()
    if digest(raw) != EXPECTED:
        raise ValueError("Public manifest hash mismatch")
    m = json.loads(raw, parse_constant=reject_constant, **options)
    if m["checks"]["discrepancies"] or m["checks"]["nonfinite"] or len(m["sources"]) != 34:
        raise ValueError("Unresolved or incomplete evidence")
    return m


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--out", type=Path, default=Path("outputs"))
    return cli


def publish(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Choose an empty output folder: {path}")
    for name, data in files.items():
        path = folder / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
