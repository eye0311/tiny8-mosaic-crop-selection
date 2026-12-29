"""Opaque inks for the full-width figure previews."""
from matplotlib.colors import to_rgba

TINY8 = "#1F5A8C"
C = "#2A7B67"
FULL960 = "#2B3642"
OTHER = "#7B8896"
LOSS = "#AD6549"
INK = "#1E2936"
MUTED = "#556575"
RULE = "#D0D8E0"
GRID = "#E6ECF0"
REST = "#DCE3EA"
HIGHLIGHT_ROW = "#EFF5FA"
WHITE = "#FFFFFF"
GOLD = "#E6BD51"  # Surviving reference-tiny training boxes, not predictions.
METHOD = {"Tiny8": TINY8, "Full960": FULL960, "C": C, "All8": OTHER, "Rand8": OTHER}


def verify(actual, expected, artist):
    if to_rgba(actual) != to_rgba(expected, 1) or artist.get_alpha() not in (None, 1):
        raise ValueError(f"Unexpected ink or opacity on {artist}: {actual} vs {expected}")


# The separate graphical abstract has its own archived colour assignments.
class Abstract:
    verify = staticmethod(verify)
    INK = "#1C2B39"
    MUTED = "#526475"
    RULE = "#CBD5DF"
    GRID = "#E2E8EE"
    TINY_BAND = "#EDF3F8"
    WHITE = "#FFFFFF"
    BASELINE = "#7B8896"
    METHOD = {
        "Tiny8": "#1F5A8C", "All8": "#8E4B73", "Rand8": "#B85A2A",
        "C": "#2A7B67", "Full960": "#2B3642", "A": "#7A4652", "B": "#6B5B8E",
        "Select": BASELINE, "MultiScale": BASELINE, "Kim": BASELINE,
    }
    MARK = {"Tiny8": "o", "All8": "s", "Rand8": "D", "C": "^", "Full960": "P",
            "A": "h", "B": "v", "Select": "X", "MultiScale": "<", "Kim": ">"}
    REFERENCE = "#475569"
    OTHER_HEADS = "#DCE4EC"
    PAIR_A, PAIR_B = "#2E6F7E", "#A86E2E"
    GT, TP, FP = "#E6B83A", "#2BB8A8", "#D1493B"
    BADGE = {"TP": "#1D5C57", "FN": "#3B4956", "FN + FP": "#7D322A"}
    DEFAULT_WINDOW = METHOD["Full960"]
    OBJECT = "#7A6356"
    LOSS = "#A34A3C"
    MOSAIC = ("#D5E3EA", "#B5CAD8", "#C8DADA", "#E3EBF1")
    PANEL = "#F4F7F9"
    CAVEAT = "#FAF3ED"
