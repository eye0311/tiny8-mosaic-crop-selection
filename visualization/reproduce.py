"""Build all data-free tables, appendices, figures and the graphical abstract."""
from pathlib import Path
import subprocess
import sys

if __package__:
    from .manifest import parser
else:
    from manifest import parser


if __name__ == "__main__":
    out = parser(__doc__).parse_args().out
    for name in ("tables", "appendices", "figures", "graphical_abstract"):
        script = Path(__file__).with_name(f"build_{name}.py")
        subprocess.run([sys.executable, "-B", *(["-S"] if sys.flags.no_site else []),
                        str(script), "--out", str(out)], check=True)
