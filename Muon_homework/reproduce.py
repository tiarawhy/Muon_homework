"""Regenerate all paper figures and data tables from bundled logs, without training."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    for script, *options in [
        ("paper_figures.py",),
        ("theory_experiments.py", "--plot-only"),
        ("lm_analysis.py",),
        ("widths.py", "--plot-only"),
    ]:
        print("Rebuilding", script, *options, flush=True)
        subprocess.run([sys.executable, str(ROOT / "code" / script), *options], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
