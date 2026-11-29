"""Render the manuscript and supplementary plots from the archived numerical data."""
from pathlib import Path
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parent
    for script in ("make_prr_figures.py", "make_fig_shots.py"):
        subprocess.run([sys.executable, str(project / "experiments" / script)],
                       cwd=project, check=True)
    print(f"Figures written to {project / 'figures' / 'prr'}")


if __name__ == "__main__":
    main()
