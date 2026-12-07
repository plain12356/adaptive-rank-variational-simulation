"""Render Figures 1-6 and Supplementary Figure 1 from the benchmark records."""
import sys
from matplotlib import rc_context
from make_prr_figures import mf, fig_scaling_main
from make_fig_shots import main as shot_figure

PLOTS = {"1": mf.fig_identities, "2": mf.fig_pulse, "3": fig_scaling_main, "4": mf.fig_splitting,
         "5": mf.fig_certificate, "6": shot_figure, "S1": mf.fig_quench_pareto}
if __name__ == "__main__":
    for number in (sys.argv[1:] or PLOTS.keys()):
        # Figure 6 uses manual margins. Keep them local to that figure.
        with rc_context():
            PLOTS[number]()
