"""Render the published main and supplementary figures that have all their inputs."""
import sys
from matplotlib import rc_context
from common import load
from make_prr_figures import mf, NAMES, fig_scaling_main
from make_fig_shots import main as shot_figure

PLOTS = {"1": mf.fig_identities, "2": mf.fig_pulse, "3": fig_scaling_main, "4": mf.fig_splitting,
         "5": mf.fig_certificate, "6": shot_figure, "S1": mf.fig_quench_pareto}
if __name__ == "__main__":
    for number in (sys.argv[1:] or PLOTS.keys()):
        if number == "6" and "method" in load("shot_alloc_timeavg_n6.pkl"):
            NAMES["fig7_shots"] = "Figure_6_independent_checkpoint_estimates"
        # Figure 6 uses manual margins. Keep them local to that figure.
        with rc_context():
            PLOTS[number]()
