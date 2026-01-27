import yaml
import os

f = open(os.path.join(".", "consts", "env_consts.yaml"))
config = yaml.safe_load(f)

# Indicates whether the code is being run on the cluster or locally
IS_CLUSTER = config["is_cluster"]


IS_PAPER = config["is_paper"]

import matplotlib as mpl

TEXT_SIZE = 8
PIX_ADD = 1.1

if IS_PAPER:
    FRAME_OFF = True
    # ---- GLOBAL STYLE (top of file) ----
    FAMILY = "Computer Modern Roman"   # or a fallback list below
    BASE_FONTSIZE = 24           # ticks, labels, titles, etc.
    LEGEND_FONTSIZE = 20         # legend text & title
    LABEL_FONTSIZE = 22
    TICK_FONTSIZE = 8
    TEXT_SIZE = 15
    PIX_ADD=0.5

    mpl.rcParams.update({
        # Fonts
        "font.family": FAMILY,                 # global family
        "font.size": BASE_FONTSIZE,            # default size everywhere
        "axes.titlesize": LABEL_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": LEGEND_FONTSIZE,
        "legend.title_fontsize": LEGEND_FONTSIZE,
        #"text.usetex": True,        # use LaTeX for all text
        #font.family": "serif",     # use serif fonts

        # (Optional) make math look like Times, too
        "mathtext.fontset": "stix",            # or "dejavuserif"
        # If Times New Roman isn’t installed, add fallbacks:

        # SVG output: keep text as text (not paths)
        # SVG output: keep text as text (not paths)
        #"svg.fonttype": "none",

        # Legend defaults (note: figure-level placement still needs fig.legend)
        "legend.frameon": True,
        "legend.loc": "upper center",
    })