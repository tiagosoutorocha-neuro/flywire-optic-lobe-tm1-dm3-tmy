"""Project-wide configuration: paths, analysis parameters, data sources and colours.

Every notebook imports from here, so a parameter changed in this file changes the whole pipeline.
Paths can be overridden with environment variables (useful for tests or a shared data drive):

    OL_DATA_DIR     folder with the raw FlyWire files          (default: <repo>/data)
    OL_RESULTS_DIR  folder for figures, tables and panels      (default: <repo>/results)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("OL_DATA_DIR", REPO_ROOT / "data"))
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = Path(os.environ.get("OL_RESULTS_DIR", REPO_ROOT / "results"))
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
PANEL_DIR = RESULTS_DIR / "panels"

for _p in (DATA_DIR, PROCESSED_DIR, FIG_DIR, TABLE_DIR, PANEL_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Data sources (FlyWire FAFB v783)
# -----------------------------------------------------------------------------
URL_BASE = os.environ.get("OL_URL_BASE", "https://storage.googleapis.com/flywire-data/codex/data/fafb/783")
ZENODO_CODEX = "https://zenodo.org/records/17030629/files"
ZENODO_SKELETONS = "https://zenodo.org/records/10877326/files"

# For each logical file: accepted file names, in order of preference.
FILES = {
    "types":       ["visual_neuron_types.csv.gz"],
    "columns":     ["column_assignment.csv.gz"],
    "neurons":     ["neurons.csv.gz"],
    "connections": ["connections_princeton_no_threshold.csv.gz", "connections_princeton.csv.gz"],
    "skeletons":   ["sk_lod1_783_healed_ds2.parquet", "sk_lod_783_healed_ds2.parquet"],
}
MIRRORS = {
    "visual_neuron_types.csv.gz": f"{ZENODO_CODEX}/visual_neuron_types.csv.gz?download=1",
    "neurons.csv.gz": f"{ZENODO_CODEX}/neurons.csv.gz?download=1",
    "sk_lod1_783_healed_ds2.parquet": f"{ZENODO_SKELETONS}/sk_lod1_783_healed_ds2.parquet?download=1",
}
SKELETON_MD5 = "a4c104776f33ec539ef859064c4de3df"   # sk_lod1_783_healed_ds2.parquet (5.4 GB)

# -----------------------------------------------------------------------------
# Circuit definition
# -----------------------------------------------------------------------------
HEMISPHERE = "right"                 # visual cell types in Codex are annotated on the right side
INPUT_TYPE = "Tm1"
TARGET_PREFIXES = ("Dm3", "TmY")
DM3, TMY = TARGET_PREFIXES

# Seung (2024): hexagonal-lattice axis along which each key type is elongated
KEY_TYPES = {"Dm3p": "p", "Dm3q": "q", "Dm3v": "v", "TmY4": "h", "TmY9q": "q", "TmY9q⊥": "q⊥"}
# Lattice axes in degrees (convention of OpticLobe.jl: e_q at 30°, e_p at 150°, e_p + e_q vertical)
HEX_AXES = {"h": 0, "q": 30, "p⊥": 60, "v": 90, "q⊥": 120, "p": 150}

# -----------------------------------------------------------------------------
# Analysis parameters
# -----------------------------------------------------------------------------
SEED = 42
MIN_SYN = 5                          # synapse threshold of the main graph (RQ1, RQ2, RQ4)
THRESHOLDS = [1, 2, 3, 5, 10]        # RQ1 sensitivity analysis
MIN_SYN_RF = 2                       # RQ3: threshold for mapping Tm1 inputs
MIN_TM1_PARTNERS = 3                 # minimum distinct Tm1 to estimate a receptive-field shape
TOP_K = [3, 5, 10, None]             # RQ3: strongest-k inputs (None = all)
N_NULL = 200                         # RQ2: null networks per model
N_PERM = 1000                        # RQ3: permutations
N_BOOT = 100                         # RQ3: bootstrap resamples per cell

# RQ4: sign of each neurotransmitter under each scenario (+1 excitatory, -1 inhibitory, 0 excluded)
SCENARIOS = {
    "Unsigned":         {"ACh": 1, "GABA": 1,  "Glu": 1,  "other": 1},
    "Glu inhibitory":   {"ACh": 1, "GABA": -1, "Glu": -1, "other": 0},
    "Glu excitatory":   {"ACh": 1, "GABA": -1, "Glu": 1,  "other": 0},
}
DEFAULT_NT = {"Tm1": "ACh", "Dm3": "Glu", "TmY": "ACh"}   # used only if neurons.csv.gz is missing
ORIENTATIONS = np.arange(0, 180, 15)   # bar orientations (degrees)
BAR_LENGTH = 6.0                       # in columns (nearest-neighbour distance = 1)
BAR_WIDTH = 1.0
DM3_GAIN = 1.0                         # relative weight of the Tm1 -> Dm3 -> TmY pathway

# -----------------------------------------------------------------------------
# Colours (colour-blind-safe categorical palette, fixed per entity)
# -----------------------------------------------------------------------------
TEXT, TEXT2, GREY_LIGHT, GREY = "#191919", "#666666", "#e3e3e3", "#bdbdbd"
TYPE_COLORS = {"Tm1": "#8a8a8a", "Dm3p": "#257de0", "Dm3q": "#f47230", "Dm3v": "#00b894",
               "TmY4": "#f2a600", "TmY9q": "#ee7fac", "TmY9q⊥": "#008a17"}
SCENARIO_COLORS = {"Unsigned": "#257de0", "Glu inhibitory": "#f47230", "Glu excitatory": "#00b894"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22e2f"]
