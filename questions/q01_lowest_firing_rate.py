# %% Question
"""
Q1. Which brain area has the lowest firing rate over the entire recording?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Each unit's firing rate over the whole recording, averaged per brain area.

one recording: each unit's firing rate is its spike count divided by the recording's length; per brain area, the mean over its units.

across recordings: per brain area, mean and 95% CI over the recording means (Hz). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
"""

# %% common analysis preamble / imports
import logging
from pathlib import Path

from tqdm import tqdm

import numpy as np
import scipy as sp
import pandas as pd
import pynapple as nap

# %matplotlib qt5
SCREEN_DPI = 221
import matplotlib as mpl

mpl.rcParams["figure.dpi"] = SCREEN_DPI
import matplotlib.pyplot as plt
import seaborn as sns

from con2phys.data_loaders import Session, get_session_folders
from con2phys.tools import report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q01_results.pqt"

# %% entire analysis
# extract data
if RERUN:
    df = []
    for folder in tqdm(session_folders):
        session = Session(folder)
        metadata = session.units.metadata
        metadata["recording"] = folder.name
        df.append(metadata)

    results = pd.concat(df)
    results["brain_area"] = results["brain_area"].astype("str")
    results = results.reset_index()
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% plot per recording
sns.barplot(data=results, x="recording", hue="brain_area", y="rate", palette=BRAIN_AREA_COLORS)

# %% plot across recordings
sns.barplot(data=results, hue="brain_area", y="rate", palette=BRAIN_AREA_COLORS)

# %% report and stats: mean and 95% CI per brain area over recording means, paired tests
report(results, "rate", unit="Hz", subject="recording")

# %% Answer
"""
answer: brain_area 2

rate (Hz), mean, 95% CI per brain_area, over recording means
  brain_area 1: 7.99 [6.81, 9.17] Hz (n = 18)
  brain_area 2: 5.31 [4.55, 6.07] Hz (n = 18)
  brain_area 3: 6.99 [6.08, 7.89] Hz (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.0084
  brain_area 1 vs 3: p = 0.28
  brain_area 2 vs 3: p = 0.0084
"""
