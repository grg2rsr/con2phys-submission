# %% Question
"""
Q5. Which brain area pair has the strongest undirected functional connectivity?

Answer: area 1 <-> 2, area 1 <-> 3, area 2 <-> 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Interaction strength as in q04, for every unit pair across two brain areas.

one recording: units filtered as in q04. For each area pair, cross-correlogram between every unit of one area and every unit of the other minus the mean of 5 surrogates with the second area's spikes jittered; strength as in q04. Per area pair, the mean over its unit pairs.

across recordings: per area pair, mean and 95% CI over recordings (s). Every two area pairs compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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
from con2phys.tools import (
    compute_cross_correlograms,
    compute_pairwise_interactions,
    filter_units,
    get_units_by_area,
    report,
)

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q05_results.pqt"

# %% parameters
BIN_SIZE = 0.05  # in s
WINDOW_SIZE = 0.5  # in s, half-width of the lag axis
AREA_PAIRS = ((1, 2), (1, 3), (2, 3))

# the jittered surrogates draw from numpy's global random state; seeded so that re-running
# the script gives the same numbers
SEED = 0
np.random.seed(SEED)

# %% entire analysis
# for each session, and each pair of brain regions
# compute cross correlograms
# compute interaction strength
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        session_df = []
        # for each brain region pair
        for pair in AREA_PAIRS:
            # select and clean units
            units_a = get_units_by_area(session, pair[0])
            units_b = get_units_by_area(session, pair[1])
            units_a = filter_units(units_a)
            units_b = filter_units(units_b)

            # cross correlogram and interaction strength
            cross_correlograms = compute_cross_correlograms(
                [units_a, units_b],
                bin_size=BIN_SIZE,
                window_size=WINDOW_SIZE,
                max_jitter=WINDOW_SIZE * 2,
            )
            interactions = compute_pairwise_interactions(
                cross_correlograms, units_a, units_b, BIN_SIZE
            )
            # one row per unit pair: unit ids from the dict keys, strength from its values
            _df = (
                pd.Series(interactions, name="strength")
                .rename_axis(["unit_a", "unit_b"])
                .reset_index()
            )
            # the recording and the brain area pair this unit pair belongs to
            _df["recording"] = session_folder.name
            _df["pair"] = f"{pair[0]}<->{pair[1]}"
            session_df.append(_df)
        all_dfs.append(pd.concat(session_df, axis=0))

    results = pd.concat(all_dfs, axis=0, ignore_index=True)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %%
sns.barplot(data=results, y="strength", hue="pair", x="recording")

# %%
sns.barplot(data=results, y="strength", x="pair")

# %% report and stats: mean and 95% CI per area pair over recording means, paired tests
report(results, "strength", group="pair", unit="s", subject="recording")


# %% Answer
"""
Answer: pair 2<->3

strength (s), mean, 95% CI per pair, over recording means
  pair 1<->2: 0.0387 [0.0275, 0.0498] s (n = 18)
  pair 1<->3: 0.0402 [0.0314, 0.049] s (n = 18)
  pair 2<->3: 0.0717 [0.0579, 0.0855] s (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  pair 1<->2 vs 1<->3: p = 0.9
  pair 1<->2 vs 2<->3: p = 0.00011
  pair 1<->3 vs 2<->3: p = 0.0005
"""
