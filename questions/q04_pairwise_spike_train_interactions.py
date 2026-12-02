# %% Question
"""
Q4. In which brain area are pairwise spike train interactions strongest at the 100 ms
timescale?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Interaction strength of every unit pair within an area, from cross-correlograms corrected for slow co-modulation by jittering the spikes.

one recording: Likely double sorted units removed (peak at zero lag in cross-correlogram). Cross-correlogram of every pair minus the mean of 5 surrogates with spikes jittered. Strength = summed absolute corrected correlogram times the bin size, divided by the pair's geometric mean rate (s). Per area, the mean over its pairs.

across recordings: per brain area, mean and 95% CI over recordings (s). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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
    report,
)

logging.basicConfig()
logging.getLogger("con2phys").setLevel(logging.INFO)

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q04_results.pqt"

# %% parameters
BIN_SIZE = 0.01  # in s

# the jittered surrogates draw from numpy's global random state; seeded so that re-running
# the script gives the same numbers
SEED = 0
np.random.seed(SEED)


# %% entire analysis
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        session_df = []
        # per brain area: all pairwise interactions between all units
        for brain_area, group in session.units.metadata.groupby("brain_area"):
            units = session.units[group.index]  # units per brain area
            # removes potential MUA
            units = filter_units(units)
            # compute cross correlogram and pairwise interactions
            cross_correlograms = compute_cross_correlograms(
                units,
                bin_size=BIN_SIZE,
            )
            interactions = compute_pairwise_interactions(
                cross_correlograms,
                units,
                bin_size=BIN_SIZE,
            )
            # drop unit indices, keep magnitude
            interactions_strengths = np.array([v for _, v in interactions.items()])

            df = pd.DataFrame(interactions_strengths, columns=["strength"])
            df["recording"] = session_folder.name
            df["brain_area"] = str(brain_area)
            session_df.append(df)
        all_dfs.append(pd.concat(session_df, axis=0))

    results = pd.concat(all_dfs, axis=0)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)


# %% inspection plots
session = Session(session_folders[0])

# per brain area: all pairwise interactions between all units
brain_area = 3
group = session.units.metadata.groupby("brain_area").get_group(brain_area)
units = session.units[group.index]  # units per brain area

# removes potential MUA
units = filter_units(units, peak_factor=2)

# compute cross correlogram and pairwise interactions
# note - the cross correlograms do not contain the autocorrelograms
cross_correlograms = compute_cross_correlograms(
    units,
    bin_size=0.005,
)
# %% lines
# plot cross correlograms
fig, axes = plt.subplots()
for combo in cross_correlograms.columns:
    axes.plot(cross_correlograms[combo], lw=0.5)

# %% heatmap
fig, axes = plt.subplots()
axes.matshow(cross_correlograms.values)
axes.set_aspect("auto")

# %%
sns.heatmap(cross_correlograms)

# %%
interactions = compute_pairwise_interactions(
    cross_correlograms,
    units,
    bin_size=BIN_SIZE,
)

# %% inspection plots
sns.boxplot(data=results, y="strength", hue="brain_area", x="recording", palette=BRAIN_AREA_COLORS)

# %% result plot
sns.barplot(
    data=results,
    y="strength",
    x="brain_area",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
    legend=False,
)

# %% report and stats: mean and 95% CI per brain area over recording means, paired tests
report(results, "strength", unit="s", subject="recording")


# %% Answer
"""
Answer: not enough data / no differences

strength (s), mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.00914 [0.00711, 0.0112] s (n = 18)
  brain_area 2: 0.021 [0.0132, 0.0289] s (n = 18)
  brain_area 3: 0.034 [0.028, 0.0399] s (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.0039
  brain_area 1 vs 3: p = 2.3e-05
  brain_area 2 vs 3: p = 0.074
"""
