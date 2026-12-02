# %% Question
"""
Q9. Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative
excitation)?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Monosynaptic connections from short-latency cross-correlogram peaks and troughs; units labelled excitatory or inhibitory by the sign of their outgoing connections (Dale's law); then the share of excitatory input onto excitatory units.

one recording: units filtered as in q04. Cross-correlogram of every pair (0.2 ms bins, ±3 ms) minus 5 surrogates jittered by up to ±5 ms, divided by the pair's geometric mean rate; coupling = its mean over 1-3 ms, for both directions. A connection is a coupling beyond 2 SD of all couplings, one threshold for all recordings. A unit is excitatory (E) if all its outgoing connections are positive, inhibitory (I) if all are negative, otherwise left out. Per area, E->E and I->E connections counted; excitatory fraction = E->E / (E->E + I->E).

across recordings: the structural E/I ratio (E->E / I->E, https://www.nature.com/articles/s41598-020-65500-4) is only reported pooled over recordings: per recording there are 0-8 connections, and half the recording-area combinations have no I->E connection. Tested instead: the excitatory fraction, mean and 95% CI over the recordings that have one (unitless); every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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

from con2phys.data_loaders import SESSIONS_PATH, Session, get_session_folders
from con2phys.tools import compute_cross_correlograms, filter_units, get_units_by_area, report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q09_results.pqt"

# %% parameters
BIN_SIZE = 0.0002  # in s
WINDOW_SIZE = 0.003  # in s, half-width of the lag axis
MAX_JITTER = 0.005  # in s
MONO_WINDOW = (0.001, 0.003)  # in s, lags of monosynaptic transmission
CONNECTION_THRESHOLD_SD = 2  # a connection: |coupling| beyond this many SDs of all couplings
THRESHOLD_SWEEP_SD = np.arange(0.5, 5.01, 0.25)  # thresholds tried in the sweep

# the jittered surrogates draw from numpy's global random state; seeded so that re-running
# the script gives the same numbers
SEED = 0
np.random.seed(SEED)


# %% monosynaptic coupling and E / I labels
def mono_coupling(cc_norm: pd.DataFrame, direction: str = "forward") -> pd.Series:
    """Average each normalized correlogram over MONO_WINDOW: coupling per directed pair.

    "forward" reads a -> b from positive lags, "backward" b -> a from negative lags; the index
    is always (source, target).
    """
    start, stop = MONO_WINDOW
    if direction == "forward":
        return cc_norm.loc[start:stop].mean()
    if direction == "backward":
        return cc_norm.loc[-stop:-start].mean().swaplevel()


def dale_label(couplings: pd.Series) -> str:
    """Label a unit from its outgoing connections (Dale's law): all positive E, all negative I."""
    if (couplings > 0).all():
        return "E"
    if (couplings < 0).all():
        return "I"
    return "mixed"


def onto_e_counts(results: pd.DataFrame, threshold_sd: float) -> pd.DataFrame:
    """Count E→E and I→E connections per recording and brain area.

    Connections: directed pairs with |coupling| beyond threshold_sd SDs of all couplings. A
    target without outgoing connections has no label, so its incoming ones are left out.

    Returns
    -------
    pd.DataFrame
        Index: (recording, brain_area), every combination. Columns: E (E→E count), I (I→E).
    """
    threshold = threshold_sd * results["coupling"].std()
    connections = results[results["coupling"].abs() > threshold].copy()

    # Dale's law: label each unit by the sign of its outgoing connections
    labels = connections.groupby(["recording", "brain_area", "source"])["coupling"].agg(dale_label)

    # label both ends of each connection
    label_of = labels.to_dict()
    for role in ("source", "target"):
        keys = zip(connections["recording"], connections["brain_area"], connections[role])
        connections[f"{role}_label"] = [label_of.get(key) for key in keys]

    # count E→E and I→E connections per recording and brain area
    onto_e = connections[connections["target_label"] == "E"]
    counts = pd.crosstab([onto_e["recording"], onto_e["brain_area"]], onto_e["source_label"])
    every_combination = pd.MultiIndex.from_product(
        [results["recording"].unique(), BRAIN_AREAS], names=["recording", "brain_area"]
    )
    return counts.reindex(index=every_combination, columns=["E", "I"], fill_value=0)


def structural_ei(results: pd.DataFrame, threshold_sd: float) -> pd.DataFrame:
    """Pool the E→E and I→E counts over recordings per brain area; sE/I is their ratio.

    Returns
    -------
    pd.DataFrame
        Index: brain_area. Columns: E (E→E count), I (I→E count), sE/I (NaN without I→E).
    """
    counts = onto_e_counts(results, threshold_sd).groupby("brain_area").sum()
    counts["sE/I"] = counts["E"] / counts["I"].replace(0, np.nan)
    return counts


# %% entire analysis
# for each session and each brain area: monosynaptic coupling of every unit pair in the area
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        for brain_area in BRAIN_AREAS:
            units = get_units_by_area(session, int(brain_area))
            units = filter_units(units)

            # jitter-corrected correlograms, divided by each pair's geometric mean rate:
            # unitless, 0 means no interaction at that lag
            cc = compute_cross_correlograms(
                units, bin_size=BIN_SIZE, window_size=WINDOW_SIZE, max_jitter=MAX_JITTER
            )
            rates = units["rate"]
            geom_means = np.array([np.sqrt(rates[a] * rates[b]) for a, b in cc.columns])
            cc_norm = cc / geom_means

            # one row per directed unit pair: both directions come out of each correlogram
            area_df = (
                pd.concat(
                    [mono_coupling(cc_norm, direction) for direction in ("forward", "backward")]
                )
                .rename("coupling")
                .rename_axis(["source", "target"])
                .reset_index()
            )
            area_df["brain_area"] = brain_area
            area_df["recording"] = session_folder.name
            all_dfs.append(area_df)

    results = pd.concat(all_dfs, ignore_index=True)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)


# %% structural E/I ratio from the couplings
# paper: https://www.nature.com/articles/s41598-020-65500-4
# sE/I = (number of E→E connections) / (number of I→E connections)

# sE/I as a function of the connection threshold
sweep = pd.concat(
    {threshold_sd: structural_ei(results, threshold_sd) for threshold_sd in THRESHOLD_SWEEP_SD},
    names=["threshold_sd"],
).reset_index()

fig, (ax_ratio, ax_count) = plt.subplots(2, 1, sharex=True, figsize=(5, 6))
for brain_area in BRAIN_AREAS:
    area = sweep[sweep["brain_area"] == brain_area]
    style = dict(color=BRAIN_AREA_COLORS[brain_area], marker="o", markersize=4, linewidth=2)
    ax_ratio.plot(area["threshold_sd"], area["sE/I"], label=f"area {brain_area}", **style)
    ax_count.plot(area["threshold_sd"], area["E"] + area["I"], **style)
ax_ratio.axhline(1, color="gray", linewidth=0.8)
ax_ratio.set_ylabel("sE/I (E→E / I→E)")
ax_ratio.legend(frameon=False)
ax_count.set_ylabel("E→E + I→E connections")
ax_count.set_xlabel("connection threshold (SD of all couplings)")

sns.despine(fig)
fig.tight_layout()

# %% excitatory fraction per recording, at CONNECTION_THRESHOLD_SD
# sE/I per recording is mostly undefined (no I→E connection in half the recording-area
# combinations); E→E / (E→E + I→E) is defined whenever any connection lands on an E unit
fractions = onto_e_counts(results, CONNECTION_THRESHOLD_SD)
fractions["excitatory_fraction"] = fractions["E"] / (fractions["E"] + fractions["I"]).replace(
    0, np.nan
)

# %% report and stats: pooled sE/I (descriptive); excitatory fraction over recordings, paired tests
print(structural_ei(results, CONNECTION_THRESHOLD_SD))
report(fractions.reset_index(), "excitatory_fraction", subject="recording")

# %% Answer
"""
Answer: not enough data / no differences

pooled over recordings, at 2 SD (descriptive)
brain_area   E   I   sE/I
1           16  11   1.45
2           10  19   0.53
3           34  15   2.27

excitatory_fraction, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.472 [0.208, 0.736] (n = 9)
  brain_area 2: 0.348 [0.159, 0.538] (n = 11)
  brain_area 3: 0.674 [0.519, 0.828] (n = 14)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.75
  brain_area 1 vs 3: p = 0.56
  brain_area 2 vs 3: p = 0.56
"""
