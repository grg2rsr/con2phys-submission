# %% Question
"""
Q11. Which brain area contains most information about variable A? Exclude inter-trial
intervals. The specific trial segment on which to base the analysis is not given because it
cannot be determined a priori for variable A.

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Information about variable A as how well a decoder predicts it from an area's firing rates, in three trial segments that exclude the inter-trial interval, with every area at the same number of units.

one recording: segments trial start => stim start, stim start => outcome, outcome => trial end. Per area and segment, each unit's firing rate z-scored; a logistic regression with (class-weighted , L2 penalty (chosen by an inner cross-validation)) decodes A, scored as balanced accuracy in 5-fold cross-validation. Each area is decoded from 20 random subsets as large as the smallest area, and the accuracies averaged. The question leaves the segment open, so each area's best segment counts; every area gets the same three chances.

across recordings: per brain area, mean and 95% CI over recordings of the best-segment accuracy (unitless). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected. The same reported for each segment.
"""

# %% Notes
"""
two kinds of balancing, for two different imbalances:
- class_weight="balanced" in the logistic regression balances the two values of variable A
  (1 in 63-95% of trials), across trials: chance stays at 0.5 however lopsided the labels
- subsampling balances the number of units across brain areas (median 33.5 / 27 / 15.5). More
  units carry more information, so an area with more units decodes better however the classes
  are weighted. Each area is decoded from N_DRAWS random subsets as large as the session's
  smallest area, and the accuracies are averaged
whole trials (before the split into segments): with all units, accuracy follows the unit count
(Spearman 0.37) and area 1, the largest, comes out highest; subsampled, the correlation drops to
0.17 and area 3 comes out highest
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

from joblib import Parallel, delayed

from con2phys.data_loaders import Session, get_session_folders
from con2phys.tools import (
    SEGMENTS,
    binned_rates,
    decoding_accuracy,
    get_units_by_area,
    report,
    segment_epochs,
)

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q11_results.pqt"

# %% parameters
# trial segments: SEGMENTS in con2phys.tools
# in s; longer segments are the 60 s response time-outs (59.98-60.7 s) and, in 10 sessions, a
# 700-1400 s last trial; every other segment lasts under 59 s
MAX_SEGMENT_DURATION = 59.0
N_FOLDS = 5  # cross-validation folds
SEED = 0  # seeds the cross-validation splits and the unit subsets
N_DRAWS = 20  # random unit subsets per area
# draws the unit subsets; seeded so that re-running the script gives the same numbers
rng = np.random.default_rng(SEED)


# %% decoding
def subsampled_accuracy(
    rates: pd.DataFrame, labels: np.ndarray, n_units: int, n_draws: int = N_DRAWS
) -> np.ndarray:
    """Score decoding_accuracy on n_draws random subsets of n_units units; one value per draw.

    Accuracy grows with the number of units, so areas are compared at equal counts. Subsets
    come from the script's seeded rng. rates: one row per trial (binned_rates, no bin size).
    """
    if n_units == rates.shape[1]:
        # every subset would hold all units: one decode instead of n_draws identical ones
        return np.full(n_draws, decoding_accuracy(rates, labels, N_FOLDS, SEED))
    subsets = [rng.choice(rates.columns, n_units, replace=False) for _ in range(n_draws)]
    # the draws are scored in parallel on all cores
    return np.array(
        Parallel(n_jobs=-1)(
            delayed(decoding_accuracy)(rates[subset], labels, N_FOLDS, SEED) for subset in subsets
        )
    )


def decode_segment(session: Session, segment: str) -> list[dict]:
    """Decode variable A from one segment of every trial, separately in each brain area.

    Returns one row per area: units and trials used, accuracy with all units, and
    subsampled_accuracy with as many units as the smallest area.
    """
    epochs = segment_epochs(session.trials, SEGMENTS[segment], MAX_SEGMENT_DURATION)
    labels = np.asarray(epochs["variable_A"])
    # per brain area, z-scored firing rates: spike count over each segment divided by its length
    rates_by_area = {
        area: binned_rates(get_units_by_area(session, int(area)), epochs) for area in BRAIN_AREAS
    }
    n_units = min(rates.shape[1] for rates in rates_by_area.values())
    return [
        {
            "segment": segment,
            "brain_area": area,
            "units": rates.shape[1],
            "trials": len(rates),
            "accuracy": decoding_accuracy(rates, labels, N_FOLDS, SEED),
            "subsampled_units": n_units,
            "subsampled_accuracy": subsampled_accuracy(rates, labels, n_units).mean(),
        }
        for area, rates in rates_by_area.items()
    ]


# %% exploration: one session, each segment and brain area
session = Session(session_folders[0])
simple = pd.DataFrame([row for segment in SEGMENTS for row in decode_segment(session, segment)])

# %% entire analysis
# for each session, each segment and each brain area: how well the area's firing rates in the
# segment decode variable A, with all its units and with as many units as the smallest area
if RERUN:
    rows = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        for segment in SEGMENTS:
            for row in decode_segment(session, segment):
                rows.append({"recording": session_folder.name, **row})

    results = pd.DataFrame(rows)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% all units, mean and 95% C.I. over sessions; dashed: chance
sns.barplot(
    data=results,
    x="segment",
    y="accuracy",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
)
plt.axhline(0.5, color="0.6", lw=0.5, ls="--")

# %% as many units as the session's smallest area
sns.barplot(
    data=results,
    x="segment",
    y="subsampled_accuracy",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
)
plt.axhline(0.5, color="0.6", lw=0.5, ls="--")

# %% best segment: per recording and area, the segment that decodes variable A best
# the segment is not given a priori; every area gets the same three chances
best = results.loc[results.groupby(["recording", "brain_area"])["subsampled_accuracy"].idxmax()]

# %% report and stats: subsampled accuracy, mean and 95% CI per brain area over recordings,
# paired tests; for each segment, then in each recording's best segment (the answer)
for segment in SEGMENTS:
    print(segment)
    report(results[results["segment"] == segment], "subsampled_accuracy", subject="recording")
print("best segment")
report(best, "subsampled_accuracy", subject="recording")

# %% Answer
"""
Answer: not enough data / no differences

subsampled accuracy in each recording's best segment (outcome => trial end in 53 of 54)
subsampled_accuracy, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.75 [0.707, 0.793] (n = 18)
  brain_area 2: 0.751 [0.699, 0.804] (n = 18)
  brain_area 3: 0.798 [0.761, 0.836] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.73
  brain_area 1 vs 3: p = 0.01
  brain_area 2 vs 3: p = 0.097
"""
