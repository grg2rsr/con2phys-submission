# %% Question
"""
Q12. During which trial segment is variable C best decoded?

Answer: trial start => stim start, stim start => outcome, outcome => trial end, or not enough
    data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
How well a decoder predicts variable C from all units' firing rates, in each of three trial segments.

one recording: segments as in q11. Time-out trials (variable C = 1, present in 5 of 18 recordings with 1-13 trials) left out, so C is binary. All units' firing rates per trial, one sample per trial so that long trials do not dominate; decoder and balanced accuracy as in q11.

across recordings: per segment, mean and 95% CI over recordings (unitless). Every pair of segments compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
"""

# %% Notes
"""
variable C takes 0, 1 or 2; 1 only in the 29 time-out trials, which segment_epochs leaves out,
so the logistic regression decodes a binary variable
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
from con2phys.tools import SEGMENTS, binned_rates, decoding_accuracy, report, segment_epochs

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q12_results.pqt"

# %% parameters
# trial segments: SEGMENTS in con2phys.tools
# in s; longer segments are the 60 s response time-outs (59.98-60.7 s, left out anyway) and, in
# 10 sessions, a 700-1400 s last trial; every other segment lasts under 59 s
MAX_SEGMENT_DURATION = 59.0
N_FOLDS = 5  # cross-validation folds
SEED = 0  # seeds the cross-validation splits


# %% decoding
def decode_segment(units: nap.TsGroup, trials: nap.IntervalSet, segment: str) -> dict:
    """Decode variable C from all units' firing rates in one segment of every trial.

    One sample per trial: the rate over the segment, so every trial counts once however long.
    Returns the segment, the numbers of units and trials used, and the balanced accuracy.
    """
    # time-outs (variable C = 1, 29 trials in all sessions) left out, so variable C is binary
    trials = trials[np.asarray(trials["variable_C"]) != 1]
    epochs = segment_epochs(trials, SEGMENTS[segment], MAX_SEGMENT_DURATION)
    rates = binned_rates(units, epochs)
    return {
        "segment": segment,
        "units": rates.shape[1],
        "trials": len(rates),
        "accuracy": decoding_accuracy(rates, np.asarray(epochs["variable_C"]), N_FOLDS, SEED),
    }


# %% exploration: one session
session = Session(session_folders[0])
simple = pd.DataFrame(
    [decode_segment(session.units, session.trials, segment) for segment in SEGMENTS]
)

# %% entire analysis
# for each session and each trial segment: how well all units' firing rates in the segment
# decode variable C
if RERUN:
    rows = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        for segment in SEGMENTS:
            rows.append(
                {
                    "recording": session_folder.name,
                    **decode_segment(session.units, session.trials, segment),
                }
            )

    results = pd.DataFrame(rows)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% accuracy per segment, mean and 95% C.I. over sessions; dashed: chance
sns.barplot(data=results, x="segment", y="accuracy")
plt.axhline(0.5, color="0.6", lw=0.5, ls="--")

# %%
sns.barplot(data=results, x="recording", hue="segment", y="accuracy")
plt.gca().set_ylim(0, 1)
plt.gca().axhline(0.5, linestyle=":", color="k")

# %% report and stats: balanced accuracy, mean and 95% CI per segment over recordings, paired tests
report(results, "accuracy", group="segment", subject="recording")

# %% Answer
"""
Answer: stim start => outcome

accuracy, mean, 95% CI per segment, over recording means
  segment outcome => trial end: 0.725 [0.697, 0.754] (n = 18)
  segment stim start => outcome: 0.77 [0.739, 0.8] (n = 18)
  segment trial start => stim start: 0.582 [0.571, 0.592] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  segment outcome => trial end vs stim start => outcome: p = 0.004
  segment outcome => trial end vs trial start => stim start: p = 2.3e-05
  segment stim start => outcome vs trial start => stim start: p = 2.3e-05
"""
