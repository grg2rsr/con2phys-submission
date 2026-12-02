# %% Question
"""
Q6. Which brain area pair has the strongest directed functional connectivity?

Answer: area 1 => 2, area 3 => 2, area 3 => 1, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Cross-correlograms between two brain areas split at zero lag: the side where the second area fires after the first measures the direction first => second.

one recording: units filtered as in q04. Cross-correlogram between every unit of area a and every unit of area b minus the mean of 5 surrogates with area b's spikes jittered. Positive lags give a => b, negative lags b => a, the zero-lag bin is dropped; strength of each half as in q04. Per direction, the mean over its directed unit pairs.

across recordings: per direction, mean and 95% CI over recordings (s). The three directions offered as answers (1 => 2, 3 => 2, 3 => 1) compared pairwise by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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
logging.getLogger("con2phys").setLevel(logging.INFO)

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q06_results.pqt"

# %% parameters
# 10 ms bins: the zero lag bin, which carries no direction and is dropped, spans only +-5 ms
BIN_SIZE = 0.01  # in s
WINDOW_SIZE = 0.25  # in s, half-width of the lag axis
MAX_JITTER = WINDOW_SIZE * 2  # in s

AREA_PAIRS = ((1, 2), (1, 3), (2, 3))
DIRECTION_ORDER = ["1=>2", "1=>3", "2=>1", "2=>3", "3=>1", "3=>2"]  # all six, for plots
ANSWER_DIRECTIONS = ["1=>2", "3=>2", "3=>1"]  # the answer options of the question

# the jittered surrogates draw from numpy's global random state; seeded so that re-running
# the script gives the same numbers
SEED = 0
np.random.seed(SEED)


# %% directed interaction strength
def directed_strengths(
    cross_correlograms: pd.DataFrame,
    units_a: nap.TsGroup,
    units_b: nap.TsGroup,
    bin_size: float = BIN_SIZE,
) -> pd.DataFrame:
    """Split each correlogram at lag 0 into an a => b and a b => a interaction strength.

    Positive lags give a => b (the target fires after the reference), negative lags b => a; the
    zero-lag bin carries no direction and is dropped. Each group must hold one brain area.

    Returns
    -------
    pd.DataFrame
        One row per unit pair and direction: source_unit, target_unit, strength (s, see
        compute_pairwise_interactions), direction (e.g. "1=>2").
    """
    # the unpacking fails if a group spans more than one brain area
    (area_a,) = units_a.metadata["brain_area"].unique()
    (area_b,) = units_b.metadata["brain_area"].unique()
    a_to_b = cross_correlograms.loc[bin_size / 2 :]
    b_to_a = cross_correlograms.loc[: -bin_size / 2]

    # the interaction keys are (reference, target) unit ids, the half decides which is the source
    frames = []
    for half, unit_columns, direction in (
        (a_to_b, ["source_unit", "target_unit"], f"{area_a}=>{area_b}"),
        (b_to_a, ["target_unit", "source_unit"], f"{area_b}=>{area_a}"),
    ):
        strengths = compute_pairwise_interactions(half, units_a, units_b, bin_size)
        frame = pd.Series(strengths, name="strength").rename_axis(unit_columns).reset_index()
        frames.append(frame.assign(direction=direction))
    return pd.concat(frames, ignore_index=True)


# %% exploration: one session, one area pair
session = Session(session_folders[0])
units_a = filter_units(get_units_by_area(session, 1))
units_b = filter_units(get_units_by_area(session, 2))
cross_correlograms = compute_cross_correlograms(
    [units_a, units_b], bin_size=BIN_SIZE, window_size=WINDOW_SIZE, max_jitter=MAX_JITTER
)

# mass to the right of lag 0 means area 1 leads area 2
fig, axes = plt.subplots()
axes.plot(cross_correlograms.index, cross_correlograms.mean(axis=1))
axes.axvline(0, color="gray", lw=0.5)
axes.set_xlabel("lag (s), area 2 spike relative to area 1 spike")
axes.set_ylabel("mean corrected rate (Hz)")

# %% entire analysis
# for each session and each area pair: correlograms, split by lag sign into two directions
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        # each area occurs in two area pairs, so its units are filtered once per session
        units_by_area = {area: filter_units(get_units_by_area(session, area)) for area in (1, 2, 3)}
        for areas in AREA_PAIRS:
            units_a, units_b = (units_by_area[area] for area in areas)
            cross_correlograms = compute_cross_correlograms(
                [units_a, units_b],
                bin_size=BIN_SIZE,
                window_size=WINDOW_SIZE,
                max_jitter=MAX_JITTER,
            )
            session_df = directed_strengths(cross_correlograms, units_a, units_b)
            session_df["recording"] = session_folder.name
            all_dfs.append(session_df)

    results = pd.concat(all_dfs, axis=0, ignore_index=True)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %%
sns.barplot(data=results, x="recording", hue="direction", y="strength")

# %% per direction
sns.barplot(data=results, y="strength", x="direction", order=DIRECTION_ORDER)

# %% report and stats: mean and 95% CI per answer direction over recording means, paired tests
report(
    results[results["direction"].isin(ANSWER_DIRECTIONS)],
    "strength",
    group="direction",
    unit="s",
    subject="recording",
)

# %% Answer
"""
Answer: 3=>2

strength (s), mean, 95% CI per direction, over recording means
  direction 1=>2: 0.0107 [0.00774, 0.0136] s (n = 18)
  direction 3=>1: 0.0105 [0.00834, 0.0126] s (n = 18)
  direction 3=>2: 0.0174 [0.0144, 0.0205] s (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  direction 1=>2 vs 3=>1: p = 1
  direction 1=>2 vs 3=>2: p = 0.0039
  direction 3=>1 vs 3=>2: p = 0.0039

"""
