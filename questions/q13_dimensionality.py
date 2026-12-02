# %% Question
"""
Q13. In which brain area is the dimensionality of neural activity highest? Use the segments
from stimulus presentation to outcome to answer this question.

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Dimensionality as the participation ratio of the units' correlations from stimulus to outcome, with every area at the same number of units.

one recording: stimulus to outcome stretches (shorter than 59 s) glued together. Per area, firing rates in 0.2 s bins, z-scored; participation ratio  (Litwin-Kumar et al. 2017), divided by the number of units, each area is scored on 20 random subsets as large as the recording's smallest area, and the ratios averaged.

across recordings: per brain area, mean and 95% CI over recordings (unitless). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
"""

# %% Notes
"""
participation ratio, normed variant
measure of distribution of variance across units
metric bounded to one:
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
    SEGMENTS,
    concatenate_epochs,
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
RESULTS_FILE = Path(__file__).parent / "q13_results.pqt"

# %% parameters
BIN_SIZE = 0.2  # in s; stimulus-to-outcome stretches have a median of 0.3-0.8 s
# in s; longer stimulus-to-outcome stretches are the 60 s response time-outs (59.98-60.7 s) and,
# in 10 sessions, a 700-1400 s last trial; every other stretch lasts under 59 s
MAX_SEGMENT_DURATION = 10.0
N_DRAWS = 20  # random unit subsets per area
SEED = 0
rng = np.random.default_rng(SEED)  # draws the unit subsets


# %% stimulus epochs
def glued_units_by_area(session: Session, epochs: nap.IntervalSet) -> dict[str, nap.TsGroup]:
    """Glue each brain area's units over the epochs, keeping units that spike in them."""
    return {
        area: concatenate_epochs(get_units_by_area(session, int(area)), epochs).getby_threshold(
            "rate", 0, op=">"
        )
        for area in BRAIN_AREAS
    }


# %% dimensionality measures
def zscored_rates(units: nap.TsGroup, bin_size: float = BIN_SIZE) -> np.ndarray:
    """Bin firing rates (bin_size s) and z-score them per unit; shape (bins, units).

    Silent units (zero variance) are dropped. Glue the units with concatenate_epochs first, so
    their time support has no gaps.
    """
    rates = units.count(bin_size).values / bin_size
    rates = rates[:, rates.std(axis=0) > 0]
    return sp.stats.zscore(rates, axis=0)


def participation_ratio(
    units: nap.TsGroup,
    bin_size: float = BIN_SIZE,
    norm: bool = False,
) -> float:
    """Participation ratio of the z-scored rates' covariance (Litwin-Kumar et al. 2017, eq. 1).

    (sum of eigenvalues)^2 / sum of squared eigenvalues: the number of units if independent, 1 if
    identical. On z-scored rates the covariance is the correlation matrix, so high-rate units do
    not dominate. norm divides by the number of units, giving (0, 1].
    """
    rates_z = zscored_rates(units, bin_size)
    covariance = np.cov(rates_z, rowvar=False)
    # (Tr C)^2 / Tr(C^2) avoids the eigendecomposition; Tr(C^2) is the sum of squared entries
    ratio = np.trace(covariance) ** 2 / np.sum(covariance**2)
    if norm:
        ratio /= rates_z.shape[1]
    return ratio


def subsampled_participation_ratio(
    units: nap.TsGroup, n_units: int, n_draws: int = N_DRAWS
) -> float:
    """Average the normed participation ratio over n_draws random subsets of n_units units.

    The normed ratio falls as units are added, so areas are compared at equal unit counts.
    Subsets come from the script's seeded rng.
    """
    if n_units == len(units):
        # every subset would hold all units
        return participation_ratio(units, norm=True)
    subsets = [rng.choice(units.index, n_units, replace=False) for _ in range(n_draws)]
    return np.mean([participation_ratio(units[subset], norm=True) for subset in subsets])


# %% entire analysis
# for each session and each brain area: dimensionality of the area's activity between
# stimulus presentation and outcome, every area of a session at the same unit count
if RERUN:
    rows = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        epochs = segment_epochs(
            session.trials, SEGMENTS["stim start => outcome"], MAX_SEGMENT_DURATION
        )
        units_by_area = glued_units_by_area(session, epochs)
        n_units = min(len(units) for units in units_by_area.values())
        for brain_area, units in units_by_area.items():
            rows.append(
                {
                    "recording": session_folder.name,
                    "brain_area": brain_area,
                    "units": len(units),
                    "subsampled_units": n_units,
                    "participation_ratio": subsampled_participation_ratio(units, n_units),
                }
            )

    results = pd.DataFrame(rows)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %%
sns.barplot(
    data=results,
    x="recording",
    hue="brain_area",
    y="participation_ratio",
    palette=BRAIN_AREA_COLORS,
)

# %%
sns.barplot(
    data=results,
    x="brain_area",
    y="participation_ratio",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
    legend=False,
)

# %% report and stats: mean and 95% CI per brain area over recordings, paired tests
report(results, "participation_ratio", subject="recording")

# %% Answer
"""
Answer: brain area 1

participation_ratio, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.893 [0.862, 0.925] (n = 18)
  brain_area 2: 0.757 [0.694, 0.82] (n = 18)
  brain_area 3: 0.722 [0.647, 0.797] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.00016
  brain_area 1 vs 3: p = 0.00038
  brain_area 2 vs 3: p = 0.28
"""
