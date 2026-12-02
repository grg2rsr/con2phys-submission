# %% Question
"""
Q10. Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Each unit's intrinsic timescale from the decay of its baseline autocorrelogram, fitted with a fast and a slow exponential; the slow one is the timescale.

one recording: baseline = from the previous trial's end to the stimulus. Autocorrelogram up to 1 s; from its peak after 2 ms, a sum of two exponential decays fitted, fast tau 2.5-100 ms, slow tau 0.1-1 s. A tau that ends on its bound is unresolved and left out. Per area, the mean slow tau over its units.

across recordings: per brain area, mean and 95% CI over recordings (s). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
"""

# %% common analysis preamble / imports
import logging
from pathlib import Path

from tqdm import tqdm

import numpy as np
import scipy as sp
from scipy.optimize import curve_fit
import pandas as pd
import pynapple as nap

# %matplotlib qt5
SCREEN_DPI = 221
import matplotlib as mpl

mpl.rcParams["figure.dpi"] = SCREEN_DPI
import matplotlib.pyplot as plt
import seaborn as sns

from con2phys.data_loaders import Session, get_session_folders
from con2phys.tools import concatenate_epochs, get_units_by_area, report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q10_results.pqt"

# %% parameters
BIN_SIZE = 0.0025  # in s
REFRACTORY_PERIOD = 0.002  # in s, the peak is searched after it
PEAK_SEARCH_END = 0.1  # in s, a later maximum is not the post-refractory peak
FIT_END = 1.0  # in s, last lag of autocorrelogram and fit; some units still decay at 0.5 s
# in s: fast tau from BIN_SIZE to TAU_SPLIT, slow tau from TAU_SPLIT to FIT_END, the same in
# every unit; a decay faster than one bin or slower than the fit window cannot be resolved
TAU_SPLIT = 0.1
# below this, under 50% of fast components resolved, against 64-82% above (all sessions)
MIN_BASELINE_SPIKES = 200


# %% baseline
# Baseline (not defined by the dataset): no stimulus and no response, about 2 s per trial.
def baseline_epochs(session: Session) -> nap.IntervalSet:
    """Cut one baseline interval per trial, from the previous trial's end to the stimulus.

    The first trial starts at its own start. Covers the gap between trials and the
    pre-stimulus period.
    """
    trials = session.trials
    return nap.IntervalSet(
        start=np.concatenate([trials.start[:1], trials.end[:-1]]),
        end=np.asarray(trials["stim_start"]),
    )


def select_units(units: nap.TsGroup, min_spikes: int = MIN_BASELINE_SPIKES) -> nap.TsGroup:
    """Keep the units with at least min_spikes spikes.

    Units without baseline spikes would give a NaN normalized autocorrelogram (rate 0).
    """
    return units[[unit for unit, spikes in units.items() if len(spikes) >= min_spikes]]


# %% two-exponential decay fit
def exponential_decay(lag: np.ndarray, amplitude: float, tau: float, offset: float) -> np.ndarray:
    """Exponential decay from amplitude + offset at lag 0 towards offset, time constant tau."""
    return amplitude * np.exp(-lag / tau) + offset


def double_exponential_decay(
    lag: np.ndarray,
    amplitude_fast: float,
    tau_fast: float,
    amplitude_slow: float,
    tau_slow: float,
    offset: float,
) -> np.ndarray:
    """Sum of a fast and a slow exponential_decay, decaying towards offset."""
    return exponential_decay(lag, amplitude_fast, tau_fast, 0) + exponential_decay(
        lag, amplitude_slow, tau_slow, offset
    )


def fit_decay(autocorrelogram: pd.Series) -> pd.Series:
    """Fit a two-exponential decay to an autocorrelogram, from its post-refractory peak.

    autocorrelogram: lag (s) index, rate / mean rate values, from nap.compute_autocorrelogram.

    Returns
    -------
    pd.Series
        peak_lag (s) and the double_exponential_decay parameters fitted from peak_lag to
        FIT_END (taus in s); NaN where the fit fails or a tau ends on a bound (unresolved).
    """
    peak_lag = autocorrelogram.loc[REFRACTORY_PERIOD:PEAK_SEARCH_END].idxmax()
    decay = autocorrelogram.loc[peak_lag:FIT_END]
    # the drop from the peak to the lowest point, split evenly between the two components;
    # each tau starts at the geometric mean of its range
    amplitude = decay.iloc[0] - decay.min()
    tau_fast, tau_slow = np.sqrt(BIN_SIZE * TAU_SPLIT), np.sqrt(TAU_SPLIT * FIT_END)
    p0 = (amplitude / 2, tau_fast, amplitude / 2, tau_slow, decay.min())
    # non-negative amplitudes decay from the peak; a non-negative offset stops a large
    # amplitude and a large negative offset from cancelling into a straight line
    bounds = ([0, BIN_SIZE, 0, TAU_SPLIT, 0], [np.inf, TAU_SPLIT, np.inf, FIT_END, np.inf])
    try:
        params, _ = curve_fit(
            double_exponential_decay,
            decay.index.values - peak_lag,
            decay.values,
            p0=p0,
            bounds=bounds,
        )
    except RuntimeError:
        params = np.full(5, np.nan)
    names = ["amplitude_fast", "tau_fast", "amplitude_slow", "tau_slow", "offset"]
    fit = pd.Series({"peak_lag": peak_lag, **dict(zip(names, params))})
    # a tau on a bound of its range was not resolved; the bounded fit stops a hair inside a
    # bound, hence the 0.1% margin
    if not BIN_SIZE * 1.001 <= fit["tau_fast"] <= TAU_SPLIT * 0.999:
        fit["tau_fast"] = np.nan
    if not TAU_SPLIT * 1.001 <= fit["tau_slow"] <= FIT_END * 0.999:
        fit["tau_slow"] = np.nan
    return fit


# %% entire analysis
# for each session and each brain area: fast and slow baseline timescale of every unit in the area
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        baseline = baseline_epochs(session)
        for brain_area in BRAIN_AREAS:
            units = select_units(
                concatenate_epochs(get_units_by_area(session, int(brain_area)), baseline)
            )
            autocorrelograms = nap.compute_autocorrelogram(
                units, binsize=BIN_SIZE, windowsize=FIT_END
            )
            # one row per unit, NaN where a component was not resolved
            area_df = (
                autocorrelograms.apply(fit_decay)
                .T[["tau_fast", "tau_slow"]]
                .rename_axis("unit")
                .reset_index()
            )
            area_df["brain_area"] = brain_area
            area_df["recording"] = session_folder.name
            all_dfs.append(area_df)

    results = pd.concat(all_dfs, ignore_index=True)[
        ["unit", "recording", "brain_area", "tau_fast", "tau_slow"]
    ]
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %%
sns.barplot(data=results, x="recording", hue="brain_area", y="tau_slow", palette=BRAIN_AREA_COLORS)

# %%
sns.barplot(data=results, x="brain_area", y="tau_slow", palette=BRAIN_AREA_COLORS)

# %% report and stats: tau_slow, mean and 95% CI per brain area over recording means, paired tests
report(results, "tau_slow", unit="s", subject="recording")

# %% Answer
"""
Answer: not enough data / no differences

tau_slow (s), mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.388 [0.354, 0.421] s (n = 18)
  brain_area 2: 0.459 [0.421, 0.498] s (n = 18)
  brain_area 3: 0.346 [0.311, 0.381] s (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.021
  brain_area 1 vs 3: p = 0.099
  brain_area 2 vs 3: p = 0.007
"""
