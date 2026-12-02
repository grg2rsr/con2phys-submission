# %% Question
"""
Q8. In which brain area are spikes most strongly phase-locked to its own LFP in the 4-10 Hz
range?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
How much each unit's firing rate depends on the phase of its area's 4-10 Hz LFP, compared with the same spikes jittered.

one recording: lfp band-passed at 4-10 Hz, with its Hilbert phase. Each unit's firing rate in 100 phase bins minus the mean of 5 surrogates with spikes jittered, which keeps the rate and removes the locking. Modulation score = summed absolute difference over the bins (Hz). Per area, the mean over its units.

across recordings: per brain area, mean and 95% CI over recordings (Hz). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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

from con2phys.data_loaders import LFP_SAMPLING_RATE_HZ, Session, get_session_folders
from con2phys.tools import get_units_by_area, jitter_units, report, strongest_band_channel

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q08_results.pqt"

# %% parameters
FILTER_BAND = (4, 10)  # in Hz
PSD_INTERVAL_SIZE = 2**4  # in s, segments the power spectral density is averaged over
N_BINS = 100  # phase bins over 0 to 2 pi
MAX_JITTER = 0.1  # in s
K_SURROGATES = 5

# the jittered surrogates draw from numpy's global random state; seeded so that re-running
# the script gives the same numbers
SEED = 0
np.random.seed(SEED)


# %% phase of the LFP and phase modulation of spiking
def lfp_phase(session: Session, brain_area: str, lfp_channel: int) -> nap.Tsd:
    """Band-pass one LFP channel to FILTER_BAND and return its phase (0 to 2 pi)."""
    # one channel only: filtering all 16-51 channels of an area costs memory for nothing
    lfp = nap.process.apply_bandpass_filter(
        session.lfp[brain_area][:, lfp_channel], FILTER_BAND, fs=LFP_SAMPLING_RATE_HZ
    )
    return nap.compute_hilbert_phase(lfp)


def compute_phase_modulation(units: nap.TsGroup, phase: nap.Tsd) -> pd.DataFrame:
    """Compute each unit's rate (Hz) per LFP phase bin, minus K_SURROGATES jittered surrogates.

    Jitter up to MAX_JITTER s, over half a 4-10 Hz cycle, removes the locking but keeps the
    rate, so 0 means no modulation.

    Returns
    -------
    pd.DataFrame
        Rows: unit ids. Columns: N_BINS phase bins over 0 to 2 pi, labelled by their centres.
    """
    tuning = dict(features=phase, bins=N_BINS, range=(0, 2 * np.pi), feature_names=["phase"])
    phase_modulation = nap.compute_tuning_curves(data=units, **tuning)
    for _ in range(K_SURROGATES):
        surrogate = nap.compute_tuning_curves(data=jitter_units(units, MAX_JITTER), **tuning)
        phase_modulation -= surrogate / K_SURROGATES
    return phase_modulation.to_pandas()


def modulation_score(phase_modulation: pd.DataFrame) -> pd.Series:
    """Sum each unit's absolute deviation from its surrogate over the phase bins (Hz)."""
    return np.abs(phase_modulation).sum(axis=1)


# %% exploration: one session, one brain area
session = Session(session_folders[0])
brain_area = "1"
units = get_units_by_area(session, int(brain_area))
# the channel with the most FILTER_BAND power stands in for the units' own channels, which the
# data does not give
lfp_channel = strongest_band_channel(session.lfp[brain_area], FILTER_BAND, PSD_INTERVAL_SIZE)
phase_modulation = compute_phase_modulation(units, lfp_phase(session, brain_area, lfp_channel))

# %% just some vis
plt.matshow(phase_modulation.values.T)

# %% modulation score
modulation_score(phase_modulation)

# %% entire analysis
# for each session and each brain area: phase modulation of the area's units by its own LFP
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        for brain_area in BRAIN_AREAS:
            units = get_units_by_area(session, int(brain_area))
            lfp_channel = strongest_band_channel(
                session.lfp[brain_area], FILTER_BAND, PSD_INTERVAL_SIZE
            )
            phase_modulation = compute_phase_modulation(
                units, lfp_phase(session, brain_area, lfp_channel)
            )
            # one row per unit
            area_df = (
                modulation_score(phase_modulation)
                .rename("modulation_score")
                .rename_axis("unit")
                .reset_index()
            )
            area_df["brain_area"] = brain_area
            area_df["recording"] = session_folder.name
            area_df["lfp_channel"] = lfp_channel
            all_dfs.append(area_df)

    results = pd.concat(all_dfs, ignore_index=True)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% report and stats: mean and 95% CI per brain area over recording means, paired tests
report(results, "modulation_score", unit="Hz", subject="recording")

# %% Answer
"""
Answer: brain area 3

modulation_score (Hz), mean, 95% CI per brain_area, over recording means
  brain_area 1: 36.8 [33.1, 40.5] Hz (n = 18)
  brain_area 2: 31.5 [28, 34.9] Hz (n = 18)
  brain_area 3: 195 [154, 235] Hz (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.043
  brain_area 1 vs 3: p = 3.1e-05
  brain_area 2 vs 3: p = 2.3e-05
"""
