# %% Question
"""
Q7. Which brain area has the highest density of putative fast-spiking interneurons based on
spike waveform and/or spike train features?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Units classified by spike width and spike timing (two-step scheme of CellExplorer, Petersen et al. 2021); density is the fraction of an area's units that are putative fast-spiking interneurons.

one recording: per unit, the trough-to-peak duration of its waveform and the rise time of its autocorrelogram. Trough-to-peak below 0.425 ms: narrow interneuron, the putative fast-spiking interneuron; of the rest, a rise time above 6 ms: wide interneuron, otherwise pyramidal. Per area, the fraction of narrow interneurons.

across recordings: per brain area, mean and 95% CI over recordings (unitless). Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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

from con2phys.data_loaders import WAVEFORM_SAMPLING_RATE_HZ, Session, get_session_folders
from con2phys.tools import report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# %% parameters
# troughs sit at samples 29-62 of the 128 for all but 2 units, which get NaN at the edges
TROUGH_OFFSETS = np.arange(-30, 61)  # in samples, -1 to +2 ms at 30 kHz
# two-step classification after CellExplorer (Petersen et al. 2021, Neuron)
WIDTH_CUTOFF = 0.000425  # in s, narrower trough-to-peak: narrow interneuron
RISE_CUTOFF = 0.006  # in s, slower autocorrelogram rise of a broad unit: wide interneuron
N_EXAMPLES = 200  # example waveforms plotted per cell type
SEED = 0
rng = np.random.default_rng(SEED)  # which units are shown as examples


# %% classification metrics
def align_on_trough(unit_waveforms: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Cut each waveform (row) to a common window of sample offsets around its trough.

    Returns
    -------
    np.ndarray
        Shape (units, offsets.size); offsets outside a waveform are NaN.
    """
    troughs = unit_waveforms.argmin(axis=1)
    sample_ix = troughs[:, np.newaxis] + offsets
    inside = (sample_ix >= 0) & (sample_ix < unit_waveforms.shape[1])
    cut = np.take_along_axis(unit_waveforms, sample_ix.clip(0, unit_waveforms.shape[1] - 1), 1)
    return np.where(inside, cut, np.nan)


def trough_to_peak_duration(aligned_waveforms: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Time (s) from the trough to the highest point after it, per unit.

    aligned_waveforms and offsets as from align_on_trough; NaN samples are ignored.
    """
    after_trough = offsets >= 0
    peak_ix = np.nanargmax(aligned_waveforms[:, after_trough], axis=1)
    return offsets[after_trough][peak_ix] / WAVEFORM_SAMPLING_RATE_HZ


def acg_rise_time(spiketrain: nap.Ts) -> float:
    """Time (s) for the autocorrelogram to recover after a spike: a fit-free acg_tau_rise.

    The first positive lag where the autocorrelogram (0.5 ms bins) reaches 1 - 1/e of its mean
    over 30-50 ms; long in non-bursting cells such as interneurons, not on the scale of
    CellExplorer's fitted constant. Without spike pairs within 50 ms: 0.5 ms, the first lag.
    """
    autocorrelogram = nap.compute_autocorrelogram(
        nap.TsGroup({0: spiketrain}), binsize=0.0005, windowsize=0.05, norm=False
    )[0]
    positive_lags = autocorrelogram.loc[autocorrelogram.index > 0]
    late_level = positive_lags.loc[0.03:0.05].mean()
    return float((positive_lags >= (1 - np.exp(-1)) * late_level).idxmax())


# %% entire analysis
dfs = []
waveforms = []
for session_folder in tqdm(session_folders, desc="scoring"):
    session = Session(session_folder)
    units = session.waveforms.columns.to_numpy()  # cluster ids
    aligned = align_on_trough(session.waveforms.d.T, TROUGH_OFFSETS)
    waveforms.append(aligned)
    dfs.append(
        pd.DataFrame(
            {
                "recording": session_folder.name,
                "unit": units,
                "brain_area": session.units.metadata.loc[units, "brain_area"].astype(str).values,
                "trough_to_peak_duration": trough_to_peak_duration(aligned, TROUGH_OFFSETS),
                "acg_rise_time": [acg_rise_time(session.units[unit]) for unit in units],
            }
        )
    )

results = pd.concat(dfs, ignore_index=True)
waveforms = np.concatenate(waveforms)

# %% classification: narrow interneurons are the putative fast-spiking interneurons
# step 1 by spike width; step 2 by spike timing, for broad units only
results["cell_type"] = np.select(
    [
        results["trough_to_peak_duration"] < WIDTH_CUTOFF,
        results["acg_rise_time"] > RISE_CUTOFF,
    ],
    ["narrow interneuron", "wide interneuron"],
    default="pyramidal",
)
results["putative_fsi"] = results["cell_type"] == "narrow interneuron"

# %% example waveforms of each cell type, aligned on the trough and scaled by its depth
time_ms = TROUGH_OFFSETS / WAVEFORM_SAMPLING_RATE_HZ * 1000
fig, axes = plt.subplots(ncols=3, sharex=True, sharey=True, figsize=(9, 3))
for axis, (cell_type, group) in zip(axes, results.groupby("cell_type")):
    # results has a default index, so its labels are row positions in waveforms
    unit_waveforms = waveforms[group.index]
    scaled = unit_waveforms / -np.nanmin(unit_waveforms, axis=1, keepdims=True)  # trough at -1
    examples = rng.choice(len(scaled), size=min(N_EXAMPLES, len(scaled)), replace=False)
    axis.plot(time_ms, scaled[examples].T, color="gray", lw=0.5, alpha=0.5)
    axis.plot(time_ms, np.nanmean(scaled, axis=0), color="k", lw=2)
    axis.set_title(f"{cell_type} (n={len(group)})")
    axis.set_xlabel("time from trough (ms)")
axes[0].set_ylabel("amplitude / trough depth")
fig.tight_layout()

# %% report and stats: fraction of putative fast-spiking interneurons per recording and area,
# mean and 95% CI over recordings, paired tests
report(results, "putative_fsi", subject="recording")

# %% Answer
"""
Answer: brain area 3

putative_fsi, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.132 [0.0409, 0.224] (n = 18)
  brain_area 2: 0.236 [0.182, 0.29] (n = 18)
  brain_area 3: 0.365 [0.304, 0.426] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.021
  brain_area 1 vs 3: p = 0.0039
  brain_area 2 vs 3: p = 0.0095
"""
