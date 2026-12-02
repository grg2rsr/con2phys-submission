# %% Question
"""
Q2. Which brain area has the highest broadband LFP power (1-100 Hz) over the entire recording?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Broadband LFP power per brain area, integrated from the power spectrum of artifact-filtered LFP.

one recording: every LFP channel band-stop filtered against line noise and artifacts. Power spectral density averaged over 16 s segments and over the area's channels, summed over 1-100 Hz times the frequency step: one power per area (V²).

across recordings: per brain area, mean and 95% CI over recordings (V²), without normalization, as the values are absolute. Every pair of areas compared by a Wilcoxon signed-rank test paired by recording, Holm-corrected.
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
from con2phys.tools import report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q02_results.pqt"

# %% parameters
PSD_INTERVAL_SIZE = 2**4  # in s, segments the power spectral density is averaged over
STOP_BANDS = (
    (49.8, 50.02),
    (50, 70),
    (94, 96),
    (99, 100),
)  # in Hz, band-stop filtered: line noise and artifacts

# %% entire analysis
if RERUN:
    rows = []
    psds = []
    for session_folder in session_folders:
        session = Session(session_folder)
        for brain_area in tqdm(BRAIN_AREAS):
            # data
            lfp = session.lfp[brain_area]

            # in place preprocess
            # notch filtering of line noise and other unknown artifacts
            for band_stop in STOP_BANDS:
                lfp = nap.process.filtering.apply_bandstop_filter(
                    lfp,
                    band_stop,
                    fs=LFP_SAMPLING_RATE_HZ,
                )

            # calculate the PSD
            psd = nap.process.spectrum.compute_mean_power_spectral_density(
                lfp,
                fs=LFP_SAMPLING_RATE_HZ,
                interval_size=PSD_INTERVAL_SIZE,
            )
            psds.append(psd)  # keep for stop band / artifact identification

            # summary per session
            # note: different number of channels per recording
            # -> mean channel power
            # psd.loc[1:100].values.sum(axis=1)
            # summed bins times bin width = integrated power, in squared LFP units
            bin_width = psd.index[1] - psd.index[0]
            res = dict(
                power=psd.loc[1:100].values.mean(axis=1).sum() * bin_width,
                recording=session_folder.name,
                brain_area=brain_area,
            )
            rows.append(res)

    results = pd.DataFrame(rows)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% artifact identification
# fig, axes = plt.subplots()
# for psd in psds:
#     y = psd.loc[1:100].values.mean(axis=1)
#     x = psd.loc[1:100].index
#     axes.plot(x, y)


# %% per recording
sns.barplot(data=results, y="power", x="recording", hue="brain_area", palette=BRAIN_AREA_COLORS)

# %% per brain_area check
sns.barplot(data=results, y="power", x="brain_area", palette=BRAIN_AREA_COLORS)

# %% report and stats: mean and 95% CI per brain area over recordings, paired tests
report(results, "power", unit="V²", subject="recording")


# %% Answer
"""
brain area 3

power (V²), mean, 95% CI per brain_area, over recording means
  brain_area 1: 8.75e-10 [3.39e-10, 1.41e-09] V² (n = 18)
  brain_area 2: 4.3e-09 [3.45e-09, 5.16e-09] V² (n = 18)
  brain_area 3: 2.23e-08 [2e-08, 2.46e-08] V² (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 2.3e-05
  brain_area 1 vs 3: p = 2.3e-05
  brain_area 2 vs 3: p = 2.3e-05
"""
