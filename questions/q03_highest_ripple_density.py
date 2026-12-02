# %% Question
"""
Q3. Which brain area (if any) has the highest density of ripples (i.e. "hippocampal" ripples
traditionally occurring during sharp wave-ripples)?

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
one recording: the mean of all LFP channels of all three areas subtracted from every channel, then band-pass 130-200 Hz. Per area, the channel with the most 130-200 Hz power. On it, the Hilbert envelope z-scored over the recording; a ripple is an epoch above 2 SD that peaks above 5 SD, merged with ripples less than 30 ms away, kept if 20-100 ms long (procedure and default parameters from FMAToolbox FindRipples defaults). Ripples are local, so a ripple within 20 ms of one in another area is removed from every area that has it. Ripple rate = remaining ripples divided by the recording's length (Hz).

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
from con2phys.tools import report, strongest_band_channel

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q03_results.pqt"

# %% parameters
# Buzsáki lab defaults. Thresholds and durations: FMAToolbox FindRipples, "thresholds"
# [2 5] SD and "durations" [30 20 100] ms (merge gap, min, max),
# https://fmatoolbox.sourceforge.net/Contents/FMAToolbox/Analyses/FindRipples.html
# Band: 130-200 Hz passband default of a Buzsáki lab findRipples script,
# https://buzsakilab.nyumc.org/datasets/MaslarovaA/Anna%27s%20Scripts/humfindRipples_a.asv
# (the official buzcode bz_FindRipples.m was not checked). Here applied to the z-scored Hilbert
# envelope. Previous values (3 / 7 SD, min 50 ms, no max) found about 10 ripples per channel and
# recording.
RIPPLE_BAND = (130, 200)  # in Hz, band-pass of the LFP before its envelope
RIPPLE_THRESHOLD = 2  # in SD of the z-scored envelope: an event's edges
RIPPLE_PEAK = 5  # in SD: an event must reach it
MIN_RIPPLE_DURATION = 0.02  # in s, shorter events are dropped
MAX_RIPPLE_DURATION = 0.1  # in s, longer events are dropped
MIN_RIPPLE_GAP = 0.03  # in s, events closer than this are merged
# in s, segments the power spectral density is averaged over, to pick each area's channel
PSD_INTERVAL_SIZE = 2**4
# in s: ripples of different areas whose centres are this close are one shared event, removed.
# Shared events lie mostly within 15 ms of each other (recordings 1 and 12)
SHARED_RIPPLE_TOLERANCE = 0.02


# %%  helpers
def common_average(session: Session) -> np.ndarray:
    """Average all LFP channels of all brain areas at each sample.

    Without its removal, most detected events coincided across all three areas: a shared
    signal (e.g. artefacts or the reference), not local ripples.
    """
    n_channels = sum(session.lfp[area].shape[1] for area in BRAIN_AREAS)
    return sum(session.lfp[area].d.sum(axis=1) for area in BRAIN_AREAS) / n_channels


def preprocess_lfp(
    lfp: nap.TsdFrame, average: np.ndarray, filter_freqs: tuple[float, float] = RIPPLE_BAND
) -> nap.TsdFrame:
    """Subtract the common average from every channel, then band-pass to filter_freqs (Hz)."""
    return nap.process.apply_bandpass_filter(
        lfp - average[:, np.newaxis], filter_freqs, fs=LFP_SAMPLING_RATE_HZ
    )


def detect_ripples(
    lfp_ripple_band: nap.Tsd,
    threshold: float = RIPPLE_THRESHOLD,  # in SD
    peak: float = RIPPLE_PEAK,  # in SD
    min_duration: float = MIN_RIPPLE_DURATION,  # in s
    max_duration: float = MAX_RIPPLE_DURATION,  # in s
    min_gap: float = MIN_RIPPLE_GAP,  # in s
) -> nap.IntervalSet:
    """Detect ripples in one band-passed LFP channel by dual thresholds on its z-scored envelope.

    Events above threshold that reach peak (SD); events closer than min_gap are merged, events
    shorter than min_duration or longer than max_duration dropped (s).
    """
    # Hilbert envelope, z-scored over the recording
    envelope = nap.process.compute_hilbert_envelope(lfp_ripple_band)
    envelope = (envelope - envelope.mean()) / envelope.std()

    # candidate events: the epochs where the envelope stays above the lower threshold
    candidates = envelope.threshold(threshold).time_support

    # keep only candidates containing at least one sample above the peak threshold
    interval_ix = candidates.in_interval(envelope.threshold(peak))
    interval_ix = np.unique(interval_ix[~np.isnan(interval_ix)]).astype(int)

    return (
        candidates[interval_ix]
        .merge_close_intervals(min_gap)
        .drop_short_intervals(min_duration)
        .drop_long_intervals(max_duration)
    )


def detect_session_ripples(session: Session) -> tuple[dict[str, int], dict[str, nap.IntervalSet]]:
    """Detect ripples in each brain area, on its channel with the most ripple-band power.

    Returns the channel and the ripples, each keyed by brain area.
    """
    average = common_average(session)
    channels, ripples = {}, {}
    for brain_area in BRAIN_AREAS:
        lfp_ripple_band = preprocess_lfp(session.lfp[brain_area], average)
        channels[brain_area] = strongest_band_channel(
            lfp_ripple_band, RIPPLE_BAND, PSD_INTERVAL_SIZE
        )
        ripples[brain_area] = detect_ripples(lfp_ripple_band[:, channels[brain_area]])
    return channels, ripples


def remove_shared_ripples(
    ripples: dict[str, nap.IntervalSet], tolerance: float = SHARED_RIPPLE_TOLERANCE
) -> dict[str, nap.IntervalSet]:
    """Drop each area's ripples whose centre lies within tolerance (s) of another area's ripple.

    Ripples are local; an event in several areas at once is a shared signal (e.g. an artefact),
    so it is dropped from every area that has it.
    """
    centres = {area: (events.start + events.end) / 2 for area, events in ripples.items()}
    local = {}
    for area, events in ripples.items():
        others = np.concatenate([centres[other] for other in ripples if other != area])
        # distance from each ripple centre to the nearest centre in the other areas
        distance = np.abs(centres[area][:, np.newaxis] - others).min(axis=1, initial=np.inf)
        local[area] = events[distance > tolerance]
    return local


# %% entire analysis
if RERUN:
    rows = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        duration = session.recording.end[0] - session.recording.start[0]
        channels, ripples = detect_session_ripples(session)
        local_ripples = remove_shared_ripples(ripples)
        for brain_area in BRAIN_AREAS:
            count = len(local_ripples[brain_area])
            rows.append(
                {
                    "channel": channels[brain_area],
                    "count": count,
                    "shared": len(ripples[brain_area]) - count,  # removed as shared events
                    "rate": count / duration,
                    "recording": session_folder.name,
                    "brain_area": brain_area,
                }
            )

    results = pd.DataFrame(rows)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% inspect: ripple rate per recording
sns.barplot(data=results, y="rate", hue="brain_area", x="recording", palette=BRAIN_AREA_COLORS)

# %% inspect: plot some ripples
# results hold only counts, so the ripples are detected again in one recording; one area's
# ripples left after removing shared events, spread evenly over the recording, shaded
session_folder, brain_area = session_folders[0], "3"
n_examples = 6
margin = 0.1  # in s, shown before and after each ripple

session = Session(session_folder)
channels, ripples = detect_session_ripples(session)
channel, ripples = channels[brain_area], remove_shared_ripples(ripples)[brain_area]
lfp = session.lfp[brain_area][:, channel]
lfp_ripple_band = preprocess_lfp(session.lfp[brain_area], common_average(session))[:, channel]
examples = ripples[np.linspace(0, len(ripples) - 1, n_examples).astype(int)]

fig, axes = plt.subplots(2, n_examples, sharex="col", figsize=(2 * n_examples, 4))
for column, (start, end) in enumerate(zip(examples.start, examples.end)):
    window = nap.IntervalSet(start - margin, end + margin)
    for ax, signal in zip(axes[:, column], (lfp, lfp_ripple_band)):
        trace = signal.restrict(window)
        ax.plot(trace.t - start, trace.values, color="k", linewidth=0.5)
        ax.axvspan(0, end - start, color=BRAIN_AREA_COLORS[brain_area], alpha=0.3)
    axes[1, column].set_xlabel("time from ripple start (s)")
axes[0, 0].set_ylabel("LFP")
axes[1, 0].set_ylabel(f"{RIPPLE_BAND[0]}-{RIPPLE_BAND[1]} Hz")
fig.suptitle(
    f"recording {session_folder.name}, area {brain_area}, channel {channel}: {len(ripples)} ripples"
)
sns.despine(fig)
fig.tight_layout()

# %% result: ripple rate per brain area
sns.barplot(
    data=results,
    y="rate",
    x="brain_area",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
    legend=False,
)

# %% report and stats: mean and 95% CI per brain area over recordings
report(results, "rate", unit="Hz", subject="recording")

# %% Answer
"""
Answer: brain area 3

rate (Hz), mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.038 [0.0261, 0.05] Hz (n = 18)
  brain_area 2: 0.0421 [0.0328, 0.0514] Hz (n = 18)
  brain_area 3: 0.133 [0.109, 0.158] Hz (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.37
  brain_area 1 vs 3: p = 0.00011
  brain_area 2 vs 3: p = 0.00011
"""
