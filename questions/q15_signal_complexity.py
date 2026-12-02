# %% Question
"""
Q15. In which brain area is the neural signal most complex? Use the segments from stimulus
presentation to trial end to answer this question.

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Complexity as the entropy of each unit's spike patterns, relative to that of spikes without temporal structure.

one recording: segments from stimulus to trial end, shorter than 59 s. Spikes in 10 ms bins read as binary words of 100 ms; word entropy by the NSB estimator, which corrects the bias of few samples (Nemenman et al. 2004). Relative entropy = word entropy / entropy of independent bins at the unit's spike probability: 1 for no temporal structure, lower for structured timing. Used instead of the entropy rate (bits/s), which follows the firing rate. Per area, the mean over its units.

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

from con2phys.data_loaders import Session, get_session_folders
from con2phys.tools import get_units_by_area, report, segment_epochs

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = False
RESULTS_FILE = Path(__file__).parent / "q15_results.pqt"

# %% parameters
# trial events the segment runs between: stimulus presentation to trial end
SEGMENT_EVENTS = ("stim_start", "end")
# in s; stimulus to trial end lasts 1.4-3 s (median per session). Longer segments, the 60 s
# response time-outs and a few very long last trials, are left out
MAX_SEGMENT_DURATION = 59.0
BIN_SIZE = 0.01  # in s, a bin with at least one spike is a 1
WORD_LENGTH = 10  # bins per word: 100 ms words, 2**10 = 1024 possible


# %% spike words and their entropy
def spike_words(
    units: nap.TsGroup,
    epochs: nap.IntervalSet,
    bin_size: float = BIN_SIZE,
    word_length: int = WORD_LENGTH,
) -> np.ndarray:
    """Encode each unit's spikes as binary words of word_length bins of bin_size (s).

    Bins and words start at each interval's start and never cross its end; incomplete ones are
    dropped.

    Returns
    -------
    np.ndarray
        Shape (words, units): integer codes 0 to 2**word_length - 1, the first bin as bit 0.
    """
    # pynapple starts the bins at each interval's start and keeps a last bin of at least half
    # bin_size; its timestamps are the bin centres
    counts = units.count(bin_size, ep=epochs)
    interval = epochs.in_interval(counts).astype(int)
    complete = counts.t + bin_size / 2 <= epochs.end[interval] + 1e-9
    spiked, interval = counts.values[complete] > 0, interval[complete]
    # each bin's position in its interval; keep the bins that fill whole words
    position = np.arange(len(interval)) - np.searchsorted(interval, interval)
    bins_in_words = np.bincount(interval, minlength=len(epochs)) // word_length * word_length
    spiked = spiked[position < bins_in_words[interval]]
    words = spiked.reshape(-1, word_length, spiked.shape[1])
    return np.einsum("wbu,b->wu", words, 2 ** np.arange(word_length))


def nsb_entropy(counts: np.ndarray, n_words: int) -> float:
    """Estimate the entropy (bits) of a word distribution from its counts, by NSB.

    Nemenman, Shafee, Bialek 2002 NIPS 14; for spike trains Nemenman et al. 2004 Phys Rev E
    69:056111. Plug-in counting underestimates the entropy of undersampled words; NSB averages
    over Dirichlet priors weighted so that the prior on the entropy is nearly flat.

    Parameters
    ----------
    counts
        Occurrences of each observed word; unobserved words may be left out.
    n_words
        Number of possible words, e.g. 2**10 for 10-bin binary words.
    """
    observed = counts[counts > 0][np.newaxis, :]
    total, n_unseen = observed.sum(), n_words - observed.size
    # numerical integral over log beta; outside 1e-6 to 1e4 the weight is negligible
    log_beta = np.linspace(np.log(1e-6), np.log(1e4), 2000)
    beta = np.exp(log_beta)[:, np.newaxis]
    concentration = n_words * beta
    # how likely the counts are under each beta (Dirichlet-multinomial), up to a constant
    log_evidence = (
        sp.special.gammaln(concentration)
        - sp.special.gammaln(total + concentration)
        + np.sum(sp.special.gammaln(observed + beta) - sp.special.gammaln(beta), axis=1)[:, None]
    )
    # d prior-mean-entropy / d beta: the density of beta that flattens the prior on entropy
    flattening = n_words * sp.special.polygamma(1, concentration + 1) - sp.special.polygamma(
        1, beta + 1
    )
    # posterior mean entropy (nats) for each beta, unseen words included
    entropy = sp.special.digamma(total + concentration + 1) - (
        np.sum((observed + beta) * sp.special.digamma(observed + beta + 1), axis=1)[:, None]
        + n_unseen * beta * sp.special.digamma(beta + 1)
    ) / (total + concentration)
    # d beta = beta d log beta
    weight = (np.exp(log_evidence - log_evidence.max()) * flattening * beta)[:, 0]
    mean_entropy = np.trapezoid(weight * entropy[:, 0], log_beta) / np.trapezoid(weight, log_beta)
    return float(mean_entropy / np.log(2))


def unit_entropies(units: nap.TsGroup, epochs: nap.IntervalSet) -> pd.DataFrame:
    """Compute each unit's spike-word entropy in the epochs, by nsb_entropy.

    relative_entropy divides by the entropy of independent bins at the unit's spike probability:
    1 means no temporal structure, below 1 structured timing (refractoriness, bursts, rhythm);
    unlike entropy_rate it does not grow with the firing rate.

    Returns
    -------
    pd.DataFrame
        Per unit: spike_probability (fraction of bins with a spike), entropy_rate (bits/s),
        relative_entropy (NaN without spikes).
    """
    # passed explicitly: spike_words' defaults are fixed when it is defined, these are read now
    words = spike_words(units, epochs, BIN_SIZE, WORD_LENGTH)
    # the words' bits, one per bin: the fraction of bins with a spike
    spike_probability = (words[:, :, np.newaxis] >> np.arange(WORD_LENGTH) & 1).mean(axis=(0, 2))
    word_entropy = np.array(
        [nsb_entropy(np.bincount(unit_words), 2**WORD_LENGTH) for unit_words in words.T]
    )
    independent = WORD_LENGTH * sp.stats.entropy([spike_probability, 1 - spike_probability], base=2)
    return pd.DataFrame(
        {
            "spike_probability": spike_probability,
            "entropy_rate": word_entropy / (WORD_LENGTH * BIN_SIZE),
            "relative_entropy": word_entropy / np.where(independent > 0, independent, np.nan),
        },
        index=pd.Index(units.index, name="unit"),
    )


# %% exploration: one session, one brain area
session = Session(session_folders[0])
epochs = segment_epochs(session.trials, SEGMENT_EVENTS, MAX_SEGMENT_DURATION)
simple = unit_entropies(get_units_by_area(session, 1), epochs)

# %% entire analysis
# for each session and each brain area: entropy of every unit's spike words, from stimulus
# presentation to trial end
if RERUN:
    all_dfs = []
    for session_folder in tqdm(session_folders):
        session = Session(session_folder)
        epochs = segment_epochs(session.trials, SEGMENT_EVENTS, MAX_SEGMENT_DURATION)
        for brain_area in BRAIN_AREAS:
            area_df = unit_entropies(get_units_by_area(session, int(brain_area)), epochs)
            area_df = area_df.reset_index()
            area_df["brain_area"] = brain_area
            area_df["recording"] = session_folder.name
            all_dfs.append(area_df)

    results = pd.concat(all_dfs, ignore_index=True)
    results.to_parquet(RESULTS_FILE)
else:
    results = pd.read_parquet(RESULTS_FILE)

# %% check: entropy rate follows the spike probability, the relative entropy should not
fig, axes = plt.subplots(ncols=2, figsize=(9, 3.5), layout="constrained")
for axis, value in zip(axes, ["entropy_rate", "relative_entropy"]):
    sns.scatterplot(
        data=results,
        x="spike_probability",
        y=value,
        hue="brain_area",
        palette=BRAIN_AREA_COLORS,
        s=6,
        ax=axis,
    )

# %% per brain area, mean and 95% C.I. over units
fig, axes = plt.subplots(ncols=2, figsize=(7, 3.5), layout="constrained")
for axis, value in zip(axes, ["entropy_rate", "relative_entropy"]):
    sns.barplot(
        data=results,
        x="brain_area",
        y=value,
        hue="brain_area",
        palette=BRAIN_AREA_COLORS,
        legend=False,
        ax=axis,
    )

axes[1].set_ylim(0.9, 1)

# %% report and stats: relative entropy, mean and 95% CI per brain area over recordings, paired tests
report(results, "relative_entropy", subject="recording")

# %% Answer
"""
Answer: not enough data / no differences

relative_entropy, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.957 [0.951, 0.963] (n = 18)
  brain_area 2: 0.955 [0.946, 0.965] (n = 18)
  brain_area 3: 0.925 [0.918, 0.933] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.97
  brain_area 1 vs 3: p = 0.00032
  brain_area 2 vs 3: p = 0.0005
"""
