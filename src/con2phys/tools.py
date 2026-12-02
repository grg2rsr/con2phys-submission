"""Analysis functions shared between several question scripts."""

import logging
from itertools import combinations

import numpy as np
import pandas as pd
import pynapple as nap
import scipy as sp
import sklearn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from statsmodels.stats.multitest import multipletests

from con2phys.data_loaders import LFP_SAMPLING_RATE_HZ, Session

_logger = logging.getLogger(__name__)

# trial segment name -> (event that starts it, event that ends it), columns of
# trials.as_dataframe()
SEGMENTS = {
    "trial start => stim start": ("start", "stim_start"),
    "stim start => outcome": ("stim_start", "outcome"),
    "outcome => trial end": ("outcome", "end"),
}


def get_units_by_area(session: Session, brain_area: int | str) -> nap.TsGroup:
    """Select the units of one brain area."""
    index = session.units.metadata.groupby("brain_area").get_group(brain_area).index
    return session.units[index]


def detect_mua(units: nap.TsGroup, peak_factor: float = 2) -> list[tuple[int, int]]:
    """Find unit pairs that share spikes, e.g. one neuron sorted twice.

    Parameters
    ----------
    peak_factor
        Flag a pair when its zero-lag 1 ms cross-correlogram bin exceeds this multiple of
        the mean of its two neighbours.
    """
    cc = nap.compute_crosscorrelogram(
        units,
        binsize=0.001,
        windowsize=0.01,
        norm=True,
    )
    combos = list(combinations(units.index, 2))
    shape = cc[combos[0]].shape
    center_index = shape[0] // 2
    bad_combos = []
    for combo in combos:
        if (
            cc[combo].iloc[center_index]
            > peak_factor
            * (cc[combo].iloc[center_index - 1] + cc[combo].iloc[center_index + 1])
            / 2
        ):
            bad_combos.append(combo)
    return bad_combos


def filter_units(
    units: nap.TsGroup,
    **mua_detection_params,
) -> nap.TsGroup:
    """Drop both units of every pair detect_mua flags; keyword arguments go to detect_mua."""
    bad_combos = detect_mua(units, **mua_detection_params)
    bad_units = set(np.array(bad_combos).flatten())
    good_indices = list(set(units.index) - set(bad_units))
    _logger.info(f"filtering out {len(bad_units)} units")

    return units[good_indices]


def jitter_units(units: nap.TsGroup, max_jitter: float = 0.1) -> nap.TsGroup:
    """Copy the units, shifting each spike by uniform noise within ±max_jitter s.

    Draws from numpy's global random state; spikes shifted past the time support are dropped.
    """
    units_jitter = nap.process.randomize.jitter_timestamps(units, max_jitter, keep_tsupport=True)
    units_jitter.set_info(brain_area=units.metadata["brain_area"])
    return units_jitter


def concatenate_epochs(units: nap.TsGroup, epochs: nap.IntervalSet) -> nap.TsGroup:
    """Glue non-overlapping epochs end to end, cutting out the time between them.

    For lag statistics (e.g. autocorrelograms) on epochs shorter than the lags, where plain
    restriction keeps the gaps and fakes a decay. Pairs across a join get a shortened lag.

    Returns
    -------
    nap.TsGroup
        Same ids and metadata, spike times (s) from 0 to the total epoch length; "rate"
        recomputed over that time.
    """
    lengths = epochs.end - epochs.start
    # how far each epoch moves back once the gaps before it are removed
    shifts = epochs.start - np.concatenate([[0], np.cumsum(lengths)[:-1]])
    restricted = units.restrict(epochs)

    def glue(spike_times: np.ndarray) -> np.ndarray:
        epoch_index = np.searchsorted(epochs.start, spike_times, side="right") - 1
        return spike_times - shifts[epoch_index]

    return nap.TsGroup(
        {unit: nap.Ts(glue(restricted[unit].t)) for unit in restricted.index},
        time_support=nap.IntervalSet(0, lengths.sum()),
        metadata=units.metadata.drop(columns="rate"),
    )


def segment_epochs(
    trials: nap.IntervalSet, events: tuple[str, str], max_duration: float
) -> nap.IntervalSet:
    """Cut one interval per trial from its first to its last event, e.g. a SEGMENTS value.

    events: two columns of trials.as_dataframe(). Keeps the trials' metadata. Left out: segments
    of max_duration (s) or longer, and trials missing an event.
    """
    first_event, last_event = events
    events = trials.as_dataframe()
    duration = events[last_event] - events[first_event]
    # a comparison with NaN is False, so trials missing an event drop out here
    kept = events[(duration > 0) & (duration < max_duration)]
    return nap.IntervalSet(
        start=kept[first_event].to_numpy(),
        end=kept[last_event].to_numpy(),
        metadata=kept.drop(columns=["start", "end"]).reset_index(drop=True),
    )


def strongest_band_channel(
    lfp: nap.TsdFrame, band: tuple[float, float], interval_size: float
) -> int:
    """Pick the LFP channel (column position) with the most power in band (Hz).

    Power: the power spectral density averaged over interval_size (s) segments, summed over band.
    """
    psd = nap.compute_mean_power_spectral_density(
        lfp, fs=LFP_SAMPLING_RATE_HZ, interval_size=interval_size
    )
    return int(np.argmax(psd.loc[band[0] : band[1]].sum()))


def binned_rates(
    units: nap.TsGroup, epochs: nap.IntervalSet, bin_size: float | None = None
) -> pd.DataFrame:
    """Bin firing rates from each interval's start (or once per interval), z-scored per unit.

    With bin_size (s), a bin cut short by the interval's end is dropped. Units without
    variance (e.g. silent) are dropped.

    Returns
    -------
    pd.DataFrame
        Rows: bins, indexed by the position of their interval in epochs. Columns: unit ids.
    """
    if bin_size is None:
        # without a bin size, pynapple counts once per interval
        rates = pd.DataFrame(
            units.count(ep=epochs).values / (epochs.end - epochs.start)[:, np.newaxis],
            index=pd.Index(np.arange(len(epochs)), name="interval"),
            columns=units.index,
        )
    else:
        # pynapple starts the bins at each interval's start and keeps a last bin of at least
        # half bin_size; its timestamps are the bin centres
        counts = units.count(bin_size, ep=epochs)
        interval = epochs.in_interval(counts).astype(int)
        complete = counts.t + bin_size / 2 <= epochs.end[interval] + 1e-9
        rates = pd.DataFrame(
            counts.values[complete] / bin_size,
            index=pd.Index(interval[complete], name="interval"),
            columns=units.index,
        )
    return rates.loc[:, rates.std() > 0].apply(sp.stats.zscore)


def decoding_accuracy(
    rates: pd.DataFrame,
    labels: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
    Cs: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> float:
    """Cross-validate an L2 logistic regression decoding trial labels; return balanced accuracy.

    Folds keep a trial's bins together, so the decoder cannot learn trials. Class weights keep
    chance at 0.5. The penalty is chosen from Cs by nested cross-validation on the training
    trials, since its best value depends on the number of units.

    Parameters
    ----------
    rates
        From binned_rates; rows are bins, indexed by trial.
    labels
        Binary, one per trial.
    n_folds, seed
        Folds of the outer and inner cross-validation, and the seed that splits trials.
    Cs
        Candidate inverse penalty strengths; smaller is stronger.
    """
    trial = rates.index.to_numpy()
    folds = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    decoder = LogisticRegressionCV(
        Cs=Cs,
        cv=folds,
        class_weight="balanced",
        scoring="balanced_accuracy",
        l1_ratios=(0.0,),  # L2 only; scikit-learn 1.9 sets the penalty type this way
        max_iter=1000,  # weak penalties need more iterations to converge
    )
    # routing hands the trial groups to the outer folds and to the decoder's inner folds
    with sklearn.config_context(enable_metadata_routing=True):
        return cross_val_score(
            decoder,
            rates,
            labels[trial],
            cv=folds,
            scoring="balanced_accuracy",
            params={"groups": trial},
        ).mean()


def report(
    results: pd.DataFrame,
    value: str,
    group: str = "brain_area",
    unit: str = "",
    interval: bool = True,
    subject: str | None = None,
) -> None:
    """Print mean, 95% CI and row count of a results column per group.

    CI: mean ± 1.96 SD / sqrt(n); NaN rows left out; for True/False the mean is the fraction True.

    Parameters
    ----------
    interval
        True prints the CI as [lower, upper], False as ± half-width.
    subject
        Column of the independent samples, e.g. "recording". Given, rows are first averaged per
        subject and group, the statistics run over subjects, and every pair of groups is
        compared by a Wilcoxon signed-rank test paired by subject, Holm-corrected.
    """
    if subject is not None:
        results = results.groupby([subject, group])[value].mean().reset_index()
    stats = results.groupby(group)[value].agg(["mean", "std", "count"])
    half_width = 1.96 * stats["std"] / np.sqrt(stats["count"])
    label, suffix = (f"{value} ({unit})", f" {unit}") if unit else (value, "")
    over = f", over {subject} means" if subject is not None else ""
    print(f"{label}, mean, 95% CI per {group}{over}")
    for name, mean, ci, count in zip(stats.index, stats["mean"], half_width, stats["count"]):
        ci_text = f"[{mean - ci:.3g}, {mean + ci:.3g}]" if interval else f"± {ci:.3g}"
        print(f"  {group} {name}: {mean:.3g} {ci_text}{suffix} (n = {count})")
    if subject is None:
        return

    paired = results.pivot(index=subject, columns=group, values=value)
    pairs = list(combinations(paired.columns, 2))
    # a subject missing either group drops out of that pair
    p_values = [sp.stats.wilcoxon(*paired[[a, b]].dropna().T.values).pvalue for a, b in pairs]
    print(f"Wilcoxon signed-rank, paired by {subject}, Holm-corrected")
    for (a, b), p in zip(pairs, multipletests(p_values, method="holm")[1]):
        print(f"  {group} {a} vs {b}: p = {p:.2g}")


def compute_cross_correlograms(
    units: nap.TsGroup | list[nap.TsGroup],
    bin_size: float = 0.005,
    window_size: float = 0.1,
    max_jitter: float = 0.1,  # Note: look into if this can be a parameter of window_size
    k: int = 5,
) -> pd.DataFrame:
    """Cross-correlate unit pairs, unnormalized, minus the mean of k jittered surrogates.

    Parameters
    ----------
    units
        One TsGroup: all pairs within it. A list of two: all pairs across them.
    bin_size, window_size, max_jitter
        In s; window_size is the half-width of the lag axis.

    Returns
    -------
    pd.DataFrame
        Index: lag (s). Columns: (reference id, target id). Values: target rate around
        reference spikes (Hz) minus surrogate; 0 means no interaction.
    """
    # pynapple's compute_crosscorrelogram takes either one TsGroup or a list of two
    cross_correlograms = nap.compute_crosscorrelogram(
        units,
        binsize=bin_size,
        windowsize=window_size,
        norm=False,
    )
    # jittering shifts each spike uniformly by up to +-max_jitter: correlations slower
    # than the jitter survive in the surrogate and cancel, faster ones are smeared out
    # and remain. Between two groups, jittering group 2 alone breaks their alignment.
    if type(units) is nap.TsGroup:
        for i in range(k):
            cross_correlograms -= (
                nap.compute_crosscorrelogram(
                    jitter_units(units, max_jitter),
                    binsize=bin_size,
                    windowsize=window_size,
                    norm=False,
                )
                / k
            )
    if type(units) is list:
        for i in range(k):
            cross_correlograms -= (
                nap.compute_crosscorrelogram(
                    [
                        units[0],
                        jitter_units(units[1], max_jitter),
                    ],
                    binsize=bin_size,
                    windowsize=window_size,
                    norm=False,
                )
                / k
            )

    return cross_correlograms


def compute_pairwise_interactions(
    cross_correlograms: pd.DataFrame,
    units_a: nap.TsGroup,
    units_b: nap.TsGroup | None = None,
    bin_size: float = 0.005,
) -> dict:
    """Score each pair: integral of |correlogram| over lags, divided by its geometric mean rate.

    Parameters
    ----------
    cross_correlograms
        From compute_cross_correlograms.
    units_a, units_b
        Groups of the reference and target units, with "rate" metadata (Hz). units_b None:
        both from units_a.
    bin_size
        In s, as used for the correlograms.

    Returns
    -------
    dict
        (reference id, target id) -> strength in s.
    """
    # within a single group of units, both partners of a pair come from units_a
    if units_b is None:
        units_b = units_a

    results = {}
    for combo in cross_correlograms.columns:
        # the integral of the signed, normed, corrected cross-correlogram
        geom_mean = np.sqrt(units_a["rate"][combo[0]] * units_b["rate"][combo[1]])
        metric = np.sum(np.abs(cross_correlograms[combo] / geom_mean)) * bin_size
        results[combo] = metric
    return results
