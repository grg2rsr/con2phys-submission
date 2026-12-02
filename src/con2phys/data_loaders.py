"""Loading of a single recording session from disk into pynapple containers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pynapple as nap

SESSIONS_PATH = Path.home() / "data_local" / "con2phys"
# sampling rates from the dataset documentation; the files carry no timestamps
LFP_SAMPLING_RATE_HZ = 500.0
WAVEFORM_SAMPLING_RATE_HZ = 30000.0
TRIAL_METADATA_COLUMNS = ["variable_A", "variable_B", "variable_C", "stim_start", "outcome"]
UNLABELLED_BRAIN_AREA = -1


def get_session_folders(sessions_path: Path = SESSIONS_PATH) -> list[Path]:
    """List the numbered session folders in numeric order."""
    folders = [
        path for path in sessions_path.glob("[0-9]*") if path.is_dir() and path.name.isdigit()
    ]
    return sorted(folders, key=lambda path: int(path.name))


def _load_lfp(path: Path, recording: nap.IntervalSet) -> nap.TsdFrame:
    """Wrap one brain area's LFP file in a TsdFrame, one column per channel."""
    # the transposed memory map stays one: only indexed samples are read from disk
    samples = np.load(path, mmap_mode="r")
    times = np.arange(samples.shape[1]) / LFP_SAMPLING_RATE_HZ
    return nap.TsdFrame(t=times, d=samples.T, time_support=recording)


def _load_waveforms(path: Path, cluster_ids: np.ndarray) -> nap.TsdFrame:
    """Load the mean waveform per cluster, one column per cluster.

    Rows of waveforms.npy follow cluster_ids (from brain_area.npy). Time axis (s): the
    extraction window, not recording time.
    """
    waveforms = np.load(path)
    times = np.arange(waveforms.shape[1]) / WAVEFORM_SAMPLING_RATE_HZ
    return nap.TsdFrame(t=times, d=waveforms.T, columns=cluster_ids)


def _build_units(
    spike_times: np.ndarray,
    clusters: np.ndarray,
    brain_area: dict[str, np.ndarray],
    recording: nap.IntervalSet,
) -> nap.TsGroup:
    """Split the flat spike train into one Ts per cluster, with brain_area metadata."""
    # spikes are time sorted across clusters, so a stable sort by cluster id gives
    # contiguous blocks that are still time sorted
    order = np.argsort(clusters, kind="stable")
    cluster_ids, block_starts = np.unique(clusters[order], return_index=True)
    times_per_cluster = np.split(spike_times[order], block_starts[1:])

    # ready made Ts objects skip pynapple's per cluster re-sorting, which dominates loading
    trains = {
        int(cluster_id): nap.Ts(t=times, time_support=recording)
        for cluster_id, times in zip(cluster_ids, times_per_cluster)
    }

    # brain areas are listed per cluster in their own file, align them to the trains
    area_per_cluster = pd.Series(brain_area["brain_area"], index=brain_area["cluster_id"])
    areas = area_per_cluster.reindex(cluster_ids).fillna(UNLABELLED_BRAIN_AREA).astype(int)
    return nap.TsGroup(trains, time_support=recording, metadata={"brain_area": areas.to_numpy()})


class Session:
    """One recording session as pynapple containers.

    Attributes
    ----------
    recording
        The full recording, from the LFP length; time support of everything else.
    trials
        One interval per trial; variables A-C, stim_start and outcome as metadata. Trials
        with a missing start or end are dropped (pynapple warns).
    units
        Spike trains keyed by cluster id, brain_area (int) as metadata.
    waveforms
        Mean waveform per cluster, one column per cluster.
    lfp
        One memory-mapped TsdFrame per brain area, keyed "1", "2", "3"; ordered deepest
        channel first.
    """

    def __init__(self, path: Path | str) -> None:
        """Load all data files of one session folder."""
        self.path = Path(path).expanduser()

        # the leading unnamed column of the csv is the trial index
        trial_data = pd.read_csv(self.path / "trial_data.csv", index_col=0)
        self.trials = nap.IntervalSet(
            start=trial_data["trial_start"].to_numpy(),
            end=trial_data["trial_end"].to_numpy(),
            metadata=trial_data[TRIAL_METADATA_COLUMNS],
        )

        # one file per brain area, the number in its name becomes the key
        lfp_paths = {
            path.stem.removeprefix("lfp_"): path for path in sorted(self.path.glob("lfp_*.npy"))
        }

        # the LFP spans the whole recording, its length defines the common time support
        sample_count = np.load(next(iter(lfp_paths.values())), mmap_mode="r").shape[1]
        self.recording = nap.IntervalSet(start=0.0, end=sample_count / LFP_SAMPLING_RATE_HZ)
        self.lfp = {probe: _load_lfp(path, self.recording) for probe, path in lfp_paths.items()}

        # unlike the others, this file is a zero-dimensional object array wrapping a dict
        brain_area = np.load(self.path / "brain_area.npy", allow_pickle=True).item()
        self.units = _build_units(
            spike_times=np.load(self.path / "spikes.npy"),
            clusters=np.load(self.path / "clusters.npy"),
            brain_area=brain_area,
            recording=self.recording,
        )
        self.waveforms = _load_waveforms(self.path / "waveforms.npy", brain_area["cluster_id"])

    def __repr__(self) -> str:
        """Name the session and the size of its contents."""
        return (
            f"Session({self.path.name!r}: {len(self.units)} units, {len(self.trials)} trials, "
            f"{self.recording.end[0]:.0f} s)"
        )

    @property
    def stim_start(self) -> nap.Ts:
        """Stimulus onset times, one per trial."""
        return nap.Ts(t=np.asarray(self.trials["stim_start"]), time_support=self.recording)

    @property
    def outcome(self) -> nap.Ts:
        """Outcome times, one per trial."""
        return nap.Ts(t=np.asarray(self.trials["outcome"]), time_support=self.recording)
