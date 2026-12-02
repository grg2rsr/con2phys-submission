# %% Question
"""
Q14. In which brain area is modularity the lowest? Use the entirety of the recording to answer
this question.

Answer: brain area 1, brain area 2, brain area 3, or not enough data / no differences

Report per row: mean, 95% C.I., units.
"""

# %% Methods
"""
Modularity of the network of excitatory monosynaptic couplings within each area.

one recording: per area with at least 5 units, a directed graph: units as nodes, an edge wherever the q09 coupling over the entire recording is positive, weighted by it. Louvain communities and their directed modularity (at most 1). No correction for graph size: across graphs, modularity does not follow the number of units.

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

import networkx as nx
from networkx.algorithms import community

from con2phys.data_loaders import Session, get_session_folders
from con2phys.tools import report

logging.basicConfig()

BRAIN_AREAS = ["1", "2", "3"]
BRAIN_AREA_COLORS = dict(zip(BRAIN_AREAS, sns.color_palette("husl", n_colors=3)))

session_folders = get_session_folders()

# rerun the entire analysis and store its results, or load the stored results
RERUN = True
RESULTS_FILE = Path(__file__).parent / "q14_results.pqt"

# %% parameters
# monosynaptic coupling of every directed unit pair, from q09 over the entire recording
COUPLING_FILE = Path(__file__).parent / "q09_results.pqt"
MIN_UNITS = 5  # smaller graphs are skipped (recording 7, brain area 2 has 2 units)
SEED = 0  # seeds the community search


# %% coupling graph and modularity
def coupling_graph(pairs: pd.DataFrame) -> nx.DiGraph:
    """Build a directed graph of the units from their excitatory (positive) coupling (q09).

    Every unit is a node, also one without excitatory coupling.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(pd.concat([pairs.source, pairs.target]).unique())
    excitatory = pairs[pairs.coupling > 0]
    graph.add_weighted_edges_from(zip(excitatory.source, excitatory.target, excitatory.coupling))
    return graph


def louvain_modularity(graph: nx.DiGraph) -> float:
    """Directed modularity (Leicht and Newman, at most 1) of the graph's Louvain communities."""
    communities = community.louvain_communities(graph, weight="weight", seed=SEED)
    return community.modularity(graph, communities, weight="weight")


# %% coupling table
coupling = pd.read_parquet(COUPLING_FILE)

# %% exploration: one recording, one brain area
graph = coupling_graph(coupling.query("recording == '2' and brain_area == '1'"))
simple = louvain_modularity(graph)

# %% excitatory coupling matrix, rows source, columns target
plt.matshow(nx.to_numpy_array(graph))

# %% entire analysis
# for each recording and each brain area with at least MIN_UNITS units: modularity of the graph
# of its units' excitatory coupling
if RERUN:
    rows = []
    for (recording, brain_area), pairs in tqdm(coupling.groupby(["recording", "brain_area"])):
        graph = coupling_graph(pairs)
        if graph.number_of_nodes() < MIN_UNITS:
            continue
        rows.append(
            {
                "recording": recording,
                "brain_area": str(brain_area),
                "units": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "modularity": louvain_modularity(graph),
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
    y="modularity",
    palette=BRAIN_AREA_COLORS,
)

# %%
sns.barplot(
    data=results,
    x="brain_area",
    y="modularity",
    hue="brain_area",
    palette=BRAIN_AREA_COLORS,
    legend=False,
)

# %% report and stats: mean and 95% CI per brain area over recordings, paired tests
report(results, "modularity", subject="recording")

# %% Answer
"""
Answer: not enough data / no differences

modularity, mean, 95% CI per brain_area, over recording means
  brain_area 1: 0.178 [0.156, 0.201] (n = 18)
  brain_area 2: 0.2 [0.16, 0.24] (n = 17)
  brain_area 3: 0.232 [0.184, 0.281] (n = 18)
Wilcoxon signed-rank, paired by recording, Holm-corrected
  brain_area 1 vs 2: p = 0.3
  brain_area 1 vs 3: p = 0.3
  brain_area 2 vs 3: p = 0.3
"""
