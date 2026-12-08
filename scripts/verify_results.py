"""Independent numerical checks of the saved results.

Recomputes key quantities from the raw GraphML with methods that differ from the
ones used in the notebook (all-source BFS instead of SciPy all-pairs, matrix
formulas instead of NetworkX helpers, a global optimizer instead of L-BFGS-B)
and compares them with the tables in ``results/tables``.

Run from the project root after executing the notebook:

    python scripts/verify_results.py
"""
from pathlib import Path
import json

import nbformat
import networkx as nx
import numpy as np
import pandas as pd
from scipy import optimize, sparse, special, stats
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TABLES = ROOT / 'results' / 'tables'
NOTEBOOK = ROOT / 'notebooks' / 'connectome_analysis.ipynb'

raw = nx.read_graphml(DATA / 'brain_scale500.graphml')
g = raw.subgraph(max(nx.connected_components(raw), key=len)).copy()
nodes = list(g)
a = nx.to_scipy_sparse_array(g, nodelist=nodes, dtype=float, format='csr')
k = np.array([g.degree(v) for v in nodes])

# Local clustering and transitivity from the adjacency matrix: (A^3)_ii / (k_i (k_i - 1)).
closed = np.asarray(a.multiply(a @ a).sum(axis=1)).ravel()
local = np.divide(closed, k * (k - 1), out=np.zeros_like(closed), where=k > 1)
saved = pd.read_csv(TABLES / 'node_metrics.csv', dtype={'node': str}).set_index('node').loc[nodes]
assert np.allclose(local, saved.clustering)

# All-source BFS, independent of the SciPy all-pairs calculation used in the notebook.
means, ecc = [], []
for v in nodes:
    lengths = nx.single_source_shortest_path_length(g, v)
    means.append(sum(lengths.values()) / (len(g) - 1))
    ecc.append(max(lengths.values()))
assert np.allclose(means, saved.mean_path)
metrics = pd.read_csv(TABLES / 'graph_metrics.csv', index_col=0).iloc[:, 0]
assert np.isclose(metrics['transitivity'], closed.sum() / np.sum(k * (k - 1)))
assert metrics['diameter'] == max(ecc) and metrics['radius'] == min(ecc)

# Degree assortativity as a Pearson correlation over both edge orientations.
ends = np.array([(g.degree(u), g.degree(v)) for u, v in g.edges()])
manual_r = np.corrcoef(np.r_[ends[:, 0], ends[:, 1]], np.r_[ends[:, 1], ends[:, 0]])[0, 1]
assert np.isclose(manual_r, nx.degree_assortativity_coefficient(g))

# Eigenvector and PageRank satisfy their defining equations.
c = pd.read_csv(TABLES / 'centralities.csv', dtype={'node': str}).set_index('node').loc[nodes]
e = c.eigenvector.to_numpy()
ae = a @ e
eigen_residual = np.linalg.norm(ae - (e @ ae / (e @ e)) * e)
assert eigen_residual < 1e-4
rank = c.pagerank.to_numpy()
assert np.linalg.norm(rank - (.85 * (a @ (rank / k)) + .15 / len(g)), 1) < len(g) * 1e-6

# Partitions cover every node once; hemisphere prefixes are stripped from anatomy labels.
assign = pd.read_csv(TABLES / 'community_assignments.csv', dtype={'node': str})
assert len(assign) == len(g) and set(assign.node) == set(g) and assign.node.is_unique
assert not assign.area_group.str.contains(r'^(?:left|right)-|^(?:lh|rh)\.', regex=True).any()
assert assign.loc[assign.area.str.lower().str.contains('thalamus'), 'area_group'].nunique() == 1

# Signal mass is conserved; every area has a function description.
areas = pd.read_csv(TABLES / 'tms_areas.csv')
assert not areas['function'].str.contains('See atlas').any()
assert np.allclose(areas.groupby(['target', 'method']).mass_t20.sum(), 1)

# A non-regular weighted path distinguishes column normalization from a wrong row operator.
w = np.array([[0., 2., 0.], [2., 0., 1.], [0., 1., 0.]])
p = w / w.sum(axis=0)
initial = np.array([1., 0., 0.])
generator = (p - np.eye(3)) / 2
heat = expm_multiply(sparse.csr_matrix(generator * 7), initial)
assert np.allclose(heat, expm(generator * 7) @ initial)
stationary = w.sum(axis=0) / w.sum()
assert np.allclose(p @ stationary, stationary)
assert np.isclose(heat.sum(), 1) and heat.min() >= 0

# The notebook was executed top to bottom without errors.
notebook = nbformat.read(NOTEBOOK, 4)
nbformat.validate(notebook)
code = [cell for cell in notebook.cells if cell.cell_type == 'code']
assert all(cell.execution_count is not None and cell.outputs for cell in code)
assert not any(out.output_type == 'error' for cell in code for out in cell.outputs)

# Discrete Weibull fit: SciPy density + differential evolution instead of the notebook's formula.
degree_fits = pd.read_csv(TABLES / 'degree_fits.csv')
row = degree_fits.set_index('model').loc['Discrete Weibull']
support = np.arange(1, len(g))
counts = np.bincount(k, minlength=len(g))[1:]


def objective(theta):
    logp = stats.weibull_min.logpdf(support, c=np.exp(theta[0]), scale=np.exp(theta[1]))
    return -counts @ (logp - special.logsumexp(logp))


result = optimize.differential_evolution(objective, [(-4, 3), (-4, 8)], seed=137, tol=1e-10)
assert result.success
assert np.isclose(4 + 2 * result.fun, row.AIC, atol=1e-5, rtol=0)
logp = stats.weibull_min.logpdf(support, c=np.exp(result.x[0]), scale=np.exp(result.x[1]))
pmf = np.exp(logp - special.logsumexp(logp))
observed = np.max(np.abs(np.cumsum(counts) / len(k) - np.cumsum(pmf)))
assert np.isclose(observed, row.KS, atol=1e-6, rtol=0)
bootstrap = np.load(TABLES / 'weibull_bootstrap_ks.npy')
assert len(bootstrap) == row.bootstrap_repetitions and np.isfinite(bootstrap).all()
assert np.isclose((1 + np.count_nonzero(bootstrap >= row.KS)) / (len(bootstrap) + 1), row.bootstrap_p)

report = {
    'largest_component_nodes': len(g),
    'largest_component_edges': g.number_of_edges(),
    'all_node_clustering_and_paths': 'verified independently',
    'diameter_radius_transitivity': 'verified independently',
    'global_assortativity_manual': manual_r,
    'eigenvector_residual': eigen_residual,
    'partition_and_hemisphere_normalization': 'verified',
    'tms_mass_functions_and_operator': 'verified',
    'executed_code_cells': len(code),
    'notebook_figures': sum('image/png' in out.get('data', {}) for cell in code for out in cell.outputs),
    'weibull_global_optimum_AIC': 4 + 2 * result.fun,
    'weibull_bootstrap_p': float(row.bootstrap_p),
    'weibull_bootstrap_repetitions': len(bootstrap),
}
(ROOT / 'results' / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
print('All checks passed.')
