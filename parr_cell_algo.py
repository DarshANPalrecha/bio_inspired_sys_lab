from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse, stats


def compute_compound_signature(
    X_treated: sparse.spmatrix | np.ndarray,
    X_control: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    compound_id: str,
    dose: float,
) -> pd.DataFrame:
    """Computes log2FC and Welch's t-test p-values for one compound-dose perturbation."""
    if sparse.issparse(X_treated):
        X_treated = X_treated.toarray()
    if sparse.issparse(X_control):
        X_control = X_control.toarray()

    # Mean expression (assuming log1p-normalized counts)
    mean_treated = np.mean(X_treated, axis=0)
    mean_control = np.mean(X_control, axis=0)
    log2_fc = mean_treated - mean_control

    # Vectorized Welch's t-test across all genes simultaneously
    t_stat, p_vals = stats.ttest_ind(
        X_treated, X_control, axis=0, equal_var=False, nan_policy="omit"
    )

    return pd.DataFrame(
        {
            "compound": compound_id,
            "dose": dose,
            "gene": gene_names,
            "log2FC": log2_fc,
            "t_stat": t_stat,
            "p_value": p_vals,
            "n_cells": X_treated.shape[0],
        }
    )


def run_parallel_httr_screen(
    X: sparse.spmatrix | np.ndarray,
    obs: pd.DataFrame,
    gene_names: np.ndarray,
    compound_col: str = "compound",
    dose_col: str = "dose",
    control_label: str = "DMSO",
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Runs parallel differential expression using standard SciPy/Pandas structures."""
    # 1. Isolate shared vehicle control matrix
    ctrl_mask = (obs[compound_col] == control_label).to_numpy()
    X_control = X[ctrl_mask]

    # 2. Group cell row indices by (compound, dose)
    obs_indexed = obs[[compound_col, dose_col]].copy()
    obs_indexed["cell_idx"] = np.arange(len(obs))
    treated_df = obs_indexed[obs_indexed[compound_col] != control_label]

    tasks = []
    for (comp, dose), group in treated_df.groupby(
        [compound_col, dose_col], observed=True
    ):
        idx = group["cell_idx"].to_numpy()
        if len(idx) >= 3:
            tasks.append((X[idx], comp, dose))

    # 3. Execute across worker threads (NumPy/SciPy release the GIL for fast math)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                compute_compound_signature,
                X_t,
                X_control,
                gene_names,
                comp,
                dose,
            )
            for X_t, comp, dose in tasks
        ]
        results = [f.result() for f in futures]

    # 4. Combine results and apply Benjamini-Hochberg FDR correction
    full_results = pd.concat(results, ignore_index=True)
    full_results["fdr"] = full_results.groupby(["compound", "dose"])[
        "p_value"
    ].transform(
        lambda p: stats.false_discovery_control(np.nan_to_num(p, nan=1.0))
    )

    return full_results


# --- Example Usage (Sized for Browser Playground Limits) ---
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_cells, n_genes = 5_000, 500

    # Simulate sparse log-normalized expression matrix
    X_mock = sparse.random(
        n_cells, n_genes, density=0.15, format="csr", random_state=rng
    )

    compounds = ["DMSO"] + [f"COMP_{i:02d}" for i in range(1, 25)]
    obs = pd.DataFrame(
        {
            "compound": rng.choice(compounds, size=n_cells),
            "dose": rng.choice([0.1, 1.0, 10.0], size=n_cells),
        }
    )
    gene_names = np.array([f"GENE_{i}" for i in range(n_genes)])

    signatures_df = run_parallel_httr_screen(X_mock, obs, gene_names)
    print(signatures_df.sort_values("fdr").head(10))
