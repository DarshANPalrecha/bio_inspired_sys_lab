from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def filter_candidate_genes(
    X: np.ndarray,
    y: np.ndarray,
    gene_names: np.ndarray,
    top_k: int = 100,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Step 1: Fast univariate differential expression filter (Disease vs. Healthy)."""
    X_disease = X[y == 1]
    X_healthy = X[y == 0]

    log2_fc = np.mean(X_disease, axis=0) - np.mean(X_healthy, axis=0)
    _, p_vals = stats.ttest_ind(X_disease, X_healthy, axis=0, equal_var=False)
    fdr = stats.false_discovery_control(np.nan_to_num(p_vals, nan=1.0))

    de_df = pd.DataFrame(
        {
            "gene": gene_names,
            "log2FC": log2_fc,
            "p_value": p_vals,
            "fdr": fdr,
            "abs_log2FC": np.abs(log2_fc),
        }
    ).sort_values(["fdr", "abs_log2FC"], ascending=[True, False])

    selected_idx = de_df.index[:top_k].to_numpy()
    return X[:, selected_idx], gene_names[selected_idx], de_df.head(top_k)


def extract_disease_signature_bgwo(
    X_sub: np.ndarray,
    y: np.ndarray,
    gene_names_sub: np.ndarray,
    n_wolves: int = 20,
    max_iter: int = 30,
    alpha_weight: float = 0.95,
    seed: int = 42,
) -> tuple[list[str], float]:
    """Step 2: Parallel Binary GWO to find a minimal, predictive gene signature."""
    rng = np.random.default_rng(seed)
    dim = X_sub.shape[1]

    # Initialize binary gene masks {0, 1}
    positions = rng.integers(0, 2, size=(n_wolves, dim)).astype(float)

    alpha_pos = np.zeros(dim)
    alpha_score = np.inf
    beta_pos = np.zeros(dim)
    beta_score = np.inf
    delta_pos = np.zeros(dim)
    delta_score = np.inf

    clf = LogisticRegression(solver="liblinear", random_state=seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def evaluate_wolf(mask: np.ndarray) -> float:
        selected = mask > 0.5
        n_selected = int(np.sum(selected))
        if n_selected == 0:
            return 1.0  # Penalize empty gene set

        # 3-fold CV classification error + panel size penalty
        acc = cross_val_score(clf, X_sub[:, selected], y, cv=cv).mean()
        error_rate = 1.0 - acc
        size_ratio = n_selected / dim
        return alpha_weight * error_rate + (1.0 - alpha_weight) * size_ratio

    with ThreadPoolExecutor() as executor:
        for t in range(max_iter):
            # Parallel fitness evaluation across the wolf pack
            fitness_vals = list(executor.map(evaluate_wolf, positions))

            for i, fitness in enumerate(fitness_vals):
                if fitness < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = fitness, positions[i].copy()
                elif fitness < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = fitness, positions[i].copy()
                elif fitness < delta_score:
                    delta_score, delta_pos = fitness, positions[i].copy()

            a = 2.0 - t * (2.0 / max_iter)

            # Continuous GWO position update
            A1 = 2.0 * a * rng.random((n_wolves, dim)) - a
            C1 = 2.0 * rng.random((n_wolves, dim))
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - positions)

            A2 = 2.0 * a * rng.random((n_wolves, dim)) - a
            C2 = 2.0 * rng.random((n_wolves, dim))
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - positions)

            A3 = 2.0 * a * rng.random((n_wolves, dim)) - a
            C3 = 2.0 * rng.random((n_wolves, dim))
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - positions)

            continuous_step = (X1 + X2 + X3) / 3.0

            # Sigmoid transfer function to map continuous steps to binary {0, 1}
            prob = 1.0 / (1.0 + np.exp(-10.0 * (continuous_step - 0.5)))
            positions = (rng.random((n_wolves, dim)) < prob).astype(float)

    final_genes = gene_names_sub[alpha_pos > 0.5].tolist()
    return final_genes, alpha_score


# --- Example Usage (Synthetic Disease vs. Healthy Cohort) ---
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples, n_genes = 120, 1_000
    y = np.array([0] * 60 + [1] * 60)  # 60 Healthy, 60 Disease

    X = rng.normal(loc=5.0, scale=1.0, size=(n_samples, n_genes))
    # Inject true disease signal into the first 8 genes
    X[y == 1, :5] += 2.2  # Up-regulated disease markers
    X[y == 1, 5:8] -= 2.0  # Down-regulated disease markers

    genes = np.array([f"GENE_{i:04d}" for i in range(n_genes)])

    # 1. Pre-filter top 50 differentially expressed candidates
    X_filtered, genes_filtered, de_table = filter_candidate_genes(
        X, y, genes, top_k=50
    )

    # 2. Extract compact disease gene signature via BGWO
    signature_genes, best_loss = extract_disease_signature_bgwo(
        X_filtered, y, genes_filtered, n_wolves=20, max_iter=25
    )

    print(f"Optimal Signature Size: {len(signature_genes)} genes")
    print(f"Selected Disease Signature: {signature_genes}")
    print("\nTop Differential Expression Stats:")
    print(
        de_table[de_table["gene"].isin(signature_genes)][
            ["gene", "log2FC", "fdr"]
        ]
    )

