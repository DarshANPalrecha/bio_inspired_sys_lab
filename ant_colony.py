from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def ant_colony_gene_selection(
    X: np.ndarray,
    y: np.ndarray,
    gene_names: np.ndarray,
    n_ants: int = 20,
    max_iter: int = 25,
    n_select: int = 8,
    alpha: float = 1.0,  # Pheromone weight
    beta: float = 2.0,  # Heuristic (F-score) weight
    rho: float = 0.2,  # Pheromone evaporation rate
    q: float = 1.0,  # Pheromone deposit constant
    seed: int = 42,
) -> tuple[list[str], float, np.ndarray]:
    """Selects a fixed-size disease gene signature using Parallel Ant Colony Optimization."""
    rng = np.random.default_rng(seed)
    n_genes = X.shape[1]

    # 1. Compute heuristic desirability (normalized ANOVA F-scores)
    f_scores, _ = f_classif(X, y)
    f_scores = np.nan_to_num(f_scores, nan=1e-6)
    heuristic = f_scores / np.max(f_scores) + 1e-6

    # 2. Initialize uniform pheromone levels across all genes
    pheromone = np.ones(n_genes, dtype=float)

    best_genes_idx = np.array([], dtype=int)
    best_accuracy = 0.0
    history = np.zeros(max_iter)

    clf = LogisticRegression(solver="liblinear", random_state=seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def evaluate_ant(gene_indices: np.ndarray) -> float:
        return float(
            cross_val_score(clf, X[:, gene_indices], y, cv=cv).mean()
        )

    with ThreadPoolExecutor() as executor:
        for t in range(max_iter):
            # Transition probability for selecting each gene
            weights = (pheromone**alpha) * (heuristic**beta)
            probs = weights / np.sum(weights)

            # Each ant samples 'n_select' distinct genes without replacement
            ant_subsets = [
                rng.choice(n_genes, size=n_select, replace=False, p=probs)
                for _ in range(n_ants)
            ]

            # Evaluate all ants in parallel
            accuracies = list(executor.map(evaluate_ant, ant_subsets))

            # Track global best gene panel
            iter_best_idx = int(np.argmax(accuracies))
            if accuracies[iter_best_idx] > best_accuracy:
                best_accuracy = accuracies[iter_best_idx]
                best_genes_idx = ant_subsets[iter_best_idx].copy()

            # 3. Evaporate existing pheromones
            pheromone *= 1.0 - rho

            # 4. Deposit new pheromones proportional to ant accuracy
            for subset, acc in zip(ant_subsets, accuracies):
                # Reward top-performing ants exponentially
                pheromone[subset] += q * (acc**2)

            history[t] = best_accuracy

    selected_genes = gene_names[np.sort(best_genes_idx)].tolist()
    return selected_genes, best_accuracy, history


# --- Example Usage (Synthetic Disease Transcriptomics Dataset) ---
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples, n_genes = 120, 200
    y = np.array([0] * 60 + [1] * 60)

    X = rng.normal(loc=5.0, scale=1.0, size=(n_samples, n_genes))
    # Inject true disease signal into 8 specific biomarkers
    X[y == 1, :5] += 2.0
    X[y == 1, 5:8] -= 1.8

    genes = np.array([f"GENE_{i:03d}" for i in range(n_genes)])

    top_genes, best_acc, acc_curve = ant_colony_gene_selection(
        X=X,
        y=y,
        gene_names=genes,
        n_ants=20,
        max_iter=20,
        n_select=8,
    )

    print(f"Best 3-Fold CV Accuracy: {best_acc:.4f}")
    print(f"Selected Disease Biomarker Panel ({len(top_genes)} genes):")
    print(top_genes)
