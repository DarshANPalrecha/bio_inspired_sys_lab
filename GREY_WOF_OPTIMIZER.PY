import numpy as np


def grey_wolf_optimizer(
    obj_func,
    dim: int,
    bounds: tuple[float, float],
    n_wolves: int = 30,
    max_iter: int = 100,
    seed: int = 42,
):
    """Minimizes an objective function using Grey Wolf Optimization (GWO)."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds

    # Initialize pack positions randomly within bounds
    positions = rng.uniform(lb, ub, size=(n_wolves, dim))

    # Initialize Alpha, Beta, and Delta leaders
    alpha_pos = np.zeros(dim)
    alpha_score = np.inf

    beta_pos = np.zeros(dim)
    beta_score = np.inf

    delta_pos = np.zeros(dim)
    delta_score = np.inf

    convergence_curve = np.zeros(max_iter)

    for t in range(max_iter):
        # 1. Evaluate fitness of all wolves
        for i in range(n_wolves):
            # Enforce search space boundaries
            positions[i] = np.clip(positions[i], lb, ub)
            fitness = obj_func(positions[i])

            # Update Alpha, Beta, and Delta hierarchy
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # Linearly decrease parameter 'a' from 2 to 0 (exploration -> exploitation)
        a = 2.0 - t * (2.0 / max_iter)

        # 2. Vectorized position update for all Omega wolves simultaneously
        r1 = rng.random((n_wolves, dim))
        r2 = rng.random((n_wolves, dim))
        A1 = 2.0 * a * r1 - a
        C1 = 2.0 * r2
        X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - positions)

        r1 = rng.random((n_wolves, dim))
        r2 = rng.random((n_wolves, dim))
        A2 = 2.0 * a * r1 - a
        C2 = 2.0 * r2
        X2 = beta_pos - A2 * np.abs(C2 * beta_pos - positions)

        r1 = rng.random((n_wolves, dim))
        r2 = rng.random((n_wolves, dim))
        A3 = 2.0 * a * r1 - a
        C3 = 2.0 * r2
        X3 = delta_pos - A3 * np.abs(C3 * delta_pos - positions)

        # Average guidance from the top three leaders
        positions = (X1 + X2 + X3) / 3.0
        convergence_curve[t] = alpha_score

    return alpha_pos, alpha_score, convergence_curve


# --- Example Usage (Sphere Benchmark Function) ---
if __name__ == "__main__":

    def sphere_function(x: np.ndarray) -> float:
        return float(np.sum(x**2))

    best_pos, best_score, history = grey_wolf_optimizer(
        obj_func=sphere_function,
        dim=10,
        bounds=(-100.0, 100.0),
        n_wolves=30,
        max_iter=200,
    )

    print(f"Best Fitness Score: {best_score:.6e}")
    print(f"Best Solution Vector:\n{np.round(best_pos, 5)}")

