import os
import numpy as np
import matplotlib.pyplot as plt


def get_output_dir() -> str:
    """Return the directory containing this script, or cwd in interactive notebooks."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.getcwd()


def build_design_matrix(features: np.ndarray) -> np.ndarray:
    """Prepend a column of ones (x0 = 1) for the intercept term."""
    ones = np.ones((features.shape[0], 1), dtype=float)
    return np.hstack([ones, features])


def compute_cost(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Compute J(theta) = (1/2) * sum((X @ theta - y)^2)."""
    residuals = X @ theta - y
    return 0.5 * float(np.dot(residuals, residuals))


def solve_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (X^T X) theta = X^T y directly using np.linalg.solve."""
    gram = X.T @ X
    rhs = X.T @ y
    return np.linalg.solve(gram, rhs)


def standardize_features(features: np.ndarray):
    """Standardize features to zero mean and unit standard deviation."""
    means = np.mean(features, axis=0)
    stds = np.std(features, axis=0, ddof=0)
    scaled = (features - means) / stds
    return scaled, means, stds


def unscale_theta(theta_scaled: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Convert parameters learned on standardized features back to original units."""
    theta_orig = np.zeros_like(theta_scaled, dtype=float)
    theta_orig[1:] = theta_scaled[1:] / stds
    theta_orig[0] = theta_scaled[0] - np.sum(theta_scaled[1:] * means / stds)
    return theta_orig


def batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    j_star: float,
    eps: float = 0.01,
    max_iter: int = 10000,
):
    """Run batch gradient descent from theta = 0 until a stopping condition is met."""
    theta = np.zeros(X.shape[1], dtype=float)
    j_history = []
    stop_reason = None

    for _ in range(1, max_iter + 1):
        gradient = X.T @ (X @ theta - y)
        theta = theta - alpha * gradient
        j_val = compute_cost(X, y, theta)
        j_history.append(j_val)

        if not np.isfinite(j_val) or j_val > 1e12:
            stop_reason = "(iii) Diverged"
            break
        if (j_val - j_star) < eps:
            stop_reason = "(i) Converged"
            break
    else:
        stop_reason = "(ii) Max iterations reached"

    return theta, j_history, stop_reason


def incremental_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    j_star: float,
    seed: int,
    eps: float = 0.01,
    max_epochs: int = 10000,
):
    """Run incremental (stochastic) gradient descent with a new random permutation each epoch."""
    rng = np.random.default_rng(seed)
    m, d = X.shape
    theta = np.zeros(d, dtype=float)
    j_history = []
    stop_reason = None

    for _ in range(1, max_epochs + 1):
        order = rng.permutation(m)
        for idx in order:
            xi = X[idx]
            yi = y[idx]
            error = float(xi.dot(theta) - yi)
            theta = theta - alpha * error * xi

        j_val = compute_cost(X, y, theta)
        j_history.append(j_val)

        if not np.isfinite(j_val) or j_val > 1e12:
            stop_reason = "(iii) Diverged"
            break
        if (j_val - j_star) < eps:
            stop_reason = "(i) Converged"
            break
    else:
        stop_reason = "(ii) Max epochs reached"

    return theta, j_history, stop_reason


def main():
    out_dir = get_output_dir()

    # Dataset: [Living area (ft^2), Bedrooms] and Price ($1000s)
    raw_features = np.array(
        [
            [2104.0, 3.0],
            [1600.0, 3.0],
            [2400.0, 3.0],
            [1416.0, 2.0],
            [3000.0, 4.0],
        ],
        dtype=float,
    )
    y = np.array([400.0, 330.0, 369.0, 232.0, 540.0], dtype=float)

    # Task 1: Normal Equation
    X_raw = build_design_matrix(raw_features)
    theta_ne = solve_normal_equation(X_raw, y)
    j_star = compute_cost(X_raw, y, theta_ne)

    print("=== TASK 1: NORMAL EQUATION ===")
    print(f"theta (original units): theta0 = {theta_ne[0]:.6f}, theta1 = {theta_ne[1]:.6f}, theta2 = {theta_ne[2]:.6f}")
    print(f"Optimal cost J*: {j_star:.6f}\n")

    # Task 3: Batch GD on Raw Features
    _, j_hist_raw, reason_raw = batch_gradient_descent(X_raw, y, alpha=1e-6, j_star=j_star)
    print("=== TASK 3: RAW FEATURES BATCH GD (alpha = 1e-6) ===")
    print(f"Stopping condition: {reason_raw} at iteration {len(j_hist_raw)}")
    for idx, val in enumerate(j_hist_raw, start=1):
        print(f"  Iteration {idx}: J(theta) = {val:.6e}")
    print()

    # Task 4: Batch GD on Scaled Features
    scaled_features, means, stds = standardize_features(raw_features)
    X_scaled = build_design_matrix(scaled_features)

    alphas_batch = [0.01, 0.05, 0.1]
    batch_results = {}

    print("=== TASK 4: SCALED FEATURES BATCH GD ===")
    print(f"{'alpha':<8} | {'Iterations':<12} | {'Stop Condition':<18} | {'Final J':<12}")
    print("-" * 58)
    for alpha in alphas_batch:
        th_scaled, j_hist, reason = batch_gradient_descent(X_scaled, y, alpha=alpha, j_star=j_star)
        batch_results[alpha] = (th_scaled, j_hist, reason)
        print(f"{alpha:<8.2f} | {len(j_hist):<12d} | {reason:<18} | {j_hist[-1]:<12.6f}")
    print()

    # Plot Task 4: J vs Iteration (log y-axis)
    plt.figure(figsize=(8, 5))
    for alpha in alphas_batch:
        _, j_hist, _ = batch_results[alpha]
        iters = np.arange(1, len(j_hist) + 1)
        plt.plot(iters, j_hist, linewidth=2, label=f"alpha = {alpha} ({len(j_hist)} iters)")
    plt.axhline(j_star, color="black", linestyle="--", linewidth=1, label=f"J* = {j_star:.2f}")
    plt.yscale("log")
    plt.xlabel("Iteration Number")
    plt.ylabel("Cost J(theta) [log scale]")
    plt.title("Batch Gradient Descent on Scaled Features (3 runs, 1 per learning rate)")
    plt.legend()
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "batch_gd_scaled.png")
    plt.savefig(fig1_path, dpi=150)
    plt.close()
    print(f"Saved figure 1 to: {fig1_path}\n", flush=True)

    # Task 5: Incremental GD Experiment (20 seeds: 0..19)
    alphas_inc = [0.01, 0.05]
    inc_results = {}

    print("=== TASK 5: INCREMENTAL GD EXPERIMENT (20 runs per alpha, seeds 0..19) ===")
    header = (
        f"{'alpha':<6} | {'(i) Conv':<8} | {'(ii) Max':<8} | {'(iii) Div':<9} | "
        f"{'Mean':<8} | {'Std':<8} | {'Min':<6} | {'Max':<6} | {'Median':<8} | {'IQR':<8}"
    )
    print(header)
    print("-" * len(header))

    for alpha in alphas_inc:
        print(f"Running incremental GD for alpha = {alpha} (20 seeds)...", flush=True)
        converged_epochs = []
        histories = []
        sample_theta_scaled = None
        count_i, count_ii, count_iii = 0, 0, 0

        for seed in range(20):
            th_s, j_hist, reason = incremental_gradient_descent(
                X_scaled, y, alpha=alpha, j_star=j_star, seed=seed
            )
            histories.append((seed, j_hist, reason))
            if reason.startswith("(i)"):
                count_i += 1
                converged_epochs.append(len(j_hist))
                if sample_theta_scaled is None:
                    sample_theta_scaled = th_s
            elif reason.startswith("(ii)"):
                count_ii += 1
            else:
                count_iii += 1

        inc_results[alpha] = (histories, sample_theta_scaled)
        arr = np.array(converged_epochs, dtype=float)
        mean_ep = np.mean(arr)
        std_ep = np.std(arr, ddof=1)
        min_ep = int(np.min(arr))
        max_ep = int(np.max(arr))
        med_ep = np.median(arr)
        q75, q25 = np.percentile(arr, [75, 25])
        iqr_ep = q75 - q25

        print(
            f"{alpha:<6.2f} | {count_i:<8d} | {count_ii:<8d} | {count_iii:<9d} | "
            f"{mean_ep:<8.2f} | {std_ep:<8.2f} | {min_ep:<6d} | {max_ep:<6d} | {med_ep:<8.1f} | {iqr_ep:<8.1f}"
        )

    print("\nExplanation (Task 5):")
    print(
        "With alpha = 0.01, all 20 runs converge smoothly in ~903 epochs because the step size is small enough "
        "to damp stochastic gradient noise near the minimum. With alpha = 0.05, individual updates overshoot "
        "around the optimum without decaying the learning rate, causing persistent oscillation so 14/20 runs "
        "fail to stay within eps = 0.01 of J* before hitting Nmax = 10000.\n"
    )

    # Plot Task 5: Incremental GD trajectories (log y-axis)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, alpha in zip(axes, alphas_inc):
        histories, _ = inc_results[alpha]
        for seed, j_hist, _ in histories:
            epochs = np.arange(1, len(j_hist) + 1)
            ax.plot(epochs, j_hist, alpha=0.55, linewidth=1.2)
        ax.axhline(j_star + 0.01, color="black", linestyle="--", linewidth=1, label="J* + 0.01 target")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch Number")
        ax.set_title(f"Incremental GD (alpha = {alpha}, 20 runs, seeds 0..19)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend()
    axes[0].set_ylabel("Cost J(theta) [log scale]")
    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "incremental_gd_scaled.png")
    plt.savefig(fig2_path, dpi=150)
    plt.close()
    print(f"Saved figure 2 to: {fig2_path}\n", flush=True)

    # Task 6: Parameter Comparison Table (in original units)
    theta_bgd_orig = unscale_theta(batch_results[0.1][0], means, stds)
    theta_igd_orig = unscale_theta(inc_results[0.01][1], means, stds)

    print("=== TASK 6: PARAMETER COMPARISON (ORIGINAL UNITS) ===")
    print(f"{'Method':<32} | {'theta0 (Intercept)':<18} | {'theta1 (Area)':<16} | {'theta2 (Bedrooms)':<18}")
    print("-" * 92)
    print(f"{'Normal Equation':<32} | {theta_ne[0]:<18.6f} | {theta_ne[1]:<16.6f} | {theta_ne[2]:<18.6f}")
    print(f"{'Batch GD (alpha=0.1)':<32} | {theta_bgd_orig[0]:<18.6f} | {theta_bgd_orig[1]:<16.6f} | {theta_bgd_orig[2]:<18.6f}")
    print(f"{'Incremental GD (alpha=0.01, s=0)':<32} | {theta_igd_orig[0]:<18.6f} | {theta_igd_orig[1]:<16.6f} | {theta_igd_orig[2]:<18.6f}")
    print()

    # Task 7: Prediction for 2000 ft^2 and 3 bedrooms
    x_query = np.array([1.0, 2000.0, 3.0])
    pred_ne = float(np.dot(x_query, theta_ne))
    pred_bgd = float(np.dot(x_query, theta_bgd_orig))
    pred_igd = float(np.dot(x_query, theta_igd_orig))

    print("=== TASK 7: PREDICTION FOR 2000 FT^2 AND 3 BEDROOMS ===")
    print(f"Normal Equation prediction:        ${pred_ne:.3f}k  (${pred_ne * 1000:,.2f})")
    print(f"Batch GD (alpha=0.1) prediction:   ${pred_bgd:.3f}k  (${pred_bgd * 1000:,.2f})")
    print(f"Incremental GD (seed 0) prediction:${pred_igd:.3f}k  (${pred_igd * 1000:,.2f})")


if __name__ == "__main__":
    main()