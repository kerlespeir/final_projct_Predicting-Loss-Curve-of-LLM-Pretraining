"""
fitting.py — Fit Momentum Law parameters Θ = (L₀, A, C, α) using Huber Loss.
L(s) = L₀ + A · S₁^{-α} - C · S₂
"""

import numpy as np
from scipy.optimize import minimize
from scipy.optimize import differential_evolution
from dataclasses import dataclass
from typing import Optional, Callable

from data_pipeline import LossCurve


# ── Model ──────────────────────────────────────────────────────────────────

def predict_loss(s1: np.ndarray, s2: np.ndarray,
                 L0: float, A: float, alpha: float, C: float) -> np.ndarray:
    """Compute predicted loss: L̂ = L₀ + A · S₁^{-α} - C · S₂."""
    # Ensure numerical stability for S₁^{-α}
    s1_safe = np.maximum(s1, 1e-12)
    return L0 + A * (s1_safe ** (-alpha)) - C * s2


# ── Huber Loss ─────────────────────────────────────────────────────────────

def huber_loss(residuals: np.ndarray, delta: float = 1e-3) -> float:
    """
    Huber loss: quadratic for |r| ≤ δ, linear for |r| > δ.
    Provides robustness to outliers.
    """
    abs_r = np.abs(residuals)
    quad_mask = abs_r <= delta
    lin_mask = ~quad_mask
    loss = np.zeros_like(abs_r)
    loss[quad_mask] = 0.5 * (abs_r[quad_mask] ** 2)
    loss[lin_mask] = delta * (abs_r[lin_mask] - 0.5 * delta)
    return np.mean(loss)


# ── Parameter Transform (unconstrained → constrained) ─────────────────────

def pack_params(L0: float, A: float, alpha: float, C: float) -> np.ndarray:
    """Pack constrained params (all > 0) into unconstrained for optimizer."""
    return np.array([np.log(L0), np.log(A), np.log(alpha), np.log(C)])


def unpack_params(theta: np.ndarray) -> tuple[float, float, float, float]:
    """Unpack unconstrained params to constrained (all > 0)."""
    L0, A, alpha, C = np.exp(theta)
    return L0, A, alpha, C


# ── Objective ──────────────────────────────────────────────────────────────

def make_objective(curves: list[LossCurve], delta: float = 1e-3) -> Callable:
    """
    Create objective function for optimizer.
    Takes unconstrained params, returns total Huber loss.
    """
    def objective(theta: np.ndarray) -> float:
        L0, A, alpha, C = unpack_params(theta)
        total_loss = 0.0
        total_points = 0
        for lc in curves:
            pred = predict_loss(lc.s1, lc.s2, L0, A, alpha, C)
            residuals = lc.loss - pred
            total_loss += np.sum(huber_loss_vec(residuals, delta))
            total_points += len(residuals)
        return total_loss / max(1, total_points)
    return objective


def huber_loss_vec(residuals: np.ndarray, delta: float = 1e-3) -> np.ndarray:
    """Vectorized Huber loss (returns per-point loss, not averaged)."""
    abs_r = np.abs(residuals)
    loss = np.where(abs_r <= delta,
                    0.5 * abs_r**2,
                    delta * (abs_r - 0.5 * delta))
    return loss


# ── Fitting ────────────────────────────────────────────────────────────────

@dataclass
class FitResult:
    """Result of parameter fitting."""
    L0: float
    A: float
    alpha: float
    C: float
    success: bool
    final_loss: float
    message: str
    n_iter: int


def fit_momentum_law(train_curves: list[LossCurve],
                     delta: float = 1e-3,
                     n_restarts: int = 20) -> FitResult:
    """
    Fit the Momentum Law parameters using L-BFGS-B with multiple random restarts.

    Args:
        train_curves: list of LossCurve objects used for fitting
        delta: Huber loss delta parameter
        n_restarts: number of random initializations

    Returns:
        FitResult with best parameters found
    """
    objective = make_objective(train_curves, delta)

    # Parameter bounds in log space (unconstrained)
    # L₀ ∈ [1e-6, 100], A ∈ [1e-6, 100], α ∈ [1e-3, 2.0], C ∈ [1e-8, 10]
    bounds = np.array([
        [-13.8, 4.6],    # log(L₀) → L₀ ∈ [1e-6, 100]
        [-13.8, 4.6],    # log(A)  → A  ∈ [1e-6, 100]
        [-6.9,  0.7],    # log(α)  → α  ∈ [1e-3, 2.0]
        [-18.4, 2.3],    # log(C)  → C  ∈ [1e-8, 10]
    ])

    best_result = None
    best_loss = float('inf')

    rng = np.random.RandomState(42)
    for i in range(n_restarts):
        # Random initialization in log-space
        x0 = bounds[:, 0] + rng.rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])

        result = minimize(
            objective, x0,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8}
        )

        if result.fun < best_loss:
            best_loss = result.fun
            best_result = result

    L0, A, alpha, C = unpack_params(best_result.x)
    return FitResult(
        L0=L0, A=A, alpha=alpha, C=C,
        success=best_result.success,
        final_loss=best_loss,
        message=best_result.message,
        n_iter=best_result.nit
    )


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(curve: LossCurve, L0: float, A: float, alpha: float,
                    C: float) -> dict:
    """Compute prediction metrics for a loss curve."""
    pred = predict_loss(curve.s1, curve.s2, L0, A, alpha, C)
    residuals = curve.loss - pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((curve.loss - np.mean(curve.loss)) ** 2)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    mse = np.mean(residuals ** 2)
    mae = np.mean(np.abs(residuals))
    max_err = np.max(np.abs(residuals))
    return {'name': curve.name, 'r2': r2, 'mse': mse, 'mae': mae,
            'max_err': max_err, 'n_points': len(curve.loss)}


if __name__ == "__main__":
    from data_pipeline import load_dataset
    curves = load_dataset()

    # Fit on constant_24000 + cosine_24000
    train_names = ['constant_24000', 'cosine_24000']
    train_curves = [curves[n] for n in train_names]

    print("Fitting on:", train_names)
    result = fit_momentum_law(train_curves, n_restarts=20)

    print(f"\nFitted parameters:")
    print(f"  L₀    = {result.L0:.6f}")
    print(f"  A     = {result.A:.6f}")
    print(f"  α     = {result.alpha:.6f}")
    print(f"  C     = {result.C:.8f}")
    print(f"  Loss  = {result.final_loss:.10f}")
    print(f"  Converged: {result.success}, Iterations: {result.n_iter}")

    print(f"\n── Metrics ──")
    for name, lc in curves.items():
        m = compute_metrics(lc, result.L0, result.A, result.alpha, result.C)
        in_train = "TRAIN" if name in train_names else "test"
        print(f"  {name:30s} [{in_train:4s}]  R²={m['r2']:.6f}  "
              f"MSE={m['mse']:.8f}  MAE={m['mae']:.6f}")
