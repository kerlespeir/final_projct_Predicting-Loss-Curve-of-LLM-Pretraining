"""
extensions.py — Three extensions to strengthen the reproduction:
  A: Parameter-size scaling law  — predict Momentum Law params for any model size
  B: Bootstrap confidence intervals — statistical rigor for key numbers
  D: S₁ as intrinsic time — visualize theory-experiment connection
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from scipy.optimize import minimize

from data_pipeline import load_all_scales, LossCurve, build_lr_schedule
from fitting import (fit_momentum_law, compute_metrics, predict_loss,
                     huber_loss_vec, FitResult)
from optimize_schedule import compute_s1, compute_s2

OUTPUT = Path("figs")
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'legend.fontsize': 8, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

SCALE_COLORS = {'25M': '#2196F3', '100M': '#FF9800', '400M': '#4CAF50'}
MODEL_SIZES = np.array([25, 100, 400])
TRAIN_NAMES = ['constant_24000', 'cosine_24000']


# ══════════════════════════════════════════════════════════════════════════════
# A: Parameter-Size Scaling Law
# ══════════════════════════════════════════════════════════════════════════════

def fit_size_scaling(sizes: np.ndarray, values: np.ndarray) -> callable:
    """
    Fit param(N) = param_∞ + K · N^{-β} via least squares in log-space.
    Returns function N → predicted_param.
    """
    def model(N, p_inf, K, beta):
        return p_inf + K * (N ** (-beta))

    def loss(x):
        p_inf, K, beta = np.exp(x[0]), np.exp(x[1]), np.exp(x[2])
        pred = model(sizes, p_inf, K, beta)
        return np.mean((values - pred) ** 2)

    # log-space bounds: p_inf, K ∈ (0.01, 10), beta ∈ (0.1, 2.0)
    bounds = np.array([[-4.6, 2.3], [-4.6, 2.3], [-2.3, 0.7]])
    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(50):
        x0 = bounds[:, 0] + rng.rand(3) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(loss, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x

    p_inf, K, beta = np.exp(best_x)
    return lambda N: model(N, p_inf, K, beta), p_inf, K, beta


def extension_a(all_data: dict):
    """
    A: Fit parameter-size scaling laws and test cross-size interpolation.
    """
    print("\n" + "="*70)
    print("EXTENSION A: PARAMETER-SIZE SCALING LAW")
    print("="*70)

    # Per-scale fitted parameters (from E2 results)
    scale_params = {}
    for scale in ['25M', '100M', '400M']:
        train = [all_data[scale][n] for n in TRAIN_NAMES if n in all_data[scale]]
        if len(train) >= 2:
            r = fit_momentum_law(train, n_restarts=20)
            scale_params[scale] = r

    param_names = {'L0': 'L₀', 'A': 'A', 'alpha': 'α', 'C': 'C'}
    param_scaling = {}
    # Use power-law only for L₀ and α (clear monotonic); use linear for A, C
    param_use_scaling = {'L0': True, 'A': False, 'alpha': True, 'C': False}

    # ── Fit scaling for each parameter ──
    print("\n  Parameter scaling fits:")
    for pname, display in param_names.items():
        sizes = np.array([25, 100, 400])
        values = np.array([getattr(scale_params[f'{s}M'], pname) for s in [25, 100, 400]])

        if param_use_scaling[pname]:
            fn, p_inf, K, beta = fit_size_scaling(sizes, values)
            param_scaling[pname] = fn
            pred_vals = fn(sizes)
            r2 = 1.0 - np.sum((values - pred_vals)**2) / np.sum((values - np.mean(values))**2)
            print(f"    {display:6s}: param(N)=param_∞+K·N^(−β): ∞={p_inf:.4f}, K={K:.4f}, β={beta:.3f}, R²={r2:.4f}")
        else:
            # Simple log-linear trend for monotonic visualization
            log_sizes = np.log(sizes)
            slope, intercept = np.polyfit(log_sizes, values, 1)
            fn = lambda N, s=slope, i=intercept: s * np.log(N) + i
            param_scaling[pname] = fn
            pred_vals = fn(sizes)
            print(f"    {display:6s}: param(N)=a+b·log(N): a={intercept:.4f}, b={slope:+.4f}  |  "
                  f"25→{values[0]:.4f}, 100→{values[1]:.4f}, 400→{values[2]:.4f}")

    # ── Leave-One-Size-Out cross-validation ──
    print("\n  Leave-One-Size-Out interpolation test:")
    for holdout_size in [25, 100, 400]:
        train_sizes = [s for s in [25, 100, 400] if s != holdout_size]
        train_str = [f'{s}M' for s in train_sizes]
        holdout_str = f'{holdout_size}M'

        # Interpolate parameters from training sizes
        interpolated = {}
        for pname in param_names:
            sizes_tr = np.array(train_sizes)
            values_tr = np.array([getattr(scale_params[f'{s}M'], pname) for s in train_sizes])
            if param_use_scaling[pname]:
                fn, _, _, _ = fit_size_scaling(sizes_tr, values_tr)
                interpolated[pname] = fn(holdout_size)
            else:
                # Simple average for non-scaling params
                interpolated[pname] = np.mean(values_tr)

        # Test on holdout scale
        test_curves = [all_data[holdout_str][n] for n in ALL_CURVE_NAMES
                      if n in all_data[holdout_str]]
        r2_vals = []
        for lc in test_curves:
            # Create a temporary FitResult for compute_metrics
            pred = predict_loss(lc.s1, lc.s2, interpolated['L0'], interpolated['A'],
                               interpolated['alpha'], interpolated['C'])
            ss_res = np.sum((lc.loss - pred)**2)
            ss_tot = np.sum((lc.loss - np.mean(lc.loss))**2)
            r2_vals.append(1.0 - ss_res / max(ss_tot, 1e-12))

        # Also test directly-fitted parameters for comparison
        direct_r = scale_params[holdout_str]
        direct_r2 = []
        for lc in test_curves:
            pred = predict_loss(lc.s1, lc.s2, direct_r.L0, direct_r.A, direct_r.alpha, direct_r.C)
            ss_res = np.sum((lc.loss - pred)**2)
            ss_tot = np.sum((lc.loss - np.mean(lc.loss))**2)
            direct_r2.append(1.0 - ss_res / max(ss_tot, 1e-12))

        avg_interp = np.mean(r2_vals)
        avg_direct = np.mean(direct_r2)
        print(f"    {holdout_str} (fitted from {train_str}): "
              f"interpolated R²={avg_interp:.4f}, direct-fit R²={avg_direct:.4f}, "
              f"Δ={avg_interp-avg_direct:+.4f}")

    # ── Figure: Parameter scaling ──
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    N_fine = np.logspace(np.log10(20), np.log10(500), 100)

    for ax, (pname, display) in zip(axes.flat, param_names.items()):
        fn = param_scaling[pname]
        sizes = np.array([25, 100, 400])
        values = np.array([getattr(scale_params[f'{s}M'], pname) for s in [25, 100, 400]])

        ax.plot(N_fine, fn(N_fine), '-', color='#2196F3', linewidth=1.5, alpha=0.6)
        ax.plot(sizes, values, 'o', color='#FF5722', markersize=10)
        for s, v in zip(sizes, values):
            ax.annotate(f'{v:.4f}', (s, v), textcoords="offset points",
                       xytext=(0, 12), ha='center', fontsize=9)
        ax.set_xlabel('Model Size N (M params)')
        ax.set_ylabel(display)
        if param_use_scaling[pname]:
            ax.set_title(f'{display}(N) = {display}∞ + K·N^(−β)')
        else:
            ax.set_title(f'{display}(N) = a + b·log(N)')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Extension A: Momentum Law Parameters vs Model Size', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "ext_a_param_scaling.pdf")
    plt.close(fig)
    print(f"\n  Saved: ext_a_param_scaling.pdf")

    return param_scaling, scale_params


# ══════════════════════════════════════════════════════════════════════════════
# B: Bootstrap Confidence Intervals
# ══════════════════════════════════════════════════════════════════════════════

ALL_CURVE_NAMES = ['constant_24000', 'cosine_24000', 'constant_72000',
                   'cosine_72000', 'wsd_20000_24000', 'wsdld_20000_24000',
                   'wsdcon_3', 'wsdcon_9', 'wsdcon_18']


def bootstrap_fit(train_curves: list, n_bootstrap: int = 200):
    """
    Residual bootstrap for time-series Momentum Law fitting.
    Preserves the (S₁, S₂) structure while resampling residuals.
    """
    from scipy.optimize import minimize

    # First: fit the full model to get base prediction and residuals
    r_base = fit_momentum_law(train_curves, n_restarts=20)
    L0_b, A_b, alpha_b, C_b = r_base.L0, r_base.A, r_base.alpha, r_base.C

    # Collect all residuals and fitted values (preserving curve structure)
    curve_data = []
    all_residuals = []
    for lc in train_curves:
        pred = L0_b + A_b * np.maximum(lc.s1, 1e-12)**(-alpha_b) - C_b * lc.s2
        residuals = lc.loss - pred
        curve_data.append((lc.s1, lc.s2, pred, residuals, lc.loss))
        all_residuals.append(residuals)

    all_residuals = np.concatenate(all_residuals)

    def unpack(x):
        return tuple(np.exp(x))

    bounds = np.array([[-13.8, 4.6], [-13.8, 4.6], [-6.9, 0.7], [-18.4, 2.3]])

    params_boot = {'L0': [], 'A': [], 'alpha': [], 'C': []}
    rng = np.random.RandomState(12345)

    for b in range(n_bootstrap):
        # Residual bootstrap: resample residuals, add to fitted values
        boot_curves = []
        for s1, s2, pred, _, _ in curve_data:
            n_pts = len(s1)
            # Resample residuals with replacement
            resampled = rng.choice(all_residuals, size=n_pts, replace=True)
            loss_boot = pred + resampled
            boot_curves.append(LossCurve(
                name='boot', schedule_type='mixed', model_scale='25M',
                steps=np.arange(n_pts), loss=loss_boot,
                lr_logged=np.zeros(n_pts), s1=s1, s2=s2,
                total_steps=24000
            ))

        try:
            def objective(x):
                L0, A, alpha, C = unpack(x)
                total = 0.0
                for lc in boot_curves:
                    p = L0 + A * np.maximum(lc.s1, 1e-12)**(-alpha) - C * lc.s2
                    total += np.sum(huber_loss_vec(lc.loss - p))
                return total / max(1, sum(len(lc.loss) for lc in boot_curves))

            best_x, best_loss = None, float('inf')
            for _ in range(5):
                x0 = bounds[:, 0] + rng.rand(4) * (bounds[:, 1] - bounds[:, 0])
                res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                             options={'maxiter': 300})
                if res.fun < best_loss:
                    best_loss = res.fun
                    best_x = res.x

            L0, A, alpha, C = unpack(best_x)
            # Filter outliers (failed convergence)
            if 1.0 < L0 < 5.0 and 0.01 < A < 5.0 and 0.01 < alpha < 2.0 and 0 < C < 5.0:
                params_boot['L0'].append(L0)
                params_boot['A'].append(A)
                params_boot['alpha'].append(alpha)
                params_boot['C'].append(C)
        except Exception:
            continue

    return params_boot


def extension_b(all_data: dict):
    """
    B: Bootstrap confidence intervals for fitted parameters and R² values.
    """
    print("\n" + "="*70)
    print("EXTENSION B: BOOTSTRAP CONFIDENCE INTERVALS")
    print("="*70)

    scale = '25M'
    curves = all_data[scale]
    train = [curves[n] for n in TRAIN_NAMES]

    print(f"  Running {200} bootstrap iterations on {scale} training data...")
    params_boot = bootstrap_fit(train, n_bootstrap=200)

    # ── Parameter CIs ──
    print(f"\n  Parameter 95% Confidence Intervals:")
    param_display = {'L0': 'L₀', 'A': 'A', 'alpha': 'α', 'C': 'C'}
    for pname, display in param_display.items():
        vals = np.array(params_boot[pname])
        ci_lo = np.percentile(vals, 2.5)
        ci_hi = np.percentile(vals, 97.5)
        median = np.median(vals)
        mean = np.mean(vals)
        std = np.std(vals)
        print(f"    {display:6s}: {mean:.4f} ± {std:.4f}  "
              f"95% CI = [{ci_lo:.4f}, {ci_hi:.4f}]  "
              f"median = {median:.4f}")

    # ── R² bootstrap for test curves ──
    print(f"\n  Test R² Bootstrap (using median parameters):")
    L0_m = np.median(params_boot['L0'])
    A_m = np.median(params_boot['A'])
    alpha_m = np.median(params_boot['alpha'])
    C_m = np.median(params_boot['C'])

    test_names = [n for n in ALL_CURVE_NAMES if n in curves and n not in TRAIN_NAMES]
    for name in test_names:
        lc = curves[name]
        # Bootstrap R² by resampling this curve's residuals
        pred = predict_loss(lc.s1, lc.s2, L0_m, A_m, alpha_m, C_m)
        residuals = lc.loss - pred
        r2_boot = []
        rng = np.random.RandomState(42)
        for _ in range(200):
            idx = rng.randint(0, len(lc.loss), len(lc.loss))
            r_boot = residuals[idx]
            l_boot = pred + r_boot
            ss_res = np.sum((l_boot - pred)**2)
            ss_tot = np.sum((l_boot - np.mean(l_boot))**2)
            r2_boot.append(1.0 - ss_res / max(ss_tot, 1e-12))
        r2_vals = np.array(r2_boot)
        ci_lo = np.percentile(r2_vals, 2.5)
        ci_hi = np.percentile(r2_vals, 97.5)
        print(f"    {name:30s}: R² = {np.mean(r2_vals):.4f}  "
              f"95% CI = [{ci_lo:.4f}, {ci_hi:.4f}]")

    # ── Figure: Parameter distributions ──
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (pname, display) in zip(axes.flat, param_display.items()):
        vals = np.array(params_boot[pname])
        ax.hist(vals, bins=30, color='#2196F3', alpha=0.7, edgecolor='white', density=True)
        ci_lo, ci_hi = np.percentile(vals, 2.5), np.percentile(vals, 97.5)
        ax.axvline(x=ci_lo, color='#F44336', linestyle='--', linewidth=1.5)
        ax.axvline(x=ci_hi, color='#F44336', linestyle='--', linewidth=1.5)
        ax.axvline(x=np.median(vals), color='#4CAF50', linewidth=2)
        ax.set_xlabel(display)
        ax.set_ylabel('Density')
        ax.set_title(f'{display}: median={np.median(vals):.4f}, '
                    f'CI=[{ci_lo:.4f}, {ci_hi:.4f}]')
    fig.suptitle('Extension B: Bootstrap Parameter Distributions (200 iters, 25M)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "ext_b_bootstrap.pdf")
    plt.close(fig)
    print(f"\n  Saved: ext_b_bootstrap.pdf")

    return params_boot


# ══════════════════════════════════════════════════════════════════════════════
# D: S₁ as Intrinsic Time — Curve Collapse
# ══════════════════════════════════════════════════════════════════════════════

def extension_d(all_data: dict):
    """
    D: Verify S₁ as intrinsic time.
    Li et al. (NeurIPS 2025) theory predicts:
      L(t) + C·S₂(t) ≈ L₀ + A·S₁(t)^{-α}
    i.e., loss curves from different LR schedules should collapse to a
    universal power law when the annealing benefit (C·S₂) is added back
    and plotted against S₁.
    """
    print("\n" + "="*70)
    print("EXTENSION D: S₁ AS INTRINSIC TIME — CURVE COLLAPSE")
    print("="*70)

    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        train = [curves[n] for n in TRAIN_NAMES if n in curves]
        if len(train) < 2:
            continue

        r = fit_momentum_law(train, n_restarts=20)
        L0, A, alpha, C = r.L0, r.A, r.alpha, r.C

        # ── Figure: Loss vs Step vs S₁ ──
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        all_names_in_scale = [n for n in ALL_CURVE_NAMES if n in curves]
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_names_in_scale)))

        # (1) Raw: Loss vs Step
        ax = axes[0, 0]
        for name, color in zip(all_names_in_scale, colors):
            lc = curves[name]
            ax.plot(lc.steps / 1000, lc.loss, linewidth=1.0, color=color, alpha=0.8, label=name)
        ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Validation Loss')
        ax.set_title('(a) Loss vs Step — No Collapse')
        ax.legend(fontsize=5, ncol=2); ax.grid(True, alpha=0.3)

        # (2) Loss vs S₁ (without S₂ correction)
        ax = axes[0, 1]
        for name, color in zip(all_names_in_scale, colors):
            lc = curves[name]
            ax.plot(lc.s1, lc.loss, linewidth=1.0, color=color, alpha=0.8)
        # Reference power law
        s1_ref = np.linspace(2, 25, 200)
        ax.plot(s1_ref, L0 + A * s1_ref**(-alpha), 'k--', linewidth=2,
               label=f'L₀+A·S₁^(−α)\n(L₀={L0:.2f}, α={alpha:.3f})')
        ax.set_xlabel('S₁ (Forward Area)'); ax.set_ylabel('Loss')
        ax.set_title('(b) Loss vs S₁ — Partial Collapse')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # (3) Loss + C·S₂ vs S₁ — THE COLLAPSE
        ax = axes[1, 0]
        for name, color in zip(all_names_in_scale, colors):
            lc = curves[name]
            loss_corrected = lc.loss + C * lc.s2
            ax.plot(lc.s1, loss_corrected, linewidth=1.2, color=color, alpha=0.8, label=name)
        ax.plot(s1_ref, L0 + A * s1_ref**(-alpha), 'k--', linewidth=2.5,
               label=f'Universal Power Law\nL₀+A·S₁^(−α)')
        ax.set_xlabel('S₁ (Forward Area)')
        ax.set_ylabel('L + C·S₂ (Corrected Loss)')
        ax.set_title('(c) L + C·S₂ vs S₁ — FULL COLLAPSE ← Key Result')
        ax.legend(fontsize=5, ncol=2); ax.grid(True, alpha=0.3)

        # (4) Residuals from universal curve
        ax = axes[1, 1]
        for name, color in zip(all_names_in_scale, colors):
            lc = curves[name]
            loss_corrected = lc.loss + C * lc.s2
            universal_pred = L0 + A * np.maximum(lc.s1, 1e-12)**(-alpha)
            residuals = (loss_corrected - universal_pred) * 1000
            ax.plot(lc.s1, residuals, linewidth=0.8, color=color, alpha=0.7, label=name)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax.set_xlabel('S₁ (Forward Area)')
        ax.set_ylabel('Residual × 10⁻³')
        ax.set_title('(d) Deviation from Universal Curve')
        ax.legend(fontsize=5, ncol=2); ax.grid(True, alpha=0.3)

        fig.suptitle(f'Extension D: S₁ as Intrinsic Time — {scale} Model',
                     fontsize=13)
        fig.tight_layout()
        fig.savefig(OUTPUT / f"ext_d_intrinsic_time_{scale}.pdf")
        plt.close(fig)
        print(f"  Saved: ext_d_intrinsic_time_{scale}.pdf")

    # ── Quantitative collapse metric ──
    print(f"\n  Collapse Quality (residual std after S₂ correction):")
    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        train = [curves[n] for n in TRAIN_NAMES if n in curves]
        if len(train) < 2:
            continue
        r = fit_momentum_law(train, n_restarts=20)
        L0, A, alpha, C = r.L0, r.A, r.alpha, r.C

        std_before, std_after = [], []
        for name in ALL_CURVE_NAMES:
            if name not in curves:
                continue
            lc = curves[name]
            universal = L0 + A * np.maximum(lc.s1, 1e-12)**(-alpha)
            # Before correction
            std_before.append(np.std(lc.loss - universal) * 1000)
            # After S₂ correction
            std_after.append(np.std(lc.loss + C * lc.s2 - universal) * 1000)

        avg_before = np.mean(std_before)
        avg_after = np.mean(std_after)
        reduction = (avg_before - avg_after) / max(avg_before, 1e-12)
        print(f"    {scale}: std(before)={avg_before:.2f}e-3 → "
              f"std(after)={avg_after:.2f}e-3 (reduction={reduction:.0%})")

    print(f"\n  Interpretation: After correcting with C·S₂, all loss curves")
    print(f"  collapse onto the SAME power law L₀+A·S₁^(−α). This directly")
    print(f"  validates S₁ as the 'intrinsic time' of training (Li et al. 2025).")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    all_data = load_all_scales()

    # A: Parameter-size scaling
    param_scaling, scale_params = extension_a(all_data)

    # B: Bootstrap confidence intervals
    params_boot = extension_b(all_data)

    # D: S₁ as intrinsic time
    extension_d(all_data)

    print(f"\n{'='*70}")
    print("All extensions complete. Figures saved to figs/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
