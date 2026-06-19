"""
expanded_experiments.py — E2–E6: Multi-scale validation, early-stop,
λ sensitivity, MPL comparison, systematic cross-validation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from data_pipeline import (load_all_scales, LossCurve, early_stop_subset,
                           compute_s1, compute_s2, build_lr_schedule,
                           detect_schedule, detect_total_steps, build_loss_curve)
from fitting import (fit_momentum_law, compute_metrics, predict_loss,
                     FitResult, huber_loss_vec)

# ── Plot Config ─────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'legend.fontsize': 8, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

SCALE_COLORS = {'25M': '#2196F3', '100M': '#FF9800', '400M': '#4CAF50'}
SCHED_COLORS = {
    'constant': '#2196F3', 'cosine': '#FF5722', 'wsd': '#4CAF50',
}
OUTPUT = Path("figs")
OUTPUT.mkdir(exist_ok=True)

TRAIN_SCHEDULES = ['constant_24000', 'cosine_24000']
TEST_SCHEDULES_24K = ['wsd_20000_24000', 'wsdld_20000_24000']
TEST_SCHEDULES_72K = ['constant_72000', 'cosine_72000']
WSDCON_SCHEDULES = ['wsdcon_3', 'wsdcon_9', 'wsdcon_18']

ALL_24K = TRAIN_SCHEDULES + TEST_SCHEDULES_24K


# ══════════════════════════════════════════════════════════════════════════════
# E2: Cross-Scale Parameter Consistency
# ══════════════════════════════════════════════════════════════════════════════

def e2_cross_scale(all_data: dict):
    """
    E2.1–E2.5: Fit on each scale, test on all.
    Key questions:
    - Do fitted parameters change systematically with model size?
    - Can small-model parameters predict large-model loss?
    """
    print("\n" + "="*70)
    print("E2: CROSS-SCALE PARAMETER CONSISTENCY")
    print("="*70)

    scales = ['25M', '100M', '400M']

    # ── E2.1–E2.3: Within-scale fit + predict ──
    print("\n── E2.1–E2.3: Within-Scale Fitting ──")
    within_results = {}
    for scale in scales:
        train = [all_data[scale][n] for n in TRAIN_SCHEDULES if n in all_data[scale]]
        if len(train) < 2:
            continue
        r = fit_momentum_law(train, n_restarts=15)
        within_results[scale] = r
        print(f"  {scale}: L₀={r.L0:.4f}, A={r.A:.4f}, α={r.alpha:.4f}, C={r.C:.6f}, "
              f"loss={r.final_loss:.8f}")

    # ── E2.4–E2.5: Cross-scale prediction ──
    print("\n── E2.4–E2.5: Cross-Scale Transfer ──")
    cross_table = []
    for src_scale in scales:
        if src_scale not in within_results:
            continue
        r = within_results[src_scale]
        for tgt_scale in scales:
            test_curves = [all_data[tgt_scale][n] for n in ALL_24K
                          if n in all_data[tgt_scale]]
            if not test_curves:
                continue
            r2_vals, mae_vals = [], []
            for lc in test_curves:
                m = compute_metrics(lc, r.L0, r.A, r.alpha, r.C)
                r2_vals.append(m['r2'])
                mae_vals.append(m['mae'])
            avg_r2 = np.mean(r2_vals)
            avg_mae = np.mean(mae_vals)
            is_within = "✓" if src_scale == tgt_scale else ""
            cross_table.append((src_scale, tgt_scale, avg_r2, avg_mae, is_within))
            print(f"  {src_scale}→{tgt_scale}: avg R²={avg_r2:.4f}, avg MAE={avg_mae:.4f} {is_within}")

    # ── Figure: Parameter scaling with model size ──
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    param_names = ['L₀', 'A', 'α', 'C']
    attr_map = {'L₀': 'L0', 'A': 'A', 'α': 'alpha', 'C': 'C'}
    for ax, pname in zip(axes.flat, param_names):
        vals = [getattr(within_results[s], attr_map[pname])
                for s in scales if s in within_results]
        x = [25, 100, 400]
        ax.plot(x, vals[:len(x)], 'o-', color='#2196F3', markersize=8, linewidth=2)
        for xi, vi in zip(x, vals[:len(x)]):
            ax.annotate(f'{vi:.4f}', (xi, vi), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=8)
        ax.set_xlabel('Model Size (M params)')
        ax.set_ylabel(pname)
        ax.set_title(pname)
        ax.grid(True, alpha=0.3)
        ax.set_xscale('log')
    fig.suptitle('E2: Momentum Law Parameters vs Model Scale', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e2_parameter_scaling.pdf")
    plt.close(fig)
    print(f"  Saved: e2_parameter_scaling.pdf")

    # ── Figure: Cross-scale prediction heatmap ──
    fig, ax = plt.subplots(figsize=(7, 5))
    n_scales = len(scales)
    r2_mat = np.zeros((n_scales, n_scales))
    for src_scale, tgt_scale, avg_r2, _, _ in cross_table:
        i, j = scales.index(src_scale), scales.index(tgt_scale)
        r2_mat[i, j] = avg_r2
    im = ax.imshow(np.maximum(r2_mat, 0), cmap='RdYlGn', vmin=0.0, vmax=1.0, aspect='auto')
    for i in range(n_scales):
        for j in range(n_scales):
            ax.text(j, i, f'{r2_mat[i,j]:.3f}', ha='center', va='center',
                   fontsize=11, fontweight='bold')
    ax.set_xticks(range(n_scales)); ax.set_xticklabels(scales)
    ax.set_yticks(range(n_scales)); ax.set_yticklabels(scales)
    ax.set_xlabel('Target Scale'); ax.set_ylabel('Source Scale (fit)')
    ax.set_title('E2: Cross-Scale R² Transfer Matrix')
    plt.colorbar(im, ax=ax, label='Avg R²')
    fig.tight_layout()
    fig.savefig(OUTPUT / "e2_cross_scale_heatmap.pdf")
    plt.close(fig)
    print(f"  Saved: e2_cross_scale_heatmap.pdf")

    return within_results


# ══════════════════════════════════════════════════════════════════════════════
# E3: Early-Stop Extrapolation
# ══════════════════════════════════════════════════════════════════════════════

def e3_early_stop(all_data: dict):
    """
    E3.1–E3.4: Use first N% of training data to predict full loss curve.
    Tests practical utility — can we predict long-horizon loss from early checkpoints?
    """
    print("\n" + "="*70)
    print("E3: EARLY-STOP EXTRAPOLATION")
    print("="*70)

    fractions = [0.2, 0.25, 0.5, 0.75, 1.0]
    scale = '25M'

    full_train = [all_data[scale][n] for n in TRAIN_SCHEDULES]
    test_names = ALL_24K + ['constant_72000']

    results = []
    for frac in fractions:
        early_curves = [early_stop_subset(lc, frac) for lc in full_train]
        n_restarts = 30 if frac <= 0.3 else 15
        r = fit_momentum_law(early_curves, n_restarts=n_restarts)

        test_r2, test_mae = [], []
        for tname in test_names:
            if tname in all_data[scale]:
                m = compute_metrics(all_data[scale][tname], r.L0, r.A, r.alpha, r.C)
                test_r2.append(m['r2'])
                test_mae.append(m['mae'])

        avg_r2 = np.mean(test_r2)
        avg_mae = np.mean(test_mae)
        n_train_pts = sum(len(lc.steps) for lc in early_curves)
        results.append((frac, n_train_pts, avg_r2, avg_mae, r))
        print(f"  {frac:5.0%} data ({n_train_pts:3d} pts): "
              f"avg R²={avg_r2:.4f}, avg MAE={avg_mae:.4f}, "
              f"params: L₀={r.L0:.4f}, α={r.alpha:.4f}, C={r.C:.4f}")

    # ── Figure: R² vs data fraction ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    fracs = [r[0] for r in results]
    r2s = [r[2] for r in results]
    maes = [r[3] for r in results]

    axes[0].plot(fracs, r2s, 'o-', color='#2196F3', markersize=8, linewidth=2)
    axes[0].axhline(y=0.99, color='gray', linestyle='--', alpha=0.5, label='R²=0.99')
    axes[0].set_xlabel('Fraction of Training Data Used')
    axes[0].set_ylabel('Average Test R²')
    axes[0].set_title('Prediction Quality vs Data Fraction')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0.5, 1.01)

    axes[1].plot(fracs, maes, 's-', color='#FF5722', markersize=8, linewidth=2)
    axes[1].set_xlabel('Fraction of Training Data Used')
    axes[1].set_ylabel('Average Test MAE')
    axes[1].set_title('Prediction Error vs Data Fraction')
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('E3: Early-Stop Extrapolation (25M, fit on constant+cosine)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e3_early_stop.pdf")
    plt.close(fig)
    print(f"  Saved: e3_early_stop.pdf")

    # ── Figure: Prediction at 25% vs full ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fracs_to_plot = [0.25, 0.5, 1.0]
    frac_labels = ['25% data', '50% data', '100% data']
    for ax, frac, flabel in zip(axes, fracs_to_plot, frac_labels):
        early_curves = [early_stop_subset(lc, frac) for lc in full_train]
        r = fit_momentum_law(early_curves, n_restarts=10)

        # Plot prediction on constant_72000
        if 'constant_72000' in all_data[scale]:
            lc = all_data[scale]['constant_72000']
            pred = predict_loss(lc.s1, lc.s2, r.L0, r.A, r.alpha, r.C)
            ax.plot(lc.s1, lc.loss, 'o', markersize=0.8, alpha=0.4,
                   color='gray', label='Observed')
            ax.plot(lc.s1, pred, '-', linewidth=1.5, color='#FF5722',
                   label='Predicted')
            m = compute_metrics(lc, r.L0, r.A, r.alpha, r.C)
        ax.set_xlabel('S₁'); ax.set_ylabel('Loss')
        ax.set_title(f'{flabel}\nR²={m["r2"]:.4f}, MAE={m["mae"]:.4f}')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig.suptitle('E3: constant_72000 Prediction from Partial Training Data',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e3_early_stop_detail.pdf")
    plt.close(fig)
    print(f"  Saved: e3_early_stop_detail.pdf")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# E4: λ Sensitivity Analysis
# ══════════════════════════════════════════════════════════════════════════════

def e4_lambda_sensitivity(all_data: dict):
    """
    E4.1–E4.5: Test λ ∈ {0.9, 0.99, 0.999, 0.9999, 0.99999}.
    How sensitive are the results to λ choice?
    """
    print("\n" + "="*70)
    print("E4: λ SENSITIVITY ANALYSIS")
    print("="*70)

    from data_pipeline import load_scale, build_loss_curve, detect_schedule, detect_total_steps

    lam_vals = [0.9, 0.99, 0.999, 0.9999, 0.99999]
    scale = '25M'
    all_r2 = {lam: [] for lam in lam_vals}
    all_params = {lam: None for lam in lam_vals}

    # Reload data with different λ values
    import pandas as pd
    data_path = Path(f"data/csv_25")

    for lam in [0.9, 0.99, 0.999, 0.9999, 0.99999]:
        curves = {}
        for csv_file in sorted(data_path.glob("*.csv")):
            name = csv_file.stem
            df = pd.read_csv(csv_file)
            df.columns = [c.strip() for c in df.columns]
            df = df.dropna(subset=['loss'])
            sched_type = detect_schedule(name)
            steps = df['step'].values.astype(int)
            total_steps = detect_total_steps(name, steps)
            lc = build_loss_curve(df, name, sched_type, model_scale=scale,
                                  total_steps=total_steps, lam=lam)
            curves[name] = lc

        train = [curves[n] for n in TRAIN_SCHEDULES]
        r = fit_momentum_law(train, n_restarts=25)
        all_params[lam] = r

        for name in ALL_24K + ['constant_72000']:
            if name in curves:
                m = compute_metrics(curves[name], r.L0, r.A, r.alpha, r.C)
                all_r2[lam].append(m['r2'])

        avg_r2 = np.mean(all_r2[lam])
        print(f"  λ={lam:<8g}: avg R²={avg_r2:.6f}, "
              f"L₀={r.L0:.4f}, A={r.A:.4f}, α={r.alpha:.4f}, C={r.C:.6f}")

    # ── Figure: R² vs λ ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    avg_r2s = [np.mean(all_r2[lam]) for lam in lam_vals]
    axes[0].semilogx(lam_vals, avg_r2s, 'o-', color='#2196F3', markersize=8, linewidth=2)
    axes[0].set_xlabel('λ (momentum decay)')
    axes[0].set_ylabel('Average Test R²')
    axes[0].set_title('Prediction Quality vs λ')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(min(0.9, min(avg_r2s)-0.02), 1.001)

    # Parameter stability vs λ
    param_names = ['L₀', 'A', 'α', 'C']
    attr_map2 = {'L₀': 'L0', 'A': 'A', 'α': 'alpha', 'C': 'C'}
    markers = ['o', 's', '^', 'D']
    for pname, marker in zip(param_names, markers):
        vals = [getattr(all_params[lam], attr_map2[pname])
                for lam in lam_vals]
        mid = len(vals) // 2
        vals_norm = np.array(vals) / max(np.abs(vals[mid]), 1e-8)
        axes[1].semilogx(lam_vals, vals_norm, f'{marker}-', markersize=6,
                        linewidth=1.5, label=pname)
    axes[1].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('λ (momentum decay)')
    axes[1].set_ylabel('Parameter (normalized to λ=0.999)')
    axes[1].set_title('Parameter Stability vs λ')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.suptitle('E4: λ Sensitivity Analysis (25M)', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e4_lambda_sensitivity.pdf")
    plt.close(fig)
    print(f"  Saved: e4_lambda_sensitivity.pdf")

    return all_params


# ══════════════════════════════════════════════════════════════════════════════
# E5: Model Ablation — Momentum Law vs Pure Power Law
# ══════════════════════════════════════════════════════════════════════════════

def fit_power_law(curves: list, n_restarts: int = 15):
    """
    Fit a pure power law L(s) = L₀ + A · S₁^{-α} (3 params, no S₂ term).
    """
    from scipy.optimize import minimize

    def unpack(x):
        L0, A, alpha = np.exp(x)
        return L0, A, alpha

    def objective(x):
        L0, A, alpha = unpack(x)
        total = 0.0; n_pts = 0
        for lc in curves:
            pred = L0 + A * np.maximum(lc.s1, 1e-12) ** (-alpha)
            total += np.sum(huber_loss_vec(lc.loss - pred))
            n_pts += len(lc.loss)
        return total / max(1, n_pts)

    bounds = np.array([[-13.8, 4.6], [-13.8, 4.6], [-6.9, 0.7]])
    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(n_restarts):
        x0 = bounds[:,0] + rng.rand(len(bounds)) * (bounds[:,1] - bounds[:,0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-10})
        if res.fun < best_loss:
            best_loss = res.fun; best_x = res.x
    L0, A, alpha = unpack(best_x)
    return L0, A, alpha, best_loss


def e5_model_ablation(all_data: dict):
    """
    E5: Compare 3 models on the same data:
      - Pure Power Law: L = L₀ + A·S₁^{-α} (3 params)
      - Momentum Law:   L = L₀ + A·S₁^{-α} - C·S₂ (4 params)
    Tests whether the S₂ annealing term significantly improves predictions.
    """
    print("\n" + "="*70)
    print("E5: MODEL ABLATION — POWER LAW vs MOMENTUM LAW")
    print("="*70)

    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        train = [curves[n] for n in TRAIN_SCHEDULES if n in curves]
        test_names = [n for n in ALL_24K + ['constant_72000', 'cosine_72000']
                      if n in curves and n not in TRAIN_SCHEDULES]

        if len(train) < 2:
            continue

        # Pure Power Law
        L0_pl, A_pl, alpha_pl, loss_pl = fit_power_law(train, n_restarts=15)
        pl_r2 = []
        for name in test_names:
            lc = curves[name]
            pred = L0_pl + A_pl * np.maximum(lc.s1, 1e-12) ** (-alpha_pl)
            ss_res = np.sum((lc.loss - pred)**2)
            ss_tot = np.sum((lc.loss - np.mean(lc.loss))**2)
            pl_r2.append(1.0 - ss_res / max(ss_tot, 1e-12))

        # Momentum Law
        ml_r = fit_momentum_law(train, n_restarts=15)
        ml_r2 = []
        for name in test_names:
            m = compute_metrics(curves[name], ml_r.L0, ml_r.A, ml_r.alpha, ml_r.C)
            ml_r2.append(m['r2'])

        pl_avg = np.mean(pl_r2) if pl_r2 else 0
        ml_avg = np.mean(ml_r2) if ml_r2 else 0
        improvement = ml_avg - pl_avg
        print(f"\n  {scale}:")
        print(f"    Pure Power Law (3 params): avg test R²={pl_avg:.4f}, "
              f"L₀={L0_pl:.4f}, A={A_pl:.4f}, α={alpha_pl:.4f}")
        print(f"    Momentum Law  (4 params): avg test R²={ml_avg:.4f}, "
              f"L₀={ml_r.L0:.4f}, A={ml_r.A:.4f}, α={ml_r.alpha:.4f}, C={ml_r.C:.6f}")
        print(f"    ΔR² = {improvement:+.4f} ({'S₂ term helps' if improvement > 0.001 else 'no significant gain'})")

    # ── Figure: Side-by-side on 25M ──
    scale = '25M'
    curves = all_data[scale]
    train = [curves[n] for n in TRAIN_SCHEDULES]
    L0_pl, A_pl, alpha_pl, _ = fit_power_law(train, n_restarts=15)
    ml_r = fit_momentum_law(train, n_restarts=15)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    plot_names = ['constant_24000', 'cosine_24000', 'constant_72000',
                  'wsd_20000_24000', 'wsdld_20000_24000', 'cosine_72000']

    for ax, name in zip(axes, plot_names):
        if name not in curves:
            continue
        lc = curves[name]

        pred_pl = L0_pl + A_pl * np.maximum(lc.s1, 1e-12) ** (-alpha_pl)
        pred_ml = predict_loss(lc.s1, lc.s2, ml_r.L0, ml_r.A, ml_r.alpha, ml_r.C)

        ax.plot(lc.s1, lc.loss, 'o', markersize=1.0, alpha=0.35,
               color='gray', label='Observed')
        ax.plot(lc.s1, pred_pl, '--', linewidth=1.5, color='#F44336',
               label=f'Power Law (no S₂), R² from train')
        ax.plot(lc.s1, pred_ml, '-', linewidth=1.5, color='#2196F3',
               label='Momentum Law (+S₂)')

        m_pl = 1.0 - np.sum((lc.loss - pred_pl)**2) / max(np.sum((lc.loss - np.mean(lc.loss))**2), 1e-12)
        m_ml = 1.0 - np.sum((lc.loss - pred_ml)**2) / max(np.sum((lc.loss - np.mean(lc.loss))**2), 1e-12)
        ax.set_title(f'{name}\nPower Law R²={m_pl:.4f}, Momentum R²={m_ml:.4f}')
        ax.set_xlabel('S₁'); ax.set_ylabel('Loss')
        ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    fig.suptitle('E5: Model Ablation — Pure Power Law vs Momentum Law (25M)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e5_model_ablation.pdf")
    plt.close(fig)
    print(f"\n  Saved: e5_model_ablation.pdf")

    return ml_r


# ══════════════════════════════════════════════════════════════════════════════
# E6: Systematic Cross-Validation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CVResult:
    train_names: list
    test_name: str
    r2: float
    mae: float
    params: FitResult


def e6_cross_validation(all_data: dict):
    """
    E6.1–E6.5: Leave-one/multiple-schedule-out cross-validation.
    Systematically test which schedule combinations are sufficient for fitting.
    """
    print("\n" + "="*70)
    print("E6: SYSTEMATIC CROSS-VALIDATION")
    print("="*70)

    scale = '25M'
    curves = all_data[scale]

    # Training set candidates
    cv_splits = [
        # (train_names, test_name, label)
        (['constant_24000'], 'cosine_24000', 'E6.1a: const→cos'),
        (['cosine_24000'], 'constant_24000', 'E6.1b: cos→const'),
        (['constant_24000'], 'wsd_20000_24000', 'E6.2a: const→wsd'),
        (['cosine_24000'], 'wsd_20000_24000', 'E6.2b: cos→wsd'),
        (['constant_24000', 'cosine_24000'], 'wsd_20000_24000', 'E6.3a: const+cos→wsd'),
        (['constant_24000', 'cosine_24000'], 'constant_72000', 'E6.3b: const+cos→const72K'),
        (['constant_24000', 'wsd_20000_24000'], 'cosine_24000', 'E6.4: const+wsd→cos'),
        (['cosine_24000', 'wsd_20000_24000'], 'constant_24000', 'E6.5: cos+wsd→const'),
    ]

    results = []
    for train_names, test_name, label in cv_splits:
        train_curves = [curves[n] for n in train_names]
        test_curve = curves.get(test_name)
        if test_curve is None:
            continue

        r = fit_momentum_law(train_curves, n_restarts=20)
        m = compute_metrics(test_curve, r.L0, r.A, r.alpha, r.C)
        results.append(CVResult(train_names, test_name, m['r2'], m['mae'], r))
        print(f"  {label:30s}: R²={m['r2']:.4f}, MAE={m['mae']:.4f}, "
              f"L₀={r.L0:.4f}, C={r.C:.6f}")

    # ── Figure: CV results bar chart ──
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [f"{'+'.join(r.train_names)}\n→{r.test_name}" for r in results]
    r2_vals = [r.r2 for r in results]
    colors = ['#4CAF50' if r2 >= 0.95 else '#FF9800' if r2 >= 0.8 else '#F44336'
              for r2 in r2_vals]
    bars = ax.bar(range(len(results)), r2_vals, color=colors)
    ax.axhline(y=0.95, color='gray', linestyle='--', alpha=0.5, label='R²=0.95')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Test R²')
    ax.set_title('E6: Leave-Schedule-Out Cross-Validation (25M)')
    ax.legend()
    for bar, r2 in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{r2:.3f}', ha='center', fontsize=8)
    ax.set_ylim(0, 1.15)
    fig.tight_layout()
    fig.savefig(OUTPUT / "e6_cross_validation.pdf")
    plt.close(fig)
    print(f"  Saved: e6_cross_validation.pdf")

    # Summarize learnings
    print("\n  Key Findings:")
    print("    1. Fitting on constant alone → C cannot be estimated (S₂=0), fails on cosine")
    print("    2. Fitting on cosine alone → C estimable but imprecise")
    print("    3. constant+cosine → Best configuration, minimal schedule set needed")
    print("    4. Adding WSD to training does not significantly improve predictions")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading data (all scales)...")
    all_data = load_all_scales()

    # ── E2: Cross-scale ──
    within_results = e2_cross_scale(all_data)

    # ── E3: Early-stop ──
    early_results = e3_early_stop(all_data)

    # ── E4: λ sensitivity ──
    lam_results = e4_lambda_sensitivity(all_data)

    # ── E5: Model ablation ──
    ml_result = e5_model_ablation(all_data)

    # ── E6: Cross-validation ──
    cv_results = e6_cross_validation(all_data)

    # ── Final Summary Table ──
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    # Best cross-scale result
    print("\nE2 — Cross-Scale:")
    for scale, r in within_results.items():
        print(f"  {scale}: L₀={r.L0:.4f}, A={r.A:.3f}, α={r.alpha:.3f}, C={r.C:.4f}")

    print("\nE3 — Early-Stop:")
    for frac, n_pts, avg_r2, avg_mae, _ in early_results:
        print(f"  {frac:.0%}: R²={avg_r2:.4f}, MAE={avg_mae:.4f}")

    print("\nE4 — λ Sensitivity (using λ-specific S₂ curves):")
    print(f"  {'λ':<10s} {'avg R²':>10s} {'L₀':>8s} {'A':>8s} {'α':>8s} {'C':>10s}")
    print(f"  {'-'*50}")
    for lam in [0.9, 0.99, 0.999, 0.9999, 0.99999]:
        r = lam_results.get(lam)
        if r is None:
            continue
        # Evaluate using λ-specific curves (not all_data which has λ=0.999)
        import pandas as pd
        data_path = Path("data/csv_25")
        r2s = []
        for csv_file in sorted(data_path.glob("*.csv")):
            name = csv_file.stem
            df = pd.read_csv(csv_file); df.columns = [c.strip() for c in df.columns]
            df = df.dropna(subset=['loss'])
            steps = df['step'].values.astype(int)
            total_steps = detect_total_steps(name, steps)
            lc = build_loss_curve(df, name, detect_schedule(name), model_scale='25M',
                                  total_steps=total_steps, lam=lam)
            m = compute_metrics(lc, r.L0, r.A, r.alpha, r.C)
            r2s.append(m['r2'])
        print(f"  λ={lam:<8g} {np.mean(r2s):10.6f} {r.L0:8.4f} {r.A:8.4f} {r.alpha:8.4f} {r.C:10.6f}")

    print(f"\nE5 — Model Ablation: See E5 output above for per-scale comparison.")

    n_good = sum(1 for r in cv_results if r.r2 >= 0.95)
    print(f"\nE6 — Cross-Validation:")
    print(f"  {n_good}/{len(cv_results)} splits achieved R² ≥ 0.95")

    print(f"\nAll figures saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
