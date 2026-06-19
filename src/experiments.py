"""
experiments.py — Run all reproduction experiments and generate figures.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from data_pipeline import load_dataset, LossCurve
from fitting import predict_loss
from fitting import fit_momentum_law, compute_metrics, unpack_params, FitResult


# ── Plot Configuration ─────────────────────────────────────────────────────

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

COLORS = {
    'constant_24000': '#2196F3',
    'constant_72000': '#1565C0',
    'cosine_24000': '#FF5722',
    'wsd_20000_24000': '#4CAF50',
    'wsdld_20000_24000': '#9C27B0',
    'wsdcon_3': '#FF9800',
    'wsdcon_9': '#795548',
    'wsdcon_18': '#607D8B',
}


def get_color(name: str) -> str:
    for key, color in COLORS.items():
        if key in name:
            return color
    return '#999999'


# ── Figure 1: Fit on Training Curves ───────────────────────────────────────

def plot_fitting(curves: dict, result: FitResult, save_path: str):
    """Plot the fit on training curves (constant_24000 + cosine_24000)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    train_names = ['constant_24000', 'cosine_24000']
    titles = ['Constant LR (η = 3e-4)', 'Cosine LR Schedule']

    for ax, name, title in zip(axes, train_names, titles):
        lc = curves[name]
        pred = predict_loss(lc.s1, lc.s2, result.L0, result.A, result.alpha, result.C)

        ax.plot(lc.s1, lc.loss, 'o', markersize=1.5, alpha=0.6,
                color=get_color(name), label='Observed loss')
        ax.plot(lc.s1, pred, '-', linewidth=1.5,
                color='black', label='Fitted: L₀+A·S₁^{-α}−C·S₂')

        ax.set_xlabel('S₁ (Forward Area)')
        ax.set_ylabel('Validation Loss')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'Fig 1: Momentum Law Fit on Training Curves\n'
                 f'L₀={result.L0:.4f}, A={result.A:.4f}, '
                 f'α={result.alpha:.4f}, C={result.C:.6f}',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Figure 2: Extrapolation to Longer Horizon ──────────────────────────────

def plot_extrapolation(curves: dict, result: FitResult, save_path: str):
    """Plot prediction on constant_72000 (3× training horizon)."""
    fig, ax = plt.subplots(figsize=(10, 5))

    lc = curves['constant_72000']
    pred = predict_loss(lc.s1, lc.s2, result.L0, result.A, result.alpha, result.C)

    # Mark the training range
    train_lc = curves['constant_24000']
    train_max_s1 = train_lc.s1[-1]

    ax.axvline(x=train_max_s1, color='gray', linestyle='--', alpha=0.5,
               label=f'Training horizon (S₁={train_max_s1:.2f})')

    ax.plot(lc.s1, lc.loss, 'o', markersize=1.2, alpha=0.5,
            color=get_color('constant_72000'), label='Observed (72K steps)')
    ax.plot(lc.s1, pred, '-', linewidth=1.5,
            color='black', label='Predicted (extrapolation)')

    metrics = compute_metrics(lc, result.L0, result.A, result.alpha, result.C)
    ax.text(0.95, 0.05, f"R² = {metrics['r2']:.6f}\nMAE = {metrics['mae']:.6f}",
            transform=ax.transAxes, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_xlabel('S₁ (Forward Area)')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Fig 2: Extrapolation to 3× Training Horizon (constant_72000)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Figure 3: Cross-Schedule Generalization ────────────────────────────────

def plot_cross_schedule(curves: dict, result: FitResult, save_path: str):
    """Plot predictions on unseen LR schedules (WSD variants)."""
    test_names = ['wsd_20000_24000', 'wsdld_20000_24000']

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    titles = ['WSD (20K stable + 4K decay)', 'WSD-LD (Linear Decay)']

    for ax, name, title in zip(axes, test_names, titles):
        lc = curves[name]
        pred = predict_loss(lc.s1, lc.s2, result.L0, result.A, result.alpha, result.C)

        ax.plot(lc.s1, lc.loss, 'o', markersize=1.5, alpha=0.6,
                color=get_color(name), label='Observed')
        ax.plot(lc.s1, pred, '-', linewidth=1.5,
                color='black', label='Predicted (unseen schedule)')

        m = compute_metrics(lc, result.L0, result.A, result.alpha, result.C)
        ax.text(0.95, 0.05, f"R²={m['r2']:.4f}, MAE={m['mae']:.4f}",
                transform=ax.transAxes, ha='right', va='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('S₁ (Forward Area)')
        ax.set_ylabel('Validation Loss')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle('Fig 3: Cross-Schedule Generalization (Unseen LR Schedules)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Figure 4: Ablation — Without S₂ term ───────────────────────────────────

def plot_ablation(curves: dict, result: FitResult, save_path: str):
    """Compare full model vs model without S₂ (-C·S₂ term removed)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    plot_names = ['constant_24000', 'cosine_24000', 'wsd_20000_24000']
    titles = ['Constant LR', 'Cosine LR', 'WSD (unseen)']

    for ax, name, title in zip(axes, plot_names, titles):
        lc = curves[name]
        pred_full = predict_loss(lc.s1, lc.s2, result.L0, result.A,
                                 result.alpha, result.C)
        pred_no_s2 = predict_loss(lc.s1, np.zeros_like(lc.s2), result.L0,
                                  result.A, result.alpha, 0.0)

        ax.plot(lc.s1, lc.loss, 'o', markersize=1.2, alpha=0.4,
                color='gray', label='Observed')
        ax.plot(lc.s1, pred_full, '-', linewidth=1.5,
                color='#4CAF50', label='Full model (with S₂)')
        ax.plot(lc.s1, pred_no_s2, '--', linewidth=1.5,
                color='#F44336', label='No S₂ (C=0)')

        m_full = np.mean(np.abs(lc.loss - pred_full))
        m_abl = np.mean(np.abs(lc.loss - pred_no_s2))
        ax.text(0.95, 0.95,
                f"MAE full: {m_full:.4f}\nMAE no S₂: {m_abl:.4f}",
                transform=ax.transAxes, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=9)

        ax.set_xlabel('S₁')
        ax.set_ylabel('Loss')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Fig 4: Ablation — Effect of Annealing Term (−C·S₂)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Figure 5: Residual Analysis ────────────────────────────────────────────

def plot_residuals(curves: dict, result: FitResult, save_path: str):
    """Plot prediction residuals for all curves."""
    all_names = ['constant_24000', 'cosine_24000', 'constant_72000',
                 'wsd_20000_24000', 'wsdld_20000_24000']

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, name in zip(axes, all_names):
        lc = curves[name]
        pred = predict_loss(lc.s1, lc.s2, result.L0, result.A, result.alpha, result.C)
        residuals = lc.loss - pred

        ax.plot(lc.s1, residuals * 1000, 'o', markersize=1.0,
                color=get_color(name), alpha=0.6)
        ax.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
        ax.set_xlabel('S₁')
        ax.set_ylabel('Residual (×10⁻³)')
        ax.set_title(f'{name}')
        ax.grid(True, alpha=0.3)

        rmse = np.sqrt(np.mean(residuals ** 2)) * 1000
        ax.text(0.05, 0.95, f'RMSE={rmse:.2f}e-3',
                transform=ax.transAxes, va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))

    # Hide unused subplot
    if len(all_names) < len(axes):
        axes[-1].set_visible(False)

    fig.suptitle('Fig 5: Prediction Residuals Across All Schedules',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Figure 6: Loss vs Steps (original x-axis) ─────────────────────────────

def plot_loss_vs_steps(curves: dict, result: FitResult, save_path: str):
    """Plot loss curves against original training steps."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    plot_specs = [
        ('constant_24000', 'Constant, 24K steps', True),
        ('cosine_24000', 'Cosine, 24K steps', True),
        ('constant_72000', 'Constant, 72K steps (extrapolation)', False),
        ('wsd_20000_24000', 'WSD, 24K steps', False),
        ('wsdld_20000_24000', 'WSD-LD, 24K steps', False),
    ]

    for ax, (name, title, is_train) in zip(axes, plot_specs):
        lc = curves[name]
        pred = predict_loss(lc.s1, lc.s2, result.L0, result.A, result.alpha, result.C)

        ax.plot(lc.steps, lc.loss, 'o', markersize=1.0, alpha=0.5,
                color=get_color(name), label='Observed')
        ax.plot(lc.steps, pred, '-', linewidth=1.2,
                color='black', label='Predicted')

        m = compute_metrics(lc, result.L0, result.A, result.alpha, result.C)
        tag = '(Train)' if is_train else '(Test)'
        ax.text(0.95, 0.05, f"{tag} R²={m['r2']:.4f}, MAE={m['mae']:.4f}",
                transform=ax.transAxes, ha='right', va='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4), fontsize=8)

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Validation Loss')
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[-1].set_visible(False)

    fig.suptitle('Fig 6: Predicted vs Observed Loss Curves (Original Steps)',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    output_dir = Path("figs")
    output_dir.mkdir(exist_ok=True)

    print("Loading data...")
    curves = load_dataset()

    # Fit on constant + cosine (24K steps)
    train_names = ['constant_24000', 'cosine_24000']
    train_curves = [curves[n] for n in train_names]
    print(f"Fitting Momentum Law on: {train_names}...")
    result = fit_momentum_law(train_curves, n_restarts=20)

    L0, A, alpha, C = result.L0, result.A, result.alpha, result.C
    print(f"\n{'='*60}")
    print(f"Fitted parameters:")
    print(f"  L₀    = {L0:.6f}")
    print(f"  A     = {A:.6f}")
    print(f"  α     = {alpha:.6f}")
    print(f"  C     = {C:.8f}")
    print(f"  Huber loss = {result.final_loss:.10f}")
    print(f"  Converged: {result.success}")
    print(f"{'='*60}\n")

    # Print all metrics
    print(f"{'Curve':30s} {'R²':>10s} {'MAE':>10s} {'MSE':>12s} {'Type':>8s}")
    print("-" * 72)
    for name in sorted(curves.keys()):
        m = compute_metrics(curves[name], L0, A, alpha, C)
        curve_type = "TRAIN" if name in train_names else "TEST"
        print(f"{name:30s} {m['r2']:10.6f} {m['mae']:10.6f} "
              f"{m['mse']:12.8f} {curve_type:>8s}")

    # Generate all figures
    print(f"\n── Generating Figures ──")
    plot_fitting(curves, result, str(output_dir / "fig1_fitting.pdf"))
    plot_extrapolation(curves, result, str(output_dir / "fig2_extrapolation.pdf"))
    plot_cross_schedule(curves, result, str(output_dir / "fig3_cross_schedule.pdf"))
    plot_ablation(curves, result, str(output_dir / "fig4_ablation.pdf"))
    plot_residuals(curves, result, str(output_dir / "fig5_residuals.pdf"))
    plot_loss_vs_steps(curves, result, str(output_dir / "fig6_loss_vs_steps.pdf"))

    # ── Additional Analysis ──

    # 1. S₂ contribution analysis
    print(f"\n── S₂ Contribution Analysis ──")
    for name in train_names + ['wsd_20000_24000', 'constant_72000']:
        lc = curves[name]
        pred_full = predict_loss(lc.s1, lc.s2, L0, A, alpha, C)
        pred_no_s2 = predict_loss(lc.s1, np.zeros_like(lc.s2), L0, A, alpha, 0)
        delta = pred_no_s2 - pred_full  # benefit from S₂ term
        print(f"  {name:30s}: S₂ benefit at final step = {delta[-1]:.6f} "
              f"(→ {delta[-1]*100:.2f}% of loss)")

    # 2. Cross-validation: fit on single schedule, predict the other
    print(f"\n── Leave-One-Schedule-Out Cross-Validation ──")
    for fit_name in train_names:
        test_name = [n for n in train_names if n != fit_name][0]
        fit_lc = curves[fit_name]
        print(f"  Fit: {fit_name} → Predict: {test_name}")
        r = fit_momentum_law([fit_lc], n_restarts=10)
        test_lc = curves[test_name]
        m = compute_metrics(test_lc, r.L0, r.A, r.alpha, r.C)
        print(f"    Params: L₀={r.L0:.4f}, A={r.A:.4f}, α={r.alpha:.4f}, C={r.C:.6f}")
        print(f"    Test R²={m['r2']:.4f}, MAE={m['mae']:.4f}")

    print(f"\nAll figures saved to {output_dir}/")


if __name__ == "__main__":
    main()
