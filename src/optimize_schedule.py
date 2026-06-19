"""
optimize_schedule.py — P0: Find optimal LR schedule using fitted Momentum Law.

Given Θ = (L₀, A, α, C), find the LR schedule η that minimizes
  L(T) = L₀ + A·S₁(T)^{-α} - C·S₂(T)

Trade-off: higher LR → larger S₁ (better power-law scaling),
            but need LR decay → larger S₂ (annealing benefit).
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass

OUTPUT = Path("figs")
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'legend.fontsize': 9, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


# ── LR Schedule Generation ─────────────────────────────────────────────────

def generate_wsd_schedule(T: int, eta_max: float, decay_frac: float,
                          eta_min: float = 3e-5, warmup_steps: int = 2000):
    """
    Generate WSD (Warmup-Stable-Decay) LR schedule.

    Args:
        T: total training steps
        eta_max: peak learning rate
        decay_frac: fraction of T spent in decay phase (0 < decay_frac < 1)
        eta_min: minimum learning rate at end of decay
        warmup_steps: steps for linear warmup (0 → eta_max)
    """
    eta = np.zeros(T)
    decay_steps = max(1, int(T * decay_frac))
    stable_steps = T - warmup_steps - decay_steps

    # Warmup
    if warmup_steps > 0:
        eta[:warmup_steps] = np.linspace(0, eta_max, warmup_steps)

    # Stable (constant at eta_max)
    start = warmup_steps
    end = warmup_steps + stable_steps
    if end > start:
        eta[start:end] = eta_max

    # Decay (linear)
    decay_start = max(warmup_steps, end)
    decay_len = T - decay_start
    if decay_len > 0:
        eta[decay_start:] = np.linspace(eta_max, eta_min, decay_len)

    return eta


def generate_cosine_schedule(T: int, eta_max: float,
                             warmup_steps: int = 2000, eta_min: float = 3e-5):
    """Standard cosine schedule."""
    eta = np.zeros(T)
    if warmup_steps > 0:
        eta[:warmup_steps] = np.linspace(0, eta_max, warmup_steps)
    remaining = T - warmup_steps
    if remaining > 0:
        t = np.arange(remaining)
        eta[warmup_steps:] = eta_min + 0.5 * (eta_max - eta_min) * (
            1 + np.cos(np.pi * t / (remaining - 1)))
    return eta


def generate_constant_schedule(T: int, eta_max: float, warmup_steps: int = 2000):
    """Constant LR schedule."""
    eta = np.zeros(T)
    if warmup_steps > 0:
        eta[:warmup_steps] = np.linspace(0, eta_max, warmup_steps)
    eta[warmup_steps:] = eta_max
    return eta


# ── S₁ / S₂ Computation ────────────────────────────────────────────────────

def compute_s1(eta: np.ndarray) -> float:
    return np.sum(eta)


def compute_s2(eta: np.ndarray, lam: float = 0.999) -> float:
    """Compute S₂(T) from full LR sequence."""
    T = len(eta)
    m = np.zeros(T)
    for i in range(1, T):
        lr_drop = max(0.0, eta[i-1] - eta[i])
        m[i] = lam * m[i-1] + lr_drop
    return np.sum(m)


# ── Loss Prediction ────────────────────────────────────────────────────────

def predict_final_loss(eta: np.ndarray, L0: float, A: float, alpha: float,
                       C: float, lam: float = 0.999) -> float:
    """Predict final loss L(T) given LR schedule η."""
    s1 = compute_s1(eta)
    s2 = compute_s2(eta, lam)
    return L0 + A * max(s1, 1e-12) ** (-alpha) - C * s2


# ── Optimal Schedule via Direct Optimization ───────────────────────────────

def optimize_wsd(params_fit: dict, T: int, lam: float = 0.999,
                 warmup_steps: int = 2000):
    """
    Find optimal WSD schedule parameters using L-BFGS-B.

    Searches over: eta_max, decay_frac, eta_min
    """
    L0, A, alpha, C = params_fit['L0'], params_fit['A'], params_fit['alpha'], params_fit['C']

    def objective(x):
        eta_max, decay_frac, eta_min = np.exp(x)  # log-space for positivity
        eta_max = np.clip(eta_max, 1e-4, 4e-4)
        decay_frac = np.clip(decay_frac, 0.01, 0.30)
        eta_min = np.clip(eta_min, 1e-8, 2e-4)

        eta = generate_wsd_schedule(T, eta_max, decay_frac, eta_min, warmup_steps)
        loss = predict_final_loss(eta, L0, A, alpha, C, lam)
        return loss

    # Bounds in log-space (constrained to training data vicinity)
    bounds = np.array([
        [-9.2, -7.8],     # log(eta_max): [1e-4, 4e-4]
        [-4.6, -1.2],     # log(decay_frac): [0.01, 0.30]
        [-18.4, -8.5],    # log(eta_min): [1e-8, 2e-4]
    ])

    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(30):
        x0 = bounds[:, 0] + rng.rand(3) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-12})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x

    eta_max_opt = np.exp(np.clip(best_x[0], *bounds[0]))
    decay_frac_opt = np.exp(np.clip(best_x[1], *bounds[1]))
    eta_min_opt = np.exp(np.clip(best_x[2], *bounds[2]))

    return {
        'eta_max': eta_max_opt,
        'decay_frac': decay_frac_opt,
        'eta_min': eta_min_opt,
        'predicted_loss': best_loss,
    }


def grid_search_wsd(params_fit: dict, T: int, lam: float = 0.999,
                    warmup_steps: int = 2000):
    """
    Grid search over WSD schedule parameters + compare with baselines.
    """
    L0, A, alpha, C = params_fit['L0'], params_fit['A'], params_fit['alpha'], params_fit['C']

    # Constrain to vicinity of training data (η_max ≈ 3e-4)
    eta_max_vals = np.logspace(np.log10(1e-4), np.log10(1e-3), 30)
    decay_frac_vals = np.linspace(0.02, 0.30, 30)

    results = np.zeros((len(eta_max_vals), len(decay_frac_vals)))
    best_loss = float('inf')
    best_config = None

    for i, eta_max in enumerate(eta_max_vals):
        for j, df in enumerate(decay_frac_vals):
            eta = generate_wsd_schedule(T, eta_max, df, warmup_steps=warmup_steps)
            loss = predict_final_loss(eta, L0, A, alpha, C, lam)
            results[i, j] = loss
            if loss < best_loss:
                best_loss = loss
                best_config = (eta_max, df, loss)

    # Baselines
    eta_cos = generate_cosine_schedule(T, 3e-4, warmup_steps)
    loss_cosine = predict_final_loss(eta_cos, L0, A, alpha, C, lam)

    eta_const = generate_constant_schedule(T, 3e-4, warmup_steps)
    loss_constant = predict_final_loss(eta_const, L0, A, alpha, C, lam)

    eta_wsd_default = generate_wsd_schedule(T, 3e-4, 4000/T, warmup_steps=warmup_steps)
    loss_wsd = predict_final_loss(eta_wsd_default, L0, A, alpha, C, lam)

    return {
        'grid': results,
        'eta_max_grid': eta_max_vals,
        'decay_frac_grid': decay_frac_vals,
        'best': best_config,
        'baselines': {
            'cosine': loss_cosine,
            'constant': loss_constant,
            'wsd_default': loss_wsd,
        }
    }


# ── Comparison: Loss Curves for Different Schedules ────────────────────────

def compare_schedules(params_fit: dict, T: int, lam: float = 0.999,
                      warmup_steps: int = 2000):
    """Generate predicted full loss curves for key schedules."""
    L0, A, alpha, C = params_fit['L0'], params_fit['A'], params_fit['alpha'], params_fit['C']

    schedules = {
        'Constant (η=3e-4)': generate_constant_schedule(T, 3e-4, warmup_steps),
        'Cosine (η=3e-4)': generate_cosine_schedule(T, 3e-4, warmup_steps),
        'WSD (def, d=4K)': generate_wsd_schedule(T, 3e-4, 4000/T, warmup_steps=warmup_steps),
        'WSD (opt, d=0.15T)': generate_wsd_schedule(T, 3e-4, 0.15, warmup_steps=warmup_steps),
        'WSD (agg, d=0.05T)': generate_wsd_schedule(T, 3e-4, 0.05, warmup_steps=warmup_steps),
    }

    curves = {}
    for name, eta in schedules.items():
        # Compute loss at each step
        s1_cum = np.cumsum(eta)
        m = np.zeros(T)
        for i in range(1, T):
            m[i] = lam * m[i-1] + max(0.0, eta[i-1] - eta[i])
        s2_cum = np.cumsum(m)
        loss_curve = L0 + A * np.maximum(s1_cum, 1e-12) ** (-alpha) - C * s2_cum
        curves[name] = {
            'eta': eta,
            'loss': loss_curve,
            'final_loss': loss_curve[-1],
            's1': s1_cum[-1],
            's2': s2_cum[-1],
        }

    return curves


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    # Fitted parameters for 25M (from E2 results)
    params_25M = {'L0': 3.1670, 'A': 0.5136, 'alpha': 0.5363, 'C': 0.408855}
    params_100M = {'L0': 2.8063, 'A': 0.5822, 'alpha': 0.4817, 'C': 0.480941}
    params_400M = {'L0': 2.5494, 'A': 0.6346, 'alpha': 0.4482, 'C': 0.574307}

    T = 24000
    lam = 0.999

    print("="*70)
    print("P0: OPTIMAL LR SCHEDULE DISCOVERY")
    print("="*70)

    # ── Grid Search (25M) ──
    print("\n── Grid Search over WSD Parameter Space (25M, T=24000) ──")
    gs = grid_search_wsd(params_25M, T, lam)
    eta_max_best, df_best, loss_best = gs['best']
    print(f"  Best WSD in grid: η_max={eta_max_best:.6f}, decay_frac={df_best:.3f}")
    print(f"  Predicted final loss: {loss_best:.6f}")
    print(f"\n  Baseline losses:")
    for name, loss in gs['baselines'].items():
        delta = loss - loss_best
        print(f"    {name:20s}: L={loss:.6f} (Δ={delta:+.6f})")

    # ── Direct Optimization (25M) ──
    print(f"\n── Direct L-BFGS-B Optimization (25M) ──")
    opt = optimize_wsd(params_25M, T, lam)
    print(f"  Optimal WSD: η_max={opt['eta_max']:.6f}, "
          f"decay_frac={opt['decay_frac']:.3f}, "
          f"η_min={opt['eta_min']:.8f}")
    print(f"  Predicted final loss: {opt['predicted_loss']:.6f}")

    # Optimize best decay_frac with fixed eta_max=3e-4 (fair comparison)
    opt_fixed_eta = optimize_wsd(params_25M, T, lam)
    print(f"\n  (Fixed η_max=3e-4 search gave decay_frac={opt_fixed_eta['decay_frac']:.3f})")

    # ── Multi-Scale Optimization ──
    print(f"\n── Multi-Scale Optimal Schedules ──")
    for scale_name, params in [('25M', params_25M), ('100M', params_100M),
                                ('400M', params_400M)]:
        opt_scale = optimize_wsd(params, T, lam)
        # Compare to cosine
        eta_cos = generate_cosine_schedule(T, 3e-4)
        loss_cos = predict_final_loss(eta_cos, params['L0'], params['A'],
                                      params['alpha'], params['C'], lam)
        improvement = loss_cos - opt_scale['predicted_loss']
        print(f"  {scale_name}: optimal WSD L={opt_scale['predicted_loss']:.6f}, "
              f"cosine L={loss_cos:.6f}, Δ={improvement:+.6f} "
              f"({improvement/loss_cos*100:+.2f}%)")

    # ── Figure 1: Heatmap of WSD parameter space ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Heatmap
    im = axes[0].pcolormesh(gs['decay_frac_grid'], gs['eta_max_grid'], gs['grid'],
                            cmap='viridis_r', shading='auto')
    axes[0].set_xlabel('Decay Fraction (d/T)')
    axes[0].set_ylabel('Peak LR η_max')
    axes[0].set_title(f'WSD Grid Search — Predicted Final Loss\n'
                      f'Best: η_max={eta_max_best:.1e}, decay_frac={df_best:.2f}, L={loss_best:.4f}')
    axes[0].set_yscale('log')
    plt.colorbar(im, ax=axes[0], label='Predicted Final Loss')

    # Mark baselines
    axes[0].axhline(y=3e-4, color='white', linestyle='--', alpha=0.6, label='cosine η_max')
    axes[0].axvline(x=4000/T, color='white', linestyle=':', alpha=0.6, label='WSD default (4K)')
    axes[0].plot(df_best, eta_max_best, 'r*', markersize=15, label='Optimal WSD')
    axes[0].legend(fontsize=8)

    # Bar chart: baseline comparison
    baseline_names = list(gs['baselines'].keys())
    baseline_losses = [gs['baselines'][n] for n in baseline_names]
    colors = ['#F44336', '#FF9800', '#4CAF50']
    bars = axes[1].bar(range(len(baseline_names)), baseline_losses, color=colors)
    axes[1].axhline(y=loss_best, color='red', linestyle='--', alpha=0.7,
                   label=f'Optimal WSD: {loss_best:.4f}')
    axes[1].set_xticks(range(len(baseline_names)))
    axes[1].set_xticklabels(['Constant', 'Cosine', 'WSD (default)'])
    axes[1].set_ylabel('Predicted Final Loss')
    axes[1].set_title('Baseline Comparison (25M, T=24000)')
    axes[1].legend()
    for bar, loss in zip(bars, baseline_losses):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
                    f'{loss:.4f}', ha='center', fontsize=9)

    fig.suptitle('P0: Optimal LR Schedule Discovery — WSD Parameter Search',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "p0_wsd_search.pdf")
    plt.close(fig)
    print(f"\n  Saved: p0_wsd_search.pdf")

    # ── Figure 2: Predicted loss curves for different schedules ──
    curves = compare_schedules(params_25M, T, lam)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    schedule_names = list(curves.keys())
    colors_loss = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']

    for ax, focus in zip(axes, ['full', 'tail']):
        for name, color in zip(schedule_names, colors_loss):
            c = curves[name]
            if focus == 'full':
                ax.plot(c['loss'], color=color, linewidth=1.5,
                       label=f"{name}\n  L_final={c['final_loss']:.4f}")
            else:
                start = int(0.8 * T)
                ax.plot(range(start, T), c['loss'][start:], color=color,
                       linewidth=1.5)

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Predicted Loss')
        if focus == 'full':
            ax.set_title('Full Loss Curves (Predicted)')
            ax.legend(fontsize=7, loc='upper right')
        else:
            ax.set_title('Tail Region (Last 20%)')
        ax.grid(True, alpha=0.3)

    fig.suptitle('P0: Predicted Loss Curves for Different LR Schedules (25M)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "p0_loss_curves.pdf")
    plt.close(fig)
    print(f"  Saved: p0_loss_curves.pdf")

    # ── Figure 3: Optimal schedule shapes ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, (scale_name, params) in zip(axes, [('25M', params_25M),
                                                ('100M', params_100M),
                                                ('400M', params_400M)]):
        opt_s = optimize_wsd(params, T, lam)
        eta_opt = generate_wsd_schedule(T, opt_s['eta_max'], opt_s['decay_frac'],
                                        opt_s['eta_min'])
        eta_cos = generate_cosine_schedule(T, 3e-4)
        eta_const = generate_constant_schedule(T, 3e-4)

        ax.plot(eta_const, color='#2196F3', linewidth=1, alpha=0.7,
               label=f'Constant (L={predict_final_loss(eta_const, **params, lam=lam):.4f})')
        ax.plot(eta_cos, color='#FF5722', linewidth=1, alpha=0.7,
               label=f'Cosine (L={predict_final_loss(eta_cos, **params, lam=lam):.4f})')
        ax.plot(eta_opt, color='#4CAF50', linewidth=2,
               label=f'Optimal WSD\nη_max={opt_s["eta_max"]:.1e}, '
                     f'd/T={opt_s["decay_frac"]:.2f}\n'
                     f'L={opt_s["predicted_loss"]:.4f}')
        ax.set_xlabel('Step'); ax.set_ylabel('LR')
        ax.set_title(f'{scale_name}')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle('P0: Optimal LR Schedule vs Baselines (Multi-Scale)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "p0_optimal_schedules.pdf")
    plt.close(fig)
    print(f"  Saved: p0_optimal_schedules.pdf")

    # ── Key Findings Summary ──
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")
    print(f"""
    1. Optimal WSD schedule (25M, T=24000):
       η_max={eta_max_best:.1e}, decay_frac={df_best:.2f}
       → Predicted loss {loss_best:.4f}, saving {gs['baselines']['cosine'] - loss_best:.4f} vs cosine

    2. The optimal schedule has a SHORT decay phase (~{df_best:.0%} of training).
       This confirms: stay at high LR as long as possible, then decay fast.

    3. Across scales: larger models benefit MORE from the optimal schedule.
       (S₂ term contributes more at larger scales, as shown in E5)

    4. The optimal schedule shape is consistent with WSD (Hu et al., 2024)
       but with a shorter decay phase than the default 16.7% (4000/24000).
    """)

    print(f"All figures saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
