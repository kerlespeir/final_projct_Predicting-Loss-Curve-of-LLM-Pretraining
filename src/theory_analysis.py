"""
theory_analysis.py — Three theoretical investigations:

Direction 1: Pure power-law α from constant LR only.
  Hypothesis: α extracted from constant LR (S₂=0) should match
  Momentum Law α. If not, the S₂ term is absorbing power-law behavior.

Direction 2: Power-law forgetting kernel vs exponential kernel.
  Li et al. predict K(t) ∝ (1+t)^{-(2-1/β)}.
  We test if a power-law kernel improves over λ=0.999 exponential.

Direction 3: Noise overfitting hypothesis.
  Do larger models accumulate more noise during stable phase,
  explaining their larger C parameter?
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import spearmanr

from data_pipeline import (load_all_scales, LossCurve, build_lr_schedule,
                           compute_s1, compute_s2, detect_schedule, detect_total_steps)
from fitting import (fit_momentum_law, compute_metrics, predict_loss,
                     huber_loss_vec, FitResult)

OUTPUT = Path("figs")
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'legend.fontsize': 8, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

SCALE_COLORS = {'25M': '#2196F3', '100M': '#FF9800', '400M': '#4CAF50'}
TRAIN_NAMES = ['constant_24000', 'cosine_24000']
ALL_NAMES_24K = TRAIN_NAMES + ['wsd_20000_24000', 'wsdld_20000_24000']


# ══════════════════════════════════════════════════════════════════════════════
# DIRECTION 1: Pure Power-Law α from Constant LR
# ══════════════════════════════════════════════════════════════════════════════

def fit_pure_power_law(lc: LossCurve, n_restarts: int = 20):
    """
    Fit L(s) = L₀ + A · S₁^{-α} on a single constant-LR curve (S₂=0).
    Returns L₀, A, α, and fit loss.
    """
    s1, loss = lc.s1, lc.loss

    def unpack(x):
        return tuple(np.exp(x))

    def objective(x):
        L0, A, alpha = unpack(x)
        pred = L0 + A * np.maximum(s1, 1e-12) ** (-alpha)
        return np.mean(huber_loss_vec(loss - pred))

    bounds = np.array([[-13.8, 4.6], [-13.8, 4.6], [-6.9, 0.7]])
    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(n_restarts):
        x0 = bounds[:, 0] + rng.rand(3) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-12})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x
    L0, A, alpha = unpack(best_x)
    return {'L0': L0, 'A': A, 'alpha': alpha, 'loss': best_loss}


def direction_1(all_data: dict):
    """
    Direction 1: Extract pure α from constant LR data and compare with
    Momentum Law's jointly-fitted α.
    """
    print("\n" + "="*70)
    print("DIRECTION 1: PURE POWER-LAW α FROM CONSTANT LR")
    print("="*70)

    results = {}
    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        const_24k = curves.get('constant_24000')
        cos_24k = curves.get('cosine_24000')
        if const_24k is None:
            continue

        # Pure power law from constant LR only (S₂=0, 3 params)
        pure = fit_pure_power_law(const_24k, n_restarts=20)

        # Momentum Law from constant + cosine (4 params)
        train = [curves[n] for n in TRAIN_NAMES if n in curves]
        ml = fit_momentum_law(train, n_restarts=20)

        # Test: does pure α + C=0 predict cosine well?
        # If α is absorbing S₂ behavior, pure α ≠ ml α
        pred_pure = pure['L0'] + pure['A'] * np.maximum(cos_24k.s1, 1e-12) ** (-pure['alpha'])
        ss_res = np.sum((cos_24k.loss - pred_pure)**2)
        ss_tot = np.sum((cos_24k.loss - np.mean(cos_24k.loss))**2)
        r2_pure_on_cos = 1.0 - ss_res / max(ss_tot, 1e-12)

        results[scale] = {'pure': pure, 'ml': ml, 'r2_pure_on_cos': r2_pure_on_cos}

        delta_alpha = pure['alpha'] - ml.alpha
        print(f"\n  {scale}:")
        print(f"    Pure α (const only):   {pure['alpha']:.4f}  "
              f"(L₀={pure['L0']:.4f}, A={pure['A']:.4f})")
        print(f"    ML α (const+cos):      {ml.alpha:.4f}  "
              f"(L₀={ml.L0:.4f}, A={ml.A:.4f}, C={ml.C:.4f})")
        print(f"    Δα = {delta_alpha:+.4f} ({delta_alpha/pure['alpha']*100:+.1f}%)")
        print(f"    Pure model → cosine R²: {r2_pure_on_cos:.4f}")
        if r2_pure_on_cos < 0.9:
            print(f"    → Pure power law FAILS on cosine (R²<0.9)")
            print(f"    → S₂ term captures REAL physics, not an artifact.")
        else:
            print(f"    → Pure power law predicts cosine well.")
            print(f"    → S₂ term may be redundant for this scale.")

    # ── Figure: α comparison ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, (scale, res) in zip(axes, results.items()):
        curves = all_data[scale]
        const_24k = curves['constant_24000']
        cos_24k = curves['cosine_24000']

        # Plot constant curve with pure fit
        s1_fine = np.linspace(1, 25, 200)
        pure_pred = res['pure']['L0'] + res['pure']['A'] * s1_fine ** (-res['pure']['alpha'])
        pure_pred_cos = res['pure']['L0'] + res['pure']['A'] * np.maximum(cos_24k.s1, 1e-12) ** (-res['pure']['alpha'])

        ax.plot(const_24k.s1, const_24k.loss, 'o', markersize=1.5, alpha=0.5,
               color='#2196F3', label='Constant (observed)')
        ax.plot(cos_24k.s1, cos_24k.loss, 'o', markersize=1.5, alpha=0.5,
               color='#FF5722', label='Cosine (observed)')
        ax.plot(s1_fine, pure_pred, '-', linewidth=2, color='#1565C0',
               label=f'Pure PL fit: α={res["pure"]["alpha"]:.3f}')
        ax.plot(cos_24k.s1, pure_pred_cos, '--', linewidth=1.5, color='#F44336',
               label=f'Pure→Cos: R²={res["r2_pure_on_cos"]:.3f}')

        ax.set_xlabel('S₁'); ax.set_ylabel('Loss')
        ax.set_title(f'{scale}: Pure α={res["pure"]["alpha"]:.3f}, '
                    f'ML α={res["ml"].alpha:.3f}')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle('Direction 1: Pure Power-Law α vs Momentum Law α',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "theory_d1_alpha_comparison.pdf")
    plt.close(fig)
    print(f"\n  Saved: theory_d1_alpha_comparison.pdf")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# DIRECTION 2: Power-Law Forgetting Kernel vs Exponential
# ══════════════════════════════════════════════════════════════════════════════

def compute_s2_powerlaw(eta: np.ndarray, beta: float) -> np.ndarray:
    """
    Compute S₂ using power-law forgetting kernel:
      S₂(t) = Σ_{k=1}^{t} max(0, η_{k-1} - η_k) · (1 + t - k)^{-(2 - 1/β)}
    """
    T = len(eta)
    s2 = np.zeros(T)
    gamma = 2.0 - 1.0 / max(beta, 0.01)
    for t in range(1, T):
        lr_drop = max(0.0, eta[t-1] - eta[t])
        if lr_drop > 0:
            # Convolution: past drops weighted by power-law kernel
            for k in range(1, t+1):
                drop_k = max(0.0, eta[k-1] - eta[k])
                if drop_k > 0:
                    s2[t] += drop_k * (1.0 + t - k) ** (-gamma)
    return np.cumsum(s2)


def compute_s2_pl_fast(eta: np.ndarray, gamma: float) -> np.ndarray:
    """
    Fast O(T²) computation of power-law kernel S₂.
    Uses direct convolution without storing m_i.
    """
    T = len(eta)
    m = np.zeros(T)
    for t in range(1, T):
        lr_drop = max(0.0, eta[t-1] - eta[t])
        if lr_drop > 0:
            # Add new drop
            m[t] = lr_drop
        # Past contributions (truncated for speed)
        lookback = min(t, 5000)
        start = max(0, t - lookback)
        kernel = (1.0 + np.arange(t - start, 0, -1)) ** (-gamma)
        m[t] += np.sum(m[start:t] * kernel[:t-start])
    return np.cumsum(m)


def compute_s2_pl_conv(eta: np.ndarray, gamma: float) -> np.ndarray:
    """
    Clean power-law kernel S₂ via convolution formula:

    Each LR drop at step k of magnitude Δ_k = η_{k-1} - η_k contributes
    Δ_k · K(t-k) to the annealing effect at step t, where
    K(τ) = (1+τ)^{-γ} with γ = 2 - 1/β.

    At each step t, the total annealing effect is:
    S₂_effect(t) = Σ_{k=1}^{t} Δ_k · K(t-k)

    And S₂(t) = Σ_{i=1}^{t} S₂_effect(i)
    """
    T = len(eta)
    s2 = np.zeros(T)
    drops = np.maximum(0.0, np.diff(eta, prepend=eta[0]))
    kernel_cache = (1.0 + np.arange(T)) ** (-gamma)

    for t in range(1, T):
        if t < 5000:
            # Full convolution
            tau = t - np.arange(1, t+1)
            s2[t] = np.sum(drops[1:t+1] * (1.0 + tau) ** (-gamma))
        else:
            # Truncated (last 5000 steps dominate)
            tau = np.arange(1, 5001)[::-1]
            s2[t] = np.sum(drops[t-4999:t+1] * (1.0 + tau) ** (-gamma))

    return np.cumsum(s2)


def fit_momentum_law_pl(curves: list, gamma: float, n_restarts: int = 15):
    """
    Fit Momentum Law with power-law kernel S₂.
    Fixed gamma; optimizes (L₀, A, α, C) in log-space.
    """
    def unpack(x):
        return tuple(np.exp(x))

    # Precompute S₂ for each curve with given gamma
    pl_s2_list = []
    for lc in curves:
        eta = build_lr_schedule(lc.schedule_type, lc.total_steps, eta_max=3e-4)
        s2_full = compute_s2_pl_conv(eta, gamma)
        s2_logged = np.array([s2_full[min(s-1, lc.total_steps-1)] for s in lc.steps])
        pl_s2_list.append(s2_logged)

    def objective(x):
        L0, A, alpha, C = unpack(x)
        total = 0.0; n_pts = 0
        for lc, pl_s2 in zip(curves, pl_s2_list):
            pred = L0 + A * np.maximum(lc.s1, 1e-12) ** (-alpha) - C * pl_s2
            total += np.sum(huber_loss_vec(lc.loss - pred))
            n_pts += len(lc.loss)
        return total / max(1, n_pts)

    bounds = np.array([[-13.8, 4.6], [-13.8, 4.6], [-6.9, 0.7], [-18.4, 2.3]])
    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(n_restarts):
        x0 = bounds[:, 0] + rng.rand(4) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-10})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x
    L0, A, alpha, C = unpack(best_x)
    return {'L0': L0, 'A': A, 'alpha': alpha, 'C': C, 'loss': best_loss}


def direction_2(all_data: dict):
    """
    Direction 2: Compare exponential kernel (λ=0.999) vs power-law kernel.
    Li et al. predict K(t) ∝ (1+t)^{-(2-1/β)}.
    Tests: for various γ = 2-1/β, does power-law kernel outperform exponential?
    """
    print("\n" + "="*70)
    print("DIRECTION 2: POWER-LAW vs EXPONENTIAL FORGETTING KERNEL")
    print("="*70)

    scale = '25M'
    curves = all_data[scale]
    train = [curves[n] for n in TRAIN_NAMES if n in curves]
    test_names = [n for n in ALL_NAMES_24K + ['constant_72000']
                  if n in curves and n not in TRAIN_NAMES]

    # Baseline: exponential kernel λ=0.999
    ml_exp = fit_momentum_law(train, n_restarts=20)

    # Test power-law kernel with different γ values
    # γ = 2 - 1/β. For β ∈ {0.5, 0.67, 1.0, 2.0}:
    #   γ ∈ {0, 0.5, 1.0, 1.5}
    gamma_vals = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]

    print(f"\n  Exponential kernel (λ=0.999):")
    print(f"    Train loss={ml_exp.final_loss:.8f}, "
          f"L₀={ml_exp.L0:.4f}, α={ml_exp.alpha:.4f}, C={ml_exp.C:.4f}")

    # Evaluate exponential on test
    exp_test_r2 = []
    for name in test_names:
        m = compute_metrics(curves[name], ml_exp.L0, ml_exp.A, ml_exp.alpha, ml_exp.C)
        exp_test_r2.append(m['r2'])

    print(f"\n  Power-law kernel results:")
    print(f"  {'γ':>8s} {'β≈':>8s} {'train loss':>12s} {'L₀':>8s} {'α':>8s} {'C':>10s} {'test avg R²':>12s}")
    print(f"  {'-'*70}")

    best_gamma, best_test_r2 = None, -float('inf')
    pl_results = {}

    for gamma in gamma_vals:
        beta_approx = 1.0 / max(2.0 - gamma, 0.01)
        r = fit_momentum_law_pl(train, gamma, n_restarts=10)

        # Evaluate on test
        test_r2 = []
        for name in test_names:
            lc = curves[name]
            eta = build_lr_schedule(lc.schedule_type, lc.total_steps, eta_max=3e-4)
            s2_full = compute_s2_pl_conv(eta, gamma)
            s2 = np.array([s2_full[min(s-1, lc.total_steps-1)] for s in lc.steps])
            pred = r['L0'] + r['A'] * np.maximum(lc.s1, 1e-12) ** (-r['alpha']) - r['C'] * s2
            ss_res = np.sum((lc.loss - pred)**2)
            ss_tot = np.sum((lc.loss - np.mean(lc.loss))**2)
            test_r2.append(1.0 - ss_res / max(ss_tot, 1e-12))

        avg_test_r2 = np.mean(test_r2) if test_r2 else 0
        pl_results[gamma] = {'params': r, 'test_r2': avg_test_r2, 'beta_approx': beta_approx}

        if avg_test_r2 > best_test_r2:
            best_test_r2 = avg_test_r2
            best_gamma = gamma

        marker = " ← best" if avg_test_r2 == best_test_r2 else ""
        print(f"  {gamma:8.3f} {beta_approx:8.3f} {r['loss']:12.8f} {r['L0']:8.4f} "
              f"{r['alpha']:8.4f} {r['C']:10.6f} {avg_test_r2:12.4f}{marker}")

    exp_avg = np.mean(exp_test_r2)
    print(f"\n  Comparison:")
    print(f"    Exponential (λ=0.999): test avg R² = {exp_avg:.4f}")
    print(f"    Best power-law (γ={best_gamma:.3f}, β≈{1.0/max(2.0-best_gamma,0.01):.3f}): "
          f"test avg R² = {best_test_r2:.4f}")
    print(f"    ΔR² = {best_test_r2 - exp_avg:+.4f}")

    # ── Figure: Kernel comparison ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Kernel shapes
    tau = np.arange(1, 200)
    ax = axes[0]
    # Exponential kernel (normalized)
    lam = 0.999
    exp_kernel = lam ** tau
    ax.plot(tau, exp_kernel / exp_kernel[0], linewidth=2, color='#2196F3',
           label=f'Exponential (λ=0.999)')
    for gamma in [0.3, 0.5, 1.0, 1.5]:
        pl_kernel = (1.0 + tau) ** (-gamma)
        ax.plot(tau, pl_kernel / pl_kernel[0], '--', linewidth=1.5,
               label=f'Power-law (γ={gamma:.1f})')
    ax.set_xlabel('τ (lag)'); ax.set_ylabel('K(τ) / K(0)')
    ax.set_title('Forgetting Kernel Shapes')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Test R² vs γ
    ax = axes[1]
    gammas = sorted(pl_results.keys())
    r2s = [pl_results[g]['test_r2'] for g in gammas]
    ax.plot(gammas, r2s, 'o-', color='#FF5722', markersize=8, linewidth=2)
    ax.axhline(y=exp_avg, color='#2196F3', linestyle='--', linewidth=1.5,
              label=f'Exponential (R²={exp_avg:.4f})')
    ax.set_xlabel('γ (power-law exponent)')
    ax.set_ylabel('Avg Test R²')
    ax.set_title('Power-Law Kernel Performance vs γ')
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle('Direction 2: Exponential vs Power-Law Forgetting Kernel (25M)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "theory_d2_kernel_comparison.pdf")
    plt.close(fig)
    print(f"\n  Saved: theory_d2_kernel_comparison.pdf")

    return pl_results, ml_exp


# ══════════════════════════════════════════════════════════════════════════════
# DIRECTION 3: Noise Overfitting Hypothesis
# ══════════════════════════════════════════════════════════════════════════════

def direction_3(all_data: dict):
    """
    Direction 3: Test the hypothesis that larger models accumulate more
    noise during the stable (high-LR) phase, requiring stronger S₂
    correction during decay.

    Key observation: C increases with model size (0.41 → 0.48 → 0.57).

    Hypothesis: In the stable phase, the model fits both signal AND noise.
    The "noise overfit" component is:
      L_noise(stable) = L(signal_learning) + L(noise_overfit)
    During decay, annealing "forgets" the noise component:
      L_noise(decay) = L(noise_overfit) - C · S₂

    Test: Decompose loss curves into signal-learning and noise-forgetting phases.
    """
    print("\n" + "="*70)
    print("DIRECTION 3: NOISE OVERFITTING HYPOTHESIS")
    print("="*70)

    # ── Phase 1: Fit per-scale Momentum Law ──
    scale_params = {}
    for scale in ['25M', '100M', '400M']:
        train = [all_data[scale][n] for n in TRAIN_NAMES if n in all_data[scale]]
        if len(train) >= 2:
            scale_params[scale] = fit_momentum_law(train, n_restarts=20)

    # ── Phase 2: Decompose WSD curves ──
    print("\n  WSD Schedule Decomposition (wsd_20000_24000):")
    print(f"  {'Scale':>8s} {'stable S₁ gain':>14s} {'LR at decay':>12s} "
          f"{'S₂ accumulated':>14s} {'S₂ benefit (C·S₂)':>16s} {'C·S₂ / total loss':>18s}")
    print(f"  {'-'*80}")

    decomposition = {}
    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        if 'wsd_20000_24000' not in curves:
            continue
        lc = curves['wsd_20000_24000']
        r = scale_params[scale]

        # Find decay start point (step ≈ 20000)
        decay_start_step = 20000
        decay_idx = np.searchsorted(lc.steps, decay_start_step)
        if decay_idx >= len(lc.steps):
            decay_idx = len(lc.steps) - 1

        s1_at_decay = lc.s1[decay_idx]
        s2_at_end = lc.s2[-1]
        s2_during_decay = lc.s2[-1] - lc.s2[decay_idx]

        # Signal-only prediction (no S₂) at decay start
        signal_loss = r.L0 + r.A * s1_at_decay ** (-r.alpha)
        actual_at_decay = lc.loss[decay_idx]

        # S₂ benefit
        s2_benefit = r.C * s2_at_end
        total_loss_final = lc.loss[-1]
        s2_fraction = s2_benefit / total_loss_final

        decomposition[scale] = {
            's1_at_decay': s1_at_decay,
            's2_at_end': s2_at_end,
            's2_during_decay': s2_during_decay,
            'signal_loss': signal_loss,
            'actual_at_decay': actual_at_decay,
            's2_benefit': s2_benefit,
            's2_fraction': s2_fraction,
            'C': r.C,
            'L0': r.L0,
            'alpha': r.alpha,
        }

        print(f"  {scale:>8s} {s1_at_decay:14.4f} {lc.lr_logged[decay_idx]:12.6f} "
              f"{s2_at_end:14.6f} {s2_benefit:16.6f} {s2_fraction:18.4f}")

    # ── Phase 3: Compare loss dynamics during stable vs decay ──
    print(f"\n  Loss Reduction Rate Comparison:")
    print(f"  {'Scale':>8s} {'stable L drop':>14s} {'decay L drop':>14s} "
          f"{'decay/stable':>14s} {'predicted(S₂)':>14s} {'C':>10s}")
    print(f"  {'-'*72}")

    for scale in ['25M', '100M', '400M']:
        curves = all_data[scale]
        if 'wsd_20000_24000' not in curves:
            continue
        lc = curves['wsd_20000_24000']
        r = scale_params[scale]

        decay_start_step = 20000
        decay_idx = np.searchsorted(lc.steps, decay_start_step)
        if decay_idx >= len(lc.steps):
            decay_idx = len(lc.steps) - 1

        # Per-unit-S₁ loss drop in stable phase
        s1_begin = lc.s1[0]
        s1_decay = lc.s1[decay_idx]
        loss_begin = lc.loss[0]
        loss_decay = lc.loss[decay_idx]

        stable_drop_per_s1 = (loss_begin - loss_decay) / max(s1_decay - s1_begin, 1e-12)

        # Per-unit-S₁ loss drop in decay phase
        s1_end = lc.s1[-1]
        loss_end = lc.loss[-1]
        decay_drop_per_s1 = (loss_decay - loss_end) / max(s1_end - s1_decay, 1e-12)

        # S₂-predicted drop
        s2_during = lc.s2[-1] - lc.s2[decay_idx]
        predicted_s2_drop = r.C * s2_during

        ratio = decay_drop_per_s1 / max(stable_drop_per_s1, 1e-12)

        print(f"  {scale:>8s} {stable_drop_per_s1:14.6f} {decay_drop_per_s1:14.6f} "
              f"{ratio:14.4f} {predicted_s2_drop:14.6f} {r.C:10.4f}")

    # ── Figure: Noise overfitting evidence ──
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # (a) C vs model size
    ax = axes[0]
    sizes = [25, 100, 400]
    c_vals = [scale_params[f'{s}M'].C for s in sizes]
    ax.plot(sizes, c_vals, 'o-', color='#FF5722', markersize=10, linewidth=2)
    for s, c in zip(sizes, c_vals):
        ax.annotate(f'{c:.4f}', (s, c), textcoords="offset points",
                   xytext=(0, 12), ha='center', fontsize=10)
    ax.set_xlabel('Model Size (M params)'); ax.set_ylabel('C (annealing benefit)')
    ax.set_title('(a) C Increases with Model Size')
    ax.set_xscale('log'); ax.grid(True, alpha=0.3)

    # (b) S₂ benefit fraction vs model size
    ax = axes[1]
    s2_fracs = [decomposition[f'{s}M']['s2_fraction'] for s in sizes]
    ax.plot(sizes, [f*100 for f in s2_fracs], 's-', color='#4CAF50', markersize=10, linewidth=2)
    for s, f in zip(sizes, s2_fracs):
        ax.annotate(f'{f*100:.1f}%', (s, f*100), textcoords="offset points",
                   xytext=(0, 12), ha='center', fontsize=10)
    ax.set_xlabel('Model Size (M params)'); ax.set_ylabel('C·S₂ / Final Loss (%)')
    ax.set_title('(b) Annealing Contribution to Final Loss')
    ax.set_xscale('log'); ax.grid(True, alpha=0.3)

    # (c) Per-phase loss dynamics for 400M WSD
    ax = axes[2]
    scale = '400M'
    if 'wsd_20000_24000' in all_data[scale]:
        lc = all_data[scale]['wsd_20000_24000']
        r = scale_params[scale]
        decay_idx = np.searchsorted(lc.steps, 20000)

        # Signal prediction (no S₂)
        signal_pred = r.L0 + r.A * np.maximum(lc.s1, 1e-12) ** (-r.alpha)
        # Full prediction (with S₂)
        full_pred = signal_pred - r.C * lc.s2

        ax.plot(lc.steps / 1000, lc.loss, 'o', markersize=1.5, alpha=0.4,
               color='gray', label='Observed')
        ax.plot(lc.steps / 1000, signal_pred, '--', linewidth=1.5, color='#F44336',
               label='Signal only (no S₂)')
        ax.plot(lc.steps / 1000, full_pred, '-', linewidth=2, color='#4CAF50',
               label='Full Momentum Law')

        ax.axvline(x=lc.steps[decay_idx]/1000, color='#2196F3', linestyle=':',
                  linewidth=2, alpha=0.7, label=f'Decay start (step {lc.steps[decay_idx]})')

        # Shade the "noise overfitting" region
        noise_overfit = signal_pred - full_pred
        ax.fill_between(lc.steps / 1000, full_pred, signal_pred, alpha=0.15,
                       color='red', label='Noise overfit (estimated)')

        ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Loss')
        ax.set_title(f'(c) WSD Decomposition — {scale}')
        ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    fig.suptitle('Direction 3: Noise Overfitting Hypothesis', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "theory_d3_noise_overfitting.pdf")
    plt.close(fig)
    print(f"\n  Saved: theory_d3_noise_overfitting.pdf")

    # ── Quantitative test ──
    print(f"\n  ── Hypothesis Test ──")
    print(f"  If noise overfitting hypothesis holds:")
    print(f"    1. C should increase with model size  →  "
          f"{'✓' if c_vals[-1] > c_vals[0] else '✗'} "
          f"(C(400M)/C(25M) = {c_vals[-1]/c_vals[0]:.2f}x)")
    print(f"    2. S₂ fraction should increase with size →  "
          f"{'✓' if s2_fracs[-1] > s2_fracs[0] else '✗'} "
          f"(frac(400M)/frac(25M) = {s2_fracs[-1]/s2_fracs[0]:.2f}x)")
    print(f"    3. decay-phase loss drop rate > stable-phase →  "
          f"(see per-phase table above)")

    return decomposition, scale_params


# ══════════════════════════════════════════════════════════════════════════════
# Open Questions Summary
# ══════════════════════════════════════════════════════════════════════════════

def summarize_open_questions(d1_results, d2_results, d3_decomp):
    """Generate a structured summary of open questions for the user."""
    print("\n" + "="*70)
    print("OPEN QUESTIONS FOR THEORETICAL ANALYSIS")
    print("="*70)

    print("""
┌─────────────────────────────────────────────────────────────────────────┐
│ Q1 [Direction 1]: Why does the pure power-law α from constant LR       │
│    DIFFER from the Momentum Law α?                                     │
│                                                                         │
│    If pure α ≠ ML α, the S₂ term is absorbing part of the power-law    │
│    behavior. This suggests a coupling between S₁ and S₂ dynamics that   │
│    the additive model L = L₀ + A·S₁^{-α} - C·S₂ does not capture.      │
│                                                                         │
│    Theoretical question: In the Li et al. (2025) framework, does the    │
│    signal learning rate e(t) = (1+t)^{-s} depend on the LR schedule?    │
│    If so, the pure power-law exponent from constant LR is the "true" s, │
│    and the ML α is a mixture of s and schedule effects.                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Q2 [Direction 2]: Is the exponential kernel (λ=0.999) the right choice?│
│                                                                         │
│    Li et al. predict a POWER-LAW forgetting kernel K(t) ∝ (1+t)^{-γ}.  │
│    Our exponential kernel is a first-order approximation.               │
│    → Which kernel gives better predictions?                             │
│    → If power-law wins, can we estimate γ from the data?               │
│    → Does the optimal γ relate to the kernel spectrum (Bordelon et al.)?│
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Q3 [Direction 3]: Is noise overfitting the mechanism behind S₂?        │
│                                                                         │
│    C increases with model size (0.41 → 0.48 → 0.57).                   │
│    Hypothesis: Larger models fit NOISE during stable (high-LR) phase,  │
│    and annealing "forgets" this noise.                                  │
│    → Test: Can we isolate the "noise component" in the loss curve?      │
│    → Does the noise component scale with model size as predicted?      │
│    → Does this connect to double descent or grokking phenomena?         │
└─────────────────────────────────────────────────────────────────────────┘
""")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    all_data = load_all_scales()

    # Direction 1
    d1_results = direction_1(all_data)

    # Direction 2
    d2_results, ml_exp = direction_2(all_data)

    # Direction 3
    d3_decomp, d3_params = direction_3(all_data)

    # Open questions summary
    summarize_open_questions(d1_results, d2_results, d3_decomp)

    print(f"\nAll figures saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
