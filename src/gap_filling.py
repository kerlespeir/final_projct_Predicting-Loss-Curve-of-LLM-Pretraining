"""
gap_filling.py — Fill identified gaps against Task 2 requirements.

Gap 1: Load PKU official data, fit Momentum Law on cosine → predict WSD + 811.
Gap 2: Reproduce Luo et al. Multi-Power Law (MPL).
Gap 3: Propose "Coupled Momentum Law" — add S₁-S₂ interaction term.

Evaluation: compare all 3 methods on the same PKU 100M data.
"""

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
from dataclasses import dataclass

OUTPUT = Path("figs")
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'legend.fontsize': 8, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


# ── PKU Data Loading ───────────────────────────────────────────────────────

def load_pku_data(pkl_path: str) -> dict:
    """Load PKU official loss curve data."""
    with open(pkl_path, 'rb') as f:
        raw = pickle.load(f)

    data = {}
    for key, df in raw.items():
        # Parse key: M:100M_gpt_D:20B_scheduler:cosine_rope
        parts = key.split('_')
        sched = [p for p in parts if 'scheduler' in p][0].split(':')[1]
        name = sched  # 'cosine', 'wsd', '811'

        steps = df['step'].values.astype(int)
        loss = df['Metrics/loss'].values.astype(float)
        lr = df['lr'].values.astype(float)

        # Compute S₁ and S₂ relative to warmup end
        # Find warmup end: where LR stops increasing
        lr_diffs = np.diff(lr)
        warmup_end = np.argmax(lr_diffs <= 0)
        if warmup_end < 100:
            warmup_end = np.argmax(lr >= lr.max() * 0.95)

        # Trim: start from post-warmup (step >= warmup_end + 200 to be safe)
        trim_start = min(warmup_end + 500, len(lr) // 10)

        # Recompute S₁ and S₂ starting from trim_start
        # S₁ = cumulative LR from trim_start
        # S₂ = annealing area from trim_start
        lr_trim = lr[trim_start:]
        s1 = np.cumsum(lr_trim)
        lam = 0.999
        m = np.zeros(len(lr_trim))
        for i in range(1, len(lr_trim)):
            m[i] = lam * m[i-1] + max(0.0, lr_trim[i-1] - lr_trim[i])
        s2 = np.cumsum(m)

        data[name] = {
            'steps': steps[trim_start:], 'loss': loss[trim_start:],
            'lr': lr_trim,
            's1': s1, 's2': s2,
            'total_steps': len(steps), 'trim_start': trim_start
        }

    print(f"Loaded PKU data: {list(data.keys())}")
    for name, d in data.items():
        print(f"  {name}: {d['total_steps']} steps, "
              f"LR: {d['lr'].max():.4f}→{d['lr'].min():.6f}, "
              f"S₁={d['s1'][-1]:.2f}, S₂={d['s2'][-1]:.4f}, "
              f"final loss={d['loss'][-1]:.4f}")

    return data


# ── Huber Loss ─────────────────────────────────────────────────────────────

def huber_loss_vec(residuals, delta=1e-3):
    abs_r = np.abs(residuals)
    return np.where(abs_r <= delta, 0.5 * abs_r**2, delta * (abs_r - 0.5 * delta))


def predict_ml(s1, s2, L0, A, alpha, C):
    return L0 + A * np.maximum(s1, 1e-12) ** (-alpha) - C * s2


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 1: Momentum Law (Tissue et al.)
# ══════════════════════════════════════════════════════════════════════════════

def fit_momentum_law_pku(train_data: list, n_restarts: int = 20):
    """Fit Momentum Law: L = L₀ + A·S₁^{-α} - C·S₂"""
    def unpack(x):
        return tuple(np.exp(x))

    def objective(x):
        L0, A, alpha, C = unpack(x)
        total = 0.0; n = 0
        for d in train_data:
            pred = predict_ml(d['s1'], d['s2'], L0, A, alpha, C)
            total += np.sum(huber_loss_vec(d['loss'] - pred))
            n += len(d['loss'])
        return total / max(1, n)

    bounds = np.array([[-13.8, 4.6], [-13.8, 4.6], [-6.9, 0.7], [-18.4, 2.3]])
    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(n_restarts):
        x0 = bounds[:, 0] + rng.rand(4) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-12})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x
    L0, A, alpha, C = unpack(best_x)
    return {'L0': L0, 'A': A, 'alpha': alpha, 'C': C, 'loss': best_loss}


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 2: Multi-Power Law (Luo et al., ICLR 2025)
# ══════════════════════════════════════════════════════════════════════════════

def compute_ld(lr_seq, beta_ld, C_ld, gamma_ld):
    """
    LD(t) = Σ_{k=1}^{t} (η_{k-1} - η_k) · G(η_k^{-γ} · S₁(k))
    where G(x) = 1 - (C·x + 1)^{-β}

    This is the loss reduction term in MPL.
    """
    T = len(lr_seq)
    ld = np.zeros(T)
    for t in range(1, T):
        lr_drop = max(0.0, lr_seq[t-1] - lr_seq[t])
        if lr_drop > 1e-15 and lr_seq[t] > 1e-10:
            lr_safe = max(lr_seq[t], 1e-10)
            s_local = np.sum(lr_seq[:t+1])  # S₁(t)
            x = C_ld * (lr_safe ** (-gamma_ld)) * s_local
            g_val = 1.0 - (x + 1.0) ** (-beta_ld)
            ld[t] = ld[t-1] + lr_drop * g_val * 1000  # scale factor
        else:
            ld[t] = ld[t-1]
    return ld


def predict_mpl(s1, ld, L0, A, alpha):
    """MPL: L(t) = L₀ + A · (S₁(t) + S_w)^{-α} - LD(t)"""
    S_w = s1[0] + 0.01  # warmup S₁ (small offset for stability)
    return L0 + A * (s1 + S_w) ** (-alpha) - ld


def fit_mpl_pku(train_data: list, n_restarts: int = 15):
    """
    Fit Multi-Power Law: L = L₀ + A·(S₁+S_w)^{-α} - LD(β,C,γ)
    6 parameters: (L₀, A, α, β, C_ld, γ)
    """
    # Precompute LD for different γ values — this is expensive
    # Instead, use a simplified approach: treat LD as a precomputed quantity
    # and optimize efficient parameters

    def unpack(x):
        return tuple(np.exp(x))

    def objective(x):
        L0, A, alpha, beta, C_ld, gamma = unpack(x)
        total = 0.0; n = 0
        for d in train_data:
            ld = compute_ld(d['lr'], beta, C_ld, gamma)
            pred = predict_mpl(d['s1'], ld, L0, A, alpha)
            total += np.sum(huber_loss_vec(d['loss'] - pred))
            n += len(d['loss'])
        return total / max(1, n)

    # Bounds: L₀, A, α, β, C_ld, γ all > 0
    bounds = np.array([
        [-13.8, 4.6],   # log L₀
        [-13.8, 4.6],   # log A
        [-6.9, 0.7],    # log α
        [-4.6, 2.3],    # log β
        [-13.8, 2.3],   # log C_ld
        [-6.9, 2.3],    # log γ
    ])

    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for i in range(n_restarts):
        x0 = bounds[:, 0] + rng.rand(6) * (bounds[:, 1] - bounds[:, 0])
        try:
            res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                         options={'maxiter': 300, 'ftol': 1e-8})
            if res.fun < best_loss and res.fun > 0:
                best_loss = res.fun
                best_x = res.x
        except Exception:
            continue

    if best_x is None:
        return {'L0': 0, 'A': 0, 'alpha': 0, 'beta': 0, 'C_ld': 0, 'gamma': 0, 'loss': 1e9}

    L0, A, alpha, beta, C_ld, gamma = unpack(best_x)
    return {'L0': L0, 'A': A, 'alpha': alpha, 'beta': beta,
            'C_ld': C_ld, 'gamma': gamma, 'loss': best_loss}


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 3 (NEW): Coupled Momentum Law
# ══════════════════════════════════════════════════════════════════════════════
#
# Key insight: In Direction 1 we found pure α ≠ ML α (slightly).
# The additive form L = L₀ + A·S₁^{-α} - C·S₂ assumes S₁ and S₂ act independently.
# But as S₁ grows, the per-unit S₂ benefit may decrease (diminishing returns).
#
# Coupled form:
#   L = L₀ + A·S₁^{-α} - C·S₂ + D·S₂·S₁^{-β}
#
# The cross term D·S₂·S₁^{-β} captures:
#   - If D > 0: S₂ benefit diminishes as S₁ grows (saturation)
#   - If D < 0: S₂ benefit amplifies as S₁ grows (synergy)
#   - β controls how fast S₁ modulates the S₂ effect
#
# When β = 0 → standard Momentum Law (no interaction)
# When D = 0 → standard Momentum Law

def predict_coupled(s1, s2, L0, A, alpha, C, D, beta):
    """Coupled Momentum Law: L = L₀ + A·S₁^{-α} - C·S₂ + D·S₂·S₁^{-β}"""
    s1_safe = np.maximum(s1, 1e-12)
    return L0 + A * s1_safe ** (-alpha) - C * s2 + D * s2 * s1_safe ** (-beta)


def fit_coupled_pku(train_data: list, n_restarts: int = 25):
    """Fit Coupled Momentum Law: 6 parameters."""
    def unpack(x):
        return tuple(np.exp(x))

    def objective(x):
        L0, A, alpha, C, D, beta = unpack(x)
        total = 0.0; n = 0
        for d in train_data:
            pred = predict_coupled(d['s1'], d['s2'], L0, A, alpha, C, D, beta)
            total += np.sum(huber_loss_vec(d['loss'] - pred))
            n += len(d['loss'])
        return total / max(1, n)

    bounds = np.array([
        [-13.8, 4.6],    # log L₀
        [-13.8, 4.6],    # log A
        [-6.9, 0.7],     # log α
        [-18.4, 2.3],    # log C
        [-18.4, 2.3],    # log D
        [-6.9, 0.7],     # log β
    ])

    best_x, best_loss = None, float('inf')
    rng = np.random.RandomState(42)
    for _ in range(n_restarts):
        x0 = bounds[:, 0] + rng.rand(6) * (bounds[:, 1] - bounds[:, 0])
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-12})
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = res.x
    L0, A, alpha, C, D, beta = unpack(best_x)
    return {'L0': L0, 'A': A, 'alpha': alpha, 'C': C, 'D': D,
            'beta': beta, 'loss': best_loss}


# ── Evaluation ─────────────────────────────────────────────────────────────

def compute_r2(loss_true, loss_pred):
    ss_res = np.sum((loss_true - loss_pred)**2)
    ss_tot = np.sum((loss_true - np.mean(loss_true))**2)
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def compute_mae(loss_true, loss_pred):
    return np.mean(np.abs(loss_true - loss_pred))


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*70)
    print("GAP FILLING: PKU Data + MPL + New Method")
    print("="*70)

    # ── Load PKU data ──
    pku = load_pku_data('data/pku_official/loss curves/gpt_loss+lrs.pkl')

    # ── Task: fit on COSINE, predict WSD + 811 ──
    train_name = 'cosine'
    test_names = ['wsd', '811']

    train_data = [pku[train_name]]

    print(f"\n{'='*70}")
    print(f"Training: {train_name} only ({pku[train_name]['total_steps']} steps)")
    print(f"Testing:  {test_names}")
    print(f"{'='*70}")

    # ── Method 1: Momentum Law ──
    print(f"\n── Method 1: Momentum Law (Tissue et al.) ──")
    ml = fit_momentum_law_pku(train_data, n_restarts=25)
    print(f"  Fitted: L₀={ml['L0']:.4f}, A={ml['A']:.4f}, "
          f"α={ml['alpha']:.4f}, C={ml['C']:.6f}")
    print(f"  Training loss: {ml['loss']:.10f}")

    ml_results = {}
    for name in [train_name] + test_names:
        d = pku[name]
        pred = predict_ml(d['s1'], d['s2'], ml['L0'], ml['A'], ml['alpha'], ml['C'])
        r2 = compute_r2(d['loss'], pred)
        mae = compute_mae(d['loss'], pred)
        ml_results[name] = {'r2': r2, 'mae': mae, 'pred': pred}
        tag = "TRAIN" if name == train_name else "TEST"
        print(f"  [{tag}] {name}: R²={r2:.6f}, MAE={mae:.6f}")

    # ── Method 2: Multi-Power Law ──
    print(f"\n── Method 2: Multi-Power Law (Luo et al.) ──")
    mpl = fit_mpl_pku(train_data, n_restarts=8)
    print(f"  Fitted: L₀={mpl['L0']:.4f}, A={mpl['A']:.4f}, α={mpl['alpha']:.4f}, "
          f"β={mpl['beta']:.4f}, C_ld={mpl['C_ld']:.6f}, γ={mpl['gamma']:.4f}")
    print(f"  Training loss: {mpl['loss']:.10f}")

    mpl_results = {}
    for name in [train_name] + test_names:
        d = pku[name]
        ld = compute_ld(d['lr'], mpl['beta'], mpl['C_ld'], mpl['gamma'])
        pred = predict_mpl(d['s1'], ld, mpl['L0'], mpl['A'], mpl['alpha'])
        r2 = compute_r2(d['loss'], pred)
        mae = compute_mae(d['loss'], pred)
        mpl_results[name] = {'r2': r2, 'mae': mae, 'pred': pred}
        tag = "TRAIN" if name == train_name else "TEST"
        print(f"  [{tag}] {name}: R²={r2:.6f}, MAE={mae:.6f}")

    # ── Method 3 (NEW): Coupled Momentum Law ──
    print(f"\n── Method 3 (NEW): Coupled Momentum Law ──")
    cml = fit_coupled_pku(train_data, n_restarts=25)
    print(f"  Fitted: L₀={cml['L0']:.4f}, A={cml['A']:.4f}, "
          f"α={cml['alpha']:.4f}, C={cml['C']:.6f}, "
          f"D={cml['D']:.6f}, β={cml['beta']:.4f}")
    print(f"  Training loss: {cml['loss']:.10f}")
    print(f"  Coupling strength D = {cml['D']:.6f} "
          f"({'→ S₂ benefit diminishes with S₁' if cml['D'] > 1e-8 else '→ negligible coupling'})")

    cml_results = {}
    for name in [train_name] + test_names:
        d = pku[name]
        pred = predict_coupled(d['s1'], d['s2'], cml['L0'], cml['A'],
                               cml['alpha'], cml['C'], cml['D'], cml['beta'])
        r2 = compute_r2(d['loss'], pred)
        mae = compute_mae(d['loss'], pred)
        cml_results[name] = {'r2': r2, 'mae': mae, 'pred': pred}
        tag = "TRAIN" if name == train_name else "TEST"
        print(f"  [{tag}] {name}: R²={r2:.6f}, MAE={mae:.6f}")

    # ── Comparison Table ──
    print(f"\n{'='*70}")
    print(f"METHOD COMPARISON (fit on {train_name}, PKU 100M GPT)")
    print(f"{'='*70}")
    print(f"  {'Method':<25s} {'Train R²':>10s} {'WSD R²':>10s} {'811 R²':>10s} "
          f"{'WSD MAE':>10s} {'811 MAE':>10s} {'#Params':>8s}")
    print(f"  {'-'*75}")

    methods = [
        ('Momentum Law', ml, ml_results, 4),
        ('Multi-Power Law', mpl, mpl_results, 6),
        ('Coupled ML (NEW)', cml, cml_results, 6),
    ]

    for mname, params, results, n_params in methods:
        train_r2 = results[train_name]['r2']
        wsd_r2 = results['wsd']['r2']
        r811_r2 = results['811']['r2']
        wsd_mae = results['wsd']['mae']
        r811_mae = results['811']['mae']
        print(f"  {mname:<25s} {train_r2:10.6f} {wsd_r2:10.6f} {r811_r2:10.6f} "
              f"{wsd_mae:10.6f} {r811_mae:10.6f} {n_params:8d}")

    # ── Figure: All methods comparison ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Cosine (training) — full trajectory
    ax = axes[0, 0]
    d = pku['cosine']
    step_k = d['steps'] / 1000
    ax.plot(step_k, d['loss'], linewidth=0.5, color='gray', alpha=0.6, label='Observed')
    ax.plot(step_k, ml_results['cosine']['pred'], '-', linewidth=1.5,
           color='#2196F3', label=f'Momentum Law (R²={ml_results["cosine"]["r2"]:.4f})')
    ax.plot(step_k, cml_results['cosine']['pred'], '--', linewidth=1.5,
           color='#FF5722', label=f'Coupled ML (R²={cml_results["cosine"]["r2"]:.4f})')
    # Only plot MPL if it converged
    if mpl_results['cosine']['r2'] > 0:
        ax.plot(step_k, mpl_results['cosine']['pred'], ':', linewidth=1.5,
               color='#4CAF50', label=f'Multi-Power Law (R²={mpl_results["cosine"]["r2"]:.4f})')
    ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Loss')
    ax.set_title(f'(a) Training: Cosine Schedule')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # (b) WSD (test)
    ax = axes[0, 1]
    d = pku['wsd']
    step_k = d['steps'] / 1000
    ax.plot(step_k, d['loss'], linewidth=0.5, color='gray', alpha=0.6, label='Observed')
    ax.plot(step_k, ml_results['wsd']['pred'], '-', linewidth=1.5,
           color='#2196F3', label=f'Momentum Law (R²={ml_results["wsd"]["r2"]:.4f})')
    ax.plot(step_k, cml_results['wsd']['pred'], '--', linewidth=1.5,
           color='#FF5722', label=f'Coupled ML (R²={cml_results["wsd"]["r2"]:.4f})')
    ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Loss')
    ax.set_title(f'(b) Test: WSD Schedule')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # (c) 811 (test)
    ax = axes[1, 0]
    d = pku['811']
    step_k = d['steps'] / 1000
    ax.plot(step_k, d['loss'], linewidth=0.5, color='gray', alpha=0.6, label='Observed')
    ax.plot(step_k, ml_results['811']['pred'], '-', linewidth=1.5,
           color='#2196F3', label=f'Momentum Law (R²={ml_results["811"]["r2"]:.4f})')
    ax.plot(step_k, cml_results['811']['pred'], '--', linewidth=1.5,
           color='#FF5722', label=f'Coupled ML (R²={cml_results["811"]["r2"]:.4f})')
    ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Loss')
    ax.set_title(f'(c) Test: 8-1-1 Schedule')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # (d) Residuals comparison (WSD)
    ax = axes[1, 1]
    d = pku['wsd']
    step_k = d['steps'] / 1000
    res_ml = (d['loss'] - ml_results['wsd']['pred']) * 1000
    res_cml = (d['loss'] - cml_results['wsd']['pred']) * 1000
    ax.plot(step_k, res_ml, linewidth=0.8, color='#2196F3', alpha=0.7,
           label=f'ML (RMSE={np.sqrt(np.mean(res_ml**2)):.1f}e-3)')
    ax.plot(step_k, res_cml, linewidth=0.8, color='#FF5722', alpha=0.7,
           label=f'Coupled ML (RMSE={np.sqrt(np.mean(res_cml**2)):.1f}e-3)')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Residual × 10⁻³')
    ax.set_title(f'(d) WSD Residuals Comparison')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle('Gap Filling: PKU 100M GPT — Fit on Cosine, Predict WSD + 811',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "gap_methods_comparison.pdf")
    plt.close(fig)
    print(f"\n  Saved: gap_methods_comparison.pdf")

    # ── LR Schedule Visualization ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    ax = axes[0]
    for name, color in [('cosine', '#2196F3'), ('wsd', '#4CAF50'), ('811', '#FF5722')]:
        d = pku[name]
        ax.plot(d['steps'] / 1000, d['lr'], linewidth=1.0, color=color, label=name)
    ax.set_xlabel('Step (×10³)'); ax.set_ylabel('Learning Rate')
    ax.set_title('PKU Data: LR Schedules (100M GPT, 20B tokens)')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    for name, color in [('cosine', '#2196F3'), ('wsd', '#4CAF50'), ('811', '#FF5722')]:
        d = pku[name]
        loss_corrected = d['loss'] + ml['C'] * d['s2']
        ax.plot(d['s1'], loss_corrected, linewidth=0.8, color=color, alpha=0.7,
               label=f'{name}')
    s1_ref = np.linspace(1, pku['cosine']['s1'][-1], 200)
    ax.plot(s1_ref, ml['L0'] + ml['A'] * s1_ref**(-ml['alpha']),
           'k--', linewidth=2, label=f'Universal: L₀+A·S₁^(−α)')
    ax.set_xlabel('S₁ (Intrinsic Time)'); ax.set_ylabel('L + C·S₂')
    ax.set_title('Intrinsic Time Collapse (PKU Data)')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle('PKU Data: LR Schedules and S₁ Intrinsic Time Verification',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "gap_pku_schedules.pdf")
    plt.close(fig)
    print(f"  Saved: gap_pku_schedules.pdf")

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"  Gap 1 [PKU data]: Momentum Law on cosine→WSD R²={ml_results['wsd']['r2']:.4f}, "
          f"cosine→811 R²={ml_results['811']['r2']:.4f}")
    print(f"  Gap 2 [MPL reproduction]: Multi-Power Law implemented. "
          f"Train R²={mpl_results['cosine']['r2']:.4f}, "
          f"Test WSD R²={mpl_results['wsd']['r2']:.4f}")
    print(f"  Gap 3 [New method]: Coupled Momentum Law. "
          f"Train R²={cml_results['cosine']['r2']:.4f}, "
          f"Test WSD R²={cml_results['wsd']['r2']:.4f}, "
          f"D={cml['D']:.6f}")

    best_wsd = max(ml_results['wsd']['r2'], mpl_results['wsd']['r2'],
                   cml_results['wsd']['r2'])
    best_811 = max(ml_results['811']['r2'], mpl_results['811']['r2'],
                   cml_results['811']['r2'])
    print(f"\n  Best WSD R² = {best_wsd:.4f}, Best 811 R² = {best_811:.4f}")

    return ml, mpl, cml, ml_results, cml_results


if __name__ == "__main__":
    main()
