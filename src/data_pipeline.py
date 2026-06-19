"""
data_pipeline.py — Multi-scale loss curve loading + S₁/S₂ computation.

Supports 25M, 100M, 400M model scales from MultiPowerLaw CSV data.
Momentum Law: L(s) = L₀ + A · S₁^{-α} - C · S₂
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ── LR Schedule Reconstruction ──────────────────────────────────────────────

def build_lr_schedule(schedule_type: str, total_steps: int,
                      warmup_steps: int = 2000,
                      eta_max: float = 3e-4,
                      eta_min: float = 3e-5) -> np.ndarray:
    """
    Reconstruct the full LR sequence η[0..total_steps-1].

    Schedule types:
      - 'constant': η = eta_max after warmup
      - 'cosine':   cosine decay from eta_max to eta_min
      - 'wsd':      warmup → stable at eta_max → linear decay to eta_min
                    Decay lasts last 4000 steps (or proportionally shorter for small total_steps).
    """
    eta = np.zeros(total_steps)
    warmup_end = min(warmup_steps, total_steps)
    eta[:warmup_end] = np.linspace(0, eta_max, warmup_end)

    post_steps = total_steps - warmup_end
    idx = np.arange(post_steps)

    if schedule_type == 'constant':
        eta[warmup_end:] = eta_max

    elif schedule_type == 'cosine':
        if post_steps <= 1:
            eta[warmup_end:] = eta_min
        else:
            eta[warmup_end:] = eta_min + 0.5 * (eta_max - eta_min) * (
                1 + np.cos(np.pi * idx / (post_steps - 1))
            )

    elif schedule_type == 'wsd':
        # Default: last ~16.7% of training is decay (4000/24000)
        # For longer runs (72000), decay is proportionally last 4000 steps
        decay_steps = min(4000, total_steps // 6)
        decay_start = total_steps - decay_steps
        for i in range(post_steps):
            gs = warmup_end + i
            if gs < decay_start:
                eta[gs] = eta_max
            else:
                frac = (gs - decay_start) / max(1, decay_steps - 1)
                eta[gs] = eta_max * (1 - frac) + eta_min * frac

    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

    return eta


# ── S₁ and S₂ Computation ──────────────────────────────────────────────────

def compute_s1(eta: np.ndarray) -> np.ndarray:
    """S₁(t) = Σ_{i=1}^{t} η_i (cumulative sum)."""
    return np.cumsum(eta)


def compute_s2(eta: np.ndarray, lam: float = 0.999) -> np.ndarray:
    """
    S₂(t): LR annealing area via momentum recursion.
      m_i = λ · m_{i-1} + max(0, η_{i-1} - η_i),  m_0 = 0
      S₂(t) = Σ_{i=1}^{t} m_i
    """
    T = len(eta)
    m = np.zeros(T)
    for i in range(1, T):
        lr_drop = max(0.0, eta[i - 1] - eta[i])
        m[i] = lam * m[i - 1] + lr_drop
    return np.cumsum(m)


# ── LossCurve Container ────────────────────────────────────────────────────

@dataclass
class LossCurve:
    name: str
    schedule_type: str
    model_scale: str            # '25M', '100M', '400M'
    steps: np.ndarray
    loss: np.ndarray
    lr_logged: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    total_steps: int


# ── Single Curve Builder ───────────────────────────────────────────────────

def build_loss_curve(df: pd.DataFrame, name: str, schedule_type: str,
                     model_scale: str = '25M',
                     total_steps: Optional[int] = None,
                     warmup_steps: int = 2000,
                     eta_max: float = 3e-4,
                     lam: float = 0.999) -> LossCurve:
    """
    Build a LossCurve from a DataFrame with (step, lr, loss) columns.
    """
    steps = df['step'].values.astype(int)
    loss = df['loss'].values.astype(float)
    lr_logged = df['lr'].values.astype(float)

    if total_steps is None:
        # Infer total steps: round up to next multiple of 128 from last step
        step_interval = _estimate_interval(steps)
        total_steps = int(np.ceil(steps[-1] / step_interval) * step_interval) + step_interval

    eta = build_lr_schedule(schedule_type, total_steps, warmup_steps, eta_max)
    s1_full = compute_s1(eta)
    s2_full = compute_s2(eta, lam)

    # Extract at logged steps (1-indexed → 0-indexed)
    s1 = np.array([s1_full[min(s - 1, total_steps - 1)] for s in steps])
    s2 = np.array([s2_full[min(s - 1, total_steps - 1)] for s in steps])

    return LossCurve(
        name=name, schedule_type=schedule_type, model_scale=model_scale,
        steps=steps, loss=loss, lr_logged=lr_logged,
        s1=s1, s2=s2, total_steps=total_steps
    )


def _estimate_interval(steps: np.ndarray) -> int:
    """Estimate logging interval from consecutive step differences."""
    if len(steps) < 2:
        return 128
    diffs = np.diff(steps[:min(20, len(steps))])
    return int(np.median(diffs))


# ── Schedule Type Detection ────────────────────────────────────────────────

def detect_schedule(name: str) -> str:
    """Detect schedule type from filename."""
    if name.startswith('constant'):
        return 'constant'
    if name.startswith('cosine'):
        return 'cosine'
    if name.startswith('wsd'):
        return 'wsd'
    return 'wsd'


def detect_total_steps(name: str, steps: np.ndarray) -> int:
    """Detect total training steps from filename and data."""
    for steps_val in [72000, 24000]:
        if f'_{steps_val}' in name:
            return steps_val
    # wsdcon variants: infer from data
    step_interval = _estimate_interval(steps)
    return int(np.ceil(steps[-1] / step_interval) * step_interval) + step_interval


# ── Multi-Scale Dataset Loader ─────────────────────────────────────────────

def load_scale(data_dir: str, model_scale: str, lam: float = 0.999) -> dict[str, LossCurve]:
    """Load all CSV files from one model scale directory."""
    data_path = Path(data_dir)
    curves = {}

    for csv_file in sorted(data_path.glob("*.csv")):
        name = csv_file.stem
        df = pd.read_csv(csv_file)
        df.columns = [c.strip() for c in df.columns]
        # Remove rows with NaN loss (corrupted data)
        df = df.dropna(subset=['loss'])

        sched_type = detect_schedule(name)
        total_steps = detect_total_steps(name, df['step'].values.astype(int))

        lc = build_loss_curve(df, name, sched_type, model_scale=model_scale,
                              total_steps=total_steps, lam=lam)
        curves[name] = lc

    return curves


def load_all_scales(data_root: str = "data", lam: float = 0.999,
                    scales: Optional[list[str]] = None) -> dict[str, dict[str, LossCurve]]:
    """
    Load data from all model scales.

    Returns:
        {'25M': {name: LossCurve, ...}, '100M': {...}, '400M': {...}}
    """
    if scales is None:
        scales = ['25M', '100M', '400M']

    all_data = {}
    for scale in scales:
        csv_dir = Path(data_root) / f"csv_{scale.lower().replace('m', '')}"
        if csv_dir.exists():
            all_data[scale] = load_scale(str(csv_dir), scale, lam=lam)
            print(f"  Loaded {scale}: {len(all_data[scale])} curves")

    return all_data


def flatten_curves(all_data: dict[str, dict[str, LossCurve]]) -> list[LossCurve]:
    """Flatten multi-scale dict into a list of LossCurve objects."""
    result = []
    for scale, curves in all_data.items():
        result.extend(curves.values())
    return result


# ── Subset Selection ───────────────────────────────────────────────────────

def select_curves(all_data: dict, scales: list[str], names: list[str]) -> list[LossCurve]:
    """Select specific curves by scale and name."""
    result = []
    for scale in scales:
        if scale in all_data:
            for name in names:
                if name in all_data[scale]:
                    result.append(all_data[scale][name])
    return result


def early_stop_subset(curve: LossCurve, fraction: float) -> LossCurve:
    """Create a subset of a LossCurve using only the first `fraction` of points."""
    n = max(2, int(len(curve.steps) * fraction))
    return LossCurve(
        name=f"{curve.name}_early{fraction:.0%}",
        schedule_type=curve.schedule_type,
        model_scale=curve.model_scale,
        steps=curve.steps[:n].copy(),
        loss=curve.loss[:n].copy(),
        lr_logged=curve.lr_logged[:n].copy(),
        s1=curve.s1[:n].copy(),
        s2=curve.s2[:n].copy(),
        total_steps=curve.total_steps
    )


if __name__ == "__main__":
    print("Loading all scales...")
    all_data = load_all_scales()

    for scale, curves in all_data.items():
        print(f"\n── {scale} ──")
        for name in sorted(curves.keys()):
            lc = curves[name]
            print(f"  {name:30s} steps={lc.steps[-1]:>6d}  "
                  f"S₁={lc.s1[-1]:>10.4f}  S₂={lc.s2[-1]:>10.6f}  "
                  f"loss={lc.loss[-1]:.4f}")
