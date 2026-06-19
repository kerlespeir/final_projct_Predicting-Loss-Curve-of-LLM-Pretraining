# Momentum Law: Reproducing and Extending Loss Curve Prediction for LLM Pretraining

Reproduction of Tissue et al. "Scaling Law with Learning Rate Annealing" (NeurIPS 2025).

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python3 src/experiments.py
```

## Project Structure

```
├── src/
│   ├── data_pipeline.py          # Multi-scale data loading + S1/S2 computation
│   ├── fitting.py                # Huber loss + L-BFGS-B optimization
│   ├── experiments.py            # Basic reproduction (Fig 1-6)
│   ├── expanded_experiments.py   # Systematic verification (E2-E6)
│   ├── optimize_schedule.py      # Optimal schedule discovery (P0)
│   ├── extensions.py             # Parameter scaling + intrinsic time
│   ├── theory_analysis.py        # Theory directions 1-3
│   ├── final_experiments.py      # Phase transition + functional form test
│   └── gap_filling.py            # PKU data + MPL + Coupled Momentum Law
├── data/
│   ├── csv_25/ csv_100/ csv_400/ # MultiPowerLaw Llama-2 loss curves
│   └── pku_official/             # Course-provided GPT 100M data
├── report.md                     # Full project report
└── requirements.txt              # numpy, scipy, pandas, matplotlib
```

## Core Formula

$$L(s) = L_0 + A \cdot S_1(s)^{-\alpha} - C \cdot S_2(s)$$

- $S_1$: cumulative learning rate (forward area / intrinsic time)
- $S_2$: exponentially-weighted sum of LR reductions (annealing area)
- $\lambda = 0.999$: momentum decay factor

## Key Results

- **Fitting**: $R^2 > 0.999$ (Llama-2 25M), $R^2 = 0.927$ (GPT 100M)
- **Extrapolation**: $R^2 = 0.998$ on 3x longer training
- **Cross-schedule**: $R^2 > 0.99$ on unseen WSD schedules
- **Early-stop**: $R^2 > 0.99$ using only 50% training data
- **Optimal schedule**: WSD outperforms cosine by 3-5%
- **Zero GPU**: all experiments run on CPU

## References

- Tissue et al. "Scaling Law with Learning Rate Annealing." NeurIPS 2025.
- Luo et al. "A Multi-Power Law for Loss Curve Prediction." ICLR 2025.
- Li et al. "Functional Scaling Laws in Kernel Regression." NeurIPS 2025 Spotlight.
- Zhang et al. "Configuration-to-Performance Scaling Law with Neural Ansatz." ICLR 2026.
