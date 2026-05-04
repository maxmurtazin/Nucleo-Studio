# DTES-Nucleus Studio V3

Exploratory topological spectral nuclear simulator.

## Features

- 3D proton/neutron nucleus visualization
- Shell + pairing + deformation proxy
- Braid event extraction from relaxation trajectory
- NCG-inspired Dirac-like interaction operator `D`
- Spectral metrics: eigenvalues, spectral gap, level spacing, r-statistic
- GUE proxy comparison for level spacing
- DTES energy landscape projection
- ACO position search
- Tiny RL-bandit random-policy baseline
- Operator search over `D` hyperparameters
- JSON and CSV exports

## Install

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

This is a research/prototyping visualization, not a validated nuclear physics solver. The physics layer is intentionally lightweight and designed for DTES/NCG/braid experimentation.

## Suggested next V4

- Add real semi-empirical mass formula baseline
- Add isotope stability table
- Add PPO via PyTorch
- Add Ant-RH compatible run logs
- Add paper-ready figure export pipeline
