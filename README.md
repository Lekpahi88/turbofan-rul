# Turbofan Remaining-Useful-Life Prediction

![ci](https://github.com/Lekpahi88/turbofan-rul/actions/workflows/ci.yml/badge.svg)

Predict how many flight cycles a jet engine has left before failure, from 21 sensor channels, using NASA's C-MAPSS run-to-failure simulation data. The model is served through a FastAPI endpoint.

> Project 1 of 8 in my AI Engineer portfolio. Skills shown: Python packaging and testing, Pandas feature engineering, scikit-learn and PyTorch, model evaluation, REST APIs, Docker, CI.

## Results (FD001 test set, 100 engines)

| Model | Val RMSE | Test RMSE | NASA score | Notes |
| --- | --- | --- | --- | --- |
| Predict the mean | | 41.94 | 33,354 | floor every model must beat |
| Ridge regression | 21.07 | 21.43 | 1,197 | rolling mean/std/slope features |
| Gradient boosting | 17.87 | 18.84 | 993 | same features |
| **LSTM (30-cycle window)** | 17.55 | **13.47** | **321** | 30 epochs, CPU, single seed |

Lower is better for both metrics. The NASA score penalises late predictions (engine fails before predicted) more than early ones.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install          # or: pip install -e ".[dev,lstm]"
make test             # runs on synthetic data, no download needed
# download the data -> see data/README.md
make train            # gradient-boosting baseline on FD001
make lstm             # sequence model
make serve            # API at http://localhost:8000/docs
```

## How it works

```
raw .txt -> data.py (load, RUL labels capped at 125, split by engine)
         -> features.py (drop flat sensors, rolling mean / std / slope)
         -> baseline.py (Ridge, GBM)  |  lstm.py (sliding windows -> LSTM)
         -> metrics.py (RMSE, NASA score) -> models/results.jsonl
         -> api.py (POST /predict with an engine's cycles -> RUL)
```

## Design decisions

| Decision | Options considered | Chosen | Why |
| --- | --- | --- | --- |
| RUL target | linear, piecewise-capped | capped at 125 | early-life sensors carry no degradation signal |
| Validation split | random rows, by engine | by engine | random rows leak an engine's future into training |
| Validation scoring | engine's last cycle, random cut-off | random cut-off per engine | scoring at the last cycle (true RUL = 0) gave val RMSE 2.9 vs test 18.8; cutting engines off at random, like the test set, brought val to 17.9 |
| LSTM target scale | raw RUL (0-125), RUL / 125 | RUL / 125 + gradient clipping | with raw targets the LSTM collapsed to predicting the mean (train RMSE stuck at 41.8 for 23 epochs); scaled, test RMSE fell from 20.4 to 13.5 |
| Model to deploy | gradient boosting, LSTM | LSTM (pending multi-seed check) | 28% lower test RMSE and 3x lower NASA score; GBM stays as a fast fallback |

## API example

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"unit": 1, "cycles": [{"cycle": 1, "settings": [0,0,100], "sensors": [518.67, 641.82, ...21 values]}]}'
```

## Data

A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.
