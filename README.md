# Turbofan Remaining-Useful-Life Prediction

![ci](https://github.com/Lekpahi88/turbofan-rul/actions/workflows/ci.yml/badge.svg)

Predict how many flight cycles a jet engine has left before failure, from 21 sensor channels, using NASA's C-MAPSS run-to-failure simulation data. The model is served through a FastAPI endpoint.

> Project 1 of 8 in my AI Engineer portfolio. Skills shown: Python packaging and testing, Pandas feature engineering, scikit-learn and PyTorch, model evaluation, REST APIs, Docker, CI.

## Results (FD001 test set, 100 engines)

| Model | Val RMSE | Test RMSE | NASA score | Notes |
| --- | --- | --- | --- | --- |
| Predict the mean | | | | floor every model must beat |
| Ridge regression | | | | |
| Gradient boosting | | | | |
| LSTM (30-cycle window) | | | | |

_Fill this in from `models/results.jsonl`. Lower is better for both metrics. The NASA score penalises late predictions (engine fails before predicted) more than early ones._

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
| _add yours_ | | | |

## API example

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"unit": 1, "cycles": [{"cycle": 1, "settings": [0,0,100], "sensors": [518.67, 641.82, ...21 values]}]}'
```

## Data

A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.
