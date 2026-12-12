# P1 plan: weeks 1-4 (about 12 hours a week)

The scaffold is already built and tested. Your job each week is to understand it, run it on real data, improve one measured number, and write down what you learned.

## Week 1: setup and data understanding

- [ ] Create a GitHub repo `turbofan-rul`, push this scaffold, confirm the CI badge goes green
- [ ] Create a venv, `make install`, `make test` (10 tests should pass)
- [ ] Download FD001 into `data/raw/` (see `data/README.md`)
- [ ] EDA notebook `notebooks/01_eda.ipynb`:
  - engine lifetimes histogram (min, median, max cycles)
  - plot each of the 21 sensors over cycles for 5 engines; mark which are flat
  - correlation of each sensor with RUL
- [ ] Read `data.py` line by line; explain in the README why RUL is capped and why the split is by engine
- **Done when:** CI is green and the notebook shows which ~14 sensors carry signal

## Week 2: baselines

- [ ] `make train-all`; add a "predict the mean" row to the results table
- [ ] Try 3 rolling-window sizes (5, 10, 20) in `FeatureBuilder`; keep the best by validation RMSE, never by test RMSE
- [ ] Plot predicted vs. true RUL for the test engines; find the 5 worst engines and explain why
- [ ] Add a test for one bug you hit
- **Done when:** results table has Mean, Ridge and GBM rows and GBM clearly beats the mean

## Week 3: deep learning

- [ ] `make lstm` with 30+ epochs; add early stopping on validation loss to `lstm.py`
- [ ] Experiment with window size (20/30/50) and hidden size; log each run in `results.jsonl`
- [ ] Save the best model with `torch.save`; add a `--model lstm` path to the API (stretch)
- [ ] Write a one-paragraph comparison: when did the LSTM help and what did it cost (training time, complexity)?
- **Done when:** the LSTM row is filled and the decision log explains the trade-off

## Week 4: ship it

- [ ] `make docker`; call `/predict` from curl and from the `/docs` page
- [ ] Fill every README section; add the architecture diagram and the results table
- [ ] Record a 3-minute demo: problem, data, results table, live API call
- [ ] Stretch: FD002/FD004 with per-operating-condition normalisation
- [ ] Write 2 resume bullets with numbers, e.g. "Cut RUL prediction RMSE from X to Y cycles with an LSTM over a gradient-boosting baseline; served via FastAPI in Docker with CI"
- **Done when:** a stranger can clone the repo, follow the README and get your numbers

## Questions to be able to answer in an interview

1. Why would a random row split give a misleadingly good score here?
2. Why cap RUL, and what happens to the metrics if you don't?
3. Why is a late prediction worse than an early one in maintenance, and how does the NASA score encode that?
4. Your GBM and LSTM are close. Which would you deploy, and why?
5. How would you monitor this model in production, and what would make you retrain it?
