"""Command line: train, evaluate on validation and test, write results.

    python -m rul.train --data data/raw --subset FD001 --model gbm
    python -m rul.train --data data/raw --model lstm --epochs 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import baseline
from .data import load_split, split_units, truncate_units
from .metrics import nasa_score, rmse


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--model", choices=["ridge", "gbm", "lstm"], default="gbm")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", default="models")
    args = p.parse_args(argv)

    train, test, true_rul = load_split(args.data, args.subset)
    tr, val = split_units(train)
    val = truncate_units(val)  # score validation like the test set, not at failure
    val_true = val.groupby("unit")["rul"].last().to_numpy()

    if args.model == "lstm":
        from . import lstm

        bundle = lstm.train_lstm(tr, epochs=args.epochs)
        predict = lstm.predict_last
    else:
        bundle = baseline.train_baseline(tr, args.model)
        predict = baseline.predict_last

    val_pred, test_pred = predict(bundle, val), predict(bundle, test)
    results = {
        "subset": args.subset,
        "model": args.model,
        "val_rmse": round(rmse(val_true, val_pred), 2),
        "test_rmse": round(rmse(true_rul, test_pred), 2),
        "test_nasa_score": round(nasa_score(true_rul, test_pred), 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.model != "lstm":
        baseline.save(bundle, out / f"{args.subset}_{args.model}.joblib")
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(results) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
