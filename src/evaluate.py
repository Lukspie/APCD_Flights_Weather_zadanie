"""Vyhodnotenie modelov podľa typu počasia (pravidlá 7, 9, 10).

Použitie:
    python src/evaluate.py --baselines          # vytvorí pred_persistence_h1.csv a pred_hourmean_h1.csv
    python src/evaluate.py                      # vyhodnotí všetky results/pred_*_h1.csv
    python src/evaluate.py --data data/dummy --results data/dummy/results --baselines

Výstupy v <results>/eval/: metrics_overall.csv, metrics_by_weather.csv, metrics_by_airport.csv,
metrics_by_weather_airport.csv, wilcoxon_by_weather.csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as C


def _abs(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else C.ROOT / p


def make_baselines(data: Path, results: Path, horizon: int) -> None:
    y = np.load(data / "y.npy")
    split = json.loads((data / "split.json").read_text(encoding="utf-8"))
    ts = pd.to_datetime(pd.read_csv(data / "timestamps.csv")["timestamp"], utc=True)
    t0, t1 = split["test"]
    targets = np.arange(max(t0, C.WINDOW - 1 + horizon), t1)

    tr0, tr1 = split["train"]
    hours = ts.dt.hour.to_numpy()
    hour_mean = np.zeros((24, C.N_NODES))
    for h in range(24):
        mask = hours[tr0:tr1] == h
        hour_mean[h] = y[tr0:tr1][mask].mean(0) if mask.any() else y[tr0:tr1].mean(0)

    stamp = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()
    for name, pred_fn in [("persistence", lambda t: y[t - horizon]), ("hourmean", lambda t: hour_mean[hours[t]])]:
        rows = [(stamp[t], ap, float(y[t, n]), float(pred_fn(t)[n]), name)
                for t in targets for n, ap in enumerate(C.AIRPORTS)]
        out = results / f"pred_{name}_h{horizon}.csv"
        pd.DataFrame(rows, columns=C.PRED_COLUMNS).to_csv(out, index=False)
        print(f"baseline -> {out}")


def metrics(g: pd.DataFrame) -> pd.Series:
    e = g["y_pred"] - g["y_true"]
    return pd.Series({"n": len(e), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())})


def evaluate(data: Path, results: Path, horizon: int) -> None:
    files = sorted(results.glob(f"pred_*_h{horizon}.csv"))
    if not files:
        raise SystemExit(f"Žiadne {results}/pred_*_h{horizon}.csv")
    preds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = set(C.PRED_COLUMNS) - set(preds.columns)
    if missing:
        raise SystemExit(f"Predikcie nemajú stĺpce {missing} (pravidlo 10)")

    labels = pd.read_csv(data / "weather_labels.csv")
    for df in (preds, labels):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = preds.merge(labels, on=["timestamp", "airport"], how="left")
    if df["weather_cat"].isna().any():
        print(f"POZOR: {df['weather_cat'].isna().sum()} predikcií bez kategórie počasia")

    # porovnávať iba spoločné (timestamp, airport) pre všetky modely
    key = ["timestamp", "airport"]
    n_models = df["model"].nunique()
    common = df.groupby(key)["model"].transform("nunique") == n_models
    if not common.all():
        print(f"POZOR: {(~common).sum()} riadkov nemajú všetky modely, vynechávam ich")
        df = df[common]

    out = results / "eval"
    out.mkdir(exist_ok=True)
    cat_order = pd.CategoricalDtype(C.WEATHER_CATEGORIES, ordered=True)
    df["weather_cat"] = df["weather_cat"].astype(cat_order)

    tables = {
        "overall": df.groupby("model").apply(metrics, include_groups=False),
        "by_weather": df.groupby(["weather_cat", "model"], observed=True).apply(metrics, include_groups=False),
        "by_airport": df.groupby(["airport", "model"]).apply(metrics, include_groups=False),
        "by_weather_airport": df.groupby(["weather_cat", "airport", "model"], observed=True)
                                .apply(metrics, include_groups=False),
    }
    for name, t in tables.items():
        t.round(3).to_csv(out / f"metrics_{name}.csv")

    # párový Wilcoxon na absolútnych chybách, pre každú kategóriu a dvojicu modelov
    df["abs_err"] = (df["y_pred"] - df["y_true"]).abs()
    wide = df.pivot_table(index=key + ["weather_cat"], columns="model", values="abs_err", observed=True).reset_index()
    models = sorted(df["model"].unique())
    rows = []
    for cat in C.WEATHER_CATEGORIES:
        sub = wide[wide["weather_cat"] == cat]
        for a, b in itertools.combinations(models, 2):
            if len(sub) < 10:
                rows.append((cat, a, b, len(sub), np.nan, np.nan, np.nan))
                continue
            stat, p = wilcoxon(sub[a], sub[b])
            rows.append((cat, a, b, len(sub), sub[a].mean() - sub[b].mean(), stat, p))
    pd.DataFrame(rows, columns=["weather_cat", "model_a", "model_b", "n", "MAE_a_minus_b", "W", "p_value"]) \
        .round(4).to_csv(out / "wilcoxon_by_weather.csv", index=False)

    print("\nCelkovo:\n", tables["overall"].round(2))
    print("\nMAE podľa počasia (min):\n",
          tables["by_weather"]["MAE"].unstack("model").round(2))
    print(f"Iba informatívne (málo vzoriek, nie do záverov): {C.INFORMATIVE_CATEGORIES}")
    print(f"\nTabuľky uložené v {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_PROCESSED))
    ap.add_argument("--results", default=str(C.RESULTS))
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--baselines", action="store_true", help="najprv vygeneruj baseline predikcie")
    a = ap.parse_args()
    data, results = _abs(a.data), _abs(a.results)
    results.mkdir(parents=True, exist_ok=True)
    if a.baselines:
        make_baselines(data, results, a.horizon)
    evaluate(data, results, a.horizon)
