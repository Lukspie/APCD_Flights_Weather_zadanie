"""Vygeneruje náhodné dáta v PRESNE takom formáte, aký bude mať data/processed/ (pravidlo 10).

Použitie:
    python src/make_dummy_data.py                 # -> data/dummy/
    python src/make_dummy_data.py --hours 2000 --with-preds

B a C na nich rozbehnú modely, kým A nepošle skutočné dáta (READY – data vX).
--with-preds pridá aj falošné predikcie do data/dummy/results/, aby sa dal otestovať evaluate.py.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config as C


def make(hours: int, out_dir, with_preds: bool) -> None:
    rng = np.random.default_rng(C.SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = pd.date_range("2023-01-01", periods=hours, freq="h", tz="UTC")
    F = len(C.FEATURES)
    X = rng.standard_normal((hours, C.N_NODES, F)).astype(np.float32)
    y = np.clip(rng.gamma(1.5, 12.0, size=(hours, C.N_NODES)) - 5, *C.Y_CLIP).astype(np.float32)

    # pravidlo 3: hodiny bez odletov (noc 05–09 UTC + občas celý deň zrušený) -> y = 0, n_flights = 0, y_mask = 0
    night = np.isin(ts.hour, [5, 6, 7, 8, 9])[:, None]
    y_mask = (~night & (rng.random((hours, C.N_NODES)) > 0.01)).astype(np.uint8)
    y[y_mask == 0] = 0.0
    n_flights = (rng.poisson(20, size=(hours, C.N_NODES)) + 1) * y_mask

    n_train = int(hours * C.SPLIT_RATIOS[0])
    n_val = int(hours * C.SPLIT_RATIOS[1])
    split = {"train": [0, n_train], "val": [n_train, n_train + n_val], "test": [n_train + n_val, hours],
             "note": "polootvorené intervaly [od, do) nad indexmi timestamps.csv"}

    # n_flights normalizovaný z-score z train časti ako v skutočných dátach (pravidlo 4)
    i_n = C.FEATURES.index("n_flights")
    n_mean, n_std = float(n_flights[:n_train].mean()), float(n_flights[:n_train].std())
    X[:, :, i_n] = (n_flights - n_mean) / n_std

    edge_index, edge_weight = C.build_graph()
    meta = {
        "data_version": "dummy",
        "airports": C.AIRPORTS,
        "features": C.FEATURES,
        "feature_mean": [n_mean if i == i_n else 0.0 for i in range(F)],
        "feature_std": [n_std if i == i_n else 1.0 for i in range(F)],
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "window": C.WINDOW,
        "horizons": C.HORIZONS,
        "y_unit": "minutes",
        "timezone": "UTC",
    }

    probs = [0.01, 0.06, 0.05, 0.03, 0.12, 0.73]  # Ine, Sneh, Hmla, Dazd_silny, Dazd_slaby, Bez_javov
    labels = pd.DataFrame({
        "timestamp": np.repeat(ts.strftime("%Y-%m-%dT%H:%M:%SZ"), C.N_NODES),
        "airport": np.tile(C.AIRPORTS, hours),
        "weather_cat": rng.choice(C.WEATHER_CATEGORIES, size=hours * C.N_NODES, p=probs),
    })

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "y_mask.npy", y_mask)
    pd.DataFrame({"idx": range(hours), "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ")}).to_csv(
        out_dir / "timestamps.csv", index=False)
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    labels.to_csv(out_dir / "weather_labels.csv", index=False)

    if with_preds:
        res = out_dir / "results"
        res.mkdir(exist_ok=True)
        t0, t1 = split["test"]
        idx = np.arange(max(t0, C.WINDOW), t1)  # všetky cieľové hodiny v teste, aj s y_mask = 0 (pravidlo 10)
        for model, noise in [("gconvgru", 8.0), ("convlstm", 10.0)]:
            rows = []
            for t in idx:
                for n, ap in enumerate(C.AIRPORTS):
                    rows.append((ts[t].strftime("%Y-%m-%dT%H:%M:%SZ"), ap, float(y[t, n]),
                                 float(y[t, n] + rng.normal(0, noise)), model))
            pd.DataFrame(rows, columns=C.PRED_COLUMNS).to_csv(res / f"pred_{model}_h1.csv", index=False)

    print(f"Hotovo: {out_dir}  X={X.shape} y={y.shape}" + ("  + falošné predikcie" if with_preds else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=24 * 120)
    ap.add_argument("--out", default=str(C.DATA_DUMMY))
    ap.add_argument("--with-preds", action="store_true")
    a = ap.parse_args()
    from pathlib import Path
    make(a.hours, Path(a.out), a.with_preds)
