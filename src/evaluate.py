"""Vyhodnotenie modelov podľa typu počasia (pravidlá 7, 9, 10).

Primárne metriky iba pre cieľové hodiny s y_mask = 1 (aspoň jeden odlet), doplnkovo pre všetky hodiny.
Masku si načíta z <data>/y_mask.npy podľa timestamp a airport; formát predikcií sa nemení.

Použitie:
    python src/evaluate.py --baselines          # vytvorí pred_persistence_h1.csv a pred_hourmean_h1.csv
    python src/evaluate.py                      # vyhodnotí všetky results/pred_*_h1.csv
    python src/evaluate.py --data data/dummy --results data/dummy/results --baselines

Výstupy v <results>/eval/: metrics_overall.csv, metrics_by_weather.csv, metrics_by_airport.csv,
metrics_by_weather_airport.csv, wilcoxon_by_weather.csv (primárne, y_mask = 1) a rovnaké tabuľky
s príponou _all_hours (doplnkovo, všetky hodiny). Metriky: n, MAE, RMSE (pravidlo 9) a doplnkovo
ME = priemer (y_pred − y_true), ktorý ukáže systematické nadhodnocovanie (> 0) alebo podhodnocovanie (< 0).

Hlavné tabuľky (metrics_*, wilcoxon_*) sa počítajú iba pre hlavné modely a baselines (config.MAIN_MODELS,
config.BASELINE_MODELS – tie, ktoré existujú) na ich spoločných hodinách. Ablácie (config.ABLATION_PARENT,
pravidlo 12) idú zvlášť do metrics_ablations_{overall,by_weather,by_airport}[_all_hours].csv, každá so svojím
hlavným modelom na ich spoločných hodinách – neúplná ablácia hlavné metriky nezúži.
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


def load_mask(data: Path) -> pd.DataFrame:
    """y_mask.npy [T, 6] -> dlhá tabuľka (timestamp, airport, y_mask)."""
    y_mask = np.load(data / "y_mask.npy")
    ts = pd.to_datetime(pd.read_csv(data / "timestamps.csv")["timestamp"], utc=True)
    return pd.DataFrame({"timestamp": np.repeat(ts.to_numpy(), C.N_NODES),
                         "airport": np.tile(C.AIRPORTS, len(ts)), "y_mask": y_mask.ravel()})


def make_baselines(data: Path, results: Path, horizon: int) -> None:
    y = np.load(data / "y.npy")
    y_mask = np.load(data / "y_mask.npy").astype(bool)
    split = json.loads((data / "split.json").read_text(encoding="utf-8"))
    ts = pd.to_datetime(pd.read_csv(data / "timestamps.csv")["timestamp"], utc=True)
    t0, t1 = split["test"]
    targets = np.arange(max(t0, C.WINDOW - 1 + horizon), t1)

    # priemer letisko x lokálna hodina dňa letiska (pravidlo 9) iba z hodín s letmi (y_mask = 1);
    # bez nich priemer letiska z train časti
    tr0, tr1 = split["train"]
    hours = np.stack([ts.dt.tz_convert(C.AIRPORT_TZ[ap]).dt.hour.to_numpy() for ap in C.AIRPORTS], axis=1)  # [T, 6]
    y_tr, m_tr, h_tr = y[tr0:tr1], y_mask[tr0:tr1], hours[tr0:tr1]
    node_mean = np.array([y_tr[m_tr[:, n], n].mean() if m_tr[:, n].any() else 0.0 for n in range(C.N_NODES)])
    hour_mean = np.tile(node_mean, (24, 1))
    for h in range(24):
        for n in range(C.N_NODES):
            sel = (h_tr[:, n] == h) & m_tr[:, n]
            if sel.any():
                hour_mean[h, n] = y_tr[sel, n].mean()

    stamp = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()
    nodes = np.arange(C.N_NODES)
    for name, pred_fn in [("persistence", lambda t: y[t - horizon]), ("hourmean", lambda t: hour_mean[hours[t], nodes])]:
        rows = [(stamp[t], ap, float(y[t, n]), float(pred_fn(t)[n]), name)
                for t in targets for n, ap in enumerate(C.AIRPORTS)]
        out = results / f"pred_{name}_h{horizon}.csv"
        pd.DataFrame(rows, columns=C.PRED_COLUMNS).to_csv(out, index=False)
        print(f"baseline -> {out}")


def metrics(g: pd.DataFrame) -> pd.Series:
    # ME = priemerná chyba (y_pred - y_true): doplnok k pravidlu 9, > 0 znamená systematické nadhodnocovanie
    e = g["y_pred"] - g["y_true"]
    return pd.Series({"n": len(e), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "ME": e.mean()})


def report(df: pd.DataFrame, out: Path, suffix: str) -> dict[str, pd.DataFrame]:
    """Tabuľky metrík a párový Wilcoxon pre jednu verziu (primárnu alebo všetky hodiny)."""
    key = ["timestamp", "airport"]
    tables = {
        "overall": df.groupby("model").apply(metrics, include_groups=False),
        "by_weather": df.groupby(["weather_cat", "model"], observed=True).apply(metrics, include_groups=False),
        "by_airport": df.groupby(["airport", "model"]).apply(metrics, include_groups=False),
        "by_weather_airport": df.groupby(["weather_cat", "airport", "model"], observed=True)
                                .apply(metrics, include_groups=False),
    }
    for name, t in tables.items():
        t.round(3).to_csv(out / f"metrics_{name}{suffix}.csv")

    # párový Wilcoxon na absolútnych chybách, pre každú kategóriu a dvojicu modelov
    df = df.assign(abs_err=(df["y_pred"] - df["y_true"]).abs())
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
        .round(4).to_csv(out / f"wilcoxon_by_weather{suffix}.csv", index=False)
    return tables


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
    df = df.merge(load_mask(data), on=["timestamp", "airport"], how="left")
    if df["y_mask"].isna().any():
        raise SystemExit(f"{df['y_mask'].isna().sum()} predikcií nemá y_mask – timestamp mimo timestamps.csv?")
    cat_order = pd.CategoricalDtype(C.WEATHER_CATEGORIES, ordered=True)
    df["weather_cat"] = df["weather_cat"].astype(cat_order)

    out = results / "eval"
    out.mkdir(exist_ok=True)

    # hlavné metriky iba na hodinách spoločných pre dostupné hlavné modely a baselines (pravidlá 9 a 12);
    # ablácie zvlášť, každá so svojím hlavným modelom – neúplná ablácia nesmie zúžiť hlavné porovnanie
    present = set(df["model"])
    main_models = [m for m in C.MAIN_MODELS + C.BASELINE_MODELS if m in present]
    if not main_models:
        raise SystemExit("Žiadny hlavný model ani baseline – spusti python src/evaluate.py --baselines")
    other = sorted(present - set(main_models) - set(C.ABLATION_PARENT))
    if other:
        print(f"INFO: modely mimo dohody {other} nie sú v hlavných metrikách (pravidlá 10 a 12).")
    main = common_rows(df, main_models, "hlavné metriky")
    primary = report(main[main["y_mask"] == 1], out, suffix="")
    secondary = report(main, out, suffix="_all_hours")
    abl = ablation_report(df, out)

    n_prim, n_all = primary["overall"]["n"].iloc[0], secondary["overall"]["n"].iloc[0]
    print(f"\nCelkovo – PRIMÁRNE (y_mask = 1, {n_prim:.0f} letisko-hodín na model):\n", primary["overall"].round(2))
    print(f"\nCelkovo – doplnkovo všetky hodiny ({n_all:.0f} letisko-hodín na model):\n",
          secondary["overall"].round(2))
    by_w = primary["by_weather"].unstack("model")
    print("\nMAE podľa počasia (min), primárne y_mask = 1:\n", by_w["MAE"].round(2))
    print("n letisko-hodín podľa počasia (y_mask = 1):", by_w["n"].iloc[:, 0].astype(int).to_dict())
    print(f"Iba informatívne (málo vzoriek, nie do záverov): {C.INFORMATIVE_CATEGORIES}")
    if abl is not None:
        print("\nAblácie (každá so svojím hlavným modelom na ich spoločných hodinách), primárne y_mask = 1:\n",
              abl.round(2))
    print(f"\nTabuľky uložené v {out}")


def common_rows(df: pd.DataFrame, models: list[str], what: str) -> pd.DataFrame:
    """Iba dané modely a iba (timestamp, airport), ktoré majú všetky z nich; pri orezaní vypíše POZOR."""
    d = df[df["model"].isin(models)]
    common = d.groupby(["timestamp", "airport"])["model"].transform("nunique") == len(models)
    if not common.all():
        short = d[~common].groupby("model").size()
        print(f"POZOR ({what}): {int((~common).sum())} riadkov nemajú všetky modely {models}, vynechávam ich: "
              f"{short.to_dict()}")
    return d[common].copy()


def ablation_report(df: pd.DataFrame, out: Path) -> pd.DataFrame | None:
    """metrics_ablations_{overall,by_weather,by_airport}[_all_hours].csv: každá ablácia a jej hlavný model
    na ich spoločných hodinách (pravidlo 12). Bez ablácií sa staré tabuľky zmažú a vráti sa None."""
    for old in out.glob("metrics_ablations_*.csv"):
        old.unlink()
    present = set(df["model"])
    frames = []
    for abl, parent in C.ABLATION_PARENT.items():
        if abl not in present:
            continue
        if parent not in present:
            print(f"POZOR: ablácia {abl} bez hlavného modelu {parent} – nedá sa porovnať.")
            continue
        frames.append(common_rows(df, [abl, parent], f"{abl} vs {parent}").assign(ablacia=abl))
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    overall = None
    for suffix, sub in [("", d[d["y_mask"] == 1]), ("_all_hours", d)]:
        tables = {
            "overall": sub.groupby(["ablacia", "model"]).apply(metrics, include_groups=False),
            "by_weather": sub.groupby(["ablacia", "weather_cat", "model"], observed=True)
                             .apply(metrics, include_groups=False),
            "by_airport": sub.groupby(["ablacia", "airport", "model"]).apply(metrics, include_groups=False),
        }
        for name, t in tables.items():
            t.round(3).to_csv(out / f"metrics_ablations_{name}{suffix}.csv")
        overall = tables["overall"] if suffix == "" else overall
    return overall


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
