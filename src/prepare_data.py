"""Príprava dát: raw lety + udalosti počasia -> data/processed/ (pravidlá 2, 3, 4, 6, 7, 10).

Použitie:
    python src/prepare_data.py               # použije cache v data/interim/, ak existuje
    python src/prepare_data.py --no-cache    # znova prečíta raw CSV (lety 3,25 GB, ~20 s)

Notebook notebooks/01_data_prep.ipynb volá tie isté funkcie a ukazuje kontroly medzi krokmi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

import config as C

DATA_VERSION = "v1"

FLIGHT_COLS = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
               "DepDelay", "ArrDelay", "Cancelled", "CancellationCode", "Diverted",
               "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
FLIGHT_STR_COLS = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CancellationCode"]
WEATHER_COLS = ["EventId", "Type", "Severity", "StartTime(UTC)", "EndTime(UTC)", "Precipitation(in)", "AirportCode"]

HOUR = pd.Timedelta(hours=1)
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def hourly_grid() -> pd.DatetimeIndex:
    """Úplný hodinový rad podľa pravidla 2 (config.PERIOD, oba konce vrátane)."""
    grid = pd.date_range(*C.PERIOD, freq="h", tz="UTC")
    assert len(grid) == C.N_HOURS, (len(grid), C.N_HOURS)
    return grid


# --- lety ---------------------------------------------------------------------------------

def load_flights(cache: bool = True) -> pd.DataFrame:
    """Lety s Origin alebo Dest v 6 letiskách. Raw CSV sa číta po dávkach, výsledok sa uloží do data/interim/."""
    path = C.DATA_INTERIM / "flights_6ap.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    reader = pacsv.open_csv(
        C.RAW_FLIGHTS, read_options=pacsv.ReadOptions(block_size=64 << 20),
        convert_options=pacsv.ConvertOptions(include_columns=FLIGHT_COLS,
                                             column_types={c: pa.string() for c in FLIGHT_STR_COLS}))
    airports = pa.array(C.AIRPORTS)
    parts, n_total = [], 0
    for batch in reader:
        n_total += batch.num_rows
        keep = pc.or_(pc.is_in(batch["Origin"], airports), pc.is_in(batch["Dest"], airports))
        parts.append(pa.Table.from_batches([batch]).filter(keep))
    df = pa.concat_tables(parts).to_pandas()
    df["Cancelled"] = df["Cancelled"].astype(bool)
    df["Diverted"] = df["Diverted"].astype(bool)
    print(f"lety: {n_total:,} riadkov v raw CSV, {len(df):,} s Origin alebo Dest v 6 letiskách")
    C.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def _local_naive(dates: pd.Series, hhmm: pd.Series) -> pd.Series:
    """FlightDate + 'HHMM' -> naivný lokálny čas (2400 = polnoc nasledujúceho dňa)."""
    hhmm = hhmm.str.zfill(4)
    return (pd.to_datetime(dates) + pd.to_timedelta(hhmm.str[:2].astype(int), unit="h")
            + pd.to_timedelta(hhmm.str[2:].astype(int), unit="min"))


def _to_utc(local: pd.Series, airport: pd.Series, ambiguous_dst: bool = False) -> pd.Series:
    """Naivný lokálny čas -> UTC podľa config.AIRPORT_TZ; iba pre riadky s letiskom v 6, ostatné NaT.

    ambiguous_dst=False: nejednoznačný čas (koniec letného času) zastaví výpočet.
    ambiguous_dst=True: nejednoznačný čas sa berie ako letný (prvý výskyt) – iba prílety, 2018 jediný let.
    """
    out = []
    for ap in C.AIRPORTS:
        loc = local[airport == ap]
        amb = np.ones(len(loc), dtype=bool) if ambiguous_dst else "raise"
        out.append(loc.dt.tz_localize(C.AIRPORT_TZ[ap], ambiguous=amb, nonexistent="raise").dt.tz_convert("UTC"))
    return pd.concat(out).reindex(local.index)


def add_utc_times(df: pd.DataFrame) -> pd.DataFrame:
    """Plánovaný odlet (Origin v 6) a plánovaný prílet (Dest v 6) v UTC (pravidlá 2 a 4).

    Prílet: CRSArrTime v pásme cieľa, dátum FlightDate + k dní, k ∈ {-1, 0, 1} tak, aby
    prílet - odlet - CRSElapsedTime (naivný lokálny čas) ležal v [-12 h, +12 h).
    """
    df = df.copy()
    dep_local = _local_naive(df["FlightDate"], df["CRSDepTime"])
    arr_local0 = _local_naive(df["FlightDate"], df["CRSArrTime"])
    diff_min = (arr_local0 - dep_local).dt.total_seconds() / 60 - df["CRSElapsedTime"]
    df["arr_day_shift"] = 0.0 - np.floor((diff_min + 720) / 1440)   # 0.0 - x: bez "-0.0"
    arr_local = arr_local0 + pd.to_timedelta(df["arr_day_shift"].fillna(0), unit="D")
    df["dep_local"], df["arr_local"] = dep_local, arr_local
    df["dep_utc"] = _to_utc(dep_local, df["Origin"])
    df["arr_utc"] = _to_utc(arr_local, df["Dest"], ambiguous_dst=True)
    # Konzistencia plánovaných časov (bez použitia pásma letiska odletu, aby overenie nebolo kruhové):
    # zvyšok = (prílet - odlet) v naivnom lokálnom čase - CRSElapsedTime = rozdiel pásiem cieľa a odletu.
    # 1) celé hodiny v rozsahu -3..+7 h (v dátach -2..+5 h: Portoriko až Havaj),
    # 2) rovná sa najčastejšiemu zvyšku pre (Origin, Dest, letný čas pri odlete, letný čas pri prílete).
    # Inak sú CRSDepTime/CRSArrTime/CRSElapsedTime v rozpore (alebo CRSElapsedTime chýba) -> mimo avg_arr_delay.
    resid = (arr_local - dep_local).dt.total_seconds() / 60 - df["CRSElapsedTime"]
    dst_on, dst_off = _dst_bounds()
    key = pd.DataFrame({"Origin": df["Origin"], "Dest": df["Dest"],
                        "dst_dep": (dep_local >= dst_on) & (dep_local < dst_off),
                        "dst_arr": (arr_local >= dst_on) & (arr_local < dst_off), "resid": resid})
    mode = key.dropna(subset=["resid"]).groupby(["Origin", "Dest", "dst_dep", "dst_arr"])["resid"] \
              .agg(lambda s: s.mode().iloc[0]).rename("mode")
    resid_mode = key.join(mode, on=["Origin", "Dest", "dst_dep", "dst_arr"])["mode"]
    df["arr_resid_min"] = resid
    df["arr_consistent"] = (resid % 60 == 0) & resid.between(-180, 420) & (resid == resid_mode)
    return df


def _dst_bounds() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Začiatok a koniec letného času v roku radu ako naivný lokálny čas (v USA 2:00 lokálne, rovnaké dni)."""
    hours = pd.date_range(f"{C.PERIOD[0][:4]}-01-01", periods=366 * 24, freq="h", tz="America/New_York")
    off = hours.map(lambda t: t.utcoffset())
    changes = hours[1:][off[1:] != off[:-1]]
    on, off_ = changes[0].tz_localize(None), changes[1].tz_localize(None)
    return on.replace(hour=2), off_.replace(hour=2)


def check_arrival_times(df: pd.DataFrame) -> dict:
    """Overenie príletov na letoch medzi našimi 6 letiskami: arr_utc == dep_utc + CRSElapsedTime.

    Kritérium: 100 % zhoda na konzistentných letoch (arr_consistent); tabuľka 'rozdiely' ukazuje všetky nezhody.
    """
    both = df[df["Origin"].isin(C.AIRPORTS) & df["Dest"].isin(C.AIRPORTS) & df["CRSElapsedTime"].notna()]
    expected = both["dep_utc"] + pd.to_timedelta(both["CRSElapsedTime"], unit="min")
    match = both["arr_utc"] == expected
    cons = both["arr_consistent"]
    arr6 = df[df["Dest"].isin(C.AIRPORTS)]
    diff = both.loc[~match, ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
                             "Cancelled", "Diverted", "arr_consistent", "dep_utc", "arr_utc"]]
    diff = diff.assign(ocakavane=expected[~match],
                       rozdiel_min=((diff["arr_utc"] - expected[~match]).dt.total_seconds() / 60).round().astype(int))
    return {
        "lety_medzi_6": len(both),
        "zhoda": int(match.sum()),
        "konzistentne_medzi_6": int(cons.sum()),
        "zhoda_konzistentne": int((match & cons).sum()),
        "rozdiely": diff,
        "nekonzistentne_prilety": int((~arr6["arr_consistent"]).sum()),
        "nekonzistentne_lietane": int((~arr6["arr_consistent"] & ~arr6["Cancelled"] & ~arr6["Diverted"]).sum()),
        "posun_dna_prilety": arr6["arr_day_shift"].value_counts(dropna=False).sort_index(),
        "CRSElapsedTime_NaN_prilety": int(arr6["CRSElapsedTime"].isna().sum()),
        "vzorka_nocnych": arr6[arr6["arr_day_shift"] == 1][["FlightDate", "Origin", "Dest", "CRSDepTime",
                                                             "CRSArrTime", "CRSElapsedTime", "arr_local", "arr_utc"]]
                          .sample(min(10, int((arr6["arr_day_shift"] == 1).sum())), random_state=C.SEED),
    }


def aggregate_flights(df: pd.DataFrame, grid: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Letisko × UTC hodina: n_flights, avg_dep_delay, avg_arr_delay, y, y_mask (pravidlá 3 a 4)."""
    flown = df[~df["Cancelled"] & ~df["Diverted"]]
    dep = flown[flown["Origin"].isin(C.AIRPORTS) & flown["DepDelay"].notna()]
    arr = flown[flown["Dest"].isin(C.AIRPORTS) & flown["ArrDelay"].notna() & flown["arr_consistent"]]
    dep = dep.assign(hour=dep["dep_utc"].dt.floor("h"))
    arr = arr.assign(hour=arr["arr_utc"].dt.floor("h"))
    in_grid = lambda h: (h >= grid[0]) & (h <= grid[-1])  # noqa: E731
    stats = {
        "zrusene_odlety": int((df["Origin"].isin(C.AIRPORTS) & df["Cancelled"]).sum()),
        "odklonene_odlety": int((df["Origin"].isin(C.AIRPORTS) & df["Diverted"]).sum()),
        "DepDelay_NaN_vynechane": int((flown["Origin"].isin(C.AIRPORTS) & flown["DepDelay"].isna()).sum()),
        "ArrDelay_NaN_vynechane": int((flown["Dest"].isin(C.AIRPORTS) & flown["ArrDelay"].isna()).sum()),
        "prilety_nekonzistentne_vynechane": int((flown["Dest"].isin(C.AIRPORTS) & flown["ArrDelay"].notna()
                                                 & ~flown["arr_consistent"]).sum()),
        "odlety_mimo_radu": dep.loc[~in_grid(dep["hour"]), "hour"].dt.year.value_counts().to_dict(),
        "prilety_mimo_radu": int((~in_grid(arr["hour"])).sum()),
    }
    dep, arr = dep[in_grid(dep["hour"])], arr[in_grid(arr["hour"])]

    idx = pd.MultiIndex.from_product([C.AIRPORTS, grid], names=["airport", "timestamp"])
    d = dep.groupby(["Origin", "hour"]).agg(n_flights=("DepDelay", "size"), y_raw=("DepDelay", "mean"))
    a = arr.groupby(["Dest", "hour"]).agg(avg_arr_raw=("ArrDelay", "mean"))
    d.index.names = a.index.names = ["airport", "timestamp"]
    out = d.join(a, how="outer").reindex(idx)
    out["n_flights"] = out["n_flights"].fillna(0).astype(int)
    out["y_mask"] = (out["n_flights"] > 0).astype(np.uint8)
    out["y"] = out["y_raw"].clip(*C.Y_CLIP).fillna(0.0)          # pravidlo 3
    out["avg_dep_delay"] = out["y"]                               # pravidlo 4: orezané ako y, bez odletov 0
    out["avg_arr_delay"] = out["avg_arr_raw"].clip(*C.Y_CLIP).fillna(0.0)
    stats["y_orezane_hore"] = int((out["y_raw"] > C.Y_CLIP[1]).sum())
    stats["y_orezane_dole"] = int((out["y_raw"] < C.Y_CLIP[0]).sum())
    stats["arr_orezane"] = int(((out["avg_arr_raw"] > C.Y_CLIP[1]) | (out["avg_arr_raw"] < C.Y_CLIP[0])).sum())
    return out, stats


def cancelled_hours(df: pd.DataFrame, fh: pd.DataFrame) -> pd.DataFrame:
    """Hodiny s y_mask = 0, v ktorých boli naplánované odlety (všetky zrušené alebo odklonené)."""
    dep = df[df["Origin"].isin(C.AIRPORTS)].assign(hour=lambda x: x["dep_utc"].dt.floor("h"))
    sched = dep.groupby(["Origin", "hour"]).agg(planovane=("Cancelled", "size"), zrusene=("Cancelled", "sum"),
                                                 odklonene=("Diverted", "sum"))
    sched.index.names = ["airport", "timestamp"]
    zero = fh[fh["y_mask"] == 0].join(sched, how="inner")
    return zero[["planovane", "zrusene", "odklonene"]]


# --- počasie --------------------------------------------------------------------------------

def load_weather(grid: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Udalosti počasia na 6 letiskách, ktoré sa prekrývajú s radom (časy sú v UTC)."""
    parts = [ch[ch["AirportCode"].isin(C.WEATHER_AIRPORT_CODES)]
             for ch in pd.read_csv(C.RAW_WEATHER, usecols=WEATHER_COLS, chunksize=1_000_000)]
    w = pd.concat(parts, ignore_index=True)
    w["start"] = pd.to_datetime(w["StartTime(UTC)"]).dt.tz_localize("UTC")
    w["end"] = pd.to_datetime(w["EndTime(UTC)"]).dt.tz_localize("UTC")
    w["airport"] = w["AirportCode"].map(C.WEATHER_AIRPORT_CODES)
    w = w[(w["end"] > grid[0]) & (w["start"] < grid[-1] + HOUR)]
    stats = {"udalosti": len(w), "nulove_alebo_zaporne_trvanie": int((w["end"] <= w["start"]).sum())}
    unknown_t = set(w["Type"]) - set(C.EVENT_TYPE_TO_FEATURE)
    unknown_s = set(w["Severity"]) - set(C.SEVERITY_LEVEL)
    if unknown_t or unknown_s:
        raise ValueError(f"neznámy Type {unknown_t} alebo Severity {unknown_s} – doplň mapovanie v config.py")
    return w[w["end"] > w["start"]].reset_index(drop=True), stats


def expand_events(w: pd.DataFrame) -> pd.DataFrame:
    """Rozpad udalostí na hodiny: aktívna v h, ak [start, end) ∩ [h, h+1) ≠ ∅ (pravidlo 4).

    precip_in sa delí podľa podielu minút udalosti v danej hodine.
    """
    h0 = w["start"].dt.floor("h")
    h1 = (w["end"] - pd.Timedelta(microseconds=1)).dt.floor("h")
    n_h = ((h1 - h0) / HOUR).astype(int) + 1
    e = w.loc[w.index.repeat(n_h)].copy()
    e["timestamp"] = h0.loc[e.index] + pd.to_timedelta(e.groupby(level=0).cumcount(), unit="h")
    h_end = e["timestamp"] + HOUR
    overlap = e["end"].where(e["end"] < h_end, h_end) - e["start"].where(e["start"] > e["timestamp"], e["timestamp"])
    e["share"] = overlap / (e["end"] - e["start"])
    e["precip_in"] = e["Precipitation(in)"].fillna(0.0) * e["share"]
    return e.reset_index(drop=True)


def weather_hourly(events: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Letisko × UTC hodina: rain, snow, fog, other, severity, precip_in, weather_cat (pravidlá 4 a 7)."""
    e = events[(events["timestamp"] >= grid[0]) & (events["timestamp"] <= grid[-1])].copy()
    e["feature"] = e["Type"].map(C.EVENT_TYPE_TO_FEATURE)
    e["sev"] = e["Severity"].map(C.SEVERITY_LEVEL)
    g = e.groupby(["airport", "timestamp"])
    flags = pd.crosstab([e["airport"], e["timestamp"]], e["feature"]).gt(0).astype(float)
    out = pd.DataFrame(index=flags.index)
    for f in ["rain", "snow", "fog", "other"]:
        out[f] = flags[f] if f in flags else 0.0
    out["severity"] = g["sev"].max().astype(float)
    out["precip_in"] = g["precip_in"].sum()
    out["weather_cat"] = g[["Type", "Severity"]].apply(
        lambda x: C.weather_category(list(zip(x["Type"], x["Severity"]))))
    idx = pd.MultiIndex.from_product([C.AIRPORTS, grid], names=["airport", "timestamp"])
    out = out.reindex(idx)
    out[["rain", "snow", "fog", "other", "severity", "precip_in"]] = \
        out[["rain", "snow", "fog", "other", "severity", "precip_in"]].fillna(0.0)
    out["weather_cat"] = out["weather_cat"].fillna("Bez_javov")
    return out


# --- čas a zostavenie ---------------------------------------------------------------------

def time_features(grid: pd.DatetimeIndex) -> pd.DataFrame:
    """hour_sin/cos, dow_sin/cos podľa lokálneho času letiska (pravidlo 4)."""
    frames = []
    for ap in C.AIRPORTS:
        local = grid.tz_convert(C.AIRPORT_TZ[ap])
        h, d = local.hour.to_numpy(), local.dayofweek.to_numpy()
        frames.append(pd.DataFrame({
            "airport": ap, "timestamp": grid,
            "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
            "dow_sin": np.sin(2 * np.pi * d / 7), "dow_cos": np.cos(2 * np.pi * d / 7)}))
    return pd.concat(frames).set_index(["airport", "timestamp"])


def make_split(T: int) -> dict:
    n_train = int(T * C.SPLIT_RATIOS[0])
    n_val = int(T * C.SPLIT_RATIOS[1])
    return {"train": [0, n_train], "val": [n_train, n_train + n_val], "test": [n_train + n_val, T],
            "note": "polootvorené intervaly [od, do) nad indexmi timestamps.csv"}


def build_dataset(fh: pd.DataFrame, wh: pd.DataFrame, grid: pd.DatetimeIndex) -> dict:
    """Spojí lety, počasie a čas do tenzorov podľa pravidla 10; z-score z train časti."""
    T, F = len(grid), len(C.FEATURES)
    full = fh.join(wh).join(time_features(grid))
    assert len(full) == T * C.N_NODES and not full[C.FEATURES].isna().any().any()

    def to_tensor(cols):  # (airport, timestamp) -> [T, 6, ...] v poradí config.AIRPORTS
        v = full[cols].to_numpy().reshape(C.N_NODES, T, -1)
        return v.transpose(1, 0, 2)

    X_raw = to_tensor(C.FEATURES).astype(np.float64)
    y = to_tensor(["y"])[..., 0].astype(np.float32)
    y_mask = to_tensor(["y_mask"])[..., 0].astype(np.uint8)
    split = make_split(T)
    tr0, tr1 = split["train"]
    mean = X_raw[tr0:tr1].reshape(-1, F).mean(0)
    std = X_raw[tr0:tr1].reshape(-1, F).std(0)
    std[std < 1e-12] = 1.0
    X = ((X_raw - mean) / std).astype(np.float32)
    labels = full["weather_cat"].reset_index()
    labels = labels.assign(timestamp=labels["timestamp"].dt.strftime(TS_FORMAT))[["timestamp", "airport", "weather_cat"]]
    return {"X": X, "X_raw": X_raw, "y": y, "y_mask": y_mask, "split": split, "mean": mean, "std": std,
            "labels": labels, "grid": grid, "full": full}


def save_processed(ds: dict, out: Path = C.DATA_PROCESSED) -> None:
    out.mkdir(parents=True, exist_ok=True)
    edge_index, edge_weight = C.build_graph()
    meta = {
        "data_version": DATA_VERSION,
        "created": dt.date.today().isoformat(),
        "airports": C.AIRPORTS,
        "features": C.FEATURES,
        "feature_mean": ds["mean"].tolist(),
        "feature_std": ds["std"].tolist(),
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "window": C.WINDOW,
        "horizons": C.HORIZONS,
        "period_utc": list(C.PERIOD),
        "y_unit": "minutes",
        "y_clip": list(C.Y_CLIP),
        "timezone": "UTC (časové príznaky podľa lokálneho času letiska)",
        "sources": [C.RAW_FLIGHTS.name, C.RAW_WEATHER.name, C.RAW_AIRPORTS.name],
    }
    np.save(out / "X.npy", ds["X"])
    np.save(out / "y.npy", ds["y"])
    np.save(out / "y_mask.npy", ds["y_mask"])
    pd.DataFrame({"idx": range(len(ds["grid"])), "timestamp": ds["grid"].strftime(TS_FORMAT)}).to_csv(
        out / "timestamps.csv", index=False)
    (out / "split.json").write_text(json.dumps(ds["split"], indent=2), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    ds["labels"].to_csv(out / "weather_labels.csv", index=False)


def run(cache: bool = True, out: Path = C.DATA_PROCESSED, save: bool = True) -> dict:
    """Celé spracovanie; vráti medzivýsledky pre notebook. Zastaví sa, ak overenie príletov nevyjde na 100 %."""
    grid = hourly_grid()
    flights = add_utc_times(load_flights(cache))
    arr_check = check_arrival_times(flights)
    if arr_check["zhoda_konzistentne"] != arr_check["konzistentne_medzi_6"]:
        print(arr_check["rozdiely"].head(20).to_string())
        raise SystemExit(f"Overenie príletov: zhoda {arr_check['zhoda_konzistentne']} z "
                         f"{arr_check['konzistentne_medzi_6']} konzistentných letov – zastavujem.")
    fh, flight_stats = aggregate_flights(flights, grid)
    weather, weather_stats = load_weather(grid)
    events = expand_events(weather)
    wh = weather_hourly(events, grid)
    ds = build_dataset(fh, wh, grid)
    if save:
        save_processed(ds, out)
    return {"grid": grid, "flights": flights, "arr_check": arr_check, "fh": fh, "flight_stats": flight_stats,
            "weather": weather, "weather_stats": weather_stats, "events": events, "wh": wh, "ds": ds}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="znova prečítať raw CSV letov")
    ap.add_argument("--out", default=str(C.DATA_PROCESSED))
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else C.ROOT / a.out
    r = run(cache=not a.no_cache, out=out)
    ac, ds = r["arr_check"], r["ds"]
    print(f"prílety: zhoda {ac['zhoda_konzistentne']:,} z {ac['konzistentne_medzi_6']:,} konzistentných letov medzi "
          f"6 letiskami (všetky: {ac['zhoda']:,} z {ac['lety_medzi_6']:,}); nekonzistentné prílety "
          f"{ac['nekonzistentne_prilety']} (lietané {ac['nekonzistentne_lietane']}); posun dňa "
          f"{ac['posun_dna_prilety'].to_dict()}")
    print("lety:", r["flight_stats"])
    print("počasie:", r["weather_stats"])
    print(f"X {ds['X'].shape}, y {ds['y'].shape}, hodín bez odletov {1 - ds['y_mask'].mean():.1%}, split {ds['split']}")
    print(f"Uložené do {out} (data {DATA_VERSION})")
