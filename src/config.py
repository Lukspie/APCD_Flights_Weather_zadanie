"""Spoločná konfigurácia projektu – jediné miesto pre konštanty z pravidiel v CLAUDE.md.

Mení iba osoba A (po dohode tímu). B a C odtiaľto len importujú.
"""
from __future__ import annotations

import math
from pathlib import Path

# --- Cesty (pravidlo 13: žiadne absolútne cesty) -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"      # medzivýsledky prepare_data.py (parquet, nie v gite)
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_DUMMY = ROOT / "data" / "dummy"
RESULTS = ROOT / "results"

# --- Pravidlo 1: uzly a ich poradie -------------------------------------------
AIRPORTS = ["ORD", "DTW", "CLE", "PHL", "LGA", "BOS"]
N_NODES = len(AIRPORTS)
AIRPORT_INDEX = {code: i for i, code in enumerate(AIRPORTS)}

# Súradnice letísk (lat, lon) z data/raw/airports_lookup.csv – používajú sa na váhy hrán.
AIRPORT_COORDS = {
    "ORD": (41.9786, -87.9048),
    "DTW": (42.21377, -83.35379),
    "CLE": (41.4117, -81.8498),
    "PHL": (39.8719, -75.2411),
    "LGA": (40.7772, -73.8726),
    "BOS": (42.36197, -71.0079),
}

# --- Pravidlo 2: čas ------------------------------------------------------------
# K1: hodinový rad v UTC. Začiatok 06:00, lebo lety sú od 1. 1. 2018 lokálneho času a skoršie hodiny
# by dali falošné nuly; lety s plánovaným odletom v roku 2019 UTC sa zahadzujú.
PERIOD = ("2018-01-01 06:00", "2018-12-31 23:00")  # UTC, vrátane oboch koncov
N_HOURS = 8754
AIRPORT_TZ = {  # lety majú lokálny čas -> prepočet na UTC podľa letiska odletu
    "ORD": "America/Chicago",
    "DTW": "America/Detroit",
    "CLE": "America/New_York",
    "PHL": "America/New_York",
    "LGA": "America/New_York",
    "BOS": "America/New_York",
}

# --- Raw dáta (K3) ----------------------------------------------------------------
RAW_FLIGHTS = DATA_RAW / "2018_flights_on_time.csv"
RAW_WEATHER = DATA_RAW / "WeatherEvents_Jan2016-Dec2022.csv"
RAW_AIRPORTS = DATA_RAW / "airports_lookup.csv"
WEATHER_AIRPORT_CODES = {f"K{a}": a for a in ["ORD", "DTW", "CLE", "PHL", "LGA", "BOS"]}  # KORD -> ORD

# --- Pravidlo 8: graf a mriežka -------------------------------------------------
ROUTE_EDGES = [("ORD", "DTW"), ("DTW", "CLE"), ("CLE", "PHL"), ("PHL", "LGA"), ("LGA", "BOS")]


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def build_graph() -> tuple[list[list[int]], list[float]]:
    """Neorientovaný graf trasy: edge_index [2, 2E] a edge_weight [2E].

    Váha = (najkratšia hrana / dĺžka hrany), teda bližšie letiská majú väčšiu váhu, max = 1.
    """
    dists = [haversine_km(AIRPORT_COORDS[u], AIRPORT_COORDS[v]) for u, v in ROUTE_EDGES]
    d_min = min(dists)
    src, dst, w = [], [], []
    for (u, v), d in zip(ROUTE_EDGES, dists):
        i, j = AIRPORT_INDEX[u], AIRPORT_INDEX[v]
        weight = d_min / d
        src += [i, j]
        dst += [j, i]
        w += [weight, weight]
    return [src, dst], w


GRID_SHAPE = (1, N_NODES)  # ConvLSTM: výška 1, šírka 6 v poradí AIRPORTS

# --- Pravidlo 4: príznaky (F = 13) ----------------------------------------------
FLIGHT_FEATURES = ["avg_dep_delay", "avg_arr_delay", "n_flights"]
WEATHER_FEATURES = ["rain", "snow", "fog", "other", "severity", "precip_in"]  # aj pre abláciu (pravidlo 12)
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
FEATURES = FLIGHT_FEATURES + WEATHER_FEATURES + TIME_FEATURES

# Mapovanie stĺpca Type z WeatherEvents na príznaky
EVENT_TYPE_TO_FEATURE = {
    "Rain": "rain", "Snow": "snow", "Fog": "fog",
    "Storm": "other", "Hail": "other", "Cold": "other", "Precipitation": "other",
}
SEVERITY_LEVEL = {"Light": 1, "UNK": 1, "Other": 1, "Moderate": 2, "Heavy": 3, "Severe": 3}

# --- Pravidlá 3, 5, 6, 11 -------------------------------------------------------
Y_CLIP = (-30.0, 300.0)   # overené: p99,9 hodinových priemerov 244 min, minimum -25 min
WINDOW = 12               # hodiny vstupu (t-11..t)
HORIZONS = [1]            # [1, 3] ak sa robí aj t+3
SPLIT_RATIOS = (0.70, 0.15, 0.15)
MIN_TEST_SAMPLES_PER_CATEGORY = 50  # letisko-hodiny s y_mask = 1; overené na data v1: najmenej Dazd_silny 144
SEED = 42
PATIENCE = 10
MAX_TUNING_CONFIGS = 20

# --- Pravidlo 7: kategórie počasia (poradie = priorita, prvá splnená vyhráva) -------
WEATHER_CATEGORIES = ["Ine", "Sneh", "Hmla", "Dazd_silny", "Dazd_slaby", "Bez_javov"]
INFORMATIVE_CATEGORIES = ["Ine"]  # málo vzoriek v teste -> iba informatívne, nie do záverov


def weather_category(active_events: list[tuple[str, str]]) -> str:
    """active_events = [(Type, Severity), ...] udalostí aktívnych v danej hodine na danom letisku."""
    types = {t for t, _ in active_events}
    if types & {"Storm", "Hail", "Cold", "Precipitation"}:
        return "Ine"
    if "Snow" in types:
        return "Sneh"
    if "Fog" in types:
        return "Hmla"
    rain_sev = [s for t, s in active_events if t == "Rain"]
    if any(s in ("Moderate", "Heavy") for s in rain_sev):
        return "Dazd_silny"
    if rain_sev:
        return "Dazd_slaby"
    return "Bez_javov"


# --- Pravidlo 10: názvy súborov ---------------------------------------------------
PROCESSED_FILES = ["X.npy", "y.npy", "y_mask.npy", "timestamps.csv", "split.json", "meta.json", "weather_labels.csv"]
PRED_COLUMNS = ["timestamp", "airport", "y_true", "y_pred", "model"]
MAX_GIT_FILE_MB = 50


def pred_path(model: str, horizon: int = 1) -> Path:
    return RESULTS / f"pred_{model}_h{horizon}.csv"


# --- Pravidlá 9 a 12: ktoré modely tvoria hlavné porovnanie a ktoré sú ablácie --------------------------
MAIN_MODELS = ["gconvgru", "convlstm"]
BASELINE_MODELS = ["persistence", "hourmean"]
ABLATION_PARENT = {"gconvgru_noweather": "gconvgru", "gconvgru_noweights": "gconvgru",
                   "gconvgru_k3": "gconvgru",   # predregistrovaná ablácia A (zápisník), #12 s K = 3
                   "convlstm_noweather": "convlstm"}


# --- results/<model>_best_config.json od B a C (prompt bod 5) – presná schéma ---------------------------
# kľúč -> typ, v poradí z dohody; float prijme aj int (napr. dropout 0), int neprijme bool
_BEST_CONFIG_HEAD = {"model": str, "trainable_params": int, "cell": str, "spatial_op": str, "hidden": int, "layers": int}
_BEST_CONFIG_TAIL = {"dropout": float, "lr": float, "batch_size": int, "epochs_trained": int, "best_val_mae": float,
                     "n_configs_tried": int, "data_version": str, "seed": int}
BEST_CONFIG_SCHEMA = {
    "gconvgru": {**_BEST_CONFIG_HEAD, "K": int, "edge_weight": bool, **_BEST_CONFIG_TAIL},
    "convlstm": {**_BEST_CONFIG_HEAD, "kernel_width": int, **_BEST_CONFIG_TAIL},
}
BEST_CONFIG_FIXED = {   # povinné hodnoty
    "gconvgru": {"model": "gconvgru", "cell": "GRU", "spatial_op": "ChebConv"},
    "convlstm": {"model": "convlstm", "cell": "LSTM", "spatial_op": "Conv2d"},
}


def best_config_path(model: str, results: Path = RESULTS) -> Path:
    return results / f"{model}_best_config.json"
