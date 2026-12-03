"""Analýza vplyvu počasia na meškania (notebook 02): výpočty a grafy.

Notebook notebooks/02_eda_weather.ipynb iba volá tieto funkcie. Grafy -> results/figures/02_*.png,
tabuľky -> results/eda/*.csv. Meškanie y sa analyzuje iba v hodinách s y_mask = 1 (pravidlo 9),
okrem zrušených letov (časť 7), kde sa rátajú aj hodiny s y_mask = 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import config as C

FIGURES = C.RESULTS / "figures"
EDA = C.RESULTS / "eda"

# --- štýl grafov (referenčná paleta, overená validate_palette.js pre svetlé pozadie) ---------------
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"}
SURFACE = "#fcfcfb"
# kategórie počasia v pevnom poradí slotov (blue, orange, aqua, yellow, magenta); Bez_javov = sivá referencia
CAT_COLORS = {"Sneh": "#2a78d6", "Dazd_silny": "#eb6834", "Dazd_slaby": "#1baf7a", "Hmla": "#eda100",
              "Ine": "#e87ba4", "Bez_javov": "#898781"}
CAT_LABELS = {"Ine": "Iné (info)", "Sneh": "Sneh", "Hmla": "Hmla", "Dazd_silny": "Dážď silný",
              "Dazd_slaby": "Dážď slabý", "Bez_javov": "Bez javov"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#256abf", "#9ec5f4", "#f0efec", "#f2a7a6", "#e34948"])
MAIN_CATS = [c for c in C.WEATHER_CATEGORIES if c not in C.INFORMATIVE_CATEGORIES]  # do záverov
MIN_N = 30   # bunky / body s menej vzorkami sa vyšednú alebo nevykreslia


def style_axes(ax, grid_axis: str = "y") -> None:
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK["axis"])
    ax.tick_params(colors=INK["secondary"], length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=INK["grid"], lw=0.6)
        ax.set_axisbelow(True)


def save_fig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    return path


def save_table(df: pd.DataFrame, name: str) -> Path:
    EDA.mkdir(parents=True, exist_ok=True)
    path = EDA / f"{name}.csv"
    df.round(4).to_csv(path)
    return path


# --- dáta -----------------------------------------------------------------------------------------

def load_long(data: Path = C.DATA_PROCESSED) -> pd.DataFrame:
    """data/processed -> dlhá tabuľka letisko × hodina: y, y_mask, kategória, príznaky v pôvodných jednotkách,
    lokálna hodina / deň v týždni / mesiac letiska a časť splitu."""
    X = np.load(data / "X.npy")
    y = np.load(data / "y.npy")
    y_mask = np.load(data / "y_mask.npy")
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    split = json.loads((data / "split.json").read_text(encoding="utf-8"))
    ts = pd.to_datetime(pd.read_csv(data / "timestamps.csv")["timestamp"], utc=True)
    X_raw = X * np.asarray(meta["feature_std"], dtype=np.float32) + np.asarray(meta["feature_mean"], dtype=np.float32)
    part = np.empty(len(ts), dtype=object)
    for name, (a, b) in ((k, split[k]) for k in ["train", "val", "test"]):
        part[a:b] = name

    frames = []
    for n, ap in enumerate(C.AIRPORTS):
        local = ts.dt.tz_convert(C.AIRPORT_TZ[ap])
        f = pd.DataFrame({"timestamp": ts, "airport": ap, "y": y[:, n], "y_mask": y_mask[:, n],
                          "local_hour": local.dt.hour, "dow": local.dt.dayofweek, "month": local.dt.month,
                          "date": local.dt.date, "part": part})
        for i, feat in enumerate(meta["features"]):
            if not feat.startswith(("hour_", "dow_")):
                f[feat] = X_raw[:, n, i]
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["n_flights"] = df["n_flights"].round().astype(int)
    labels = pd.read_csv(data / "weather_labels.csv")
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], utc=True)
    df = df.merge(labels, on=["timestamp", "airport"], how="left", validate="one_to_one")
    df["weather_cat"] = pd.Categorical(df["weather_cat"], categories=C.WEATHER_CATEGORIES, ordered=True)
    df["airport"] = pd.Categorical(df["airport"], categories=C.AIRPORTS, ordered=True)
    return df


# --- 1. mapa trasy ----------------------------------------------------------------------------------

def route_map() -> tuple[plt.Figure, pd.DataFrame]:
    """Letiská zo súradníc config.AIRPORT_COORDS, hrany trasy so vzdialenosťou (km) a váhou hrany grafu."""
    edge_index, edge_weight = C.build_graph()
    rows = []
    for (u, v), w in zip(C.ROUTE_EDGES, edge_weight[::2]):
        rows.append({"hrana": f"{u}–{v}", "km": C.haversine_km(C.AIRPORT_COORDS[u], C.AIRPORT_COORDS[v]),
                     "vaha": w})
    edges = pd.DataFrame(rows).set_index("hrana")

    lat0 = np.mean([c[0] for c in C.AIRPORT_COORDS.values()])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for (u, v), (_, e) in zip(C.ROUTE_EDGES, edges.iterrows()):
        (la1, lo1), (la2, lo2) = C.AIRPORT_COORDS[u], C.AIRPORT_COORDS[v]
        ax.plot([lo1, lo2], [la1, la2], color=INK["axis"], lw=2 + 3 * e["vaha"], solid_capstyle="round", zorder=1)
        ax.annotate(f"{e['km']:.0f} km\nváha {e['vaha']:.2f}", ((lo1 + lo2) / 2, (la1 + la2) / 2),
                    textcoords="offset points", xytext=(44, 0) if e["km"] < 200 else (0, -26),  # krátke hrany: vedľa
                    ha="left" if e["km"] < 200 else "center", va="center", fontsize=8, color=INK["secondary"])
    for n, ap in enumerate(C.AIRPORTS):
        la, lo = C.AIRPORT_COORDS[ap]
        ax.scatter(lo, la, s=90, color="#2a78d6", edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{n}={ap}", (lo, la), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=10, color=INK["primary"])
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xlabel("zemepisná dĺžka (°)", color=INK["secondary"])
    ax.set_ylabel("zemepisná šírka (°)", color=INK["secondary"])
    ax.set_title("Trasa ORD → DTW → CLE → PHL → LGA → BOS: uzly a hrany grafu (hrúbka = váha)",
                 loc="left", color=INK["primary"])
    style_axes(ax, grid_axis="both")
    ax.margins(x=0.06, y=0.25)
    return fig, edges


# --- 2. meškanie podľa kategórie × letiska --------------------------------------------------------

def delay_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Štatistiky y (iba y_mask = 1) pre kategóriu × letisko a rozdiel mediánu oproti Bez_javov."""
    d = df[df["y_mask"] == 1]
    t = d.groupby(["weather_cat", "airport"], observed=False)["y"].agg(
        n="size", mean="mean", median="median", p90=lambda s: s.quantile(0.9))
    ref = t.xs("Bez_javov", level="weather_cat")["median"]
    t["median_minus_bez_javov"] = t["median"] - t.index.get_level_values("airport").map(ref).to_numpy()
    allap = d.groupby("weather_cat", observed=False)["y"].agg(n="size", mean="mean", median="median",
                                                              p90=lambda s: s.quantile(0.9))
    allap["median_minus_bez_javov"] = allap["median"] - allap.loc["Bez_javov", "median"]
    allap = allap.assign(airport="spolu").set_index("airport", append=True)
    return pd.concat([t, allap]).sort_index()


def plot_delay_heatmap(tab: pd.DataFrame) -> plt.Figure:
    cols = C.AIRPORTS + ["spolu"]
    med = tab["median"].unstack("airport").reindex(index=C.WEATHER_CATEGORIES, columns=cols)
    diff = tab["median_minus_bez_javov"].unstack("airport").reindex(index=C.WEATHER_CATEGORIES, columns=cols)
    n = tab["n"].unstack("airport").reindex(index=C.WEATHER_CATEGORIES, columns=cols)
    rows = [CAT_LABELS[c] for c in C.WEATHER_CATEGORIES]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    lim = np.nanmax(np.abs(diff.where(n >= MIN_N).to_numpy()))
    panels = [(axes[0], med, SEQ, None, "Medián meškania y (min)"),
              (axes[1], diff, DIV, TwoSlopeNorm(0, -lim, lim), "Medián mínus „Bez javov“ na tom istom letisku (min)")]
    for ax, val, cmap, norm, title in panels:
        shown = val.where(n >= MIN_N)
        im = ax.imshow(shown.to_numpy(dtype=float), cmap=cmap, norm=norm, aspect="auto")
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                nn = n.iat[i, j]
                if nn < MIN_N:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#f0efec", zorder=2))
                    txt, color = f"n={nn:.0f}", INK["muted"]
                else:
                    v = val.iat[i, j]
                    txt = f"{v:+.1f}" if norm is not None else f"{v:.1f}"
                    txt += f"\nn={nn:.0f}"
                    rgba = im.cmap(im.norm(v))
                    color = "white" if (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) < 0.55 else INK["primary"]
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=color, zorder=3)
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(rows)), rows)
        ax.axvline(len(C.AIRPORTS) - 0.5, color=SURFACE, lw=3)
        ax.set_title(title, loc="left", fontsize=10, color=INK["primary"])
        ax.tick_params(colors=INK["secondary"], length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    fig.suptitle(f"Meškanie odletov podľa počasia a letiska, 2018, iba hodiny s odletmi (sivé: n < {MIN_N})",
                 x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


# --- 3. denný profil ----------------------------------------------------------------------------------

def daily_profile(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Priemer y podľa lokálnej hodiny letiska a kategórie (y_mask = 1) s 95 % bootstrap intervalom."""
    rng = np.random.default_rng(C.SEED)
    d = df[df["y_mask"] == 1]
    rows = []
    for (cat, h), g in d.groupby(["weather_cat", "local_hour"], observed=True):
        v = g["y"].to_numpy()
        if len(v) >= MIN_N:
            boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append({"weather_cat": cat, "local_hour": h, "n": len(v), "mean": v.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index(["weather_cat", "local_hour"])


def plot_daily_profile(prof: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    order = ["Bez_javov"] + [c for c in MAIN_CATS if c != "Bez_javov"]
    for cat in order:
        p = prof.xs(cat, level="weather_cat")
        p = p[p["n"] >= MIN_N]
        color = CAT_COLORS[cat]
        lw = 2.5 if cat == "Bez_javov" else 2
        ax.fill_between(p.index, p["ci_low"], p["ci_high"], color=color, alpha=0.12, lw=0)
        ax.plot(p.index, p["mean"], color=color, lw=lw, label=CAT_LABELS[cat],
                ls="--" if cat == "Bez_javov" else "-")
        if len(p):
            ax.annotate(CAT_LABELS[cat], (p.index[-1], p["mean"].iloc[-1]), textcoords="offset points",
                        xytext=(6, 0), va="center", fontsize=8.5, color=INK["secondary"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(4.5, 24.2)
    ax.set_xlabel("lokálna hodina letiska (plánovaný odlet)", color=INK["secondary"])
    ax.set_ylabel("priemerné meškanie y (min)", color=INK["secondary"])
    ax.set_title(f"Denný profil meškania podľa počasia, 2018, všetky letiská, 95 % interval (bootstrap); "
                 f"body s n < {MIN_N} vynechané", loc="left", fontsize=10, color=INK["primary"])
    ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=9, labelcolor=INK["secondary"])
    style_axes(ax)
    return fig
