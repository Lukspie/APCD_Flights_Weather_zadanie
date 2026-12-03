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
from matplotlib.ticker import FuncFormatter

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


def fmt(v: float, nd: int = 1, sign: bool = False) -> str:
    """Číslo s desatinnou čiarkou a typografickým mínusom (správa je po slovensky)."""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))


def comma_axes(ax) -> None:
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)


def style_axes(ax, grid_axis: str = "y") -> None:
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK["axis"])
    ax.tick_params(colors=INK["secondary"], length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=INK["grid"], lw=0.6)
        ax.set_axisbelow(True)
    comma_axes(ax)


def colorbar(fig, im, ax, **kw):
    cb = fig.colorbar(im, ax=ax, fraction=kw.pop("fraction", 0.03), pad=kw.pop("pad", 0.02), **kw)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(COMMA)
    cb.ax.tick_params(colors=INK["secondary"], length=0)
    return cb


def save_fig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    return path


def save_table(df: pd.DataFrame, name: str, folder: Path = EDA) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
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

    kx = np.cos(np.radians(41.0))  # 1° dĺžky ≈ cos(41°) × 1° šírky v oblasti trasy
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for (u, v), (_, e) in zip(C.ROUTE_EDGES, edges.iterrows()):
        (la1, lo1), (la2, lo2) = C.AIRPORT_COORDS[u], C.AIRPORT_COORDS[v]
        ax.plot([lo1, lo2], [la1, la2], color=INK["axis"], lw=2 + 3 * e["vaha"], solid_capstyle="round", zorder=1)
        # popis pri strede hrany, posunutý kolmo na hranu (na stranu "pod" hranou)
        dx, dy = (lo2 - lo1) * kx, la2 - la1
        # DTW–CLE a LGA–BOS nad hranou: aby nekolidovali s ORD–DTW a s pravým okrajom
        side = -1 if (u, v) in {("DTW", "CLE"), ("LGA", "BOS")} else 1
        nx, ny = side * dy / np.hypot(dx, dy), -side * dx / np.hypot(dx, dy)
        ax.annotate(f"{e['km']:.0f} km · váha {fmt(e['vaha'], 2)}", ((lo1 + lo2) / 2, (la1 + la2) / 2),
                    textcoords="offset points", xytext=(14 * nx, 14 * ny),
                    ha="left" if nx > 0.3 else "right" if nx < -0.3 else "center",
                    va="top" if ny < -0.3 else "bottom" if ny > 0.3 else "center",
                    fontsize=8, color=INK["secondary"])
    for n, ap in enumerate(C.AIRPORTS):
        la, lo = C.AIRPORT_COORDS[ap]
        ax.scatter(lo, la, s=90, color="#2a78d6", edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{n}={ap}", (lo, la), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=10, color=INK["primary"])
    ax.set_aspect(1 / kx)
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
                    txt = fmt(v, 1, sign=norm is not None)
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
        colorbar(fig, im, ax)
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


def profile_contrast(prof: pd.DataFrame, hours=(7, 10, 13, 16, 19, 22)) -> pd.DataFrame:
    """Rozdiel (min) a pomer priemeru y voči Bez_javov v tej istej lokálnej hodine, pre vybrané hodiny."""
    ref = prof.xs("Bez_javov", level="weather_cat")["mean"]
    rows = []
    for cat in [c for c in MAIN_CATS if c != "Bez_javov"]:
        p = prof.xs(cat, level="weather_cat")
        for h in hours:
            if h in p.index and p.loc[h, "n"] >= MIN_N:
                rows.append({"kategoria": cat, "hodina": h, "n": int(p.loc[h, "n"]), "priemer": p.loc[h, "mean"],
                             "bez_javov": ref.loc[h], "rozdiel_min": p.loc[h, "mean"] - ref.loc[h],
                             "pomer": p.loc[h, "mean"] / ref.loc[h]})
    return pd.DataFrame(rows).set_index(["kategoria", "hodina"])


# --- 4. sezónnosť a načasovanie počasia -------------------------------------------------------------

def monthly(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(a) priemer y (y_mask = 1) podľa letiska × lokálneho mesiaca, (b) podiel hodín kategórie podľa mesiaca (%),
    zo všetkých letisko-hodín (počasie nastáva bez ohľadu na lety)."""
    d = df[df["y_mask"] == 1]
    delay = d.groupby(["month", "airport"], observed=True)["y"].mean().unstack("airport")[C.AIRPORTS]
    delay["spolu"] = d.groupby("month")["y"].mean()
    share = pd.crosstab(df["month"], df["weather_cat"], normalize="index")[C.WEATHER_CATEGORIES] * 100
    return delay, share


def weather_timing(df: pd.DataFrame, cats=("Sneh", "Dazd_silny")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Podiel letisko-hodín danej kategórie (%) podľa lokálneho mesiaca a podľa lokálnej hodiny (všetky hodiny)."""
    by_month = pd.DataFrame({c: df.groupby("month")["weather_cat"].apply(lambda s: (s == c).mean() * 100)
                             for c in cats})
    by_hour = pd.DataFrame({c: df.groupby("local_hour")["weather_cat"].apply(lambda s: (s == c).mean() * 100)
                            for c in cats})
    return by_month, by_hour


def _split_months() -> list[tuple[float, str]]:
    """Hranice val a test ako zlomkový mesiac (pre os mesiacov)."""
    split = json.loads((C.DATA_PROCESSED / "split.json").read_text(encoding="utf-8"))
    grid = pd.date_range(*C.PERIOD, freq="h", tz="UTC")
    out = []
    for name in ["val", "test"]:
        t = grid[split[name][0]].tz_convert("America/New_York")
        out.append((t.month + (t.day - 1) / t.days_in_month - 0.5, name))
    return out


def plot_seasonality(delay: pd.DataFrame, share: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.1], hspace=0.55, wspace=0.18)
    months = delay.index.to_numpy()
    ymax = np.nanmax(delay[C.AIRPORTS].to_numpy()) * 1.1
    bounds = _split_months()
    for k, ap in enumerate(C.AIRPORTS):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        ax.plot(months, delay[ap], color="#2a78d6", lw=2, marker="o", ms=4)
        for x, name in bounds:
            ax.axvline(x, color=INK["axis"], lw=1, ls=":")
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(1, 13))
        ax.set_title(ap, loc="left", fontsize=10, color=INK["primary"])
        style_axes(ax)
        if k % 3:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("priemer y (min)", color=INK["secondary"])
    ax = fig.add_subplot(gs[2, :])
    bottom = np.zeros(len(share))
    for cat in [c for c in C.WEATHER_CATEGORIES if c != "Bez_javov"]:
        ax.bar(share.index, share[cat], bottom=bottom, color=CAT_COLORS[cat], width=0.7,
               edgecolor="white", linewidth=1, label=CAT_LABELS[cat])
        bottom += share[cat].to_numpy()
    for x, name in bounds:
        ax.axvline(x, color=INK["axis"], lw=1, ls=":")
        ax.text(x + 0.05, bottom.max() * 1.02, name, fontsize=8, color=INK["muted"])
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("mesiac 2018 (lokálny čas letiska)", color=INK["secondary"])
    ax.set_ylabel("podiel hodín (%)", color=INK["secondary"])
    ax.set_title("Podiel letisko-hodín s počasím (bez „Bez javov“), všetky letiská", loc="left", fontsize=10,
                 color=INK["primary"])
    ax.legend(frameon=False, ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              labelcolor=INK["secondary"])
    style_axes(ax)
    fig.suptitle("Sezónnosť 2018: priemerné meškanie podľa mesiaca (hore, iba hodiny s odletmi) a výskyt počasia "
                 "(dole); bodkované čiary = začiatok val a test", x=0.01, ha="left", color=INK["primary"])
    return fig


def plot_weather_timing(by_month: pd.DataFrame, by_hour: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, tab, xl in [(axes[0], by_month, "mesiac 2018"), (axes[1], by_hour, "lokálna hodina letiska")]:
        for cat in tab.columns:
            ax.plot(tab.index, tab[cat], color=CAT_COLORS[cat], lw=2, marker="o", ms=3.5, label=CAT_LABELS[cat])
            ax.annotate(CAT_LABELS[cat], (tab.index[-1], tab[cat].iloc[-1]), textcoords="offset points",
                        xytext=(6, 0), va="center", fontsize=8.5, color=INK["secondary"])
        ax.set_xlabel(xl, color=INK["secondary"])
        style_axes(ax)
    axes[0].set_xticks(range(1, 13))
    axes[1].set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("podiel letisko-hodín (%)", color=INK["secondary"])
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK["secondary"])
    fig.suptitle("Kedy nastáva sneh a silný dážď: podiel hodín podľa mesiaca a podľa lokálnej hodiny (všetky letiská)",
                 x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


# --- 5. šírenie po trase: krížová korelácia ------------------------------------------------------------

XCORR_CONDITIONS = {
    "dobré (zdroj Bez javov)": "#898781",
    "zlé na zdroji": "#2a78d6",
    "zlé iba na zdroji, cieľ Bez javov": "#eb6834",
}


def anomalies(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anomálie y = y − priemer(letisko × lokálna hodina × deň v týždni), iba y_mask = 1 (inak NaN).
    Vráti široké tabuľky [čas × letisko]: anomálie a kategórie počasia."""
    d = df.copy()
    d["y_m"] = d["y"].where(d["y_mask"] == 1)
    base = d.groupby(["airport", "local_hour", "dow"], observed=True)["y_m"].transform("mean")
    d["anom"] = d["y_m"] - base
    anom = d.pivot(index="timestamp", columns="airport", values="anom")[C.AIRPORTS]
    cat = d.pivot(index="timestamp", columns="airport", values="weather_cat")[C.AIRPORTS].astype(str)
    return anom, cat


def lagged_xcorr(anom: pd.DataFrame, cat: pd.DataFrame, max_lag: int = 6) -> pd.DataFrame:
    """Pearsonova korelácia anom_zdroj(t) a anom_cieľ(t + posun) pre susedné letiská v oboch smeroch.
    Podmienky podľa počasia v čase t: zdroj Bez javov / zdroj iné / zdroj iné a cieľ Bez javov.
    95 % interval cez Fisherovu transformáciu (autokorelácia ho robí užším, než by mal byť)."""
    rows = []
    pairs = [(u, v) for u, v in C.ROUTE_EDGES] + [(v, u) for u, v in C.ROUTE_EDGES]
    for src, dst in pairs:
        a_s, a_d = anom[src].to_numpy(), anom[dst].to_numpy()
        clear_s, clear_d = (cat[src] == "Bez_javov").to_numpy(), (cat[dst] == "Bez_javov").to_numpy()
        conds = {"dobré (zdroj Bez javov)": clear_s, "zlé na zdroji": ~clear_s,
                 "zlé iba na zdroji, cieľ Bez javov": ~clear_s & clear_d}
        for name, cond in conds.items():
            for k in range(max_lag + 1):
                x, y_ = a_s[: len(a_s) - k], a_d[k:]
                ok = cond[: len(a_s) - k] & ~np.isnan(x) & ~np.isnan(y_)
                n = int(ok.sum())
                r = np.corrcoef(x[ok], y_[ok])[0, 1] if n > 3 else np.nan
                se = 1 / np.sqrt(n - 3) if n > 3 else np.nan
                rows.append({"zdroj": src, "ciel": dst, "podmienka": name, "posun_h": k, "n": n, "r": r,
                             "ci_low": np.tanh(np.arctanh(r) - 1.96 * se), "ci_high": np.tanh(np.arctanh(r) + 1.96 * se)})
    return pd.DataFrame(rows)


def plot_xcorr(xc: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(len(C.ROUTE_EDGES), 2, figsize=(11, 12), sharex=True, sharey=True)
    for i, (u, v) in enumerate(C.ROUTE_EDGES):
        for j, (src, dst) in enumerate([(u, v), (v, u)]):
            ax = axes[i, j]
            for name, color in XCORR_CONDITIONS.items():
                g = xc[(xc.zdroj == src) & (xc.ciel == dst) & (xc.podmienka == name)]
                ax.fill_between(g.posun_h, g.ci_low, g.ci_high, color=color, alpha=0.12, lw=0)
                ax.plot(g.posun_h, g.r, color=color, lw=2, marker="o", ms=3.5,
                        ls="--" if name.startswith("dobré") else "-", label=name)
            g3 = xc[(xc.zdroj == src) & (xc.ciel == dst) & (xc.podmienka.str.startswith("zlé iba"))]
            ax.text(0.99, 0.95, f"n (zlé iba na zdroji) = {g3.n.min()}–{g3.n.max()}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=INK["muted"])
            ax.axhline(0, color=INK["axis"], lw=0.8)
            ax.set_title(f"{src} → {dst}", loc="left", fontsize=10, color=INK["primary"])
            style_axes(ax)
    for ax in axes[-1]:
        ax.set_xlabel("posun (h): meškanie cieľa o k hodín neskôr", color=INK["secondary"])
        ax.set_xticks(range(0, 7))
    for ax in axes[:, 0]:
        ax.set_ylabel("korelácia r", color=INK["secondary"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.938),
               labelcolor=INK["secondary"])
    fig.suptitle("Šírenie meškania po trase: korelácia anomálií meškania susedných letísk s posunom 0–6 h\n"
                 "(vľavo smer na východ, vpravo na západ; 95 % interval, hodiny s odletmi na oboch letiskách)",
                 x=0.01, y=0.995, ha="left", color=INK["primary"])
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    return fig


# --- 6. Kruskal-Wallis + Dunn ------------------------------------------------------------------------

def daily_table(df: pd.DataFrame) -> pd.DataFrame:
    """Letisko × lokálny deň: priemer y (y_mask = 1) a prevládajúca kategória (najčastejšia medzi hodinami
    s odletmi; pri zhode rozhoduje poradie priority z pravidla 7)."""
    d = df[df["y_mask"] == 1]
    prio = {c: i for i, c in enumerate(C.WEATHER_CATEGORIES)}

    def dominant(s: pd.Series) -> str:
        vc = s.astype(str).value_counts()
        top = vc[vc == vc.max()].index
        return min(top, key=prio.get)

    g = d.groupby(["airport", "date"], observed=True)
    out = pd.DataFrame({"y": g["y"].mean(), "hodin": g["y"].size(), "weather_cat": g["weather_cat"].agg(dominant)})
    return out.reset_index()


def kruskal_dunn(df: pd.DataFrame, min_group: int = 10) -> tuple[pd.DataFrame, dict]:
    """Kruskal-Wallis medzi kategóriami (bez Ine) pre každé letisko aj spolu, na hodinách a na dňoch;
    veľkosť efektu ε² = (H − k + 1) / (n − k); Dunn post-hoc s korekciou Holm."""
    import scikit_posthocs as sp
    from scipy.stats import kruskal

    levels = {"hodiny": df[df["y_mask"] == 1][["airport", "weather_cat", "y"]].astype({"weather_cat": str}),
              "dni": daily_table(df)[["airport", "weather_cat", "y"]]}
    rows, dunn = [], {}
    for level, data in levels.items():
        data = data[data["weather_cat"].isin(MAIN_CATS)]
        for scope in C.AIRPORTS + ["spolu"]:
            d = data if scope == "spolu" else data[data["airport"] == scope]
            sizes = d.groupby("weather_cat").size().reindex(MAIN_CATS, fill_value=0)
            used = [c for c in MAIN_CATS if sizes[c] >= min_group]
            d = d[d["weather_cat"].isin(used)]
            H, p = kruskal(*[d.loc[d["weather_cat"] == c, "y"] for c in used])
            n, k = len(d), len(used)
            rows.append({"uroven": level, "letisko": scope, "n": n, "k": k, "H": H, "p": p,
                         "epsilon2": (H - k + 1) / (n - k),
                         **{f"n_{c}": int(sizes[c]) for c in MAIN_CATS}})
            dm = sp.posthoc_dunn(d, val_col="y", group_col="weather_cat", p_adjust="holm")
            dunn[(level, scope)] = dm.reindex(index=used, columns=used)
    return pd.DataFrame(rows).set_index(["uroven", "letisko"]), dunn


def _fmt_p(p: float) -> str:
    return "<0,001" if p < 0.001 else fmt(p, 3)


def plot_dunn(dunn: dict, summary: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, level in zip(axes, ["hodiny", "dni"]):
        m = dunn[(level, "spolu")]
        cats = list(m.index)
        val = -np.log10(m.to_numpy(dtype=float).clip(1e-12))
        np.fill_diagonal(val, np.nan)
        im = ax.imshow(val, cmap=SEQ, vmin=0, vmax=6, aspect="auto")
        for i in range(len(cats)):
            for j in range(len(cats)):
                if i == j:
                    continue
                p = m.iat[i, j]
                rgba = im.cmap(im.norm(val[i, j]))
                light = (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) >= 0.55
                ax.text(j, i, _fmt_p(p), ha="center", va="center", fontsize=8,
                        color=INK["primary"] if light else "white")
        labels = [CAT_LABELS[c] for c in cats]
        ax.set_xticks(range(len(cats)), labels, rotation=20)
        ax.set_yticks(range(len(cats)), labels)
        s = summary.loc[(level, "spolu")]
        ax.set_title(f"{'Hodiny' if level == 'hodiny' else 'Dni (prevládajúce počasie)'}: n = {s.n:.0f}, "
                     f"H = {fmt(s.H, 0)}, ε² = {fmt(s.epsilon2, 3)}", loc="left", fontsize=10, color=INK["primary"])
        ax.tick_params(colors=INK["secondary"], length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        cb = colorbar(fig, im, ax)
        cb.set_label("−log10 p (Holm)", color=INK["secondary"])
    fig.suptitle("Dunn post-hoc medzi kategóriami počasia, všetky letiská spolu (p-hodnoty po korekcii Holm)",
                 x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


# --- 7. a 8. úroveň letov: zrušené lety a WeatherDelay ------------------------------------------------

def flights_with_weather(cache: bool = True) -> pd.DataFrame:
    """Odlety zo 6 letísk v rade (pravidlo 2) s kategóriou počasia letiska v hodine plánovaného odletu
    (aj hodiny s y_mask = 0). Zdroj: data/interim/flights_6ap.parquet cez prepare_data (nie je v gite)."""
    import prepare_data as P

    f = P.add_utc_times(P.load_flights(cache))
    f = f[f["Origin"].isin(C.AIRPORTS)].copy()
    f["timestamp"] = f["dep_utc"].dt.floor("h")
    start, end = (pd.Timestamp(x, tz="UTC") for x in C.PERIOD)
    f = f[(f["timestamp"] >= start) & (f["timestamp"] <= end)]
    labels = pd.read_csv(C.DATA_PROCESSED / "weather_labels.csv")
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], utc=True)
    f = f.rename(columns={"Origin": "airport"}).merge(labels, on=["timestamp", "airport"], how="left",
                                                      validate="many_to_one")
    f["weather_cat"] = pd.Categorical(f["weather_cat"], categories=C.WEATHER_CATEGORIES, ordered=True)
    f["airport"] = pd.Categorical(f["airport"], categories=C.AIRPORTS, ordered=True)
    f["date"] = pd.concat([f.loc[f["airport"] == ap, "dep_utc"].dt.tz_convert(C.AIRPORT_TZ[ap]).dt.date
                           for ap in C.AIRPORTS]).reindex(f.index)
    f["code_B"] = f["Cancelled"] & (f["CancellationCode"] == "B")
    return f[["airport", "timestamp", "date", "weather_cat", "Cancelled", "Diverted", "CancellationCode", "code_B",
              "DepDelay", "ArrDelay", "WeatherDelay", "NASDelay", "CarrierDelay", "LateAircraftDelay"]]


def cancellation_rates(fw: pd.DataFrame) -> pd.DataFrame:
    """Podiel zrušených z plánovaných odletov (%) a podiel zrušení s kódom B (počasie) podľa kategórie × letiska."""
    def agg(g):
        return pd.Series({"planovane": len(g), "zrusene": int(g["Cancelled"].sum()),
                          "zrusene_pct": g["Cancelled"].mean() * 100,
                          "kod_B_z_zrusenych_pct": g["code_B"].sum() / max(g["Cancelled"].sum(), 1) * 100})
    t = fw.groupby(["weather_cat", "airport"], observed=False).apply(agg, include_groups=False)
    s = fw.groupby("weather_cat", observed=False).apply(agg, include_groups=False)
    s = s.assign(airport="spolu").set_index("airport", append=True)
    return pd.concat([t, s]).sort_index()


def top_cancel_days(fw: pd.DataFrame, k: int = 12) -> pd.DataFrame:
    """Letisko-dni s najviac zrušenými odletmi: plánované, zrušené, podiel, kód B a hodiny počasia v ten deň."""
    g = fw.groupby(["airport", "date"], observed=True)
    days = pd.DataFrame({"planovane": g.size(), "zrusene": g["Cancelled"].sum(), "kod_B": g["code_B"].sum()})
    days["zrusene_pct"] = days["zrusene"] / days["planovane"] * 100
    top = days.sort_values("zrusene", ascending=False).head(k)
    wcat = fw.drop_duplicates(["airport", "timestamp"]).groupby(["airport", "date"], observed=True)["weather_cat"]
    top["pocasie_hodiny"] = [", ".join(f"{CAT_LABELS[c]} {n}" for c, n in wcat.get_group(i).value_counts().items()
                                       if n > 0 and c != "Bez_javov") or "–" for i in top.index]
    return top


def plot_cancellations(tab: pd.DataFrame) -> plt.Figure:
    cols = C.AIRPORTS + ["spolu"]
    rate = tab["zrusene_pct"].unstack("airport").reindex(index=C.WEATHER_CATEGORIES, columns=cols)
    plan = tab["planovane"].unstack("airport").reindex(index=C.WEATHER_CATEGORIES, columns=cols)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    im = ax.imshow(rate.where(plan >= 100).to_numpy(dtype=float), cmap=SEQ, aspect="auto", vmin=0)
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            if plan.iat[i, j] < 100:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#f0efec", zorder=2))
                ax.text(j, i, f"n={plan.iat[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color=INK["muted"], zorder=3)
                continue
            v = rate.iat[i, j]
            rgba = im.cmap(im.norm(v))
            light = (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) >= 0.55
            ax.text(j, i, f"{fmt(v)} %\nn={plan.iat[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                    color=INK["primary"] if light else "white", zorder=3)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(C.WEATHER_CATEGORIES)), [CAT_LABELS[c] for c in C.WEATHER_CATEGORIES])
    ax.axvline(len(C.AIRPORTS) - 0.5, color=SURFACE, lw=3)
    ax.set_title("Zrušené z plánovaných odletov (%), n = plánované odlety (sivé: n < 100)", loc="left", fontsize=10,
                 color=INK["primary"])
    ax.tick_params(colors=INK["secondary"], length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    colorbar(fig, im, ax)

    s = tab.xs("spolu", level="airport").reindex(C.WEATHER_CATEGORIES)
    y = np.arange(len(s))
    ax2.barh(y, s["kod_B_z_zrusenych_pct"], color=[CAT_COLORS[c] for c in s.index], height=0.6)
    for yi, (v, n) in enumerate(zip(s["kod_B_z_zrusenych_pct"], s["zrusene"])):
        ax2.text(v + 1, yi, f"{fmt(v, 0)} % (z {n:.0f})", va="center", fontsize=8, color=INK["secondary"])
    style_axes(ax2, grid_axis="x")   # pred set_yticks: formátovač čiarky by prepísal názvy kategórií
    ax2.set_yticks(y, [CAT_LABELS[c] for c in s.index])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("podiel zrušení s kódom B – počasie (%)", color=INK["secondary"])
    ax2.set_title("Aké príčiny uviedli aerolinky (všetky letiská)", loc="left", fontsize=10, color=INK["primary"])
    fig.suptitle("Zrušené odlety podľa počasia v hodine plánovaného odletu, 2018 (vrátane hodín bez odletov)",
                 x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


def weatherdelay_summary(fw: pd.DataFrame) -> pd.DataFrame:
    """Lietané odlety: podiel s WeatherDelay > 0, priemerné WeatherDelay a NASDelay na let (NaN = 0, vyplnené iba pri
    ArrDelay ≥ 15) a podiel kategórie na letoch a na všetkých minútach WeatherDelay."""
    fl = fw[~fw["Cancelled"] & ~fw["Diverted"]].copy()
    for c in ["WeatherDelay", "NASDelay"]:
        fl[c] = fl[c].fillna(0)
    g = fl.groupby("weather_cat", observed=False)
    t = pd.DataFrame({"lety": g.size(),
                      "s_WeatherDelay_pct": g["WeatherDelay"].apply(lambda s: (s > 0).mean() * 100),
                      "WeatherDelay_na_let": g["WeatherDelay"].mean(),
                      "NASDelay_na_let": g["NASDelay"].mean(),
                      "DepDelay_priemer": g["DepDelay"].mean()})
    t["podiel_letov_pct"] = t["lety"] / t["lety"].sum() * 100
    t["podiel_minut_WeatherDelay_pct"] = g["WeatherDelay"].sum() / fl["WeatherDelay"].sum() * 100
    return t


def plot_weatherdelay(t: pd.DataFrame) -> plt.Figure:
    t = t.reindex(C.WEATHER_CATEGORIES)
    labels = [CAT_LABELS[c] for c in t.index]
    y = np.arange(len(t))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    colors = [CAT_COLORS[c] for c in t.index]
    ax1.barh(y, t["s_WeatherDelay_pct"], color=colors, height=0.6)
    for yi, v in enumerate(t["s_WeatherDelay_pct"]):
        ax1.text(v, yi, f" {fmt(v)} %", va="center", fontsize=8, color=INK["secondary"])
    ax1.set_title("Lety s WeatherDelay > 0 (%)", loc="left", fontsize=10, color=INK["primary"])
    h = 0.36
    ax2.barh(y - h / 2, t["WeatherDelay_na_let"], height=h, color="#2a78d6", label="WeatherDelay")
    ax2.barh(y + h / 2, t["NASDelay_na_let"], height=h, color="#898781", label="NASDelay")
    ax2.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK["secondary"])
    ax2.set_title("Priemerné minúty na lietaný let", loc="left", fontsize=10, color=INK["primary"])
    ax3.barh(y - h / 2, t["podiel_letov_pct"], height=h, color="#c3c2b7", label="podiel letov")
    ax3.barh(y + h / 2, t["podiel_minut_WeatherDelay_pct"], height=h, color="#2a78d6", label="podiel minút WeatherDelay")
    for yi, v in enumerate(t["podiel_minut_WeatherDelay_pct"]):
        ax3.text(v, yi + h / 2, f" {fmt(v, 0)} %", va="center", fontsize=8, color=INK["secondary"])
    ax3.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK["secondary"])
    ax3.set_title("Kde sú minúty WeatherDelay (%)", loc="left", fontsize=10, color=INK["primary"])
    for ax in (ax1, ax2, ax3):
        style_axes(ax, grid_axis="x")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    fig.suptitle("WeatherDelay (príčina uvedená aerolinkou, iba pri prílete s meškaním ≥ 15 min) podľa našej kategórie "
                 "počasia v hodine odletu", x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig
