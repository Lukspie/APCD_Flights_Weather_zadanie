"""Porovnanie modelov na teste (notebook 03): metriky, bootstrap intervaly, hypotézy H1–H3, tabuľka architektúr.

Notebook notebooks/03_model_comparison.ipynb iba volá tieto funkcie. Vstup: results/pred_*_h1.csv (formát z pravidla 10),
maska a kategórie počasia z data/processed/. Primárne metriky iba pre y_mask = 1 (pravidlo 9).
Hypotézy H1–H3 sú zapísané v zápisníku pred výsledkami (*Hypotézy o modeloch stanovené pred výsledkami*).

Intervaly: blokový bootstrap po dňoch (UTC) – hodiny toho istého dňa sú autokorelované, bootstrap po hodinách by dal
príliš úzke intervaly.

Spoločné hodiny: hlavné tabuľky, grafy, H1 a Wilcoxon sa počítajú na hodinách spoločných pre gconvgru, convlstm,
persistence a hourmean (main_frame). Ablácie (pravidlo 12) sa porovnávajú oddelene, každá iba so svojím hlavným
modelom na ich spoločných hodinách (ablation_frames, ablation_vs_main) – neúplná ablácia hlavné porovnanie nezúži.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import config as C
import evaluate as E
from weather_analysis import CAT_LABELS, DIV, INK, MIN_N, SURFACE, colorbar, fmt, style_axes

EAST, WEST = ["PHL", "LGA", "BOS"], ["ORD", "DTW", "CLE"]   # H1: koridor PHL–LGA–BOS vs západ
BASELINES = ["persistence", "hourmean"]
# modely v pevnom poradí slotov referenčnej palety; baselines sivé (referencia, nie kategória)
MODEL_STYLE = {"gconvgru": ("GConvGRU", "#2a78d6"), "convlstm": ("ConvLSTM", "#eb6834"),
               "persistence": ("Persistence", "#52514e"), "hourmean": ("Hourmean", "#c3c2b7")}
MAIN_MODELS = ["gconvgru", "convlstm"]   # H1 a tabuľka architektúr iba pre tieto (pravidlo 12)
# ablácie (pravidlo 12): rovnaká farba ako hlavný model, svetlejšia a šrafovaná, poradie hneď za hlavným modelom
ABLATIONS = {"gconvgru_noweather": ("GConvGRU bez počasia", "gconvgru", "//"),
             "gconvgru_noweights": ("GConvGRU bez váh hrán", "gconvgru", "xx"),
             "convlstm_noweather": ("ConvLSTM bez počasia", "convlstm", "//")}
EXTRA_COLORS = ["#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]   # iné, nedohodnuté modely
N_BOOT = 2000


def model_order(models) -> list[str]:
    """Hlavné modely, za každým jeho ablácie, potom baselines, nakoniec ostatné."""
    models = list(dict.fromkeys(models))
    order = []
    for m in MAIN_MODELS:
        order += [m] if m in models else []
        order += [a for a, (_, parent, _) in ABLATIONS.items() if parent == m and a in models]
    order += [m for m in BASELINES if m in models]
    return order + sorted(m for m in models if m not in order)


def _tint(hex_color: str, amount: float = 0.6) -> str:
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)])
    return "#" + "".join(f"{int(round(c + (255 - c) * amount)):02x}" for c in rgb)


def style(model: str, order: list[str]) -> tuple[str, str, str | None]:
    """(popis, farba výplne, šrafovanie) pre model."""
    if model in MODEL_STYLE:
        return (*MODEL_STYLE[model], None)
    if model in ABLATIONS:
        label, parent, hatch = ABLATIONS[model]
        return label, _tint(MODEL_STYLE[parent][1]), hatch
    extra = [m for m in order if m not in MODEL_STYLE and m not in ABLATIONS]
    return model, EXTRA_COLORS[extra.index(model) % len(EXTRA_COLORS)], None


# --- dáta ----------------------------------------------------------------------------------------------

def load_predictions(data: Path = C.DATA_PROCESSED, results: Path = C.RESULTS, horizon: int = 1) -> pd.DataFrame:
    """Všetky pred_*_h{horizon}.csv + kategória počasia + y_mask, bez orezania na spoločné hodiny.
    Spoločné hodiny určuje až main_frame() (hlavné modely + baselines) a ablation_frames() (ablácia + jej model)."""
    files = sorted(results.glob(f"pred_*_h{horizon}.csv"))
    if not files:
        raise FileNotFoundError(f"žiadne {results}/pred_*_h{horizon}.csv – spusti python src/evaluate.py --baselines")
    preds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = set(C.PRED_COLUMNS) - set(preds.columns)
    if missing:
        raise ValueError(f"predikcie nemajú stĺpce {missing} (pravidlo 10)")
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    labels = pd.read_csv(data / "weather_labels.csv")
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], utc=True)
    df = preds.merge(labels, on=["timestamp", "airport"], how="left").merge(E.load_mask(data),
                                                                             on=["timestamp", "airport"], how="left")
    if df["y_mask"].isna().any() or df["weather_cat"].isna().any():
        raise ValueError("niektoré predikcie nemajú y_mask alebo kategóriu – timestamp mimo data/processed?")
    df["err"] = df["y_pred"] - df["y_true"]
    df["abs_err"] = df["err"].abs()
    df["date"] = df["timestamp"].dt.date
    df["region"] = np.where(df["airport"].isin(EAST), "východ", "západ")
    df["weather_cat"] = pd.Categorical(df["weather_cat"], categories=C.WEATHER_CATEGORIES, ordered=True)
    df["airport"] = pd.Categorical(df["airport"], categories=C.AIRPORTS, ordered=True)
    return df


def _common(df: pd.DataFrame, models: list[str], what: str) -> pd.DataFrame:
    """Iba dané modely a iba (timestamp, airport), ktoré majú všetky z nich; pri orezaní vypíše POZOR."""
    d = df[df["model"].isin(models)]
    common = d.groupby(["timestamp", "airport"])["model"].transform("nunique") == len(models)
    if not common.all():
        short = d[~common].groupby("model").size()
        print(f"POZOR ({what}): {int((~common).sum())} riadkov nemajú všetky modely {models}, vynechávam ich: "
              f"{short.to_dict()}")
    return d[common].copy()


def main_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Hlavné porovnanie: GConvGRU, ConvLSTM, persistence, hourmean (tie, ktoré existujú) na ich spoločných hodinách.
    Ablácie a iné modely sem nepatria, aby neúplná ablácia nezúžila porovnanie hlavných modelov."""
    present = set(df["model"])
    models = [m for m in MAIN_MODELS + BASELINES if m in present]
    other = sorted(present - set(models) - set(ABLATIONS))
    if other:
        print(f"INFO: modely mimo dohody {other} nie sú v hlavnom porovnaní (pravidlá 10 a 12).")
    return _common(df, models, "hlavné porovnanie")


def ablation_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Každá ablácia spolu so svojím hlavným modelom, iba na ich spoločných hodinách."""
    present = set(df["model"])
    out = {}
    for abl, (_, parent, _) in ABLATIONS.items():
        if abl not in present:
            continue
        if parent not in present:
            print(f"POZOR: ablácia {abl} bez hlavného modelu {parent} – nedá sa porovnať.")
            continue
        out[abl] = _common(df, [abl, parent], f"{abl} vs {parent}")
    return out


def overall(df: pd.DataFrame) -> pd.DataFrame:
    """n, MAE, RMSE, ME pre každý model: primárne (y_mask = 1) a doplnkovo všetky hodiny."""
    out = {}
    for name, d in [("primárne (y_mask = 1)", df[df["y_mask"] == 1]), ("všetky hodiny", df)]:
        t = d.groupby("model").apply(E.metrics, include_groups=False)
        out[name] = t.reindex(model_order(t.index))
    return pd.concat(out, axis=1)


def by_airport_me(df: pd.DataFrame) -> pd.DataFrame:
    """ME (y_pred − y_true) podľa letiska, primárne – H3."""
    d = df[df["y_mask"] == 1]
    t = d.groupby(["model", "airport"], observed=True)["err"].mean().unstack("airport")
    return t.reindex(model_order(t.index))


# --- bootstrap -----------------------------------------------------------------------------------------

def _boot_weights(n_days: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    return np.stack([np.bincount(r, minlength=n_days) for r in idx]).astype(float)


def block_bootstrap(df: pd.DataFrame, by: list[str], value: str = "abs_err", n_boot: int = N_BOOT,
                    seed: int = C.SEED) -> pd.DataFrame:
    """Priemer `value` pre skupiny by + model s 95 % intervalom z bootstrapu po dňoch."""
    keys = by + ["model"]
    s = df.pivot_table(index="date", columns=keys, values=value, aggfunc="sum", fill_value=0, observed=True)
    n = df.pivot_table(index="date", columns=keys, values=value, aggfunc="count", fill_value=0, observed=True)
    w = _boot_weights(len(s), n_boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ s.to_numpy()) / (w @ n.to_numpy())
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"n": n.sum().to_numpy(), "mean": s.sum().to_numpy() / n.sum().to_numpy(),
                         "ci_low": lo, "ci_high": hi}, index=s.columns)


def mae_by_weather(df: pd.DataFrame) -> pd.DataFrame:
    return block_bootstrap(df[df["y_mask"] == 1], ["weather_cat"])


def plot_mae_by_weather(tab: pd.DataFrame) -> plt.Figure:
    models = model_order(tab.index.get_level_values("model"))
    cats = [c for c in C.WEATHER_CATEGORIES if c in tab.index.get_level_values("weather_cat")]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for k, m in enumerate(models):
        label, color, hatch = style(m, models)
        sub = tab.xs(m, level="model").reindex(cats)
        x = np.arange(len(cats)) + (k - (len(models) - 1) / 2) * width
        parent = ABLATIONS.get(m, (None, None))[1]
        ax.bar(x, sub["mean"], width=width * 0.92, color=color, label=label, hatch=hatch, linewidth=1,
               edgecolor=MODEL_STYLE[parent][1] if parent else "white")
        ax.errorbar(x, sub["mean"], yerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
                    fmt="none", ecolor=INK["primary"], elinewidth=1, capsize=2)
    n = tab.xs(models[0], level="model").reindex(cats)["n"]
    if "Ine" in cats:   # iba informatívne: sivé pozadie; os y podľa ostatných kategórií (Ine má široký interval)
        i = cats.index("Ine")
        ax.axvspan(i - 0.5, i + 0.5, color="#f0efec", zorder=0)
        main = tab[tab.index.get_level_values("weather_cat") != "Ine"]
        ax.set_ylim(0, main["ci_high"].max() * 1.15)
    ax.set_ylabel("MAE (min)", color=INK["secondary"])
    ax.set_title("MAE podľa počasia na teste, iba hodiny s odletmi (y_mask = 1); 95 % interval z bootstrapu po dňoch",
                 loc="left", fontsize=10, color=INK["primary"])
    style_axes(ax)
    ax.set_xticks(range(len(cats)), [f"{CAT_LABELS[c]}\nn={v:.0f}" for c, v in zip(cats, n)])
    ax.legend(frameon=False, ncol=len(models), fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              labelcolor=INK["secondary"])
    return fig


# --- zlepšenie oproti persistence (H2) -----------------------------------------------------------------

def improvement_vs_persistence(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """(MAE_persistence − MAE_model) / MAE_persistence × 100 podľa skupiny `by` (primárne); > 0 = model je lepší."""
    d = df[df["y_mask"] == 1]
    mae = d.groupby([by, "model"], observed=True)["abs_err"].mean().unstack("model")
    if "persistence" not in mae:
        raise ValueError("chýba pred_persistence – spusti python src/evaluate.py --baselines")
    imp = (mae.rsub(mae["persistence"], axis=0)).div(mae["persistence"], axis=0) * 100
    imp = imp.drop(columns="persistence").T
    return imp.reindex(model_order(imp.index))


def plot_improvement(imp_weather: pd.DataFrame, imp_airport: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.9 + 0.55 * len(imp_weather)),
                             gridspec_kw={"width_ratios": [imp_weather.shape[1], imp_airport.shape[1]]})
    lim = np.nanmax(np.abs(np.r_[imp_weather.to_numpy().ravel(), imp_airport.to_numpy().ravel()]))
    lim = max(lim, 1.0)
    for ax, t, title in [(axes[0], imp_weather, "podľa počasia"), (axes[1], imp_airport, "podľa letiska")]:
        im = ax.imshow(t.to_numpy(dtype=float), cmap=DIV.reversed(), norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iat[i, j]
                if np.isnan(v):
                    continue
                rgba = im.cmap(im.norm(v))
                light = (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) >= 0.55
                ax.text(j, i, f"{fmt(v, 1, sign=True)} %", ha="center", va="center", fontsize=8,
                        color=INK["primary"] if light else "white")
        cols = [CAT_LABELS.get(c, c) for c in t.columns]
        ax.set_xticks(range(t.shape[1]), cols)
        ax.set_yticks(range(t.shape[0]), [style(m, list(t.index))[0] for m in t.index])
        ax.set_title(title, loc="left", fontsize=10, color=INK["primary"])
        ax.tick_params(colors=INK["secondary"], length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    colorbar(fig, im, axes[1])
    fig.suptitle("Zlepšenie MAE oproti persistence (%), test, y_mask = 1; modrá = lepší než persistence, červená = horší",
                 x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


# --- H1: ConvLSTM − GConvGRU na východe a západe --------------------------------------------------------

def h1_test(df: pd.DataFrame, a: str = "convlstm", b: str = "gconvgru", n_boot: int = N_BOOT,
            seed: int = C.SEED) -> pd.DataFrame | None:
    """Párový rozdiel absolútnych chýb d = |e_a| − |e_b| (primárne). d > 0 = GConvGRU je lepší.
    Priemer d pre východ (PHL, LGA, BOS), západ (ORD, DTW, CLE) a rozdiel východ − západ, bootstrap po dňoch."""
    d = df[(df["y_mask"] == 1) & df["model"].isin([a, b])]
    if d["model"].nunique() < 2:
        return None
    w = d.pivot_table(index=["timestamp", "airport", "date", "region"], columns="model", values="abs_err",
                      observed=True).dropna().reset_index()
    w["d"] = w[a] - w[b]
    s = w.pivot_table(index="date", columns="region", values="d", aggfunc="sum", fill_value=0)
    n = w.pivot_table(index="date", columns="region", values="d", aggfunc="count", fill_value=0)
    wb = _boot_weights(len(s), n_boot, seed)
    boot = (wb @ s.to_numpy()) / (wb @ n.to_numpy())
    point = s.sum().to_numpy() / n.sum().to_numpy()
    cols = list(s.columns)
    rows = []
    for k, r in enumerate(cols):
        lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
        rows.append({"oblasť": r, "n": int(n[r].sum()), "priemer_d": point[k], "ci_low": lo, "ci_high": hi})
    if {"východ", "západ"} <= set(cols):
        ie, iw = cols.index("východ"), cols.index("západ")
        diff = boot[:, ie] - boot[:, iw]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"oblasť": "východ − západ", "n": int(n.sum().sum()), "priemer_d": point[ie] - point[iw],
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index("oblasť")


def plot_h1(t: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 2.8))
    y = np.arange(len(t))
    colors = ["#2a78d6" if i != "východ − západ" else INK["primary"] for i in t.index]
    ax.errorbar(t["priemer_d"], y, xerr=[t["priemer_d"] - t["ci_low"], t["ci_high"] - t["priemer_d"]], fmt="none",
                ecolor=INK["secondary"], elinewidth=1.5, capsize=3)
    ax.scatter(t["priemer_d"], y, s=60, color=colors, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(0, color=INK["axis"], lw=1)
    for yi, (v, lo, hi) in enumerate(zip(t["priemer_d"], t["ci_low"], t["ci_high"])):
        ax.annotate(f"{fmt(v, 2, sign=True)} [{fmt(lo, 2)}; {fmt(hi, 2)}]", (hi, yi), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=8.5, color=INK["secondary"])
    style_axes(ax, grid_axis="x")
    ax.set_yticks(y, list(t.index))
    ax.invert_yaxis()
    ax.set_xlabel("priemer |chyba ConvLSTM| − |chyba GConvGRU| (min); > 0 = GConvGRU lepší", color=INK["secondary"])
    ax.set_title("H1: výhoda GConvGRU nad ConvLSTM na východe (PHL, LGA, BOS) a na západe (ORD, DTW, CLE), 95 % interval",
                 loc="left", fontsize=10, color=INK["primary"])
    ax.margins(x=0.35)
    return fig


# --- Wilcoxon a architektúry -----------------------------------------------------------------------------

def wilcoxon_main(df: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """Párový Wilcoxon na absolútnych chybách medzi modelmi hlavného porovnania, podľa počasia (y_mask = 1).
    Počíta sa priamo na main_frame(), nie zo súboru evaluate.py, aby ho neovplyvnili ablácie."""
    import itertools

    from scipy.stats import wilcoxon

    d = df[df["y_mask"] == 1]
    wide = d.pivot_table(index=["timestamp", "airport", "weather_cat"], columns="model", values="abs_err",
                         observed=True).reset_index()
    models = model_order(d["model"].unique())
    rows = []
    for cat in C.WEATHER_CATEGORIES:
        sub = wide[wide["weather_cat"] == cat]
        for a, b in itertools.combinations(models, 2):
            row = {"weather_cat": cat, "model_a": a, "model_b": b, "n": len(sub),
                   "MAE_a_minus_b": np.nan, "W": np.nan, "p_value": np.nan}
            if len(sub) >= min_n:
                stat, p = wilcoxon(sub[a], sub[b])
                row.update({"MAE_a_minus_b": sub[a].mean() - sub[b].mean(), "W": stat, "p_value": p})
            row["obe_baselines"] = a in BASELINES and b in BASELINES
            rows.append(row)
    return pd.DataFrame(rows)


# --- ablácie: každá iba so svojím hlavným modelom ---------------------------------------------------------

def ablation_vs_main(frames: dict[str, pd.DataFrame], n_boot: int = N_BOOT, seed: int = C.SEED) -> pd.DataFrame:
    """Rozdiel MAE ablácia − hlavný model (y_mask = 1) celkovo a podľa počasia, na ich spoločných hodinách,
    s 95 % intervalom z bootstrapu po dňoch (párovo). Rozdiel > 0 = ablácia je horšia, odstránená časť pomáha."""
    rows = []
    for abl, d in frames.items():
        parent = ABLATIONS[abl][1]
        d = d[d["y_mask"] == 1]
        w = d.pivot_table(index=["timestamp", "airport", "date", "weather_cat"], columns="model", values="abs_err",
                          observed=True).dropna().reset_index()
        w["d"] = w[abl] - w[parent]
        w["skupina"] = w["weather_cat"].astype(str)
        both = pd.concat([w, w.assign(skupina="spolu")])
        s = both.pivot_table(index="date", columns="skupina", values="d", aggfunc="sum", fill_value=0)
        n = both.pivot_table(index="date", columns="skupina", values="d", aggfunc="count", fill_value=0)
        wb = _boot_weights(len(s), n_boot, seed)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = (wb @ s.to_numpy()) / (wb @ n.to_numpy())
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        mae = both.groupby("skupina")[[parent, abl]].mean()
        for k, g in enumerate(s.columns):
            rows.append({"ablacia": abl, "hlavny_model": parent, "skupina": g, "n": int(n[g].sum()),
                         "MAE_hlavny": mae.loc[g, parent], "MAE_ablacia": mae.loc[g, abl],
                         "rozdiel": s[g].sum() / n[g].sum(), "ci_low": lo[k], "ci_high": hi[k]})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    t["skupina"] = pd.Categorical(t["skupina"], categories=["spolu"] + C.WEATHER_CATEGORIES, ordered=True)
    t["ablacia"] = pd.Categorical(t["ablacia"], categories=list(ABLATIONS), ordered=True)
    return t.sort_values(["ablacia", "skupina"]).set_index(["ablacia", "skupina"])


def plot_ablations(t: pd.DataFrame) -> plt.Figure:
    present = set(t.index.get_level_values("ablacia"))
    abls = [a for a in ABLATIONS if a in present]   # poradie: ablácie GConvGRU, potom ConvLSTM
    groups = ["spolu"] + C.WEATHER_CATEGORIES
    fig, axes = plt.subplots(1, len(abls), figsize=(4.6 * len(abls), 3.6), sharey=True, squeeze=False)
    for ax, abl in zip(axes[0], abls):
        sub = t.xs(abl, level="ablacia").reindex(groups).dropna(subset=["rozdiel"])
        y = np.array([groups.index(g) for g in sub.index])
        parent_color = MODEL_STYLE[ABLATIONS[abl][1]][1]
        colors = [INK["muted"] if g == "Ine" else parent_color for g in sub.index]
        ax.errorbar(sub["rozdiel"], y, xerr=[sub["rozdiel"] - sub["ci_low"], sub["ci_high"] - sub["rozdiel"]],
                    fmt="none", ecolor=INK["secondary"], elinewidth=1.2, capsize=2)
        ax.scatter(sub["rozdiel"], y, s=45, color=colors, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        ax.axvline(0, color=INK["axis"], lw=1)
        style_axes(ax, grid_axis="x")
        ax.set_yticks(range(len(groups)), ["Spolu" if g == "spolu" else CAT_LABELS[g] for g in groups])
        ax.set_title(f"{ABLATIONS[abl][0]}\n(n = {int(sub.loc['spolu', 'n']) if 'spolu' in sub.index else 0})",
                     loc="left", fontsize=10, color=INK["primary"])
        ax.set_xlabel("MAE ablácia − hlavný model (min)", color=INK["secondary"])
    axes[0, 0].invert_yaxis()
    fig.suptitle("Ablácie oproti svojmu hlavnému modelu, test, y_mask = 1; > 0 = bez danej časti je model horší; "
                 "95 % interval z bootstrapu po dňoch; Iné iba informatívne", x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout()
    return fig


CONFIG_LABELS = {"trainable_params": "trénovateľné parametre", "cell": "bunka", "spatial_op": "priestorová operácia",
                 "hidden": "hidden", "layers": "vrstvy", "K": "K (ChebConv)", "edge_weight": "váhy hrán",
                 "kernel_width": "šírka kernelu (Conv2d)", "dropout": "dropout", "lr": "lr", "batch_size": "batch",
                 "epochs_trained": "trénované epochy", "best_val_mae": "najlepšia val MAE (min)",
                 "n_configs_tried": "skúšané konfigurácie", "data_version": "verzia dát", "seed": "seed"}


def _fmt_config_value(v) -> str:
    if isinstance(v, bool):
        return "áno" if v else "nie"
    if isinstance(v, int):
        return f"{v:,}".replace(",", " ")
    if isinstance(v, float):
        return f"{v:g}".replace(".", ",")
    return str(v)


def architecture_table(results: Path = C.RESULTS) -> pd.DataFrame:
    """Tabuľka architektúr z results/<model>_best_config.json podľa config.BEST_CONFIG_SCHEMA (B a C).
    Riadky = kľúče schémy, stĺpce = modely. „čaká na B/C“ = súbor ešte nie je, „chýba“ = chýba kľúč,
    „–“ = kľúč sa modelu netýka (K a váhy hrán iba GConvGRU, šírka kernelu iba ConvLSTM)."""
    in_schema = {k for s in C.BEST_CONFIG_SCHEMA.values() for k in s if k != "model"}
    keys = [k for k in CONFIG_LABELS if k in in_schema] + sorted(in_schema - set(CONFIG_LABELS))
    cols = {}
    for model, who in [("gconvgru", "B"), ("convlstm", "C")]:
        schema, path = C.BEST_CONFIG_SCHEMA[model], C.best_config_path(model, results)
        cfg, note = None, f"čaká na {who}"
        if path.exists():
            try:
                cfg = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                note = "neplatný JSON"
        col = {}
        for k in keys:
            if k not in schema:
                col[k] = "–"
            elif cfg is None:
                col[k] = note
            elif k not in cfg:
                col[k] = "chýba"
            else:
                col[k] = _fmt_config_value(cfg[k])
        cols[MODEL_STYLE[model][0]] = col
    t = pd.DataFrame(cols)
    t.index = [CONFIG_LABELS.get(k, k) for k in t.index]
    return t
