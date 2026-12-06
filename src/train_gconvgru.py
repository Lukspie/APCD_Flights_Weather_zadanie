"""Tréning, ladenie a test GConvGRU (osoba B).

    python src/train_gconvgru.py --data data/dummy        # skúška na dummy dátach -> data/dummy/results_gconvgru/
    python src/train_gconvgru.py                          # ladenie (max 20 konfigurácií) + jeden test -> results/
    python src/train_gconvgru.py --no-weather             # ablácia bez meteorologických príznakov (pravidlo 12)
    python src/train_gconvgru.py --no-weights             # ablácia s edge_weight = 1 (pravidlo 12)

Pravidlá: okno 12 h -> y v t+1 (5), cieľová hodina leží v danej časti, okno smie siahať do predchádzajúcej (6),
graf z meta.json (8), maskovaný L1, Adam, early stopping na val MAE s maskou, patience 10, max 20 konfigurácií,
výber iba podľa val (11), predikcie vo formáte pravidla 10 pre všetky cieľové hodiny testu.
Ablácie používajú hyperparametre hlavného modelu (results/gconvgru_best_config.json), bez nového ladenia.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from gconvgru import GConvGRU, count_params, masked_l1  # noqa: E402

GRID = {  # prompt B, bod 4 (72 kombinácií)
    "hidden": [32, 64, 128],
    "K": [1, 2, 3],
    "layers": [1, 2],
    "lr": [1e-3, 5e-4],
    "dropout": [0.0, 0.2],
}
BATCH_SIZE = 64     # rovnako ako ConvLSTM (C), aby sa modely líšili iba architektúrou
MAX_EPOCHS = 100
EVAL_BATCH = 512


# --- dáta ----------------------------------------------------------------------------------------------
class Data:
    def __init__(self, data_dir: Path, no_weather: bool = False, no_weights: bool = False):
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["airports"] == C.AIRPORTS, "poradie letísk nesedí s config.AIRPORTS (pravidlo 1)"
        assert meta["features"] == C.FEATURES, "poradie príznakov nesedí s config.FEATURES (pravidlo 4)"
        self.data_version = meta.get("data_version", "?")

        # graf z meta.json (pravidlo 8); ablácia --no-weights: všetky váhy 1
        self.edge_index = torch.tensor(meta["edge_index"], dtype=torch.long)
        ew = torch.tensor(meta["edge_weight"], dtype=torch.float32)
        self.edge_weight = torch.ones_like(ew) if no_weights else ew
        self.use_edge_weight = not no_weights

        X = np.load(data_dir / "X.npy").astype(np.float32)          # [T, 6, F], už z-score
        y = np.load(data_dir / "y.npy").astype(np.float32)          # [T, 6], minúty
        mask = np.load(data_dir / "y_mask.npy").astype(np.float32)  # [T, 6]
        self.timestamps = pd.read_csv(data_dir / "timestamps.csv")["timestamp"].to_numpy()
        split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
        self.split = {k: tuple(split[k]) for k in ("train", "val", "test")}

        self.features = list(C.FEATURES)
        if no_weather:
            keep = [i for i, f in enumerate(C.FEATURES) if f not in C.WEATHER_FEATURES]
            X = X[:, :, keep]
            self.features = [C.FEATURES[i] for i in keep]

        # normalizácia cieľa iba z train časti a iba z hodín s y_mask = 1 (prompt B, bod 1)
        a, b = self.split["train"]
        vals = y[a:b][mask[a:b] == 1]
        self.y_mean, self.y_std = float(vals.mean()), float(vals.std())

        self.X = torch.from_numpy(X)                    # [T, 6, F]
        self.y = torch.from_numpy(y)
        self.y_norm = (self.y - self.y_mean) / self.y_std
        self.mask = torch.from_numpy(mask)
        self.n_features = self.X.shape[2]

    def targets(self, part: str) -> torch.Tensor:
        """Indexy cieľových hodín s = t+1 v danej časti; okno X[s-12 .. s-1] smie siahať do predchádzajúcej časti."""
        a, b = self.split[part]
        idx = torch.arange(max(a, C.WINDOW), b)
        assert idx.min() >= a and idx.max() < b and idx.min() - C.WINDOW >= 0
        return idx

    def windows(self, idx: torch.Tensor) -> torch.Tensor:
        """[n] cieľových indexov -> [n, 12, 6, F] (časy s-12 .. s-1, teda t-11 .. t)."""
        offs = torch.arange(-C.WINDOW, 0)
        return self.X[idx[:, None] + offs]

    def build_model(self, cfg: dict) -> GConvGRU:
        return GConvGRU(self.n_features, cfg["hidden"], cfg["K"], cfg["layers"], cfg["dropout"],
                        self.edge_index, self.edge_weight)


# --- tréning -------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model: GConvGRU, d: Data, idx: torch.Tensor) -> torch.Tensor:
    """Predikcie v minútach [n, 6]."""
    model.eval()
    out = [model(d.windows(idx[i:i + EVAL_BATCH])) for i in range(0, len(idx), EVAL_BATCH)]
    return torch.cat(out) * d.y_std + d.y_mean


def masked_mae_minutes(model: GConvGRU, d: Data, idx: torch.Tensor) -> float:
    return float(masked_l1(predict(model, d, idx), d.y[idx], d.mask[idx]))


def train_one(cfg: dict, d: Data, max_epochs: int, log_prefix: str = "") -> dict:
    torch.manual_seed(C.SEED)
    model = d.build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(C.SEED)
    tr, va = d.targets("train"), d.targets("val")

    best = {"val_mae": float("inf"), "epoch": 0, "state": None}
    history, bad = [], 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        tot, n = 0.0, 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            bi = perm[i:i + BATCH_SIZE]
            m = d.mask[bi]
            if m.sum() == 0:
                continue
            opt.zero_grad()
            loss = masked_l1(model(d.windows(bi)), d.y_norm[bi], m)
            loss.backward()
            opt.step()
            tot += loss.item() * float(m.sum())
            n += float(m.sum())
        train_mae = tot / n * d.y_std          # normalizovaný L1 -> minúty (dropout zapnutý)
        val_mae = masked_mae_minutes(model, d, va)
        history.append({"epoch": epoch, "train_mae_min": train_mae, "val_mae_min": val_mae})
        if val_mae < best["val_mae"]:
            best = {"val_mae": val_mae, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    model.load_state_dict(best["state"])
    print(f"{log_prefix}best val MAE {best['val_mae']:.3f} min (epocha {best['epoch']}, spolu {epoch}), "
          f"{time.time() - t0:.0f} s", flush=True)
    return {"model": model, "best_val_mae": best["val_mae"], "best_epoch": best["epoch"],
            "epochs_trained": epoch, "history": history, "seconds": time.time() - t0}


def sample_configs(n: int) -> list[dict]:
    """n konfigurácií z mriežky GRID (72 kombinácií) náhodne bez opakovania, seed 42."""
    keys = list(GRID)
    all_cfgs = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    return random.Random(C.SEED).sample(all_cfgs, min(n, len(all_cfgs)))


# --- výstupy -------------------------------------------------------------------------------------------
def write_predictions(model: GConvGRU, d: Data, path: Path, name: str) -> pd.DataFrame:
    """Pravidlo 10: všetky cieľové hodiny testu (aj y_mask = 0), y_true a y_pred v minútach."""
    idx = d.targets("test")
    a, b = d.split["test"]
    assert idx[0] == a and idx[-1] == b - 1, "test musí pokryť všetky cieľové hodiny"
    pred = predict(model, d, idx).numpy()
    n = len(idx)
    df = pd.DataFrame({
        "timestamp": np.repeat(d.timestamps[idx.numpy()], C.N_NODES),
        "airport": np.tile(C.AIRPORTS, n),
        "y_true": d.y[idx].numpy().reshape(-1),
        "y_pred": pred.reshape(-1),
        "model": name,
    })[C.PRED_COLUMNS]
    df.to_csv(path, index=False)
    return df


def plot_curves(hist: pd.DataFrame, tuning: pd.DataFrame, best_id: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    h = hist[hist["config_id"] == best_id]
    ax.plot(h["epoch"], h["train_mae_min"], label="train (s dropoutom)")
    ax.plot(h["epoch"], h["val_mae_min"], label="val")
    be = int(tuning.loc[tuning["config_id"] == best_id, "best_epoch"].iloc[0])
    ax.axvline(be, color="grey", ls="--", lw=1, label=f"najlepšia epocha {be}")
    ax.set(xlabel="epocha", ylabel="MAE [min], y_mask = 1", title=f"GConvGRU – najlepšia konfigurácia #{best_id}")
    ax.legend()
    ax = axes[1]
    for cid, g in hist.groupby("config_id"):
        ax.plot(g["epoch"], g["val_mae_min"], lw=2 if cid == best_id else 0.8,
                color="C3" if cid == best_id else "0.6", zorder=3 if cid == best_id else 1)
    ax.set(xlabel="epocha", ylabel="val MAE [min]", title=f"Ladenie: {len(tuning)} konfigurácií (červená = najlepšia)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_ablation(kind: str, d: Data, out: Path, max_epochs: int) -> None:
    name = f"gconvgru_{kind}"
    best_cfg = json.loads(C.best_config_path("gconvgru", out).read_text(encoding="utf-8"))
    cfg = {k: best_cfg[k] for k in GRID}
    what = f"bez počasia ({', '.join(C.WEATHER_FEATURES)})" if kind == "noweather" else "edge_weight = 1"
    print(f"ablácia {what}, konfigurácia hlavného modelu: {cfg}")
    res = train_one(cfg, d, max_epochs, f"  {kind}: ")
    pd.DataFrame(res["history"]).to_csv(out / f"{name}_history.csv", index=False)
    write_predictions(res["model"], d, out / f"pred_{name}_h1.csv", name)
    summary = {**cfg, "edge_weight": d.use_edge_weight, "trainable_params": count_params(res["model"]),
               "best_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"],
               "epochs_trained": res["epochs_trained"], "features": d.features,
               "data_version": d.data_version, "seed": C.SEED}
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"hotovo: pred_{name}_h1.csv, val MAE {res['best_val_mae']:.3f} min (hlavný model {best_cfg['best_val_mae']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(C.DATA_PROCESSED))
    ap.add_argument("--results", default=None, help="predvolene results/ pre data/processed, inak <data>/results_gconvgru")
    ap.add_argument("--max-configs", type=int, default=C.MAX_TUNING_CONFIGS)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-weather", action="store_true", help="ablácia: bez config.WEATHER_FEATURES")
    g.add_argument("--no-weights", action="store_true", help="ablácia: edge_weight = 1")
    args = ap.parse_args()

    data_dir = Path(args.data).resolve()
    real = data_dir == C.DATA_PROCESSED.resolve()
    out = Path(args.results) if args.results else (C.RESULTS if real else data_dir / "results_gconvgru")
    out.mkdir(parents=True, exist_ok=True)
    assert args.max_configs <= C.MAX_TUNING_CONFIGS, "najviac 20 konfigurácií (pravidlo 11)"

    d = Data(data_dir, no_weather=args.no_weather, no_weights=args.no_weights)
    tr, va, te = d.targets("train"), d.targets("val"), d.targets("test")
    print(f"dáta {data_dir.name} ({d.data_version}), F = {d.n_features}, okná train/val/test = "
          f"{len(tr)}/{len(va)}/{len(te)}, y z train (y_mask=1): mean {d.y_mean:.2f}, std {d.y_std:.2f} min, "
          f"torch {torch.__version__}, {torch.get_num_threads()} vlákien")
    # kontrola úniku: cieľové hodiny častí sa neprekrývajú, okno končí pred cieľom
    assert tr.max() < va.min() and va.max() < te.min()
    try:
        shown = out.resolve().relative_to(C.ROOT).as_posix()
    except ValueError:
        shown = out.name
    print(f"výstupy -> {shown}")   # bez absolútnej cesty (logy idú do gitu)

    if args.no_weather or args.no_weights:
        run_ablation("noweather" if args.no_weather else "noweights", d, out, args.max_epochs)
        return

    # --- ladenie iba podľa val ---
    cfgs = sample_configs(args.max_configs)
    rows, hists, best = [], [], None
    for cid, cfg in enumerate(cfgs, 1):
        res = train_one(cfg, d, args.max_epochs, f"[{cid:2}/{len(cfgs)}] {cfg} -> ")
        rows.append({"config_id": cid, **cfg, "trainable_params": count_params(res["model"]),
                     "best_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"],
                     "epochs_trained": res["epochs_trained"], "seconds": round(res["seconds"], 1)})
        hists += [{"config_id": cid, **h} for h in res["history"]]
        pd.DataFrame(rows).to_csv(out / "gconvgru_tuning.csv", index=False)   # priebežne
        if best is None or res["best_val_mae"] < best[1]["best_val_mae"]:
            best = (cid, res, cfg)
    tuning = pd.DataFrame(rows)
    hist = pd.DataFrame(hists)
    tuning.to_csv(out / "gconvgru_tuning.csv", index=False)
    hist.to_csv(out / "gconvgru_history.csv", index=False)
    best_id, res, cfg = best
    print(f"\nnajlepšia konfigurácia #{best_id}: {cfg}, val MAE {res['best_val_mae']:.3f} min")

    torch.save(res["model"].state_dict(), out / "gconvgru_best.pt")   # *.pt je v .gitignore
    plot_curves(hist, tuning, best_id, out / "gconvgru_training_curves.png")

    # --- test raz ---
    df = write_predictions(res["model"], d, C.pred_path("gconvgru") if real else out / "pred_gconvgru_h1.csv",
                           "gconvgru")
    best_config = {
        "model": "gconvgru", "trainable_params": count_params(res["model"]), "cell": "GRU", "spatial_op": "ChebConv",
        "hidden": cfg["hidden"], "layers": cfg["layers"], "K": cfg["K"], "edge_weight": d.use_edge_weight,
        "dropout": float(cfg["dropout"]), "lr": float(cfg["lr"]), "batch_size": BATCH_SIZE,
        "epochs_trained": res["epochs_trained"], "best_val_mae": round(res["best_val_mae"], 4),
        "n_configs_tried": len(cfgs), "data_version": d.data_version, "seed": C.SEED,
    }
    assert list(best_config) == list(C.BEST_CONFIG_SCHEMA["gconvgru"])
    C.best_config_path("gconvgru", out).write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    print(f"predikcie: {len(df)} riadkov ({len(te)} hodín x 6), best_config: {best_config}")


if __name__ == "__main__":
    main()
