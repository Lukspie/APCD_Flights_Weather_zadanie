"""Predregistrovaná ablácia gconvgru_k3 (osoba A; zápisník *Ablácia gconvgru_k3 stanovená pred výsledkom*).

Kód B (src/gconvgru.py, src/train_gconvgru.py) sa nemení – tento skript iba importuje jeho dáta, model a tréning
a nastaví najlepšiu konfiguráciu z ladenia B (#12) s vynúteným K. Tréning na CPU, seed 42 (ako u B).

Použitie:
    python src/ablation_gconvgru_k3.py --check   # kontrola zopakovateľnosti: #12 s K = 1, do results/ nič neukladá
    python src/ablation_gconvgru_k3.py           # ablácia: #12 s K = 3 -> results/pred_gconvgru_k3_h1.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import train_gconvgru as T  # noqa: E402

CFG_12 = {"hidden": 32, "K": 1, "layers": 2, "lr": 1e-3, "dropout": 0.2}   # najlepšia konfigurácia B (#12)
TOLERANCE = 0.05   # min, kontrola zopakovateľnosti (zápisník)


def reference() -> tuple[float, float]:
    """val MAE #12 z ladenia B a test MAE (y_mask = 1) z pred_gconvgru_h1.csv."""
    tuning = pd.read_csv(C.RESULTS / "gconvgru_tuning.csv").set_index("config_id")
    row = tuning.loc[12]
    assert {k: row[k] for k in CFG_12} == CFG_12, f"konfigurácia #12 v gconvgru_tuning.csv nesedí: {row.to_dict()}"
    return float(row["best_val_mae"]), test_mae_from_csv(C.pred_path("gconvgru"))


def test_mae_from_csv(path: Path) -> float:
    p = pd.read_csv(path)
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    ts = pd.to_datetime(pd.read_csv(C.DATA_PROCESSED / "timestamps.csv")["timestamp"], utc=True)
    mask = pd.DataFrame({"timestamp": np.repeat(ts.to_numpy(), C.N_NODES), "airport": np.tile(C.AIRPORTS, len(ts)),
                         "y_mask": np.load(C.DATA_PROCESSED / "y_mask.npy").ravel()})
    p = p.merge(mask, on=["timestamp", "airport"])
    p = p[p["y_mask"] == 1]
    return float((p["y_pred"] - p["y_true"]).abs().mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="kontrola zopakovateľnosti #12 s K = 1 (nič neukladá)")
    ap.add_argument("--report", action="store_true",
                    help="vyhodnotenie stanovené vopred: rozdiel MAE k3 − gconvgru celkovo, podľa počasia, východ/západ")
    args = ap.parse_args()

    if args.report:
        import model_comparison as M
        frame = M.ablation_frames(M.load_predictions())["gconvgru_k3"]
        weather = M.ablation_vs_main({"gconvgru_k3": frame}).xs("gconvgru_k3", level="ablacia")
        region = M.h1_test(frame, a="gconvgru_k3", b="gconvgru")   # d = |e_k3| − |e_gconvgru|, < 0 = graf pomáha
        region = region.rename(columns={"priemer_d": "rozdiel"})
        out = C.RESULTS / "eval"
        weather.round(4).to_csv(out / "comparison_gconvgru_k3_weather.csv")
        region.round(4).to_csv(out / "comparison_gconvgru_k3_region.csv")
        print("MAE gconvgru_k3 − gconvgru (y_mask = 1, 95 % interval, bootstrap po dňoch):")
        print(weather[["n", "MAE_hlavny", "MAE_ablacia", "rozdiel", "ci_low", "ci_high"]].round(3).to_string())
        print(region.round(3).to_string())
        return 0

    d = T.Data(C.DATA_PROCESSED)
    ref_val, ref_test = reference()
    print(f"torch {torch.__version__}, CPU, {torch.get_num_threads()} vlákien, seed {C.SEED}, dáta {d.data_version}")

    if args.check:
        cfg = CFG_12
        res = T.train_one(cfg, d, T.MAX_EPOCHS, "kontrola #12, K = 1: ")
        with tempfile.TemporaryDirectory() as tmp:   # pokusný beh sa do results/ neukladá
            path = Path(tmp) / "pred_check.csv"
            T.write_predictions(res["model"], d, path, "gconvgru_check")
            test = test_mae_from_csv(path)
            mine = pd.read_csv(path)["y_pred"].to_numpy()
        orig = pd.read_csv(C.pred_path("gconvgru"))["y_pred"].to_numpy()
        dv, dt = res["best_val_mae"] - ref_val, test - ref_test
        print(f"val MAE  {res['best_val_mae']:.4f} (B {ref_val:.4f}), rozdiel {dv:+.4f} min")
        print(f"test MAE {test:.4f} (B {ref_test:.4f}), rozdiel {dt:+.4f} min")
        print(f"predikcie oproti pred_gconvgru_h1.csv: max |rozdiel| {np.abs(mine - orig).max():.4f}, "
              f"priemer |rozdiel| {np.abs(mine - orig).mean():.4f} min")
        ok = abs(dv) <= TOLERANCE and abs(dt) <= TOLERANCE
        print("KONTROLA PREŠLA" if ok else f"KONTROLA NEPREŠLA (odchýlka nad {TOLERANCE} min) – ablácia sa nespustí")
        return 0 if ok else 1

    cfg = {**CFG_12, "K": 3}
    name = "gconvgru_k3"
    res = T.train_one(cfg, d, T.MAX_EPOCHS, "ablácia #12, K = 3: ")
    T.write_predictions(res["model"], d, C.pred_path(name), name)
    pd.DataFrame(res["history"]).to_csv(C.RESULTS / f"{name}_history.csv", index=False)
    test = test_mae_from_csv(C.pred_path(name))
    summary = {**cfg, "edge_weight": True, "trainable_params": T.count_params(res["model"]),
               "best_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"],
               "epochs_trained": res["epochs_trained"], "test_mae": test,
               "reference": {"gconvgru_val_mae": ref_val, "gconvgru_test_mae": ref_test},
               "data_version": d.data_version, "seed": C.SEED, "device": "cpu"}
    (C.RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"hotovo: pred_{name}_h1.csv, val MAE {res['best_val_mae']:.4f} (K = 1: {ref_val:.4f}), "
          f"test MAE {test:.4f} (K = 1: {ref_test:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
