"""Automatická časť kontroly pripravenosti (gate) – overí formát dát podľa pravidla 10.

Použitie:
    python src/check_processed.py                  # data/processed/
    python src/check_processed.py --dir data/dummy

FAIL = porušené pravidlo, dáta sa NESMÚ poslať B a C.
WARN = treba sa pozrieť a rozhodnúť (väčšinou (!) predpoklady).
Exit kód 0 = žiadny FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

results: list[tuple[str, str, str]] = []


def ok(name, msg=""):
    results.append(("OK", name, msg))


def warn(name, msg):
    results.append(("WARN", name, msg))


def fail(name, msg):
    results.append(("FAIL", name, msg))


def check(d: Path) -> None:
    missing = [f for f in C.PROCESSED_FILES if not (d / f).exists()]
    if missing:
        fail("súbory", f"chýbajú: {missing}")
        return
    ok("súbory", f"všetkých {len(C.PROCESSED_FILES)} existuje")

    X = np.load(d / "X.npy")
    y = np.load(d / "y.npy")
    y_mask = np.load(d / "y_mask.npy")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    ts = pd.read_csv(d / "timestamps.csv")
    labels = pd.read_csv(d / "weather_labels.csv")

    # --- meta.json -----------------------------------------------------------
    if meta.get("airports") == C.AIRPORTS:
        ok("poradie letísk", ", ".join(C.AIRPORTS))
    else:
        fail("poradie letísk", f"meta.json má {meta.get('airports')}, pravidlo 1 vyžaduje {C.AIRPORTS}")
    for key in ["features", "feature_mean", "feature_std", "edge_index", "edge_weight", "data_version"]:
        if key not in meta:
            fail("meta.json", f"chýba kľúč '{key}'")
    feats = meta.get("features", [])
    if feats != C.FEATURES:
        warn("príznaky", f"meta.json {feats} != config.FEATURES {C.FEATURES}. Ak sa pravidlo 4 zmenilo, "
                         "uprav config.py, CLAUDE.md a prompty B, C.")
    ei = np.asarray(meta.get("edge_index", []))
    ew = np.asarray(meta.get("edge_weight", []))
    if ei.shape == (2, 2 * len(C.ROUTE_EDGES)) and len(ew) == ei.shape[1] and np.isclose(ew.max(), 1.0):
        ok("graf", f"{ei.shape[1]} orientovaných hrán, max váha 1")
    else:
        fail("graf", f"edge_index {ei.shape}, edge_weight {ew.shape} – očakávané (2, 10) a 10, max váha 1")

    # --- X, y ------------------------------------------------------------------
    if X.ndim == 3 and X.shape[1] == C.N_NODES and X.shape[2] == len(feats):
        ok("X tvar", str(X.shape))
    else:
        fail("X tvar", f"{X.shape}, očakávané [T, {C.N_NODES}, {len(feats)}]")
    if X.dtype != np.float32:
        warn("X dtype", f"{X.dtype}, odporúčané float32")
    if not np.isfinite(X).all():
        fail("X hodnoty", f"{(~np.isfinite(X)).sum()} NaN/inf")
    else:
        ok("X hodnoty", "bez NaN/inf")

    T = X.shape[0]
    if y.shape == (T, C.N_NODES):
        ok("y tvar", str(y.shape))
    else:
        fail("y tvar", f"{y.shape}, očakávané ({T}, {C.N_NODES})")
    if not np.isfinite(y).all():
        fail("y hodnoty", "obsahuje NaN/inf")
    elif y.min() < C.Y_CLIP[0] - 1e-6 or y.max() > C.Y_CLIP[1] + 1e-6:
        fail("y hodnoty", f"rozsah [{y.min():.1f}, {y.max():.1f}] mimo orezania {C.Y_CLIP}")
    else:
        ok("y hodnoty", f"rozsah [{y.min():.1f}, {y.max():.1f}] min, priemer {y.mean():.1f}")

    # --- y_mask (pravidlo 3): 0 = hodina bez odletov -> y = 0 a n_flights = 0 ----------
    if y_mask.shape != (T, C.N_NODES):
        fail("y_mask tvar", f"{y_mask.shape}, očakávané ({T}, {C.N_NODES})")
    elif not np.isin(y_mask, [0, 1]).all():
        fail("y_mask hodnoty", f"obsahuje iné hodnoty ako 0/1: {np.unique(y_mask)[:10]}")
    elif y.shape == y_mask.shape:
        m0 = y_mask == 0
        problems = []
        if (y[m0] != 0).any():
            problems.append(f"{(y[m0] != 0).sum()} hodín s y_mask = 0 má y != 0")
        if "n_flights" in feats and "feature_mean" in meta and X.shape[:2] == y_mask.shape:
            i_n = feats.index("n_flights")
            n_raw = X[:, :, i_n] * meta["feature_std"][i_n] + meta["feature_mean"][i_n]
            if (np.abs(n_raw[m0]) > 0.5).any():
                problems.append(f"{(np.abs(n_raw[m0]) > 0.5).sum()} hodín s y_mask = 0 má n_flights != 0")
            if (n_raw[~m0] < 0.5).any():
                problems.append(f"{(n_raw[~m0] < 0.5).sum()} hodín s y_mask = 1 má n_flights = 0")
        if problems:
            fail("y_mask", "; ".join(problems))
        else:
            ok("y_mask", f"0/1, konzistentná s y a n_flights; hodín bez letov {m0.mean():.1%}")

    # --- timestamps --------------------------------------------------------------
    t = pd.to_datetime(ts["timestamp"], utc=True)
    if len(t) != T:
        fail("timestamps", f"{len(t)} riadkov, X má {T}")
    else:
        diffs = t.diff().dropna()
        if (diffs == pd.Timedelta(hours=1)).all():
            ok("timestamps", f"hodinový UTC rad bez medzier, {t.iloc[0]} až {t.iloc[-1]}")
            start, end = (pd.Timestamp(x, tz="UTC") for x in C.PERIOD)
            if meta.get("data_version") != "dummy" and (t.iloc[0] != start or t.iloc[-1] != end):
                fail("rozsah radu", f"{t.iloc[0]} až {t.iloc[-1]}, pravidlo 2 vyžaduje {start} až {end} (T = {C.N_HOURS})")
        else:
            bad = diffs[diffs != pd.Timedelta(hours=1)]
            fail("timestamps", f"{len(bad)} medzier/duplikátov, prvý pri indexe {bad.index[0]}")

    # --- split -------------------------------------------------------------------
    try:
        tr, va, te = split["train"], split["val"], split["test"]
        contiguous = tr[0] == 0 and tr[1] == va[0] and va[1] == te[0] and te[1] == T
        min_len = C.WINDOW + max(C.HORIZONS)
        long_enough = all(p[1] - p[0] > min_len for p in (tr, va, te))
        if contiguous and long_enough:
            ratios = [(p[1] - p[0]) / T for p in (tr, va, te)]
            ok("split", "chronologický, bez prekryvu, " + " / ".join(f"{r:.0%}" for r in ratios))
            if any(abs(r - e) > 0.03 for r, e in zip(ratios, C.SPLIT_RATIOS)):
                warn("split pomer", f"{ratios} sa líši od {C.SPLIT_RATIOS} – je to dohodnuté?")
        else:
            fail("split", f"train {tr}, val {va}, test {te}, T={T} – musí nadväzovať a každá časť > {min_len} h")
    except (KeyError, TypeError, IndexError) as e:
        fail("split", f"zlý formát split.json: {e}")
        te = None

    # --- weather labels ------------------------------------------------------------
    need = {"timestamp", "airport", "weather_cat"}
    if not need.issubset(labels.columns):
        fail("weather_labels", f"chýbajú stĺpce {need - set(labels.columns)}")
    else:
        bad_cat = set(labels["weather_cat"]) - set(C.WEATHER_CATEGORIES)
        bad_ap = set(labels["airport"]) - set(C.AIRPORTS)
        if bad_cat or bad_ap:
            fail("weather_labels", f"neznáme kategórie {bad_cat or '-'}, letiská {bad_ap or '-'}")
        else:
            ok("weather_labels", f"{len(labels)} riadkov, kategórie podľa pravidla 7")
        if te is not None and len(t) == T:
            lab_t = pd.to_datetime(labels["timestamp"], utc=True)
            test_ts = set(t.iloc[te[0]:te[1]])
            covered = labels[lab_t.isin(test_ts)]
            expected = len(test_ts) * C.N_NODES
            if len(covered) < expected:
                fail("weather_labels test", f"pokrýva {len(covered)} z {expected} letisko-hodín testu")
            # pravidlo 6: rátajú sa iba letisko-hodiny s y_mask = 1 (primárne hodnotenie, pravidlo 9)
            if y_mask.shape == (T, C.N_NODES):
                mask_long = pd.DataFrame({"timestamp": np.repeat(t.to_numpy(), C.N_NODES),
                                          "airport": np.tile(C.AIRPORTS, T), "y_mask": y_mask.ravel()})
                covered = covered.assign(timestamp=lab_t[covered.index]).merge(mask_long, on=["timestamp", "airport"])
                covered = covered[covered["y_mask"] == 1]
            counts = covered["weather_cat"].value_counts().reindex(C.WEATHER_CATEGORIES, fill_value=0)
            low = counts[(counts < C.MIN_TEST_SAMPLES_PER_CATEGORY) & ~counts.index.isin(C.INFORMATIVE_CATEGORIES)]
            summary = ", ".join(f"{k}={v}" for k, v in counts.items())
            if len(low):
                warn("kategórie v teste (!)", f"{summary}. Pod {C.MIN_TEST_SAMPLES_PER_CATEGORY}: "
                                              f"{list(low.index)} – dohodnite iné delenie (pravidlo 6).")
            else:
                ok("kategórie v teste", f"(y_mask = 1) {summary}")

    # --- normalizácia (pravidlo 4) -------------------------------------------------
    if te is not None and X.ndim == 3:
        Xtr = X[split["train"][0]:split["train"][1]].reshape(-1, X.shape[2])
        m, s = Xtr.mean(0), Xtr.std(0)
        off = [feats[i] if i < len(feats) else str(i) for i in range(len(m))
               if abs(m[i]) > 0.2 or abs(s[i] - 1) > 0.2]
        if off:
            warn("normalizácia", f"príznaky mimo z-score na train časti: {off}")
        else:
            ok("normalizácia", "train časť má mean≈0, std≈1")

    # --- veľkosti (pravidlo 14) ----------------------------------------------------
    big = {f: (d / f).stat().st_size / 2**20 for f in C.PROCESSED_FILES}
    over = {f: round(mb, 1) for f, mb in big.items() if mb > C.MAX_GIT_FILE_MB}
    if over:
        warn("veľkosť súborov", f"nad {C.MAX_GIT_FILE_MB} MB: {over} -> Git LFS alebo disk + odkaz a SHA256 v README")
    else:
        ok("veľkosť súborov", f"najväčší {max(big.values()):.1f} MB, môže ísť priamo do gitu")


def main() -> int:
    sys.stdout.reconfigure(errors="replace")  # presmerovaný výstup na Windowse (cp1250) nesmie padnúť na '≈'
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(C.DATA_PROCESSED))
    d = Path(ap.parse_args().dir)
    if not d.is_absolute():
        d = C.ROOT / d
    check(d)

    width = max(len(n) for _, n, _ in results)
    for status, name, msg in results:
        print(f"[{status:4}] {name:<{width}}  {msg}")
    n_fail = sum(s == "FAIL" for s, _, _ in results)
    n_warn = sum(s == "WARN" for s, _, _ in results)
    print()
    if n_fail:
        print(f"NIE JE PRIPRAVENÉ: {n_fail} FAIL, {n_warn} WARN. Neposielať B a C.")
    else:
        print(f"FORMÁT OK ({n_warn} WARN). Zvyšok gate skontroluj ručne podľa prompts/prompt_A.md, sekcia Kontrola pripravenosti:")
        print("  K1–K3 potvrdené, (!) predpoklady overené a zapísané v README, verzia dát v README,")
        print("  git status čistý, PR data-analysis -> main zmergovaný. Potom: READY – data vX.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
