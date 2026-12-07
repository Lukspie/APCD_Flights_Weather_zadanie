"""Vstupná kontrola pre osoby B a C (a A pred READY).

Overí, že máš všetko, čo potrebuješ na svoju časť:
  1. Python 3.11 vo venv,
  2. presné verzie balíkov z requirements.txt,
  3. knižnice a rýchly test modelu pre tvoju rolu (B: torch_geometric + GConvGRU, C: ConvLSTM cez Conv2d),
  4. git vetvu a aktuálnosť voči origin/main,
  5. pripravenosť dát od A (README hlási READY – data vX, data/processed prejde check_processed.py),
  6. (B, C) results/<model>_best_config.json podľa config.BEST_CONFIG_SCHEMA, ak už existuje (iba upozornenie).

Nič neinštaluje ani nemení. Na konci vypíše, čo chýba, a navrhnuté príkazy.

Použitie (z koreňa repa, vo venv):
    git fetch origin
    python src/check_env.py --role B                 # alebo C, A
    python src/check_env.py --role B --best-config   # iba schéma best_config.json, pred pushom výsledkov

Exit kód: 0 = všetko OK, 1 = chýba prostredie (dá sa doinštalovať),
          2 = dáta od A ešte nie sú pripravené (treba počkať na READY).
          S --best-config: 0 = JSON zodpovedá schéme, 1 = nesedí; ak JSON existuje a sekcia B/C v zápisníku
          je prázdna, vypíše UPOZORNENIE so zoznamom povinných zápisov (exit kód nemení).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import config as C

ROLE_BRANCH = {"A": "data-analysis", "B": "gconvgru", "C": "convlstm"}
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"  # cpu: .../whl/cpu
TORCH_BUILDS = ("cu118", "cu121", "cu124", "cpu")   # buildy, v ktorých torch 2.5.1 existuje (cu128 nie – RTX 50xx)


def torch_build(torch_version: str | None) -> str:
    """CUDA build z nainštalovaného torch, ak preň existuje torch 2.5.1; inak cpu (napr. +cu128 pri RTX 50xx)."""
    build = (torch_version or "").partition("+")[2]
    return build if build in TORCH_BUILDS else "cpu"

rows: list[tuple[str, str, str]] = []   # (status, čo, detail)
commands: list[str] = []
env_missing = False
data_blocked = False


def add(status: str, what: str, detail: str = "") -> None:
    global env_missing, data_blocked
    rows.append((status, what, detail))
    if status in ("CHÝBA", "ZLÁ VERZIA", "FAIL"):
        env_missing = True
    if status == "ČAKAJ":
        data_blocked = True


def installed_version(dist: str) -> str | None:
    for name in (dist, dist.replace("_", "-"), dist.replace("-", "_")):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            continue
    return None


def pinned_requirements() -> list[tuple[str, str]]:
    """Riadky 'balík==verzia' z requirements.txt (bez komentárov)."""
    out = []
    for line in (C.ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) == (3, 11):
        add("OK", "Python", sys.version.split()[0])
    else:
        add("FAIL", "Python", f"{v.major}.{v.minor} – projekt vyžaduje 3.11 (pravidlo 13)")
        commands.append("py -3.11 -m venv .venv   # Linux/Mac: python3.11 -m venv .venv")
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        add("OK", "venv", sys.prefix)
    else:
        add("FAIL", "venv", "nebežíš vo venv (pravidlo 13)")
        commands.append(r".venv\Scripts\activate   # Linux/Mac: source .venv/bin/activate")


def check_packages() -> None:
    for name, want in pinned_requirements():
        have = installed_version(name)
        if have is None:
            add("CHÝBA", name, f"treba {want}")
            hint = "   # nesmie zmeniť torch – najprv --dry-run (prompt B, krok 0)" if name in PYG_LIBS else ""
            commands.append(f"pip install torch=={want} --index-url {TORCH_INDEX}" if name == "torch"
                            else f"pip install {name}=={want}{hint}")
        elif have.split("+")[0] != want.split("+")[0]:
            add("ZLÁ VERZIA", name, f"máš {have}, treba {want}")
            build = have.partition("+")[2]   # zachovať CUDA build, ktorý už máš (cu121 / cu124 / cpu)
            index = f"https://download.pytorch.org/whl/{torch_build(have)}" if build else TORCH_INDEX
            note = (f"   # torch {want} nemá build {build} (napr. RTX 50xx) – iba cpu"
                    if build and build not in TORCH_BUILDS else "")
            commands.append(f"pip install torch=={want} --index-url {index}{note}" if name == "torch"
                            else f"pip install {name}=={want}")
        else:
            add("OK", name, have)


def check_torch() -> bool:
    try:
        import torch
    except ImportError:
        return False
    cuda = torch.cuda.is_available()
    add("INFO", "CUDA", f"dostupná ({torch.cuda.get_device_name(0)})" if cuda else "nedostupná – pôjde to aj na CPU")
    return True


PYG_LIBS = ["torch_geometric", "torch_geometric_temporal"]
PYG_EXTRA = ["pyg_lib", "torch_scatter", "torch_sparse", "torch_cluster", "torch_spline_conv"]  # ak boli potrebné
reminder: list[str] = []   # riadky balík==verzia, ktoré má B poslať A na pripnutie (prompt B, krok 0, bod 5)


def pyg_wheel_index(torch_want: str | None, torch_have: str | None) -> str:
    """PyG wheel index pre verziu torch z requirements.txt a CUDA build nainštalovaného torch
    (napr. 2.5.1 + cu124 -> torch-2.5.0+cu124); bez buildu cpu."""
    base = (torch_want or torch_have or "2.5.1").split("+")[0]
    return f"https://data.pyg.org/whl/torch-{'.'.join(base.split('.')[:2])}.0+{torch_build(torch_have)}.html"


def gconvgru_fallback() -> str | None:
    """Test záložného GConvGRU od B (src/gconvgru.py, ChebConv, prompt B krok 0); popis výsledku alebo None."""
    try:
        import torch
        from gconvgru import GConvGRUCell
        ei, ew = C.build_graph()
        F = len(C.FEATURES)
        cell = GConvGRUCell(F, 8, K=2)
        h = None
        x = torch.randn(C.N_NODES, F)
        for _ in range(3):
            h = cell(x, torch.tensor(ei), torch.tensor(ew, dtype=torch.float32), h)
        return f"záloha src/gconvgru.py (ChebConv): forward 3 kroky, výstup {tuple(h.shape)}"
    except Exception:
        return None


def check_role_B() -> None:
    pinned = dict(pinned_requirements())
    torch_have, torch_want = installed_version("torch"), pinned.get("torch")
    index = pyg_wheel_index(torch_want, torch_have)
    no_torch_change = (f"nesmie zmeniť torch {torch_want}; ak by pip chcel torch meniť: --no-deps alebo -f {index}"
                       if torch_want else "")
    fallback = gconvgru_fallback()
    for lib in PYG_LIBS:
        try:
            importlib.import_module(lib)
            have = installed_version(lib) or "?"
            want = pinned.get(lib)
            if want:   # pripnutý balík: verziu už skontroloval check_packages (bez duplicitného riadku)
                continue
            else:
                note = "" if want else " – ešte nie je pripnutá, nahlás verziu A"
                add("OK", lib, have + note)
        except Exception as e:  # ImportError aj chyby pri importe (nekompatibilné verzie)
            if lib == "torch_geometric_temporal" and fallback:
                add("INFO", lib, "nepoužíva sa – GConvGRU je v src/gconvgru.py cez ChebConv (záložný postup, "
                                 "requirements.txt)")
                continue
            if lib in pinned:   # chýbajúci pripnutý balík už hlási check_packages (s upozornením na torch)
                continue
            add("CHÝBA", lib, f"{type(e).__name__}: {str(e)[:120]}")
            if lib not in pinned:
                commands.append(f"pip install {lib} --dry-run   # najprv plán: {no_torch_change}; "
                                "verziu kompatibilnú s torch zvoľ s Claude Code a nahlás ju A")
            else:
                commands.append(f"pip install {lib}=={pinned[lib]}   # {no_torch_change}")

    # PyG nesmie zmeniť torch (pravidlo 13): inštalácia torch_geometric(_temporal) ho niekedy povýši alebo zníži
    torch_changed = bool(installed_version("torch_geometric") and torch_have and torch_want
                         and torch_have.split("+")[0] != torch_want.split("+")[0])
    if torch_changed:
        add("FAIL", "torch po inštalácii PyG",
            f"máš torch {torch_have}, requirements.txt má {torch_want} – inštalácia PyG pravdepodobne zmenila torch; "
            "vráť torch (príkaz nižšie) a PyG preinštaluj bez zmeny torch")
        pyg = " ".join(f"{lib}=={pinned[lib]}" for lib in PYG_LIBS if lib in pinned) or " ".join(PYG_LIBS)
        commands.append(f"pip install {pyg} --no-deps   # po vrátení torch; alebo -f {index}")
    else:   # pri inom torch verzie PyG neplatia – PRIPOMIENKA až po oprave
        # riadky na pripnutie: nainštalované, ale v requirements.txt ešte nepripnuté balíky PyG
        for lib in PYG_LIBS + PYG_EXTRA:
            have = installed_version(lib)
            if have and lib not in pinned:
                reminder.append(f"{lib}=={have}")
        if reminder and torch_have:
            reminder.append(f"# torch {torch_have} (na porovnanie CUDA buildu, nepripína sa)")
    try:
        import torch
        from torch_geometric_temporal.nn.recurrent import GConvGRU
        ei, ew = C.build_graph()
        F = len(C.FEATURES)
        cell = GConvGRU(in_channels=F, out_channels=8, K=2)
        h = None
        x = torch.randn(C.N_NODES, F)
        for _ in range(3):
            h = cell(x, torch.tensor(ei), torch.tensor(ew, dtype=torch.float32), h)
        add("OK", "test GConvGRU", f"torch_geometric_temporal: forward 3 kroky, výstup {tuple(h.shape)}")
    except Exception as e:
        if fallback:
            add("OK", "test GConvGRU", fallback)
            return
        add("FAIL", "test GConvGRU", f"{type(e).__name__}: {str(e)[:120]}")
        rows.append(("INFO", "záloha", "ak torch_geometric_temporal nepôjde, GConvGRU sa dá napísať ručne "
                                       "cez torch_geometric.nn.ChebConv (prompt B, záložný postup)"))


ROLE_MODEL = {"B": "gconvgru", "C": "convlstm"}


def validate_best_config(model: str, path: Path | None = None) -> list[str]:
    """Problémy v results/<model>_best_config.json voči config.BEST_CONFIG_SCHEMA; prázdny zoznam = OK."""
    path = path or C.best_config_path(model)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [f"{path.name} neexistuje"]
    except json.JSONDecodeError as e:
        return [f"{path.name} nie je platný JSON: {e}"]
    if not isinstance(cfg, dict):
        return [f"{path.name} musí byť JSON objekt"]
    problems = []
    schema = C.BEST_CONFIG_SCHEMA[model]
    for key, typ in schema.items():
        if key not in cfg:
            problems.append(f"chýba kľúč '{key}'")
            continue
        v = cfg[key]
        ok = (isinstance(v, bool) if typ is bool else
              isinstance(v, (int, float)) and not isinstance(v, bool) if typ is float else
              isinstance(v, int) and not isinstance(v, bool) if typ is int else isinstance(v, typ))
        if not ok:
            problems.append(f"'{key}' má byť {typ.__name__}, je {type(v).__name__} ({v!r})")
    for key, want in C.BEST_CONFIG_FIXED[model].items():
        if key in cfg and cfg[key] != want:
            problems.append(f"'{key}' má byť {want!r}, je {cfg[key]!r}")
    checks = [("trainable_params", lambda v: v > 0, "> 0"), ("hidden", lambda v: v > 0, "> 0"),
              ("layers", lambda v: v >= 1, ">= 1"), ("K", lambda v: v >= 1, ">= 1"),
              ("kernel_width", lambda v: v >= 1 and v % 2 == 1, "nepárne >= 1 (šírka 6 ostane zachovaná)"),
              ("dropout", lambda v: 0 <= v < 1, "v [0, 1)"), ("lr", lambda v: v > 0, "> 0"),
              ("batch_size", lambda v: v > 0, "> 0"), ("epochs_trained", lambda v: v > 0, "> 0"),
              ("best_val_mae", lambda v: v > 0, "> 0 (minúty, y_mask = 1)"),
              ("n_configs_tried", lambda v: 1 <= v <= C.MAX_TUNING_CONFIGS, f"1 až {C.MAX_TUNING_CONFIGS} (pravidlo 11)"),
              ("seed", lambda v: v == C.SEED, f"{C.SEED} (pravidlo 6)")]
    for key, test, desc in checks:
        if key in schema and key in cfg and not any(p.startswith(f"'{key}'") for p in problems):
            if not test(cfg[key]):
                problems.append(f"'{key}' = {cfg[key]!r}, má byť {desc}")
    meta_path = C.DATA_PROCESSED / "meta.json"
    if "data_version" in cfg and meta_path.exists():
        version = json.loads(meta_path.read_text(encoding="utf-8")).get("data_version")
        if cfg["data_version"] != version:
            problems.append(f"'data_version' = {cfg['data_version']!r}, data/processed má {version!r} – pretrénuj")
    extra = set(cfg) - set(schema)
    if extra:
        problems.append(f"navyše kľúče {sorted(extra)} – odstráň ich alebo dohodni s A")
    return problems


NOTEBOOK = C.ROOT / "docs" / "rozhodnutia_a_obmedzenia.md"
NOTEBOOK_SECTION = {"B": "## B – GConvGRU", "C": "## C – ConvLSTM"}
REQUIRED_NOTES = {   # prompt B/C, sekcia „Zápisník – povinné zápisy pred pull requestom“
    "B": ["výber najlepšej konfigurácie a priebeh ladenia (počet konfigurácií, val MAE, prečo táto)",
          "verzie knižníc a problémy s nimi (torch_geometric, torch_geometric_temporal, prípadne záloha cez ChebConv)",
          "každá odchýlka od pravidiel alebo promptu",
          "obmedzenia modelu (dosah K na grafe so 6 uzlami, GRU vs LSTM oproti ConvLSTM)",
          "výsledky ablácií, ak sú"],
    "C": ["výber najlepšej konfigurácie a priebeh ladenia",
          "problémy s prostredím alebo knižnicami, ak boli",
          "každá odchýlka od pravidiel alebo promptu",
          "obmedzenia modelu (predpoklad pravidelnej mriežky – rovnaké vzdialenosti a váhy susedov, dosah kernelu, "
          "LSTM vs GRU oproti GConvGRU)",
          "výsledok ablácie, ak je"],
}


def notebook_section_empty(role: str) -> bool | None:
    """True, ak sekcia B/C v zápisníku nemá ani jeden zápis (iba komentár); None, ak sa nedá zistiť."""
    if not NOTEBOOK.exists():
        return None
    text = NOTEBOOK.read_text(encoding="utf-8")
    start = text.find(NOTEBOOK_SECTION[role])
    if start < 0:
        return None
    body = text[start + len(NOTEBOOK_SECTION[role]):]
    nxt = re.search(r"^## ", body, flags=re.M)
    body = re.sub(r"<!--.*?-->", "", body[: nxt.start()] if nxt else body, flags=re.S)
    return "### [" not in body


def check_best_config(role: str) -> None:
    """Riadok vo vstupnej kontrole: best_config.json sa vytvára až po teste, preto nechýbajúci súbor nie je chyba."""
    model = ROLE_MODEL[role]
    path = C.best_config_path(model)
    if not path.exists():
        add("INFO", "best_config.json", f"{path.name} zatiaľ nie je (vznikne po teste, prompt bod 5)")
        return
    problems = validate_best_config(model, path)
    add("OK" if not problems else "POZOR", "best_config.json",
        "zodpovedá schéme" if not problems else "; ".join(problems))


def check_role_C() -> None:
    try:
        import torch
        F = len(C.FEATURES)
        conv = torch.nn.Conv2d(F + 8, 4 * 8, kernel_size=(1, 3), padding=(0, 1))
        out = conv(torch.randn(2, F + 8, *C.GRID_SHAPE))
        ok_shape = tuple(out.shape) == (2, 32, *C.GRID_SHAPE)
        add("OK" if ok_shape else "FAIL", "test Conv2d (ConvLSTM brány)", f"výstup {tuple(out.shape)}")
    except Exception as e:
        add("FAIL", "test Conv2d (ConvLSTM brány)", f"{type(e).__name__}: {str(e)[:120]}")


def git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def check_git(role: str) -> None:
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    want = ROLE_BRANCH[role]
    if branch is None:
        add("FAIL", "git", "nie je to git repo alebo git chýba")
        return
    if branch == want:
        add("OK", "git vetva", branch)
    else:
        add("FAIL", "git vetva", f"si na '{branch}', máš byť na '{want}' (pravidlo 14)")
        commands.append(f"git switch {want}   # alebo: git switch -c {want}")
    if git("rev-parse", "--verify", "origin/main") is None:
        add("INFO", "origin/main", "nenájdené – remote ešte nie je, alebo spusti git fetch origin")
        return
    behind = git("rev-list", "--count", "HEAD..origin/main")
    if behind and behind != "0":
        add("FAIL", "aktuálnosť", f"vetve chýba {behind} commitov z origin/main")
        commands.append("git merge origin/main")
    else:
        add("OK", "aktuálnosť", "vetva obsahuje celý origin/main (po git fetch)")


def run_check_processed() -> int:
    # PYTHONIOENCODING: zachytený výstup by sa na Windowse kódoval v cp1250 a validátor by padol na znaku '≈'
    r = subprocess.run([sys.executable, str(C.ROOT / "src" / "check_processed.py")], cwd=C.ROOT,
                       capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return r.returncode


def check_data(role: str) -> None:
    readme = (C.ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"\*\*Stav:\*\*\s*(NOT READY|READY)\s*[–-]\s*data\s*(v\d+)", readme)
    if not m or m.group(1) != "READY":
        status = "INFO" if role == "A" else "ČAKAJ"
        add(status, "README stav dát", (m.group(0) if m else "riadok **Stav:** nenájdený")
            + " – A ešte nevydal READY; dovtedy iba dummy dáta")
        if role == "A" and all((C.DATA_PROCESSED / f).exists() for f in C.PROCESSED_FILES):
            ok_data = run_check_processed() == 0
            add("OK" if ok_data else "FAIL", "check_processed.py",
                "data/processed pred READY: " + ("bez FAIL" if ok_data else "hlási FAIL – oprav pred READY"))
        return
    version = m.group(2)
    add("OK", "README stav dát", f"READY – data {version}")

    meta_path = C.DATA_PROCESSED / "meta.json"
    missing = [f for f in C.PROCESSED_FILES if not (C.DATA_PROCESSED / f).exists()]
    if missing:
        add("ČAKAJ", "data/processed", f"chýbajú {missing} – git pull z main, prípadne stiahni podľa README "
                                       "(disk/LFS) a over SHA256")
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("data_version") != version:
        add("ČAKAJ", "verzia dát", f"meta.json má {meta.get('data_version')}, README hlási {version}")
    else:
        add("OK", "verzia dát", version)
    if run_check_processed() == 0:
        add("OK", "check_processed.py", "bez FAIL")
    else:
        add("ČAKAJ", "check_processed.py", "hlási FAIL – nahlás A, netrénuj na týchto dátach")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["A", "B", "C"])
    ap.add_argument("--best-config", action="store_true",
                    help="iba over results/<model>_best_config.json (B, C) pred pushom; exit 0 = OK, 1 = nesedí")
    args = ap.parse_args()
    role = args.role

    if args.best_config:
        models = [ROLE_MODEL[role]] if role in ROLE_MODEL else list(ROLE_MODEL.values())
        bad = False
        model_role = {m: r for r, m in ROLE_MODEL.items()}
        for model in models:
            problems = validate_best_config(model)
            print(f"{C.best_config_path(model).name}: " + ("OK – zodpovedá schéme" if not problems else "NESEDÍ"))
            for p in problems:
                print("   -", p)
            bad |= bool(problems)
            r = model_role[model]
            if C.best_config_path(model).exists() and notebook_section_empty(r):
                # iba upozornenie, exit kód sa nemení (pravidlo 15, prompt B/C)
                print(f"UPOZORNENIE: sekcia {r} v docs/rozhodnutia_a_obmedzenia.md je prázdna. "
                      f"Pred pull requestom do nej zapíš (formát z hlavičky súboru):")
                for i, note in enumerate(REQUIRED_NOTES[r], 1):
                    print(f"   {i}. {note}")
        if bad:
            print("\nSchéma: config.BEST_CONFIG_SCHEMA (prompt bod 5). Oprav súbor a spusti kontrolu znova.")
        return 1 if bad else 0

    check_python()
    check_packages()
    if check_torch():
        if role == "B":
            check_role_B()
        elif role == "C":
            check_role_C()
        if role in ROLE_MODEL:
            check_best_config(role)
    check_git(role)
    check_data(role)

    width = max(len(w) for _, w, _ in rows)
    print(f"Vstupná kontrola – osoba {role}\n")
    for status, what, detail in rows:
        print(f"[{status:10}] {what:<{width}}  {detail}")
    print()
    if commands:
        print("Navrhované príkazy (spusti ich až po súhlase):")
        for c in dict.fromkeys(commands):
            print("   ", c)
        print()
    if reminder:
        print("PRIPOMIENKA – pošli A tieto riadky na pripnutie do requirements.txt (hneď po prejdení vstupnej")
        print("kontroly, ešte pred tréningom), spolu s presným inštalačným príkazom vrátane --index-url / -f:")
        for line in reminder:
            print("   ", line)
        print()
    if env_missing:
        print("VÝSLEDOK: prostredie nie je kompletné. Doinštaluj chýbajúce veci a spusti kontrolu znova.")
    if data_blocked:
        print("VÝSLEDOK: dáta od A ešte nie sú pripravené. Pokračuj iba na dummy dátach.")
    if not env_missing and not data_blocked:
        print("VÝSLEDOK: všetko pripravené, môžeš začať.")
    return 1 if env_missing else 2 if data_blocked else 0


if __name__ == "__main__":
    sys.exit(main())
