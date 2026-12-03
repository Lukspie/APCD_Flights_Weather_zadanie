"""Vstupná kontrola pre osoby B a C (a A pred READY).

Overí, že máš všetko, čo potrebuješ na svoju časť:
  1. Python 3.11 vo venv,
  2. presné verzie balíkov z requirements.txt,
  3. knižnice a rýchly test modelu pre tvoju rolu (B: torch_geometric + GConvGRU, C: ConvLSTM cez Conv2d),
  4. git vetvu a aktuálnosť voči origin/main,
  5. pripravenosť dát od A (README hlási READY – data vX, data/processed prejde check_processed.py).

Nič neinštaluje ani nemení. Na konci vypíše, čo chýba, a navrhnuté príkazy.

Použitie (z koreňa repa, vo venv):
    git fetch origin
    python src/check_env.py --role B      # alebo C, A

Exit kód: 0 = všetko OK, 1 = chýba prostredie (dá sa doinštalovať),
          2 = dáta od A ešte nie sú pripravené (treba počkať na READY).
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
            commands.append(f"pip install torch=={want} --index-url {TORCH_INDEX}" if name == "torch"
                            else f"pip install {name}=={want}")
        elif have.split("+")[0] != want.split("+")[0]:
            add("ZLÁ VERZIA", name, f"máš {have}, treba {want}")
            commands.append(f"pip install torch=={want} --index-url {TORCH_INDEX}" if name == "torch"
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


def check_role_B() -> None:
    pinned = dict(pinned_requirements())
    for lib in ("torch_geometric", "torch_geometric_temporal"):
        try:
            importlib.import_module(lib)
            have = installed_version(lib) or "?"
            want = pinned.get(lib)
            if want and have.split("+")[0] != want:
                add("ZLÁ VERZIA", lib, f"máš {have}, treba {want}")
                commands.append(f"pip install {lib}=={want}")
            else:
                note = "" if want else " – ešte nie je pripnutá, nahlás verziu A"
                add("OK", lib, have + note)
        except Exception as e:  # ImportError aj chyby pri importe (nekompatibilné verzie)
            add("CHÝBA", lib, f"{type(e).__name__}: {str(e)[:120]}")
            if lib not in pinned:
                commands.append(f"pip install {lib}   # verziu kompatibilnú s torch {pinned.get('torch', '2.5.1')}"
                                " zvoľ s Claude Code a nahlás ju A")
            else:
                commands.append(f"pip install {lib}=={pinned[lib]}")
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
        add("OK", "test GConvGRU", f"forward 3 kroky, výstup {tuple(h.shape)}")
    except Exception as e:
        add("FAIL", "test GConvGRU", f"{type(e).__name__}: {str(e)[:120]}")
        rows.append(("INFO", "záloha", "ak torch_geometric_temporal nepôjde, GConvGRU sa dá napísať ručne "
                                       "cez torch_geometric.nn.ChebConv (prompt B, záložný postup)"))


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
    role = ap.parse_args().role

    check_python()
    check_packages()
    if check_torch():
        if role == "B":
            check_role_B()
        elif role == "C":
            check_role_C()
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
    if env_missing:
        print("VÝSLEDOK: prostredie nie je kompletné. Doinštaluj chýbajúce veci a spusti kontrolu znova.")
    if data_blocked:
        print("VÝSLEDOK: dáta od A ešte nie sú pripravené. Pokračuj iba na dummy dátach.")
    if not env_missing and not data_blocked:
        print("VÝSLEDOK: všetko pripravené, môžeš začať.")
    return 1 if env_missing else 2 if data_blocked else 0


if __name__ == "__main__":
    sys.exit(main())
