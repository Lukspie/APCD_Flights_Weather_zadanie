# Prompt B – GConvGRU (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba B**.
Plná verzia promptu (aj pre claude.ai chat) je v dokumente tímu.

## Prostredie (prvý krok)
- `git pull origin main`, potom venv s Pythonom 3.11 a presne verzie z `requirements.txt` (pravidlo 13):
  ```bash
  py -3.11 -m venv .venv            # Linux/macOS: python3.11 -m venv .venv
  .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
  pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # alebo cu124 / cpu podľa GPU
  pip install -r requirements.txt
  python src/make_dummy_data.py && python src/check_processed.py --dir data/dummy
  ```
- Verzie v `requirements.txt` nemením. Ak niečo nejde alebo potrebujem iný balík či verziu, napíšem A.
- Doinštalujem `torch_geometric` a `torch_geometric_temporal` vo verziách kompatibilných s torch 2.5.1
  (a mojím CUDA buildom), overím `import torch_geometric_temporal` a forward `GConvGRU` na náhodných dátach.
  Presné verzie (`pip show torch_geometric torch_geometric_temporal`, prípadne aj `torch_scatter`/`torch_sparse`,
  ak boli potrebné) nahlásim A a A ich pripne do `requirements.txt`.

## Git
- Najprv `git pull origin main`, potom `git switch -c gconvgru` (alebo `git switch gconvgru`).
- Commitujem iba: `src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_*.csv`, `results/gconvgru_*`
  a svoju sekciu B v `docs/rozhodnutia_a_obmedzenia.md` (pravidlo 15).
- Nikdy nemením `data/processed/`, `src/config.py`, `src/evaluate.py` ani súbory A a C. Váhy (`*.pt`) necommitujem.
- Commit s prefixom [B], push do `origin gconvgru`, do `main` iba cez pull request.
- Keď A vydá novú verziu dát: `git merge origin/main` do mojej vetvy a pretrénovať.

## Pripravenosť dát
Na skutočných dátach trénuj až keď README v `main` hlási **READY – data vX** a `python src/check_processed.py`
prejde. Dovtedy `python src/make_dummy_data.py` a `--data data/dummy`. Pri štarte sa ma opýtaj, či A neposlal
upravené pravidlá k tejto verzii dát.

## Moja úloha
1. **Dataset:** z `X.npy`, `y.npy`, `y_mask.npy`, `split.json` okná [12, 6, F] -> cieľ [6] a maska cieľa [6].
   Cieľová hodina musí ležať v danej časti. Vstupné okno (t-11..t) smie siahať do predchádzajúcej časti, lebo obsahuje iba minulosť (pravidlo 6).
   Cieľ normalizovať štatistikami z train časti (iba hodiny s `y_mask` = 1), výstup vrátiť do minút.
   Konštanty z `src/config.py`.
2. **Model:** `torch_geometric_temporal.nn.recurrent.GConvGRU(in_channels=F, out_channels=hidden, K)`,
   12 časových krokov s prenášaným skrytým stavom, na konci `Linear(hidden -> 1)` pre každý uzol.
   Graf z `meta.json` (`edge_index`, `edge_weight`). Batch ako disjunktný graf (B*6 uzlov, posunutý edge_index).
3. **Test na náhodných dátach:** tvary, forward/backward, preučenie na malej vzorke.
4. **Ladenie** (max 20 konfigurácií): hidden {32, 64, 128}, K {1, 2, 3}, vrstvy {1, 2}, lr {1e-3, 5e-4}, dropout {0, 0.2}.
   Maskovaný L1 loss (iba ciele s `y_mask` = 1, pravidlo 11), Adam, early stopping na val MAE s rovnakou maskou
   (patience 10). Na ceste so 6 uzlami K=3 znamená dosah 2 susedov.
5. **Test raz:** najlepší model podľa val MAE -> `results/pred_gconvgru_h1.csv` presne vo formáte z pravidla 10,
   pre všetky cieľové hodiny testu (aj s `y_mask` = 0). Formát sa nemení, masku si `evaluate.py` načíta sám.
   Over ho: `python src/evaluate.py --baselines` musí prebehnúť bez chyby.
6. **Ak je čas:** ablácia bez meteorologických príznakov (`config.WEATHER_FEATURES`), graf s váhami vs bez.

## Výstupy
`src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_h1.csv`, tréningové krivky a tabuľka ladenia
(`results/gconvgru_*`), kapitola správy: architektúra, hyperparametre, priebeh ladenia.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, loss, únik dát medzi train a test).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Keď narazíme na podstatné rozhodnutie, obmedzenie alebo možnú otázku na obhajobu, navrhni zápis do `docs/rozhodnutia_a_obmedzenia.md` (moja sekcia) a po mojom súhlase ho pridaj do commitu.
- Začni kostrou modelu a testom na náhodných dátach tvaru [batch, 12, 6, F].
