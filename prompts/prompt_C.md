# Prompt C – ConvLSTM (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba C**.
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

## Git
- Najprv `git pull origin main`, potom `git switch -c convlstm` (alebo `git switch convlstm`).
- Commitujem iba: `src/convlstm.py`, `src/train_convlstm.py`, `results/pred_convlstm_*.csv`, `results/convlstm_*`.
- Nikdy nemením `data/processed/`, `src/config.py`, `src/evaluate.py` ani súbory A a B. Váhy (`*.pt`) necommitujem.
- Commit s prefixom [C], push do `origin convlstm`, do `main` iba cez pull request.
- Keď A vydá novú verziu dát: `git merge origin/main` do mojej vetvy a pretrénovať.

## Pripravenosť dát
Na skutočných dátach trénuj až keď README v `main` hlási **READY – data vX** a `python src/check_processed.py`
prejde. Dovtedy `python src/make_dummy_data.py` a `--data data/dummy`. Pri štarte sa ma opýtaj, či A neposlal
upravené pravidlá k tejto verzii dát.

## Moja úloha
1. **Dataset:** okná preusporiadať na [batch, 12, F, 1, 6] (kanály = príznaky, výška 1, šírka 6 v poradí
   `config.AIRPORTS`). Cieľ [batch, 6] normalizovať štatistikami z train časti, výstup vrátiť do minút.
2. **Model:** vlastná `ConvLSTMCell` (brány cez `Conv2d` na spojení [x, h], kernel (1, k), padding (0, k//2),
   aby šírka ostala 6). 1 až 2 vrstvy, posledný skrytý stav -> `Conv2d 1x1` -> [batch, 6].
   Okrajové letiská ORD a BOS majú iba jedného suseda, čo zodpovedá trase.
3. **Test na náhodných dátach:** tvary, forward/backward, preučenie na malej vzorke.
4. **Ladenie** (max 20 konfigurácií): hidden {16, 32, 64}, šírka kernelu k {3, 5}, vrstvy {1, 2}, lr {1e-3, 5e-4},
   dropout {0, 0.2}. Loss L1, Adam, early stopping na val MAE (patience 10).
5. **Test raz:** najlepší model podľa val MAE -> `results/pred_convlstm_h1.csv` presne vo formáte z pravidla 10.
   Over ho: `python src/evaluate.py --baselines` musí prebehnúť bez chyby.
6. **Ak je čas:** ablácia bez meteorologických príznakov (`config.WEATHER_FEATURES`).
7. **Do správy:** ConvLSTM berie trasu ako pravidelnú 1D mriežku (rovnaké vzdialenosti a váhy susedov),
   graf v GConvGRU používa váhy hrán podľa vzdialenosti.

## Výstupy
`src/convlstm.py`, `src/train_convlstm.py`, `results/pred_convlstm_h1.csv`, tréningové krivky a tabuľka ladenia
(`results/convlstm_*`), kapitola správy: architektúra, hyperparametre, priebeh ladenia.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, loss, únik dát medzi train a test).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Začni `ConvLSTMCell` a testom na náhodných dátach tvaru [batch, 12, F, 1, 6].
