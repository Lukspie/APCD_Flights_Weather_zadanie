# Prompt C – ConvLSTM (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba C**.
Plná verzia promptu (aj pre claude.ai chat) je v dokumente tímu.

## Prostredie (príkazy na inštaláciu – použi ich, keď ich navrhne vstupná kontrola)
- venv s Pythonom 3.11 a presne verzie z `requirements.txt` (pravidlo 13):
  ```bash
  py -3.11 -m venv .venv            # Linux/macOS: python3.11 -m venv .venv
  .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
  pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # alebo cu124 / cpu podľa GPU
  pip install -r requirements.txt
  python src/make_dummy_data.py && python src/check_processed.py --dir data/dummy
  ```
- Verzie v `requirements.txt` nemením. Ak niečo nejde alebo potrebujem iný balík či verziu, napíšem A.

## Git
- Vetvu nastaví vstupná kontrola (krok 0, bod 1).
- Commitujem iba: `src/convlstm.py`, `src/train_convlstm.py`, `results/pred_convlstm_*.csv`, `results/convlstm_*`
  a svoju sekciu C v `docs/rozhodnutia_a_obmedzenia.md` (pravidlo 15).
- Nikdy nemením `data/processed/`, `src/config.py`, `src/evaluate.py` ani súbory A a B. Váhy (`*.pt`) necommitujem.
- Commit s prefixom [C], push do `origin convlstm`, do `main` iba cez pull request.
- Keď A vydá novú verziu dát: `git merge origin/main` do mojej vetvy a pretrénovať.

## Pripravenosť dát
Na skutočných dátach trénuj až keď README v `main` hlási **READY – data vX** a `python src/check_processed.py`
prejde. Dovtedy `python src/make_dummy_data.py` a `--data data/dummy`. Pri štarte sa ma opýtaj, či A neposlal
upravené pravidlá k tejto verzii dát.

## Vstupná kontrola (krok 0 – kým neprejde, nerob nič iné)
1. `git fetch origin`, `git switch convlstm` (ak vetva neexistuje: `git switch -c convlstm origin/main`), `git merge origin/main`.
2. `python src/check_env.py --role C` a ukáž mi celý výstup (exit kód 0 = OK, 1 = chýba prostredie, 2 = ČAKAJ na dáta od A).
3. Zrozumiteľne vypíš, čo chýba, a navrhnuté príkazy, a opýtaj sa „Mám to nainštalovať?“. Bez môjho súhlasu nič neinštaluj; verzie z `requirements.txt` nemeň.
4. Po inštalácii spusti kontrolu znova, kým prostredie nie je kompletné.
5. Pri ČAKAJ pracuj iba na dummy dátach (kostra, testy, tréningový skript); na skutočných dátach až keď kontrola prejde bez ČAKAJ.

## Moja úloha
1. **Dataset:** okná preusporiadať na [batch, 12, F, 1, 6] (kanály = príznaky, výška 1, šírka 6 v poradí
   `config.AIRPORTS`). Cieľ [batch, 6] a maska cieľa [batch, 6] z `y_mask.npy`.
   Cieľová hodina musí ležať v danej časti. Vstupné okno (t-11..t) smie siahať do predchádzajúcej časti, lebo obsahuje iba minulosť (pravidlo 6).
   Cieľ normalizovať štatistikami z train časti (iba hodiny s `y_mask` = 1), výstup vrátiť do minút.
2. **Model:** vlastná `ConvLSTMCell` (brány cez `Conv2d` na spojení [x, h], kernel (1, k), padding (0, k//2),
   aby šírka ostala 6). 1 až 2 vrstvy, posledný skrytý stav -> `Conv2d 1x1` -> [batch, 6].
   Okrajové letiská ORD a BOS majú iba jedného suseda, čo zodpovedá trase.
3. **Test na náhodných dátach:** tvary, forward/backward, preučenie na malej vzorke.
4. **Ladenie** (max 20 konfigurácií): hidden {16, 32, 64}, šírka kernelu k {3, 5}, vrstvy {1, 2}, lr {1e-3, 5e-4},
   dropout {0, 0.2}. Maskovaný L1 loss (iba ciele s `y_mask` = 1, pravidlo 11), Adam,
   early stopping na val MAE s rovnakou maskou (patience 10).
5. **Test raz:** najlepší model podľa val MAE -> `results/pred_convlstm_h1.csv` presne vo formáte z pravidla 10,
   pre všetky cieľové hodiny testu (aj s `y_mask` = 0). Formát sa nemení, masku si `evaluate.py` načíta sám.
   Over ho: `python src/evaluate.py --baselines` musí prebehnúť bez chyby.
   Počet trénovateľných parametrov najlepšieho modelu (`sum(p.numel() for p in model.parameters() if p.requires_grad)`)
   a jeho konfiguráciu ulož do `results/convlstm_best_config.json` presne s týmito kľúčmi (schéma je v
   `config.BEST_CONFIG_SCHEMA`, nič navyše): `model` ("convlstm"), `trainable_params`, `cell` ("LSTM"), `spatial_op` ("Conv2d"), `hidden`, `layers`,
   `kernel_width`, `dropout`, `lr`, `batch_size`, `epochs_trained`, `best_val_mae`, `n_configs_tried`,
   `data_version`, `seed`.
   `best_val_mae` = val MAE v minútach s maskou y_mask = 1, `n_configs_tried` najviac 20 (pravidlo 11),
   `data_version` z `data/processed/meta.json`, `seed` = 42. Pred pushom over:
   `python src/check_env.py --role C --best-config` (exit 0 = súbor zodpovedá schéme).
6. **Ak je čas:** ablácia bez meteorologických príznakov (`config.WEATHER_FEATURES`).
   Abláciu ulož ako `results/pred_convlstm_noweather_h1.csv` so stĺpcom `model` = `convlstm_noweather`.
   `best_config.json` sa robí iba pre hlavný model.
7. **Do správy:** ConvLSTM berie trasu ako pravidelnú 1D mriežku (rovnaké vzdialenosti a váhy susedov),
   graf v GConvGRU používa váhy hrán podľa vzdialenosti.

## Zápisník – povinné zápisy pred pull requestom
Do svojej sekcie C v `docs/rozhodnutia_a_obmedzenia.md` (formát z hlavičky súboru, pravidlo 15), najneskôr v commite s predikciami:
1. výber najlepšej konfigurácie a priebeh ladenia,
2. problémy s prostredím alebo knižnicami, ak boli,
3. každá odchýlka od pravidiel alebo promptu,
4. obmedzenia modelu (predpoklad pravidelnej mriežky – rovnaké vzdialenosti a váhy susedov, dosah kernelu, LSTM vs GRU oproti GConvGRU),
5. výsledok ablácie, ak je.
`python src/check_env.py --role C --best-config` upozorní, ak je sekcia C ešte prázdna.

## Výstupy
`src/convlstm.py`, `src/train_convlstm.py`, `results/pred_convlstm_h1.csv`, tréningové krivky a tabuľka ladenia
(`results/convlstm_*`), kapitola správy: architektúra, hyperparametre, priebeh ladenia.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, loss, únik dát medzi train a test).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Ak sa odchýliš od schváleného postupu, najprv sa zastav a opýtaj sa, aj keď je dôvod dobrý; odchýlku potom zapíš do zápisníka.
- Vstupnú kontrolu zopakuj po každom `git merge origin/main`.
- Keď narazíme na podstatné rozhodnutie, obmedzenie alebo možnú otázku na obhajobu, navrhni zápis do `docs/rozhodnutia_a_obmedzenia.md` (moja sekcia) a po mojom súhlase ho pridaj do commitu.
- Po vstupnej kontrole začni `ConvLSTMCell` a testom na náhodných dátach tvaru [batch, 12, F, 1, 6].
