# Prompt B – GConvGRU (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba B**.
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
- Commitujem iba: `src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_*.csv`, `results/gconvgru_*`
  a svoju sekciu B v `docs/rozhodnutia_a_obmedzenia.md` (pravidlo 15).
- Nikdy nemením `data/processed/`, `src/config.py`, `src/evaluate.py` ani súbory A a C. Váhy (`*.pt`) necommitujem.
- Commit s prefixom [B], push do `origin gconvgru`, do `main` iba cez pull request.
- Keď A vydá novú verziu dát: `git merge origin/main` do mojej vetvy a pretrénovať.

## Pripravenosť dát
Na skutočných dátach trénuj až keď README v `main` hlási **READY – data vX** a `python src/check_processed.py`
prejde. Dovtedy `python src/make_dummy_data.py` a `--data data/dummy`. Pri štarte sa ma opýtaj, či A neposlal
upravené pravidlá k tejto verzii dát.

## Vstupná kontrola (krok 0 – kým neprejde, nerob nič iné)
1. `git fetch origin`, `git switch gconvgru` (ak vetva neexistuje: `git switch -c gconvgru origin/main`), `git merge origin/main`.
2. `python src/check_env.py --role B` a ukáž mi celý výstup (exit kód 0 = OK, 1 = chýba prostredie, 2 = ČAKAJ na dáta od A).
3. Zrozumiteľne vypíš, čo chýba, a navrhnuté príkazy, a opýtaj sa „Mám to nainštalovať?“. Bez môjho súhlasu nič neinštaluj; verzie z `requirements.txt` nemeň.
4. Po inštalácii spusti kontrolu znova, kým prostredie nie je kompletné.
5. `torch_geometric` a `torch_geometric_temporal` kompatibilné s torch z `requirements.txt` nainštaluj po mojom súhlase,
   **tak, aby sa nezmenila verzia torch** (pravidlo 13):
   - najprv pozri plán inštalácie (`pip install … --dry-run`); ak by pip chcel torch zmeniť, zastav sa, opýtaj sa ma
     a navrhni inštaláciu s `--no-deps` alebo z PyG wheel indexu pre torch 2.5.1
     (`-f https://data.pyg.org/whl/torch-2.5.0+cu121.html`, resp. `+cu124` / `+cpu` podľa tvojho buildu torch),
   - po inštalácii over `pip show torch` (verzia 2.5.1) a spusti `python src/check_env.py --role B` znova
     (ak sa torch zmenil, kontrola hlási FAIL „torch po inštalácii PyG“ a navrhne opravu),
   - hneď po prejdení vstupnej kontroly (test GConvGRU OK), ešte pred tréningom, priprav správu pre A s riadkami
     `balík==verzia` (blok PRIPOMIENKA z `check_env.py`) a presným inštalačným príkazom, ktorým si knižnice
     nainštaloval (vrátane `--index-url` / `-f`); A ich pripne do `requirements.txt`.
   Ak `torch_geometric_temporal` nepôjde rozbehnúť, navrhni záložný postup – GConvGRU ručne cez
   `torch_geometric.nn.ChebConv` – a zapíš to do zápisníka (sekcia B).
6. Pri ČAKAJ pracuj iba na dummy dátach (kostra, testy, tréningový skript); na skutočných dátach až keď kontrola prejde bez ČAKAJ.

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
   Počet trénovateľných parametrov najlepšieho modelu (`sum(p.numel() for p in model.parameters() if p.requires_grad)`)
   a jeho konfiguráciu ulož do `results/gconvgru_best_config.json` presne s týmito kľúčmi (schéma je v
   `config.BEST_CONFIG_SCHEMA`, nič navyše): `model` ("gconvgru"), `trainable_params`, `cell` ("GRU"), `spatial_op` ("ChebConv"), `hidden`, `layers`, `K`,
   `edge_weight` (true/false), `dropout`, `lr`, `batch_size`, `epochs_trained`, `best_val_mae`, `n_configs_tried`,
   `data_version`, `seed`.
   `best_val_mae` = val MAE v minútach s maskou y_mask = 1, `n_configs_tried` najviac 20 (pravidlo 11),
   `data_version` z `data/processed/meta.json`, `seed` = 42. Pred pushom over:
   `python src/check_env.py --role B --best-config` (exit 0 = súbor zodpovedá schéme).
6. **Ak je čas:** ablácia bez meteorologických príznakov (`config.WEATHER_FEATURES`), graf s váhami vs bez.
   Ablácie ukladaj ako samostatné súbory `results/pred_gconvgru_noweights_h1.csv` a
   `results/pred_gconvgru_noweather_h1.csv` so stĺpcom `model` = `gconvgru_noweights` resp. `gconvgru_noweather`.
   `best_config.json` sa robí iba pre hlavný model.

## Zápisník – povinné zápisy pred pull requestom
Do svojej sekcie B v `docs/rozhodnutia_a_obmedzenia.md` (formát z hlavičky súboru, pravidlo 15), najneskôr v commite s predikciami:
1. výber najlepšej konfigurácie a priebeh ladenia (počet konfigurácií, val MAE, prečo táto),
2. verzie knižníc a problémy s nimi (`torch_geometric`, `torch_geometric_temporal`, prípadne záloha cez ChebConv),
3. každá odchýlka od pravidiel alebo promptu,
4. obmedzenia modelu (dosah K na grafe so 6 uzlami, GRU vs LSTM oproti ConvLSTM),
5. výsledky ablácií, ak sú.
`python src/check_env.py --role B --best-config` upozorní, ak je sekcia B ešte prázdna.

## Výstupy
`src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_h1.csv`, tréningové krivky a tabuľka ladenia
(`results/gconvgru_*`), kapitola správy: architektúra, hyperparametre, priebeh ladenia.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, loss, únik dát medzi train a test).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Ak sa odchýliš od schváleného postupu, najprv sa zastav a opýtaj sa, aj keď je dôvod dobrý; odchýlku potom zapíš do zápisníka.
- Vstupnú kontrolu zopakuj po každom `git merge origin/main`.
- Keď narazíme na podstatné rozhodnutie, obmedzenie alebo možnú otázku na obhajobu, navrhni zápis do `docs/rozhodnutia_a_obmedzenia.md` (moja sekcia) a po mojom súhlase ho pridaj do commitu.
- Po vstupnej kontrole začni kostrou modelu a testom na náhodných dátach tvaru [batch, 12, 6, F].
