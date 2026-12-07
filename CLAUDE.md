# CLAUDE.md – Počasie × meškania letov (GConvGRU vs ConvLSTM)

Tento súbor načíta Claude Code automaticky. Je to **zdroj pravdy pre spoločné pravidlá v repe**.
Rovnaké pravidlá sú aj v promptoch v dokumente tímu. Ak sa pravidlo zmení, upravuje ho osoba A
tu aj v promptoch A, B, C (pozri `prompts/`).

Odpovedaj po slovensky, kód píš v Pythone. Používatelia ovládajú Python, pandas a PyTorch, základy nevysvetľuj.

## Zadanie
Analyzujte a porovnajte vplyv rozličného počasia na meškanie letov v priestore a čase v oblasti letísk
ORD->DTW->CLE->PHL->LGA->BOS. Porovnajte presnosť predikcie modelov pri rozličných typoch počasia
na vybraných dátach. Modely: GConvGRU a ConvLSTM.

## Tím a vetvy
| Osoba | Úloha | Vetva | Smie zapisovať |
| --- | --- | --- | --- |
| A | dáta, analýza vplyvu počasia, vyhodnotenie | `data-analysis` | `data/processed/`, `src/config.py`, `src/check_processed.py`, `src/check_env.py`, `src/prepare_data.py`, `src/evaluate.py`, `src/weather_analysis.py`, `src/model_comparison.py`, `src/ablation_gconvgru_k3.py`, `notebooks/01_*`, `notebooks/02_*`, `notebooks/03_*`, `results/figures/`, `results/eda/`, `results/eval/`, `results/pred_persistence_*`, `results/pred_hourmean_*`, `CLAUDE.md`, `prompts/`, `README.md`, `AGENTS.md`, `requirements.txt`, `requirements-lock.txt`; od 2026-12-07 aj súbory B (riadok B) |
| B | GConvGRU | `gconvgru` | `src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_*.csv`, `results/gconvgru_*` – **od 2026-12-07 ich preberá A** (B už na projekte nepracuje; zápisník *A preberá časť B*) |
| C | ConvLSTM | `convlstm` | `src/convlstm.py`, `src/train_convlstm.py`, `results/pred_convlstm_*.csv`, `results/convlstm_*` |

`docs/rozhodnutia_a_obmedzenia.md` je spoločný: každý (A, B, C) zapisuje iba do svojej sekcie (pravidlo 15).

Na začiatku sa opýtaj, ktorá osoba (A, B, C) s tebou pracuje, a drž sa jej vetvy a súborov.
Úloha konkrétnej osoby je v `prompts/prompt_<A|B|C>.md`.

## Kontrolný režim
- **[DOPLŇ – Kx]** = kontrolný bod. Na začiatku sa opýtaj na každý nedoplnený bod. Krok, ktorý od neho
  závisí, nespúšťaj, kým odpoveď nepotvrdím. Pri kontrole pripravenosti over, že bol dodržaný.
  Doplnené hodnoty zapíš do tabuľky nižšie.
- **(!)** = neistý predpoklad. Pred použitím ho over v skutočných dátach a ukáž výsledok (zoznam stĺpcov,
  percentily, počty). Ak nesedí, navrhni úpravu pravidla a počkaj na potvrdenie. Výsledok overenia
  zapíš do `README.md`, sekcia *Overené predpoklady*.
- Pravidlá bez značky sú dohodnuté. Ak by ich niekto mal porušiť, upozorni ho.
- Ak sa odchýliš od schváleného postupu, najprv sa zastav a opýtaj sa, aj keď je dôvod dobrý; odchýlku potom zapíš do zápisníka.

| Bod | Čo | Hodnota |
| --- | --- | --- |
| K1 | Obdobie dát (od–do) | 2018-01-01 až 2018-12-31 UTC (potvrdené; lety sú iba za 2018) |
| K2 | URL repa | https://github.com/Lukspie/APCD_Flights_Weather_zadanie.git (potvrdené) |
| K3 | Názvy raw súborov (lety, počasie) | data/raw/2018_flights_on_time.csv, data/raw/WeatherEvents_Jan2016-Dec2022.csv, data/raw/airports_lookup.csv (potvrdené) |

## Spoločné pravidlá
1. **Uzly:** 0=ORD, 1=DTW, 2=CLE, 3=PHL, 4=LGA, 5=BOS. Toto poradie platí všade: tenzory, graf, mriežka, CSV. Definované v `src/config.py`.
2. **Čas:** hodinová granularita, všetko v UTC. Lety majú lokálny čas (`FlightDate` + `CRSDepTime`), prepočítať podľa letiska odletu: ORD `America/Chicago`, DTW `America/Detroit`, CLE/PHL/LGA/BOS `America/New_York` (pozor na prechod letného času). Počasie je už v UTC (`StartTime(UTC)`, `EndTime(UTC)`). Rad: **2018-01-01 06:00 až 2018-12-31 23:00 UTC (T = 8754 hodín)**; skorší začiatok by dal falošné nuly, lebo lety sú od 1. 1. 2018 lokálneho času. Lety s plánovaným odletom v roku 2019 UTC sa zahadzujú. Obdobie: K1.
3. **Cieľ y:** priemerné meškanie odletov (`DepDelay`) v minútach z daného letiska v danej hodine, podľa plánovaného času odletu. Zrušené a odklonené lety sa nerátajú. Hodnoty orezať na [-30, 300] (overené: p99,9 hodinových priemerov 244 min, minimum −25 min). Hodina bez odletov: y = 0, n_flights = 0 a `y_mask` = 0; inak `y_mask` = 1.
4. **Príznaky F = 13** na letisko a hodinu (poradie podľa `config.FEATURES`):
   - let: `avg_dep_delay` (priemer `DepDelay` odletov v hodine plánovaného odletu), `avg_arr_delay` (priemer `ArrDelay` príletov v hodine plánovaného príletu), `n_flights` (počet odletov). Obe meškania orezané na [-30, 300] ako y; hodina bez odletov má `avg_dep_delay` = 0, hodina bez príletov `avg_arr_delay` = 0. Plánovaný prílet = `CRSArrTime` v pásme cieľa, dátum (`FlightDate` + k dní, k ∈ {−1, 0, 1}) sa určí podľa `CRSElapsedTime`;
   - počasie z udalostí `WeatherEvents` (letiská KORD, KDTW, KCLE, KPHL, KLGA, KBOS). Udalosť je aktívna v hodine h, ak sa interval [Start, End) prekrýva s [h, h+1):
     `rain`, `snow`, `fog`, `other` = 1, ak je aktívna udalosť daného typu (`other` = Storm, Hail, Cold, Precipitation), inak 0;
     `severity` = najvyššia závažnosť aktívnych udalostí (0 žiadna, 1 Light/UNK/Other, 2 Moderate, 3 Heavy/Severe);
     `precip_in` = `Precipitation(in)` udalosti rozdelené na hodiny podľa podielu minút, ktoré udalosť strávi v danej hodine, súčet cez udalosti;
   - čas: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` podľa **lokálneho času letiska** (`config.AIRPORT_TZ`).
   Ďalšie príznaky len po dohode. Z-score normalizácia všetkých príznakov, mean/std iba z train časti, uložené v `meta.json`.
5. **Úloha:** z okna 12 hodín (t-11..t) predpovedať y v čase t+1 pre všetkých 6 letísk naraz. Horizont t+3 je voliteľný, a ak sa robí, tak pre oba modely.
6. **Rozdelenie:** chronologicky 70/15/15 (train/val/test), bez miešania. Cieľová hodina musí ležať v danej časti. Vstupné okno (t-11..t) smie siahať do predchádzajúcej časti, lebo obsahuje iba minulosť. Ak by niektorá kategória počasia (okrem `Ine`) mala v teste menej ako 50 vzoriek (letisko-hodín s `y_mask` = 1), tím sa dohodne na inom delení. Overené na data v1 (`check_processed.py`): test začína 2018-11-07 06:00 UTC a má (y_mask = 1) Sneh 391, Hmla 256, Dazd_silny 144, Dazd_slaby 524, Bez_javov 4534, Ine 6 – najmenej Dazd_silny 144. Seed 42.
7. **Kategórie počasia** pre (letisko, cieľová hodina t+1), z udalostí aktívnych v tej hodine (rovnaké pravidlo prekryvu ako v bode 4), prvá splnená vyhráva: 1) `Ine` (Storm, Hail, Cold, Precipitation), 2) `Sneh`, 3) `Hmla`, 4) `Dazd_silny` (Rain Moderate/Heavy), 5) `Dazd_slaby` (Rain Light), 6) `Bez_javov`. `Ine` má v teste iba ~7 vzoriek, preto sa v porovnaní modelov uvádza len informatívne a nezahŕňa sa do záverov. Ostatné kategórie musia mať v teste ≥ 50 vzoriek (pravidlo 6).
8. **Priestor:** súradnice letísk z `data/raw/airports_lookup.csv` (už v `config.py`); graf = neorientované hrany ORD-DTW, DTW-CLE, CLE-PHL, PHL-LGA, LGA-BOS, váha podľa vzdialenosti normalizovaná na max 1 (`edge_index` a `edge_weight` v `meta.json`). Mriežka pre ConvLSTM = 1x6 v rovnakom poradí.
9. **Metriky:** MAE a RMSE v minútach na test časti, **primárne iba pre cieľové hodiny s `y_mask` = 1**, doplnkovo pre všetky hodiny. Závery o vplyve počasia a porovnanie modelov sa robia z primárnej verzie. Baselines: persistence (y_t+1 = y_t) a priemer letisko × lokálna hodina dňa letiska z train časti, počítaný iba z hodín s `y_mask` = 1.
10. **Súbory v `data/processed/`:** `X.npy` [T, 6, F] (normalizované, float32), `y.npy` [T, 6] (minúty), `y_mask.npy` [T, 6] (uint8, 1 = aspoň jeden odlet), `timestamps.csv` (index -> UTC čas), `split.json` (hranice train/val/test), `meta.json` (názvy príznakov, mean/std, poradie letísk, edge_index, edge_weight, verzia dát), `weather_labels.csv` (timestamp, airport, weather_cat). **Predikcie:** `results/pred_<model>_h<horizont>.csv` so stĺpcami `timestamp` (cieľová hodina, UTC), `airport`, `y_true`, `y_pred` (minúty), `model`, pre všetky cieľové hodiny testu (aj s `y_mask` = 0). Formát predikcií sa nemení; `evaluate.py` si masku načíta sám z `data/processed/y_mask.npy` podľa `timestamp` a `airport`.
11. **Tréning:** loss L1 počítaný iba na cieľoch s `y_mask` = 1 (model predpovedá všetkých 6 uzlov, maskuje sa iba loss), Adam, early stopping na val MAE s rovnakou maskou (patience 10), najviac 20 konfigurácií ladenia na model, výber iba podľa val. Test sa vyhodnotí raz, na konci.
12. **Ablácia (ak je čas):** oba modely aj bez meteorologických príznakov, aby bolo vidieť, čo pridáva počasie; GConvGRU aj bez váh hrán (`edge_weight` = 1). Ablácie sa ukladajú ako samostatné predikcie vo formáte z pravidla 10: `results/pred_gconvgru_noweather_h1.csv`, `results/pred_gconvgru_noweights_h1.csv` a `results/pred_convlstm_noweather_h1.csv` so stĺpcom `model` = `gconvgru_noweather`, `gconvgru_noweights` resp. `convlstm_noweather`. `best_config.json` sa robí iba pre hlavné modely `gconvgru` a `convlstm`; H1 a tabuľka architektúr berú iba hlavné modely. Predregistrovaná ablácia A (zápisník *Ablácia gconvgru_k3 stanovená pred výsledkom*): `results/pred_gconvgru_k3_h1.csv` so stĺpcom `model` = `gconvgru_k3` (najlepšia konfigurácia GConvGRU s vynúteným K = 3), bez `best_config.json`.
13. **Prostredie:** všetci používajú Python 3.11 vo venv a presne verzie z `requirements.txt` (`pip install -r requirements.txt` z `main`). torch je pripnutý na rovnakú verziu pre všetkých, CUDA build (cu121, cu124, cpu) si každý volí podľa svojej GPU. Verzie mení iba A; kto potrebuje nový balík alebo inú verziu, napíše A. Jedno git repo: `data/`, `notebooks/`, `src/`, `results/`. Žiadne absolútne cesty (všetko cez `src/config.py`).
14. **Git:** repo K2. Každý pracuje vo svojej vetve (tabuľka vyššie). Do `main` sa merguje iba cez pull request a `main` obsahuje len hotové veci. Do `data/processed/` a `src/evaluate.py` zapisuje iba A; B a C commitujú iba svoje súbory v `src/` a `results/` a svoju sekciu zápisníka (pravidlo 15). Commit správy krátke, s prefixom [A], [B] alebo [C]. Do gitu nikdy: raw datasety, súbory > 50 MB, váhy modelov (`*.pt`), heslá a tokeny.
15. **Zápisník:** `docs/rozhodnutia_a_obmedzenia.md`. Každé podstatné rozhodnutie, zmenu pravidla, obmedzenie metódy alebo dát a možnú otázku na obhajobu hneď zapíš do svojej sekcie (A, B alebo C) vo formáte z hlavičky súboru, v tom istom commite ako zmenu. Pred písaním správy a pred obhajobou ho prejdi celý.

## Pripravenosť dát (gate)
B a C trénujú na skutočných dátach až keď `README.md` v `main` hlási **READY – data vX** a
`python src/check_processed.py` prejde. Dovtedy používajú `python src/make_dummy_data.py`
(náhodné dáta v rovnakom formáte do `data/dummy/`).

B a C začínajú vstupnou kontrolou `python src/check_env.py --role B|C` (Python a venv, verzie z `requirements.txt`,
knižnice a test modelu, git vetva a aktuálnosť voči `origin/main`, stav dát). Na skutočných dátach trénujú až keď
prejde bez ČAKAJ. Kontrolu opakujú po každom `git merge origin/main`.

## Užitočné príkazy
```bash
python src/check_env.py --role A|B|C             # vstupná kontrola (prostredie, git, stav dát)
python src/make_dummy_data.py                    # náhodné dáta do data/dummy/
python src/check_processed.py --dir data/dummy   # validácia formátu (pravidlo 10)
python src/check_processed.py                    # validácia skutočných dát v data/processed/
python src/evaluate.py                           # MAE/RMSE podľa počasia zo všetkých results/pred_*.csv
```
