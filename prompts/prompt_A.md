# Prompt A – dáta, analýza počasia, vyhodnotenie (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba A**.
Pracuj vo vetve `data-analysis`. Plná verzia promptu (aj pre claude.ai chat) je v dokumente tímu.

## Čo už v repe je
- `src/config.py` – konštanty z pravidiel (letiská, graf, príznaky, prahy, split). Keď sa pravidlo zmení, meň ho tu.
- `src/check_processed.py` – automatická časť gate (pravidlo 10). Dopĺňaj kontroly, ak pribudnú pravidlá.
- `src/make_dummy_data.py` – náhodné dáta v správnom formáte pre B a C.
- `src/check_env.py` – vstupná kontrola pre B a C (a A pred READY): prostredie, git, stav dát. Nič neinštaluje.
- `src/prepare_data.py` + `notebooks/01_data_prep.ipynb` – spracovanie raw dát do `data/processed/`.
- `src/evaluate.py` – MAE/RMSE podľa počasia, letiska a kombinácie, baselines (`--baselines`), Wilcoxon.

## Moja úloha
1. **Kontrolné body:** K1 (2018) a K3 (súbory v `data/raw/`) sú doplnené a K1 je potvrdené. Opýtaj sa ma na K2 (URL repa) a nechaj si potvrdiť K3. Zapíš ich do `CLAUDE.md` a `README.md`.
2. **Ukážka dát:** prezri si raw súbory v `data/raw/` sám (sú veľké: lety 3,25 GB, počasie 1,1 GB – čítaj po častiach alebo iba potrebné stĺpce cez `usecols`, filtruj na 6 letísk a rok 2018). Ukáž mi hlavičky, typy a počty riadkov. Názvy stĺpcov si nevymýšľaj.
3. **Overenie (!) predpokladov:** pravidlá 3, 4, 7 a 8 sú overené a prepísané (pozri README). Pravidlo 6 je overené na data v1 (najmenej Dazd_silny 144 letisko-hodín s `y_mask` = 1 v teste). Pri novej verzii dát ho znova overí `check_processed.py`.
4. **Príprava dát** v `notebooks/01_data_prep.ipynb` (ťažšiu logiku daj do `src/prepare_data.py`, notebook ju volá):
   - lety: filter Origin/Dest na 6 letísk, prevod `FlightDate` + `CRSDepTime` z lokálneho času na UTC podľa `config.AIRPORT_TZ`; plánovaný prílet v UTC = plánovaný odlet v UTC + `CRSElapsedTime` (nie z `CRSArrTime`, ten má dátum dňa odletu); bez zrušených a odklonených, agregácia letisko × hodina (pravidlá 2, 3);
   - počasie: filter `AirportCode` na `config.WEATHER_AIRPORT_CODES` a rok 2018, rozpad udalostí na hodiny podľa prekryvu [Start, End) s [h, h+1), príznaky podľa `config.EVENT_TYPE_TO_FEATURE` a `config.SEVERITY_LEVEL`, kategória cez `config.weather_category()` (pravidlá 4, 7);
   - úplný hodinový rad `config.PERIOD` (2018-01-01 06:00 až 2018-12-31 23:00 UTC, T = 8754) × 6 letísk, lety s odletom v roku 2019 UTC zahodiť; hodiny bez odletov: y = 0, n_flights = 0, `y_mask` = 0 (pravidlo 3); z-score z train časti, súbory do `data/processed/` vrátane `y_mask.npy` (pravidlo 10). `meta.json` musí mať `data_version`. Graf ber z `config.build_graph()`.
5. **Kontrola:** `python src/check_processed.py` bez FAIL. Každý WARN so mnou prejdi.
6. **Zverejnenie** (pravidlo 14): skontroluj veľkosti (nad 50 MB -> Git LFS: `git lfs install`, `git lfs track "data/processed/*.npy"`, commitni aj `.gitattributes`; alebo disk + odkaz a SHA256 v README a `data/processed/*.npy` do `.gitignore`). Commit s prefixom [A], push do `origin data-analysis`, pull request do `main`.
7. **Analýza vplyvu počasia** v `notebooks/02_eda_weather.ipynb`: meškanie podľa kategórie a letiska (heatmapa), denný profil podľa počasia, šírenie meškania po trase (krížová korelácia susedných letísk, posun 0 až 6 h, dobré vs zlé počasie), Kruskal-Wallis + Dunn post-hoc. Využi aj stĺpec `WeatherDelay` (minúty meškania, ktoré aerolinky pripísali počasiu) a porovnaj ho s našimi kategóriami.
   Pridaj podiel zrušených letov podľa kategórie počasia a letiska (iba analýza, ako príznak ho nepridávaj). Snehové dni s `y_mask` = 0 (všetky lety zrušené, napr. 2018-01-04, 2018-03-02, 2018-03-13, 2018-03-21) sú najsilnejší dopad počasia a v analýze nesmú chýbať.
8. **Baselines:** `python src/evaluate.py --baselines` (hourmean iba z hodín s `y_mask` = 1, persistence bez zmeny).
9. **Finále:** keď B a C pushnú `results/pred_*.csv`, spusti `python src/evaluate.py`, priprav grafy (MAE podľa počasia pre GConvGRU, ConvLSTM, baselines; primárne `y_mask` = 1, všetky hodiny doplnkovo) a interpretáciu.
   Do porovnania modelov patrí aj tabuľka architektúr: počet trénovateľných parametrov GConvGRU a ConvLSTM (najlepšia konfigurácia podľa val), typ bunky (GRU / LSTM), priestorová operácia (ChebConv s váhami hrán / Conv2d na mriežke 1×6), hidden, počet vrstiev, K resp. šírka kernelu. Podklady dodajú B a C (zápisník: *Modely sa líšia nielen priestorom, ale aj rekurentnou bunkou*).

## Kontrola pripravenosti (gate) – pred pushom do main a pred tým, ako B a C začnú
Prejdi so mnou každý bod a ukáž dôkaz:
- [ ] K1, K2, K3 doplnené a potvrdené.
- [ ] Každý (!) predpoklad overený v dátach, výsledok zapísaný v README.
- [ ] `python src/check_processed.py` bez FAIL.
- [ ] `python src/check_env.py --role A` prejde bez FAIL. Po prepnutí na READY musí `check_env.py` pre B aj C hlásiť stav dát OK.
- [ ] Každá kategória počasia má v teste aspoň 50 vzoriek, alebo je dohodnuté iné delenie.
- [ ] README: verzia dát, tabuľka verzií, prípadne odkaz na disk alebo LFS a SHA256.
- [ ] Zápisník `docs/rozhodnutia_a_obmedzenia.md`, sekcia A, zodpovedá aktuálnym pravidlám a dátam.
- [ ] `git status` čistý, žiadne raw dáta ani tokeny; `data-analysis` pushnutá, PR do `main` zmergovaný.

Až keď je všetko splnené, zmeň v README stav na **READY – data vX** a napíš mi to. Ak sa niektoré pravidlo
zmenilo, vypíš presne, ktoré riadky v promptoch B a C a v `CLAUDE.md` sa menia, a navrhni nový text.
B a C dostanú upravené prompty spolu so správou READY.

## Posudzovanie pull requestov od B a C
Pri každom PR od B alebo C so mnou prejdi tento zoznam a pri každom bode ukáž dôkaz, skôr než PR zmergujem:
- [ ] Predikcie vo formáte z pravidla 10 (`timestamp`, `airport`, `y_true`, `y_pred`, `model`) pre všetky cieľové hodiny testu (aj s `y_mask` = 0); `python src/evaluate.py` prebehne bez POZOR pri hlavných modeloch.
- [ ] `python src/check_env.py --role B|C --best-config` bez chyby (exit 0) a bez upozornenia na prázdnu sekciu zápisníka.
- [ ] Povinné zápisy v ich sekcii zápisníka (prompt B/C, sekcia *Zápisník – povinné zápisy pred pull requestom*).
- [ ] Žiadne zmeny mimo ich súborov: `git diff --stat origin/main...origin/<vetva>` obsahuje iba súbory z tabuľky vlastníctva v `CLAUDE.md` a ich sekciu zápisníka.
- [ ] Ablácie podľa konvencie z pravidla 12 (názvy súborov a hodnoty stĺpca `model`), `best_config.json` iba pre hlavný model.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, počty, NaN, časové medzery).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Ak sa odchýliš od schváleného postupu, najprv sa zastav a opýtaj sa, aj keď je dôvod dobrý; odchýlku potom zapíš do zápisníka.
- Keď narazíme na podstatné rozhodnutie, obmedzenie alebo možnú otázku na obhajobu, navrhni zápis do `docs/rozhodnutia_a_obmedzenia.md` (moja sekcia) a po mojom súhlase ho pridaj do commitu.
- Commituj po logických krokoch, pred commitom skontroluj `git status` a veľkosti súborov.
