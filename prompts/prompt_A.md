# Prompt A – dáta, analýza počasia, vyhodnotenie (pre Claude Code v tomto repe)

Spoločné pravidlá, kontrolný režim a vetvy sú v `CLAUDE.md` (načíta sa automaticky). Ja som **osoba A**.
Pracuj vo vetve `data-analysis`. Plná verzia promptu (aj pre claude.ai chat) je v dokumente tímu.

## Čo už v repe je
- `src/config.py` – konštanty z pravidiel (letiská, graf, príznaky, prahy, split). Keď sa pravidlo zmení, meň ho tu.
- `src/check_processed.py` – automatická časť gate (pravidlo 10). Dopĺňaj kontroly, ak pribudnú pravidlá.
- `src/make_dummy_data.py` – náhodné dáta v správnom formáte pre B a C.
- `src/evaluate.py` – MAE/RMSE podľa počasia, letiska a kombinácie, baselines (`--baselines`), Wilcoxon.

## Moja úloha
1. **Kontrolné body:** K1 (2018) a K3 (súbory v `data/raw/`) sú doplnené a K1 je potvrdené. Opýtaj sa ma na K2 (URL repa) a nechaj si potvrdiť K3. Zapíš ich do `CLAUDE.md` a `README.md`.
2. **Ukážka dát:** prezri si raw súbory v `data/raw/` sám (sú veľké: lety 3,25 GB, počasie 1,1 GB – čítaj po častiach alebo iba potrebné stĺpce cez `usecols`, filtruj na 6 letísk a rok 2018). Ukáž mi hlavičky, typy a počty riadkov. Názvy stĺpcov si nevymýšľaj.
3. **Overenie (!) predpokladov:** pravidlá 4, 7 a 8 sú už overené a prepísané (pozri README). Zostáva pravidlo 3 (orezanie y – percentily meškaní na 6 letiskách) a pravidlo 6 (počty kategórií v teste po spracovaní). Pre každý ukáž dôkaz, zapíš výsledok do README a ak treba, navrhni zmenu. Po mojom potvrdení uprav `config.py`, `CLAUDE.md` a vypíš, čo treba zmeniť v promptoch B a C.
4. **Príprava dát** v `notebooks/01_data_prep.ipynb` (ťažšiu logiku daj do `src/prepare_data.py`, notebook ju volá):
   - lety: filter Origin/Dest na 6 letísk, prevod `FlightDate` + `CRSDepTime` (resp. `CRSArrTime`) z lokálneho času na UTC podľa `config.AIRPORT_TZ`, bez zrušených a odklonených, agregácia letisko × hodina (pravidlá 2, 3);
   - počasie: filter `AirportCode` na `config.WEATHER_AIRPORT_CODES` a rok 2018, rozpad udalostí na hodiny podľa prekryvu [Start, End) s [h, h+1), príznaky podľa `config.EVENT_TYPE_TO_FEATURE` a `config.SEVERITY_LEVEL`, kategória cez `config.weather_category()` (pravidlá 4, 7);
   - úplný hodinový rad 2018 × 6 letísk (chýbajúce hodiny doplniť podľa pravidla 3), z-score z train časti, súbory do `data/processed/` (pravidlo 10). `meta.json` musí mať `data_version`. Graf ber z `config.build_graph()`.
5. **Kontrola:** `python src/check_processed.py` bez FAIL. Každý WARN so mnou prejdi.
6. **Zverejnenie** (pravidlo 14): skontroluj veľkosti (nad 50 MB -> Git LFS: `git lfs install`, `git lfs track "data/processed/*.npy"`, commitni aj `.gitattributes`; alebo disk + odkaz a SHA256 v README a `data/processed/*.npy` do `.gitignore`). Commit s prefixom [A], push do `origin data-analysis`, pull request do `main`.
7. **Analýza vplyvu počasia** v `notebooks/02_eda_weather.ipynb`: meškanie podľa kategórie a letiska (heatmapa), denný profil podľa počasia, šírenie meškania po trase (krížová korelácia susedných letísk, posun 0 až 6 h, dobré vs zlé počasie), Kruskal-Wallis + Dunn post-hoc. Využi aj stĺpec `WeatherDelay` (minúty meškania, ktoré aerolinky pripísali počasiu) a porovnaj ho s našimi kategóriami.
8. **Baselines:** `python src/evaluate.py --baselines`.
9. **Finále:** keď B a C pushnú `results/pred_*.csv`, spusti `python src/evaluate.py`, priprav grafy (MAE podľa počasia pre GConvGRU, ConvLSTM, baselines) a interpretáciu.

## Kontrola pripravenosti (gate) – pred pushom do main a pred tým, ako B a C začnú
Prejdi so mnou každý bod a ukáž dôkaz:
- [ ] K1, K2, K3 doplnené a potvrdené.
- [ ] Každý (!) predpoklad overený v dátach, výsledok zapísaný v README.
- [ ] `python src/check_processed.py` bez FAIL.
- [ ] Každá kategória počasia má v teste aspoň 50 vzoriek, alebo je dohodnuté iné delenie.
- [ ] README: verzia dát, tabuľka verzií, prípadne odkaz na disk alebo LFS a SHA256.
- [ ] `git status` čistý, žiadne raw dáta ani tokeny; `data-analysis` pushnutá, PR do `main` zmergovaný.

Až keď je všetko splnené, zmeň v README stav na **READY – data vX** a napíš mi to. Ak sa niektoré pravidlo
zmenilo, vypíš presne, ktoré riadky v promptoch B a C a v `CLAUDE.md` sa menia, a navrhni nový text.
B a C dostanú upravené prompty spolu so správou READY.

## Ako mi pomáhať
- Postupuj po krokoch, po každom navrhni kontrolu (tvary, počty, NaN, časové medzery).
- Ak by niečo porušilo pravidlá, upozorni ma. Nemeň to potichu.
- Commituj po logických krokoch, pred commitom skontroluj `git status` a veľkosti súborov.
