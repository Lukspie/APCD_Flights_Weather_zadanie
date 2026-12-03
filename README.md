# Počasie × meškania letov – GConvGRU vs ConvLSTM

Tímový projekt: vplyv počasia na meškania letov na trase ORD → DTW → CLE → PHL → LGA → BOS
a porovnanie presnosti GConvGRU a ConvLSTM pri rôznych typoch počasia.

Spoločné pravidlá sú v [`CLAUDE.md`](CLAUDE.md), úlohy jednotlivých osôb v [`prompts/`](prompts/).

## Stav dát

**Stav:** NOT READY – data v0
<!-- Keď prejde gate (prompts/prompt_A.md, sekcia Kontrola pripravenosti), zmeň na: READY – data v1 (YYYY-MM-DD) -->

| Verzia | Dátum | Čo sa zmenilo | B a C musia pretrénovať? |
| --- | --- | --- | --- |
| v0 | – | iba štruktúra repa, žiadne dáta | – |

Odkaz na dáta mimo gitu (ak sú > 50 MB): [DOPLŇ alebo zmaž]
SHA256: [DOPLŇ alebo zmaž]

## Kontrolné body

| Bod | Čo | Hodnota | Potvrdené |
| --- | --- | --- | --- |
| K1 | Obdobie dát | 2018-01-01 až 2018-12-31 UTC (lety sú iba za 2018, počasie 2016–2022 → prienik 2018) | [x] |
| K2 | URL repa | [DOPLŇ] – zatiaľ iba lokálne repo; plán: `github.com/Lukspie/APCD_Flights_Weather_zadanie` | [ ] |
| K3 | Názvy raw súborov | `data/raw/2018_flights_on_time.csv` (BTS On-Time, 3,25 GB), `data/raw/WeatherEvents_Jan2016-Dec2022.csv` (udalosti počasia, 1,1 GB), `data/raw/airports_lookup.csv`; zdroj: Downloads\Flights.zip, Downloads\WeatherEvents_Jan2016-Dec2022.csv.zip | [x] |

## Overené predpoklady (!)

| Pravidlo | Predpoklad | Výsledok overenia v dátach | Zmena pravidla? |
| --- | --- | --- | --- |
| 3 | Orezanie y na [-30, 300] min | | |
| 4 | Stĺpce príznakov existujú (teplota, vietor, viditeľnosť, zrážky) | NIE. Počasie sú udalosti: Type (Rain, Snow, Fog, Storm, Hail, Cold, Precipitation), Severity, StartTime(UTC), EndTime(UTC), Precipitation(in), AirportCode (KORD…). Teplota, vietor ani viditeľnosť nie sú. | ÁNO – potvrdené, pravidlo prepísané (CLAUDE.md, config.py) |
| 6 | Každá kategória počasia má v teste ≥ 50 vzoriek | Test 70/15/15 začína 2018-11-07 06:00 UTC. Letisko-hodiny v teste: Rain_Light 946, Snow 544, Fog 358, Rain_ModHeavy 192, Other (Storm+Hail+Cold+Precipitation) 7. | `Ine` iba informatívne; po spracovaní overiť cez check_processed.py |
| 7 | Búrka a sneh sa dajú rozpoznať, jednotky viditeľnosti a vetra, prahy | Kategórie sú priamo v stĺpci Type, prahy netreba. Storm za 2018 na 6 letiskách iba 13 udalostí, Hail 16, Cold 4 – na porovnanie príliš málo. Udalosť trvá medián 1 h (max 56 h). | ÁNO – potvrdené, pravidlo prepísané (CLAUDE.md, config.py) |
| 8 | Súradnice letísk v `src/config.py` | Nahradené hodnotami z `data/raw/airports_lookup.csv` | nie |

## Návrhy zmien pravidiel (čakajú na potvrdenie v kroku 5)

| Pravidlo | Návrh | Dopad |
| --- | --- | --- |
| 6 | „Cieľová hodina musí ležať v danej časti. Vstupné okno (t-11..t) smie siahať do predchádzajúcej časti, lebo obsahuje iba minulosť.“ | `evaluate.py` už tak funguje; všetky modely majú rovnaký počet testovacích vzoriek. V prompte B sa mení riadok „Okná nesmú prekročiť hranice častí“. |

## Štruktúra

```
data/raw/          raw datasety (NIE sú v gite)
data/processed/    spoločné súbory podľa pravidla 10 (zapisuje iba A)
data/dummy/        náhodné dáta na testovanie (NIE sú v gite)
notebooks/         01_data_prep, 02_eda_weather (A)
src/config.py      konštanty z pravidiel (letiská, graf, príznaky, prahy)
src/check_processed.py   automatická kontrola formátu dát (gate)
src/make_dummy_data.py   náhodné dáta v správnom formáte
src/evaluate.py    metriky podľa počasia + baselines + Wilcoxon
src/gconvgru.py, src/train_gconvgru.py   (B)
src/convlstm.py,  src/train_convlstm.py  (C)
results/           pred_<model>_h<horizont>.csv, grafy, eval/
```

## Inštalácia

Všetci používajú Python 3.11 vo venv a presne verzie z `requirements.txt` (pravidlo 13). Verzie mení iba A.

```bash
py -3.11 -m venv .venv                 # Linux/macOS: python3.11 -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate

# 1) torch podľa GPU – verzia 2.5.1 pre všetkých, mení sa iba CUDA build (cu121 / cu124 / cpu)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2) zvyšok presne podľa requirements.txt
pip install -r requirements.txt

# 3) overenie
python src/make_dummy_data.py --with-preds
python src/check_processed.py --dir data/dummy     # musí skončiť "FORMÁT OK"
```

torch nainštaluj **pred** `requirements.txt`, inak pip stiahne predvolený build z PyPI.

**Úplne rovnaké prostredie** (aj všetky nepriame závislosti, napr. statsmodels pod scikit-posthocs): v kroku 2
namiesto `requirements.txt` použi `pip install -r requirements-lock.txt` (vygenerované z `.venv` osoby A).
Odporúčané pri rozdieloch vo výsledkoch medzi členmi tímu.

**Kernel pre notebooky:** VS Code nájde `.venv` v koreni repa sám (vpravo hore *Select Kernel* → `.venv`).
Pre Jupyter: `python -m ipykernel install --user --name apcd-flights --display-name "Python 3.11 (.venv APCD flights)"`.
`torch_geometric` a `torch_geometric_temporal` (potrebuje B) doplní A do `requirements.txt` po nahlásení verzií od B.

## Spustenie

```bash
python src/make_dummy_data.py --with-preds          # náhodné dáta + falošné predikcie
python src/check_processed.py --dir data/dummy      # skúška validátora
python src/evaluate.py --data data/dummy --results data/dummy/results --baselines

python src/check_processed.py                       # skutočné dáta
python src/evaluate.py --baselines                  # skutočné vyhodnotenie
```

## Vetvy

| Vetva | Osoba |
| --- | --- |
| `data-analysis` | A |
| `gconvgru` | B |
| `convlstm` | C |

Do `main` iba cez pull request.
