# Počasie × meškania letov – GConvGRU vs ConvLSTM

Tímový projekt: vplyv počasia na meškania letov na trase ORD → DTW → CLE → PHL → LGA → BOS
a porovnanie presnosti GConvGRU a ConvLSTM pri rôznych typoch počasia.

Spoločné pravidlá sú v [`CLAUDE.md`](CLAUDE.md), úlohy jednotlivých osôb v [`prompts/`](prompts/).
Rozhodnutia, obmedzenia a otázky na obhajobu: [`docs/rozhodnutia_a_obmedzenia.md`](docs/rozhodnutia_a_obmedzenia.md).

## Stav dát

**Stav:** READY – data v1 (2026-12-03)
<!-- Nová verzia dát: zvýš vX tu aj v meta.json (data_version), pridaj riadok do tabuľky a prejdi gate znova. -->

| Verzia | Dátum | Čo sa zmenilo | B a C musia pretrénovať? |
| --- | --- | --- | --- |
| v0 | – | iba štruktúra repa, žiadne dáta | – |
| v1 | 2026-12-03 | prvé skutočné dáta: 2018-01-01 06:00 až 2018-12-31 23:00 UTC (T = 8754) × 6 letísk, F = 13 príznakov (z-score z train), y orezané na [−30, 300] + `y_mask`, split 70/15/15 (test od 2018-11-07 06:00 UTC), `weather_labels.csv`; `check_processed.py` bez FAIL a bez WARN | áno – B a C trénujú na v1 (dovtedy iba dummy dáta) |

Dáta sú priamo v gite v `data/processed/` (7 súborov, spolu ~5 MB, najväčší `X.npy` 2,6 MB) – odkaz na disk, Git LFS ani SHA256 netreba.

## Baselines – laťka pre modely (data v1, test)

`python src/evaluate.py --baselines`, primárne metriky (y_mask = 1, 5855 letisko-hodín):

| model | MAE | RMSE |
| --- | --- | --- |
| **persistence** (y_t+1 = y_t) | **9,91** | **18,98** |
| hourmean (letisko × lokálna hodina z train) | 13,81 | 23,28 |

**Laťka: persistence MAE 9,91 min.** GConvGRU a ConvLSTM ju majú porážať, hlavne pri snehu (persistence 15,05 min,
n = 391) a silnom daždi (16,74 min, n = 144), kde je chyba najvyššia. Podrobné tabuľky (aj `_all_hours`) sú v `results/eval/`.

## Kontrolné body

| Bod | Čo | Hodnota | Potvrdené |
| --- | --- | --- | --- |
| K1 | Obdobie dát | 2018-01-01 až 2018-12-31 UTC (lety sú iba za 2018, počasie 2016–2022 → prienik 2018) | [x] |
| K2 | URL repa | https://github.com/Lukspie/APCD_Flights_Weather_zadanie.git | [x] |
| K3 | Názvy raw súborov | `data/raw/2018_flights_on_time.csv` (BTS On-Time, 3,25 GB), `data/raw/WeatherEvents_Jan2016-Dec2022.csv` (udalosti počasia, 1,1 GB), `data/raw/airports_lookup.csv`; zdroj: Downloads\Flights.zip, Downloads\WeatherEvents_Jan2016-Dec2022.csv.zip | [x] |

## Overené predpoklady (!)

| Pravidlo | Predpoklad | Výsledok overenia v dátach | Zmena pravidla? |
| --- | --- | --- | --- |
| 3 | Orezanie y na [-30, 300] min; hodiny bez odletov | Hodinové priemery DepDelay (38 759 letisko-hodín s letmi, 2018): p0,1 −14, p1 −8, medián 4,8, p99 122, p99,9 244 min, min −25, max 1020. Mimo [−30, 300] je 20 hodín (0,05 %), všetky nad 300 (9 z nich má 1–2 lety). Hodiny s n_flights = 0: ORD 24 %, DTW 26 %, CLE 32 %, PHL 27 %, LGA 26 %, BOS 22 %; takmer všetky lokálne 23:00–04:59 (cez deň < 1 %). 130 nulových hodín malo naplánované lety, všetky zrušené (snehové búrky, napr. 2018-01-04, 2018-03-02, 2018-03-13, 2018-03-21). Lety sú od 1. 1. 2018 lokálneho času -> 00:00–05:59 UTC 1. 1. by boli falošné nuly. | ÁNO – potvrdené: hranice [−30, 300] ponechané; pridaná `y_mask` (pravidlá 3, 9, 10, 11), rad od 2018-01-01 06:00 UTC (pravidlo 2) |
| 4 | Stĺpce príznakov existujú (teplota, vietor, viditeľnosť, zrážky) | NIE. Počasie sú udalosti: Type (Rain, Snow, Fog, Storm, Hail, Cold, Precipitation), Severity, StartTime(UTC), EndTime(UTC), Precipitation(in), AirportCode (KORD…). Teplota, vietor ani viditeľnosť nie sú. | ÁNO – potvrdené, pravidlo prepísané (CLAUDE.md, config.py) |
| 6 | Každá kategória počasia (okrem `Ine`) má v teste ≥ 50 vzoriek | Rad 2018-01-01 06:00 až 2018-12-31 23:00 UTC (T = 8754), test 70/15/15 začína 2018-11-07 06:00 UTC (1314 h). Odhad z raw dát, letisko-hodiny všetky / s y_mask = 1: Sneh 542 / 391, Hmla 330 / 256, Dazd_silny 187 / 144, Dazd_slaby 740 / 524, Bez_javov 6078 / 4534, Ine 7 / 6. | Overené na data v1 (`check_processed.py`, y_mask = 1): Sneh 391, Hmla 256, Dazd_silny 144, Dazd_slaby 524, Bez_javov 4534, Ine 6 (iba informatívne) – najmenej Dazd_silny 144 ≥ 50, delenie 70/15/15 ponechané. Okná: cieľ v danej časti, vstup smie siahať do predchádzajúcej – potvrdené |
| 7 | Búrka a sneh sa dajú rozpoznať, jednotky viditeľnosti a vetra, prahy | Kategórie sú priamo v stĺpci Type, prahy netreba. Storm za 2018 na 6 letiskách iba 13 udalostí, Hail 16, Cold 4 – na porovnanie príliš málo. Udalosť trvá medián 1 h (max 56 h). | ÁNO – potvrdené, pravidlo prepísané (CLAUDE.md, config.py) |
| 8 | Súradnice letísk v `src/config.py` | Nahradené hodnotami z `data/raw/airports_lookup.csv` | nie |

## Štruktúra

```
data/raw/          raw datasety (NIE sú v gite)
data/processed/    spoločné súbory podľa pravidla 10 (zapisuje iba A)
data/dummy/        náhodné dáta na testovanie (NIE sú v gite)
notebooks/         01_data_prep, 02_eda_weather, 03_model_comparison (A)
docs/rozhodnutia_a_obmedzenia.md   zápisník rozhodnutí, obmedzení a otázok na obhajobu (pravidlo 15)
src/config.py      konštanty z pravidiel (letiská, graf, príznaky, prahy)
src/check_processed.py   automatická kontrola formátu dát (gate)
src/check_env.py         vstupná kontrola prostredia, gitu a stavu dát (B, C; A pred READY)
src/prepare_data.py      spracovanie raw dát do data/processed/ (volá ho notebook 01)
src/weather_analysis.py  analýza vplyvu počasia (notebook 02)
src/model_comparison.py  porovnanie modelov, hypotézy H1–H3 (notebook 03)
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

**B a C začínajú príkazom `python src/check_env.py --role B` (resp. `--role C`)** – vstupná kontrola overí Python a venv,
verzie z `requirements.txt`, knižnice a test modelu, git vetvu a stav dát. Nič neinštaluje, iba vypíše, čo chýba,
a navrhnuté príkazy. Exit kód 0 = OK, 1 = chýba prostredie, 2 = čakaj na READY (dovtedy iba dummy dáta).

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
