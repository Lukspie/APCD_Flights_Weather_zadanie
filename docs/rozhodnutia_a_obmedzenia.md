# Rozhodnutia, obmedzenia a otázky na obhajobu

Spoločný zápisník tímu (pravidlo 15 v `CLAUDE.md`). Sem patrí všetko, čo by sa inak stratilo v chate
alebo v commitoch a bude to treba vysvetliť v správe alebo na obhajobe:

- **Rozhodnutie:** čo sme zvolili, prečo a aké boli alternatívy.
- **Obmedzenie:** slabé miesto metódy alebo dát, o ktorom vieme a ktoré vedome akceptujeme.
- **Otázka na obhajobu:** čo sa môže doktorandka spýtať a čo odpovieme.

## Ako zapisovať

- Každý píše **iba do svojej sekcie** (A, B, C), aby nevznikali konflikty pri merge.
- Zápis patrí do **toho istého commitu** ako zmena, ktorej sa týka.
- Formát jedného zápisu:

```
### [typ] Krátky názov
- Dátum, autor: 2026-12-03, A
- Čo: jedna až dve vety
- Prečo / dôkaz: čísla, odkaz na notebook alebo commit
- Dopad: čo to mení vo výsledkoch, správe alebo pre B/C
- Na obhajobu: čo povedať (ak sa to týka)
```

`[typ]` je `Rozhodnutie`, `Obmedzenie`, `Otázka` alebo `Nápad` (vylepšenie, ktoré sa zatiaľ nerobí – napr. pri zmrazenej infraštruktúre).

Pred písaním správy a pred obhajobou prejdite súbor celý.

---

## A – dáta, analýza, vyhodnotenie

### [Rozhodnutie] Výklad zadania: oblasť 6 letísk, všetky odlety
- Dátum, autor: 2026-12-03, A
- Čo: „ORD→DTW→CLE→PHL→LGA→BOS" chápeme ako oblasť 6 letísk. Pre každé letisko rátame meškanie všetkých jeho odletov, nie iba letov po trase (ORD→DTW atď.).
- Prečo / dôkaz: zadanie hovorí o „oblasti letísk"; lety iba po trase by dali riedke hodinové rady s množstvom prázdnych hodín.
- Dopad: y = priemerné DepDelay všetkých odletov z letiska v hodine.
- Na obhajobu: ak je pochybnosť, overiť u doktorandky vopred.

### [Rozhodnutie] Obdobie 2018, rad od 2018-01-01 06:00 UTC
- Dátum, autor: 2026-12-03, A
- Čo: lety sú iba za rok 2018 (počasie 2016–2022), preto K1 = 2018. Hodinový rad začína 2018-01-01 06:00 UTC (T = 8754), lety s odletom v roku 2019 UTC sa zahadzujú.
- Prečo / dôkaz: lety sú od 1. 1. 2018 lokálneho času, takže 00:00–04:59 UTC (ET) a 00:00–05:59 UTC (ORD) by dali falošné nuly (v bežný deň sú v týchto hodinách večerné lety predchádzajúceho dňa). Hodiny 06–09 UTC sú prázdne každý deň (noc), prvý odlet 1. 1. je o 10:00 UTC (ORD 11:00 UTC). 296 odletov z 31. 12. lokálneho času padne do 2019 UTC.
- Dopad: pravidlo 2.

### [Rozhodnutie] Počasie ako udalosti, nie merania
- Dátum, autor: 2026-12-03, A
- Čo: dataset WeatherEvents obsahuje udalosti (Type, Severity, začiatok, koniec, zrážky), nie teplotu, vietor ani viditeľnosť. Príznaky: rain, snow, fog, other (0/1), severity (0–3), precip_in. Udalosť je aktívna v hodine h, ak sa [Start, End) prekrýva s [h, h+1).
- Prečo / dôkaz: overenie (!) pravidla 4, README – Overené predpoklady.
- Dopad: pravidlá 4 a 7, F = 13.

### [Rozhodnutie] Kategórie počasia a „Ine" iba informatívne
- Dátum, autor: 2026-12-03, A
- Čo: Ine → Sneh → Hmla → Dazd_silny → Dazd_slaby → Bez_javov. Ine (Storm, Hail, Cold, Precipitation) sa v porovnaní modelov uvádza iba informatívne.
- Prečo / dôkaz: za 2018 na 6 letiskách Storm 13, Hail 16, Cold 4, Precipitation 18 udalostí; v teste iba 7 letisko-hodín (6 s letmi).
- Na obhajobu: je to vlastnosť dát, nie nedostatok práce. Porovnávame 4 typy počasia s dostatkom vzoriek a stav bez javov.

### [Rozhodnutie] Váhy hrán grafu podľa vzdialenosti
- Dátum, autor: 2026-12-03, A
- Čo: hrany iba medzi susedmi na trase, váha = najkratšia hrana / dĺžka hrany (haversine zo súradníc v `airports_lookup.csv`), max 1.
- Prečo: jednoduchý a obhájiteľný predpoklad, že meškanie sa ľahšie šíri medzi blízkymi letiskami. Alternatíva: počet letov medzi letiskami.
- Na obhajobu: GConvGRU váhy používa, ConvLSTM berie letiská ako pravidelný rad so zhodnými susedmi. Rozdiel v presnosti čiastočne ukazuje, či informácia o vzdialenostiach pomáha. Pri K = 3 vidí GConvGRU dvoch susedov.

### [Rozhodnutie] Orezanie y na [-30, 300] min
- Dátum, autor: 2026-12-03, A
- Čo: hranice ponechané.
- Prečo / dôkaz: p99,9 hodinových priemerov 244 min, minimum −25 min (dolná hranica sa neuplatní); vypadne 20 z 38 759 hodín s letmi (0,05 %). Z nich 9 má 1–2 lety a 13 najviac 5 letov; najvyššie hodnoty (PHL 1020 a 1015 min, 1 let) sú z 2018-03-02 (nor'easter).

### [Rozhodnutie] Maska y_mask: hodnotíme iba hodiny s letmi
- Dátum, autor: 2026-12-03, A
- Čo: hodina bez odletov má y = 0 a y_mask = 0. Primárne metriky a závery sa robia iba z hodín s y_mask = 1, všetky hodiny sa uvádzajú doplnkovo. L1 loss je maskovaný. Formát predikcií B a C sa nemení, masku načíta evaluate.py.
- Prečo / dôkaz: 22–32 % hodín nemá žiadny odlet (takmer všetky v noci). Tie trafí každý model aj baseline, takže by znižovali MAE a stierali rozdiely medzi kategóriami počasia.
- Dopad: pravidlá 3, 9, 10, 11.

### [Rozhodnutie] Okná na hranici val/test
- Dátum, autor: 2026-12-03, A
- Čo: cieľová hodina musí ležať v danej časti. Vstupné okno (t-11..t) smie siahať do predchádzajúcej časti.
- Prečo: okno obsahuje iba minulosť, takže nevzniká únik dát, a oba modely sa hodnotia na rovnakých hodinách.
- Dopad: pravidlo 6.

### [Rozhodnutie] Dátum príletu cez CRSElapsedTime
- Dátum, autor: 2026-12-03, A
- Čo: plánovaný prílet = CRSArrTime v pásme cieľa; dátum (FlightDate + k dní, k ∈ {−1, 0, 1}) sa určí tak, aby zodpovedal CRSElapsedTime (rozdiel prílet − odlet − CRSElapsedTime v naivnom lokálnom čase musí ležať v [−12 h, +12 h); rozdiel pásiem v USA je najviac ±6 h). Overené na letoch medzi našimi 6 letiskami proti „odlet v UTC + CRSElapsedTime" (požiadavka 100 % zhody).
- Prečo / dôkaz: CRSArrTime má dátum dňa odletu (nočné lety by sa zaradili o 24 h skôr); 84,2 % príletov (z 948 412) je z letísk mimo našich 6, ktorých časové pásmo nepoznáme, takže vzorec „odlet v UTC + CRSElapsedTime" sa na ne nedá použiť priamo. Alternatíva (pásmo zo súradníc cez timezonefinder) by pridala závislosť.
- Dopad: pravidlo 4 (avg_arr_delay), `src/prepare_data.py`.

### [Obmedzenie] Nekonzistentné plánované časy v BTS dátach
- Dátum, autor: 2026-12-03, A
- Čo: 79 z 975 024 príletov na naše letiská (39 lietaných) má CRSDepTime, CRSArrTime a CRSElapsedTime vo vzájomnom rozpore, napr. CRSElapsedTime −60 min a 434 min pri ORD→LGA, ktorý bežne trvá ~130 min, alebo LGA→DTW s príletom 09:51 pri odlete 15:00. Tieto lety sú vynechané z avg_arr_delay, odlety ani y sa nemenia. Cieľová premenná y sa počíta iba z odletov (CRSDepTime, DepDelay), takže ju vynechanie neovplyvňuje.
- Prečo / dôkaz: konzistentný let má zvyšok (prílet − odlet v naivnom lokálnom čase − CRSElapsedTime) rovný rozdielu časových pásiem: celé hodiny v rozsahu −3..+7 h a zároveň najčastejší zvyšok dvojice (Origin, Dest, letný čas pri odlete, letný čas pri prílete). Kontrola nepoužíva pásmo letiska odletu, takže overenie nie je kruhové: na letoch medzi našimi 6 letiskami je 10 nezhôd zo 155 042 (7 zrušených alebo odklonených), všetkých 10 kontrola označí ako nekonzistentné a na 155 032 konzistentných je zhoda s „odlet v UTC + CRSElapsedTime" 100 % (notebook 01, bod 2a). Samotná kontrola na celé hodiny by našla iba 39 záznamov (29 lietaných) a prepustila by 4 lety s chybou presne 60 min (napr. ORD→LGA s CRSElapsedTime 70 min). Medzi 79 je aj 1 odklonený let bez CRSElapsedTime.
- Dopad: 39 lietaných príletov (0,004 %) mimo avg_arr_delay.
- Na obhajobu: sú to chyby v zdrojových dátach. Pri nekonzistentnom zázname nevieme, ktorý z troch časov je zlý, preto ho radšej vynecháme.

### [Rozhodnutie] Nejednoznačný čas príletu pri konci letného času
- Dátum, autor: 2026-12-03, A
- Čo: prílet v hodine 01:00–01:59 dňa 2018-11-04 sa berie ako letný čas (prvý výskyt). Týka sa 1 letu (ORD→BOS 2018-11-03 22:05 CDT, 134 min), správnosť potvrdená cez odlet v UTC + CRSElapsedTime (01:19 EDT). Pri odletoch sa nejednoznačný alebo neexistujúci čas nepripúšťa (výpočet sa zastaví); v 2018 nenastal.

### [Rozhodnutie] Letové príznaky orezané ako y, hodina bez príletov = 0
- Dátum, autor: 2026-12-03, A
- Čo: avg_dep_delay a avg_arr_delay sú orezané na [−30, 300] rovnako ako y. Hodina bez odletov má avg_dep_delay = 0, hodina bez príletov avg_arr_delay = 0.
- Prečo / dôkaz: bez orezania by extrémy z hodín s jedným letom (napr. 1020 min) skreslili z-score celého príznaku. Nula pre hodinu bez letov zodpovedá pravidlu 3 a o prázdnej hodine informuje n_flights = 0.
- Dopad: pravidlo 4; avg_dep_delay v čase t je rovné y v čase t (vstup obsahuje aj minulé hodnoty cieľa).

### [Rozhodnutie] Časové príznaky a hourmean baseline podľa lokálneho času letiska
- Dátum, autor: 2026-12-03, A
- Čo: hour_sin/cos a dow_sin/cos sa počítajú z lokálneho času letiska (ORD a DTW/ET pásma podľa `config.AIRPORT_TZ`), rovnako hourmean baseline v `evaluate.py`.
- Prečo: letový poriadok sa riadi lokálnym časom; v UTC by sa denný profil pri prechode letného času posunul o hodinu. Train je prevažne v letnom čase a test (11–12) v zimnom, takže hourmean podľa UTC hodiny by bol v teste posunutý.
- Dopad: pravidlá 4 a 9.

### [Rozhodnutie] precip_in podľa podielu minút v hodine
- Dátum, autor: 2026-12-03, A
- Čo: zrážky udalosti (Precipitation(in)) sa rozdelia na hodiny podľa podielu minút, ktoré udalosť strávi v danej hodine (napr. udalosť 10:50–12:10 s 0,8 in dá 10:00 → 0,1, 11:00 → 0,6, 12:00 → 0,1).
- Prečo: rovnomerné delenie na dotknuté hodiny by krátkemu presahu do hodiny pripísalo rovnaký diel ako celej hodine.
- Dopad: pravidlo 4.

### [Rozhodnutie] Pripnuté verzie knižníc
- Dátum, autor: 2026-12-03, A
- Čo: všetci inštalujú presné verzie z `requirements.txt` (a `requirements-lock.txt`) vo venv s Pythonom 3.11. numpy 1.26.4 (nie 2.x).
- Prečo: rovnaké výsledky u všetkých; torch_geometric_temporal je staršia knižnica a s numpy 2 môže mať problémy. Preto pyarrow 25.0.1: pyarrow 26 vyžaduje NumPy 2 (pri importe padá) a `pip check` to nezachytí – overené v čistom venv.

### [Obmedzenie] avg_dep_delay za hodinu t obsahuje informáciu z budúcnosti
- Dátum, autor: 2026-12-03, A
- Čo: priemerné meškanie odletov za hodinu t obsahuje aj lety plánované na hodinu t, ktoré reálne odleteli neskôr (napr. o 2 hodiny). Ich presné meškanie by sme na konci hodiny t ešte nepoznali. Rovnako avg_arr_delay obsahuje lety, ktoré pristáli až po hodine t.
- Prečo akceptujeme: bežné zjednodušenie pri agregovaných hodinových radoch; presné riešenie by vyžadovalo rekonštruovať stav v reálnom čase (ktoré lety už odleteli).
- Dopad: modely môžu vyzerať o niečo presnejšie, než by boli v reálnej prevádzke. Týka sa oboch modelov rovnako, takže porovnanie GConvGRU vs ConvLSTM ostáva férové.
- Na obhajobu: povedať ako známe obmedzenie. Možné vylepšenie: príznak iba z letov, ktoré do konca hodiny t naozaj odleteli.

### [Obmedzenie] Maska skrýva dni so všetkými zrušenými letmi
- Dátum, autor: 2026-12-03, A
- Čo: pri snehových búrkach boli zrušené všetky lety, hodina má y_mask = 0 a z hodnotenia modelov vypadne. Overené: 130 letisko-hodín s naplánovanými letmi, ktoré boli všetky zrušené (ostatné nulové hodiny nemajú žiadny naplánovaný let); z toho 63 cez deň (lokálne 7–20 h): 2018-01-04 (BOS 13 h, LGA 10 h, PHL 1 h), 2018-03-02 (LGA 8, PHL 6, BOS 1), 2018-03-13 (BOS 13), 2018-03-21 (LGA 10), 2018-02-09 (DTW 1). Denné hodiny sú všetky v train časti; zo 130 je 121 v train, 4 vo val a 5 v teste (ORD 2018-11-26 04–05 UTC počas snehovej búrky v Chicagu, 44 zrušených letov, a 3 nočné hodiny s jediným zrušeným letom).
- Prečo akceptujeme: y = 0 tam neznamená „bez meškania", takže hodnotiť ho by bolo nesprávne.
- Dopad: najsilnejší dopad počasia sa ukáže cez rušenie letov, nie cez meškanie. Preto notebook 02 obsahuje podiel zrušených letov podľa počasia a letiska.
- Na obhajobu: modely predpovedajú meškanie lietajúcich letov; rušenie analyzujeme zvlášť.

### [Obmedzenie] Iba jeden rok a test iba v zime
- Dátum, autor: 2026-12-03, A
- Čo: dáta pokrývajú iba rok 2018; test je 2018-11-07 až 2018-12-31.
- Dopad: porovnanie modelov platí pre zimné obdobie (sneh, hmla, dážď); letné búrky v teste nie sú. Sezónnosť sa nedá overiť na viacerých rokoch.
- Na obhajobu: chronologické delenie je nutné, aby sa nepredpovedala minulosť z budúcnosti; dôsledkom je zimný test.

### [Obmedzenie] Počasie bez meraných veličín
- Dátum, autor: 2026-12-03, A
- Čo: chýba teplota, vietor a viditeľnosť; máme iba typ a závažnosť udalosti a zrážky.
- Dopad: nevieme modelovať napr. silný vietor bez zrážok, pokiaľ nebol zaznamenaný ako Storm. Príklad z dát: 2018-03-02 (nor'easter) boli na LGA zrušené všetky lety 8 denných hodín, hoci WeatherEvents tam zaznamenali iba dážď (Light až Heavy) – hlavnou príčinou bol podľa všetkého silný vietor (nor'easter Riley), ktorý v dátach nie je.
- Na obhajobu: kategória počasia je odvodená z toho, čo dataset zaznamenal; niektoré dopady (vietor) sa preto prejavia v kategórii Dážď alebo Bez javov.

### [Obmedzenie] WeatherDelay je údaj aeroliniek
- Dátum, autor: 2026-12-03, A
- Čo: stĺpec WeatherDelay vypĺňajú aerolinky samy a časť meškania spôsobeného počasím vykazujú pod NASDelay alebo LateAircraftDelay.
- Dopad: v analýze ho používame ako doplnkový pohľad, nie ako presnú mieru vplyvu počasia.

### [Rozhodnutie] Baselines: laťka pre modely je persistence (MAE 9,91 min)
- Dátum, autor: 2026-12-03, A
- Čo: na teste (y_mask = 1, 5855 letisko-hodín) má persistence MAE 9,91 / RMSE 18,98 min, hourmean 13,81 / 23,28 min. Persistence je lepšia vo všetkých kategóriách s dostatkom vzoriek okrem Dazd_silny (Wilcoxon p = 0,64) a na všetkých letiskách okrem CLE (14,69 vs 14,02).
- Prečo / dôkaz: `python src/evaluate.py --baselines`, tabuľky v `results/eval/`.
- Dopad: GConvGRU a ConvLSTM musia porážať hlavne persistence; chyba je najvyššia pri snehu (15,05 min) a silnom daždi (16,74 min).
- Na obhajobu: meškania sú silne autokorelované, preto je „posledná hodnota“ ťažko poraziteľná; prínos modelov treba ukázať hlavne pri zmene počasia.

### [Rozhodnutie] EDA počasia na celom roku 2018
- Dátum, autor: 2026-12-03, A
- Čo: notebook 02 opisuje vplyv počasia na celom roku 2018 (otázka zadania), ale z EDA nerobíme rozhodnutia o modeloch (príznaky, hyperparametre), aby sa do nich nedostala informácia z testu.
- Na obhajobu: analýza vplyvu a porovnanie modelov sú oddelené; modely sa ladia iba podľa val.

### [Obmedzenie] WeatherDelay iba pri prílete s meškaním ≥ 15 min
- Dátum, autor: 2026-12-03, A
- Čo: WeatherDelay je vyplnené iba pri ArrDelay ≥ 15 (21,3 % lietaných letov), WeatherDelay > 0 má 1,47 % letov. Je to príčina meškania príletu, my modelujeme odlety. NaN berieme ako 0 a let priraďujeme k letisku a hodine odletu.
- Dopad: porovnanie s našimi kategóriami je iba doplnkové (notebook 02, časť 8).

### [Obmedzenie] Krížová korelácia nie je dôkaz príčinného šírenia
- Dátum, autor: 2026-12-03, A
- Čo: súčasné meškanie susedných letísk môže mať spoločnú príčinu (rovnaký front počasia). Posun > 0 h naznačuje šírenie, ale nedokazuje ho. Hodinové testy sú ovplyvnené autokoreláciou.
- Čiastočné riešenie: tretia krivka berie iba hodiny so zlým počasím na letisku-zdroji a s kategóriou Bez_javov na cieli v tom istom čase. Ak sa meškanie prenesie aj vtedy, ide skôr o šírenie po trase (lietadlá, posádky, regulácia toku) než o spoločný front. Stále to nevylučuje počasie, ktoré dataset na cieli nezaznamenal (napr. vietor), a pri malom n je odhad neistý.
- Dopad: v správe hovoríme o „súvislosti s posunom“, nie o dokázanom šírení.

### [Obmedzenie] Modely sa líšia nielen priestorom, ale aj rekurentnou bunkou
- Dátum, autor: 2026-12-03, A
- Čo: GConvGRU = GRU bunka (2 brány) + grafová konvolúcia (ChebConv, váhy hrán podľa vzdialenosti). ConvLSTM = LSTM bunka (3 brány + pamäťová bunka) + Conv2d na mriežke 1×6, kde sú všetci susedia rovnako ďaleko. Zadanie predpisuje práve tieto dva modely, takže sa súčasne líšia v dvoch veciach.
- Dopad: rozdiel v presnosti nemožno celý pripísať grafu oproti mriežke. Časť môže byť rozdiel LSTM vs GRU a rozdiel v počte parametrov.
- Ako zmierňujeme: rovnaké dáta, split, maska, loss, early stopping a rozpočet ladenia (pravidlá 5, 6, 9, 11). V správe uvedieme počet parametrov oboch modelov. Ak bude čas, ablácia B: GConvGRU bez váh hrán (edge_weight = 1), ktorá oddelí prínos skutočných vzdialeností.
- Na obhajobu: „Porovnávame dva zavedené časopriestorové modely, ako zadanie žiada. Ich rozdiel je kombinácia priestorovej reprezentácie (graf vs mriežka) a typu bunky (GRU vs LSTM). Čistý vplyv grafu by vyžadoval porovnať napr. GConvGRU s ConvGRU, čo je mimo rozsahu zadania.“

### [Otázka] Prečo hmla takmer nezvyšuje meškanie?
- Dátum, autor: 2026-12-03, A
- Čo: pri spojení letísk je medián meškania pri hmle −0,2 min oproti Bez javov, lebo 607 z 1081 hodín s hmlou a odletmi je na DTW, kde je vplyv −1,1 min; na BOS je +8,5 min, na ORD +1,5 min.
- Prečo / dôkaz (notebook 02, časť 2): hmla na DTW je častá (771 h, 84 % Moderate, najviac v decembri – 168 h) a najmä ráno a dopoludnia (5–8 h 30 %, 9–12 h 27 % hodín). Prevádzka pri nej nie je menšia (medián n_flights 18, rovnako ako bez javov) a ranný podiel (38 % hodín s odletmi) je podobný ako na ostatných letiskách (33–40 %), takže denná doba ani objem letov výnimočnosť DTW nevysvetľujú.
- Na obhajobu: efekt počasia závisí od letiska. Na DTW hmla zrejme zriedka obmedzí kapacitu (možné vysvetlenia – prevažne stredná intenzita, vybavenie letiska na lety podľa prístrojov – sú hypotézy, z našich dát sa overiť nedajú). Preto porovnávame aj podľa letiska (heatmapa) a Kruskal-Wallis robíme aj zvlášť pre každé letisko. Pozor pri porovnaní modelov: kategória Hmla v teste pochádza prevažne z DTW (177 z 256 letisko-hodín s odletmi, 69 %), takže MAE pri hmle bude hlavne MAE na DTW.

### [Obmedzenie] Denný profil spája letiská; relatívny a absolútny efekt
- Dátum, autor: 2026-12-03, A
- Čo: krivky v notebooku 02, časť 3, miešajú efekt počasia so zložením letísk a hodín (napr. Hmla je hlavne DTW). Meškanie sa cez deň hromadí aj bez počasia (Bez javov 2,9 min o 7 h, 17,6 min o 19 h), preto rozlišujeme relatívny a absolútny efekt: silný dážď má relatívny efekt počas dňa zhruba stály (≈ 4×: 7 h 3,8×, 19 h 4,1×), absolútny dopad je najväčší večer (+8 → +54 min); sneh relatívne najviac škodí ráno (7 h 6,2×, 19 h 2,6×).
- Hypotézy a ich overenie (časť 4): sneh ráno – čiastočne potvrdené, sneh je najčastejší 5–8 h (4,8–4,9 % hodín oproti 2,8–3,4 % popoludní), odmrazovanie sa z dát overiť nedá; silný dážď večer ako letné búrky – nepotvrdené, silný dážď nie je sústredený v lete (jún–august 1,8–2,3 %, maximum november 3,4 %) a podľa hodiny je rozložený takmer rovnomerne (17–20 h 2,4–2,5 % oproti 1,6–1,7 % na obed). Večerný absolútny dopad dažďa teda vysvetľuje skôr hromadenie meškaní počas dňa.
- Dopad: závery z denného profilu čítať spolu s heatmapou podľa letísk a s tabuľkou pomerov (`results/eda/daily_profile_contrast.csv`).

### [Obmedzenie] Rozdielna úroveň meškania v train a v teste (sezónnosť)
- Dátum, autor: 2026-12-04, A
- Čo: train obsahuje letný vrchol meškania (júl–august 16–19 min), test je november–december (12,2 a 7,7 min). Priemer y v hodinách s odletmi: train 13,4 min, val 7,5 min, test 10,2 min (medián 5,5 / 2,6 / 3,9).
- Dopad: modely naučené na vyššej úrovni môžu v teste meškanie nadhodnocovať; persistence je voči tomu odolná. `evaluate.py` preto uvádza aj ME = priemer (y_pred − y_true) ako doplnok k MAE a RMSE (pravidlo 9 sa nemení).

### [Rozhodnutie] Priestorová väzba meškaní v koridore PHL–LGA–BOS
- Dátum, autor: 2026-12-04, A
- Čo: V koridore PHL–LGA–BOS je silná priestorová väzba meškaní, ktorá trvá aj vtedy, keď na cieľovom letisku nie je zlé počasie (LGA → PHL 0,54 vs 0,38 pri posune 0 h, 0,44 vs 0,25 pri 6 h). Nie je to teda iba spoločný front počasia. Smer šírenia z dát neurčíme – krivky A→B a B→A sú takmer symetrické – a väzba môže pochádzať aj zo spoločného preťaženého vzdušného priestoru severovýchodu. Na západe (ORD–DTW–CLE) a cez CLE–PHL efekt nie je.
- Prečo / dôkaz: notebook 02, časť 5, `results/eda/xcorr_route.csv`; n pri podmienke „zlé iba na zdroji“ 278–1084.
- Na obhajobu: argument pre graf s váhami hrán (blízke letiská sa ovplyvňujú viac); zároveň platí obmedzenie „krížová korelácia nie je dôkaz príčinného šírenia“.

### [Obmedzenie] Počasie vysvetľuje len malú časť variability hodinového meškania
- Dátum, autor: 2026-12-04, A
- Čo: Kruskal-Wallis na hodinách: ε² = 0,028 spolu (CLE 0,007 – ORD 0,061), všetky letiská p < 0,001. Na denných priemeroch sa robustne líši iba „počasie vs bez javov“ (sneh, silný a slabý dážď p < 0,001, hmla p = 0,90); typy počasia navzájom väčšinou nie (napr. sneh vs silný dážď p = 0,32).
- Obmedzenie robustnosti: pri pravidle „prevládajúce počasie dňa“ sú denné skupiny malé (spolu Dazd_silny 11 dní, Hmla 23, Sneh 72; na jednotlivých letiskách iba 2–4 kategórie). Iné denné pravidlo sme vedome nepridali – pravidlá vymýšľané po pohľade na výsledky by boli riziko výberu „toho, čo vyjde“.
- Na obhajobu: typ počasia vysvetľuje ~3 % variability hodinového meškania, zvyšok je čas dňa, hromadenie meškaní a prevádzka – preto modely dostávajú aj meškanie z predchádzajúcich hodín a persistence je silná.

### [Otázka] Prečo je v lete najviac meškaní, hoci zaznamenaného počasia je najmenej?
- Dátum, autor: 2026-12-04, A
- Čo: júl–august 16–19 min pri 11–14 % letisko-hodín s počasím (notebook 02, časť 4).
- Na obhajobu: hypotézy – letné búrky sú v datasete zachytené len čiastočne (Storm iba 13 udalostí za rok na 6 letiskách) alebo sú inde na trase, a letný objem prevádzky. Z našich dát sa to rozlíšiť nedá.

### [Rozhodnutie] Najsilnejší dopad počasia je rušenie letov
- Dátum, autor: 2026-12-04, A
- Čo: pri snehu je zrušených 12,7 % plánovaných odletov (bez javov 1,5 %, ≈ 8×), LGA 47,4 %, PHL 33,8 %, BOS 23,5 %; CLE 4,2 % a DTW 3,2 %. Silný dážď 8,1 %, hmla 4,4 %. Aerolinky pripisujú počasiu (kód B) 76 % zrušení pri snehu, 72 % pri hmle, 47–48 % pri daždi (rovnako ako bez javov).
- Prečo / dôkaz: notebook 02, časť 7, `results/eda/cancellations.csv`, `results/eda/cancel_top_days.csv`.
- Na obhajobu: modely predpovedajú meškanie uskutočnených letov; rušenie je samostatný (a väčší) dopad, ktorý ukazujeme v notebooku 02, časť 7.

### [Obmedzenie] Kategórie z letiska odletu nezachytia asi polovicu vplyvu počasia
- Dátum, autor: 2026-12-04, A
- Čo: 48 % minút WeatherDelay pripadá na hodiny „Bez javov“ a 46 % zrušení v týchto hodinách má kód B (počasie). NASDelay je v každej kategórii väčší ako WeatherDelay (sneh 11,6 vs 4,4 min na let).
- Prečo / dôkaz: notebook 02, časti 7 a 8, `results/eda/weatherdelay_by_weather.csv`.
- Dopad: náš dataset popisuje počasie iba na letisku odletu; počasie na cieli, na trase a vietor chýbajú.

### [Obmedzenie] Kategória Sneh v teste sú prevažne západné letiská
- Dátum, autor: 2026-12-04, A
- Čo: z 391 letisko-hodín so snehom a odletmi v teste je 346 (89 %) z CLE, DTW a ORD, kde má sneh menší vplyv (medián +4,9, +7,6, +13,1 min); východné pobrežie iba 45 h. Snehová búrka ORD 25.–26. 11. (548 zrušených 26. 11.) dáva len 11 hodín so snehom a odletmi.
- Dopad: MAE modelov pri snehu v teste opisuje hlavne sneh na západných letiskách (podobne ako Hmla ≈ DTW).

### [Rozhodnutie] Hypotézy o modeloch stanovené pred výsledkami
- Dátum, autor: 2026-12-04, A
- Čo: pred tým, ako B alebo C odovzdali predikcie (v `origin` ešte neexistujú vetvy `gconvgru` ani `convlstm`), stanovujeme tieto hypotézy pre porovnanie na teste (primárne metriky, y_mask = 1):
  - H1: GConvGRU bude mať voči ConvLSTM väčšiu výhodu na PHL, LGA, BOS než na ORD, DTW, CLE (silná priestorová väzba v koridore PHL–LGA–BOS, notebook 02, časť 5).
  - H2: zlepšenie modelov oproti persistence bude najväčšie pri Sneh a Dazd_silny (najvyššia chyba persistence, 15–17 min).
  - H3: hourmean bude v teste nadhodnocovať (ME > 0) a pri modeloch sledujeme to isté (posun úrovne train → test).
- Prečo: hypotézy zapísané pred výsledkami chránia pred tým, aby sme si vysvetlenie vybrali až podľa toho, čo vyjde. Commit s týmto zápisom predchádza v histórii predikciám B a C.
- Dopad: notebook 03 (porovnanie modelov) testuje každú hypotézu zvlášť; výsledok (potvrdená / nepotvrdená) zapíšeme bez úpravy hypotéz.

### [Rozhodnutie] Konvencia ablácií a schéma best_config.json
- Dátum, autor: 2026-12-04, A
- Čo: ablácie sa ukladajú ako samostatné predikcie vo formáte z pravidla 10 – `results/pred_gconvgru_noweather_h1.csv` (bez meteorologických príznakov), `results/pred_gconvgru_noweights_h1.csv` (GConvGRU s `edge_weight` = 1) a `results/pred_convlstm_noweather_h1.csv`, so stĺpcom `model` = `gconvgru_noweather`, `gconvgru_noweights` resp. `convlstm_noweather` (pravidlo 12). `best_config.json` majú iba hlavné modely, s presnou schémou `config.BEST_CONFIG_SCHEMA`, ktorú B a C overia pred pushom cez `python src/check_env.py --role B|C --best-config`.
- Prečo: pevné názvy umožnia `evaluate.py` a notebooku 03 spracovať ablácie bez ručných zásahov – zobrazia sa ako samostatné riadky (v grafoch farbou hlavného modelu, svetlejšie a šrafované), ale H1 a tabuľka architektúr berú iba hlavné modely `gconvgru` a `convlstm`. Ablácia `gconvgru_noweights` oddelí prínos skutočných vzdialeností v grafe (zápis *Modely sa líšia nielen priestorom, ale aj rekurentnou bunkou*).
- Dopad: ablácia má mať predikcie pre všetky cieľové hodiny testu. Neúplná ablácia však hlavné porovnanie nezúži ani v notebooku 03, ani v `evaluate.py` (zápis *Ablácie sa porovnávajú oddelene od hlavného porovnania*); iba sa vypíše POZOR.
- Overené: falošné predikcie troch ablácií na dummy dátach – 7 modelov v tabuľkách aj grafoch, H1 nezmenené (n = 2039), tabuľka architektúr iba GConvGRU a ConvLSTM.

### [Rozhodnutie] Ablácie sa porovnávajú oddelene od hlavného porovnania
- Dátum, autor: 2026-12-04, A
- Čo: v notebooku 03 sa hlavné tabuľky, grafy, H1 a Wilcoxon počítajú na hodinách spoločných pre `gconvgru`, `convlstm`, `persistence` a `hourmean` (`model_comparison.main_frame`). Každá ablácia sa porovnáva iba so svojím hlavným modelom na ich spoločných hodinách (`ablation_frames`, `ablation_vs_main`): rozdiel MAE ablácia − hlavný model celkovo a podľa počasia s 95 % intervalom z párového bootstrapu po dňoch. Pri orezaní hodín sa vypíše POZOR.
- Prečo: neúplná ablácia (napr. B stihne abláciu iba pre časť testu) nesmie zmeniť výsledky hlavného porovnania ani test hypotéz H1–H3.
- Overené na dummy dátach: ablácia `gconvgru_noweather` so 70 % riadkov – hlavné tabuľky aj H1 sú identické ako bez ablácií (n = 2598 / 2039 pri y_mask = 1), ablácia sa porovná na svojich 1819 hodinách (1418 s y_mask = 1) a vypíše POZOR. Testovacie súbory zmazané.
- Dopad: interpretácia ablácie platí iba pre jej hodiny (n je v tabuľke aj v grafe `03_ablations.png`).
- Doplnené 2026-12-04: rovnako `evaluate.py` – hlavné tabuľky `results/eval/metrics_*` a `wilcoxon_*` iba na hodinách spoločných pre dostupné hlavné modely a baselines (pokým predikcie B a C chýbajú, iba pre baselines); ablácie zvlášť do `metrics_ablations_{overall,by_weather,by_airport}[_all_hours].csv`, každá so svojím hlavným modelom. Zoznam hlavných modelov, baselines a ablácií je na jednom mieste v `config.py` (`MAIN_MODELS`, `BASELINE_MODELS`, `ABLATION_PARENT`). Overené na dummy dátach: s neúplnou abláciou je všetkých 10 hlavných tabuliek bajtovo identických ako bez ablácií; po odstránení ablácií sa staré `metrics_ablations_*` zmažú; skutočné tabuľky s baselines sa nezmenili.

### [Rozhodnutie] Zastaviť sa pred odchýlkou a povinné zápisy B a C
- Dátum, autor: 2026-12-04, A
- Čo: do kontrolného režimu v `CLAUDE.md` a do „Ako mi pomáhať“ v promptoch A, B, C pribudlo: „Ak sa odchýliš od schváleného postupu, najprv sa zastav a opýtaj sa, aj keď je dôvod dobrý; odchýlku potom zapíš do zápisníka.“ Prompty B a C majú sekciu *Zápisník – povinné zápisy pred pull requestom* (výber konfigurácie a ladenie, knižnice, odchýlky, obmedzenia modelu, ablácie). `python src/check_env.py --role B|C --best-config` upozorní, ak `best_config.json` existuje, ale sekcia B/C je ešte prázdna (exit kód nemení). `prompts/prompt_A.md` má kontrolný zoznam na posudzovanie PR od B a C.
- Prečo: pri práci A sa ukázalo, že odchýlky od schváleného postupu (napr. sprísnená kontrola príletov) treba odsúhlasiť vopred; a zápisy B a C sú podklad pre správu a obhajobu – bez kontroly by mohli chýbať.
- Dopad: B a C to dostanú pri `git clone`; A pri každom ich PR prejde kontrolný zoznam s osobou A pred merge.

### [Rozhodnutie] Inštalácia PyG bez zmeny torch a hlásenie verzií hneď po kroku 0
- Dátum, autor: 2026-12-04, A
- Čo: B inštaluje `torch_geometric` a `torch_geometric_temporal` tak, aby sa nezmenila verzia torch (2.5.1): najprv `pip install … --dry-run`, pri pokuse zmeniť torch sa zastaví a navrhne `--no-deps` alebo PyG wheel index pre torch 2.5.1 (`https://data.pyg.org/whl/torch-2.5.0+<build>.html`). Hneď po prejdení vstupnej kontroly, ešte pred tréningom, pošle A riadky `balík==verzia` a presný inštalačný príkaz; A ich pripne do `requirements.txt`.
- `check_env.py --role B`: FAIL „torch po inštalácii PyG“, ak je PyG nainštalované a torch sa líši od `requirements.txt` (s návrhom opravy pre B-ov CUDA build); blok PRIPOMIENKA s hotovými riadkami na skopírovanie (PyG a prípadné `pyg_lib`, `torch_scatter`, `torch_sparse`, `torch_cluster`, `torch_spline_conv`), zobrazený iba keď torch sedí.
- Prečo: inštalácia PyG niekedy povýši alebo zníži torch, čím by B mal iné prostredie ako A a C (pravidlo 13); a verzie nahlásené až s výsledkami by prišli neskoro – C a A by medzitým pracovali bez nich.
- Overené simuláciou troch stavov prostredia B (PyG chýba / PyG s torch 2.5.1 / PyG s torch 2.6.0+cu124).

### [Rozhodnutie] AGENTS.md pre Codex
- Dátum, autor: 2026-12-06, A
- Čo: B používa Codex, ktorý nenačíta `CLAUDE.md`, ale `AGENTS.md`. V koreni repa je preto `AGENTS.md`, ktorý Codex odkazuje na `CLAUDE.md` (záväzné pravidlá, prečítať celý na začiatku každého sedenia) a na `prompts/prompt_<A|B|C>.md`; kde sa píše „Claude Code“, myslí sa tým aj Codex. `AGENTS.md` vlastní A (tabuľka vlastníctva v `CLAUDE.md`).
- Prečo: bez toho by Codex u B nepoznal spoločné pravidlá (uzly, maska, formát predikcií, git, zápisník). Výnimka zo zmrazenia infraštruktúry, schválená osobou A; pravidlá sa nemenia, ostávajú iba v `CLAUDE.md`.
- Dopad: B dostane `AGENTS.md` pri `git merge origin/main`.

### [Rozhodnutie] torch_geometric 2.8.1 pripnutý, záloha GConvGRU v check_env, torch pre RTX 50xx iba cpu
- Dátum, autor: 2026-12-07, A
- Čo: v `requirements.txt` je pripnutý `torch_geometric==2.8.1` (nahlásil B; inštalácia `pip install torch_geometric==2.8.1`, torch ostáva 2.5.1); `torch_geometric_temporal` sa nepoužíva (zápis B *GConvGRU ručne cez ChebConv*), v `requirements.txt` je pri ňom poznámka. `requirements-lock.txt` je pregenerovaný z `.venv` A (pribudlo 10 balíkov: PyG a jeho závislosti, torch a numpy bez zmeny). `check_env.py --role B` testuje GConvGRU najprv cez `torch_geometric_temporal`, inak cez zálohu `src/gconvgru.py` (ChebConv); chýbajúci `torch_geometric_temporal` je pri funkčnej zálohe iba INFO. Pri builde torch, pre ktorý torch 2.5.1 neexistuje (napr. `cu128` pri RTX 50xx), navrhuje `--index-url …/whl/cpu` a PyG index `torch-2.5.0+cpu`.
- Prečo: dohodnutá výnimka zo zmrazenia (verzie od B) a požiadavky B schválené A: bez zálohy by `check_env` hlásil B stále FAIL, a návrh `torch==2.5.1 …/cu128` neexistuje (B aj C trénujú na `2.5.1+cpu`).
- Dopad: `torch_geometric` je v `requirements.txt` pre všetkých (pravidlo 13) – C a A ho doinštalujú cez `pip install -r requirements.txt` (čistý Python, bez natívnych knižníc). Overené: skutočné prostredie A (rola A, B, C), simulácia torch `2.7.0+cu128` a chýbajúceho PyG; každý balík sa vo výpise objaví raz.

### [Obmedzenie] Záporné ME modelov: L1 loss odhaduje podmienený medián
- Dátum, autor: 2026-12-07, A
- Čo: oba modely sa učia s L1 loss, ktorá odhaduje podmienený medián, nie priemer. Meškania sú silne zošikmené doprava (test, y_mask = 1: priemer 10,18, medián 3,88 min, medián − priemer −6,29, šikmosť 5,3; train −7,86), preto modely majú záporné ME nezávisle od posunu úrovne medzi train a test.
- Dôkaz: medián chyby GConvGRU −0,20 / ConvLSTM +0,09 min, podhodnotených 51 % / 49 %, ale ME −2,78 / −2,57 min. Posun úrovne (train 13,40 → test 10,18) by ME tlačil kladne – tak je to pri hourmean (priemer z train): ME +3,16, medián chyby +6,80, nadhodnotených 74 %.
- Na obhajobu: pre L1 je MAE (pravidlo 9) správna metrika; záporné ME je dôsledok voľby loss, nie chyba modelu. Nevychýlený priemer by dala MSE loss, za cenu horšieho MAE a citlivosti na extrémy.

### [Rozhodnutie] Vyhodnotenie hypotéz H1–H3 (bez úpravy hypotéz)
- Dátum, autor: 2026-12-07, A
- H1 nepotvrdená: d = |e_ConvLSTM| − |e_GConvGRU| východ −0,08 [−0,17; 0,00], západ −0,15 [−0,32; −0,03], východ − západ +0,06 [−0,06; 0,22]. Najlepší GConvGRU má K = 1 (graf nepoužíva), takže porovnanie je ConvLSTM (vidí susedov) proti GRU bez susedov. Na val bol graf horší: K = 1 6,250, K = 2 6,367 (+0,118 pri rovnakých ostatných parametroch), K = 3 6,389.
  Doplnené 2026-12-07 – graf na teste (predregistrovaná ablácia `gconvgru_k3`, #12 s K = 3): MAE k3 − K = 1 celkovo +0,21 [+0,09; +0,37] min (7,59 vs 7,39), východ +0,06 [−0,06; +0,19], západ +0,36 [+0,15; +0,70], východ − západ −0,30 [−0,70; −0,02]. Graf na teste nepomáha ani na východe; menej škodí v koridore PHL–LGA–BOS, kde je priestorová väzba silná (notebook 02, časť 5).
- H2 nepotvrdená (relatívne zlepšenie oproti persistence, metrika z notebooku 03): Sneh 19,1 % / 21,1 %, Dazd_silny 27,1 % / 25,5 %, Bez_javov 26,8 % / 28,0 % (GConvGRU / ConvLSTM). Doplnkovo v minútach je zlepšenie najväčšie pri Dazd_silny (4,5 / 4,3 min).
- H3 čiastočne: hourmean ME +3,16 (potvrdené); modely ME −2,78 / −2,57 – opačné znamienko, vysvetlené L1 (zápis vyššie).
- Ďalej: GConvGRU 7,39 vs ConvLSTM 7,27 min, Wilcoxon významný iba pri Bez_javov (p = 0,011); ablácie bez počasia bez významného rozdielu, náznak prínosu počasia iba pri snehu.

### [Nápad] Graf ablácií: os x bez kategórie Iné
- Dátum, autor: 2026-12-07, A
- Čo: v `03_ablations.png` roztiahne os x interval kategórie Iné (n = 6) a ostatné kategórie sú stlačené. Os x určiť podľa ostatných kategórií (ako v `03_mae_by_weather.png`). Infraštruktúra je zmrazená – iba nápad.

### [Rozhodnutie] A preberá časť B
- Dátum, autor: 2026-12-07, A
- Čo: B už na projekte nepracuje, jeho časť (GConvGRU) preberá A: súbory `src/gconvgru.py`, `src/train_gconvgru.py`, `results/pred_gconvgru_*` a `results/gconvgru_*` (tabuľka vlastníctva v `CLAUDE.md`). Hotová práca B (PR #13 – model, ladenie, predikcie, ablácia bez počasia, zápisy v sekcii B) sa nemení; sekciu B v zápisníku A nepíše, nové zápisy ku GConvGRU idú do sekcie A.
- Prečo: projekt potrebuje dokončiť abláciu `gconvgru_k3` a prípadné opravy GConvGRU a nikto iný ich nemôže robiť.
- Dopad: kód B sa nemení; doplnky (napr. ablácia) A píše do vlastných súborov, ktoré model a tréningovú logiku B iba importujú.

### [Rozhodnutie] Ablácia gconvgru_k3 stanovená pred výsledkom
- Dátum, autor: 2026-12-07, A
- Čo: najlepšia konfigurácia B #12 (hidden 32, 2 vrstvy, lr 1e-3, dropout 0,2) s vynúteným K = 3, ostatné rovnaké ako u B (Adam, batch 64, najviac 100 epôch, early stopping na val MAE s y_mask = 1, patience 10, maskovaný L1), seed 42, CPU ako u B. Výstup `results/pred_gconvgru_k3_h1.csv`, `model` = `gconvgru_k3` (pravidlo 12), bez `best_config.json`.
- Prečo: slúži iba na odpoveď, či graf pomáha na teste (najlepší GConvGRU má K = 1 a graf nepoužíva, zápis *Vyhodnotenie hypotéz H1–H3*), nie na výber modelu – hlavný model ostáva `gconvgru` (K = 1, výber podľa val). Výsledok zapíšeme bez ohľadu na smer.
- Vyhodnotenie (stanovené vopred): rozdiel MAE `gconvgru_k3` − `gconvgru` (y_mask = 1) celkovo, podľa počasia a pre východ (PHL, LGA, BOS) a západ (ORD, DTW, CLE), s 95 % intervalom z bootstrapu po dňoch. Rozdiel < 0 znamená, že graf na teste pomáha.
- Kontrola zopakovateľnosti pred abláciou: konfigurácia #12 s K = 1 na CPU so seed 42 musí dať val MAE ≈ 6,250 a test MAE ≈ 7,39 (rozdiel do ~0,05 min); inak sa ablácia nespustí a rozdiel sa najprv vysvetlí. Pokusný beh s K = 1 sa do `results/` neukladá.

### [Rozhodnutie] Výsledok ablácie gconvgru_k3: graf na teste nepomáha
- Dátum, autor: 2026-12-07, A
- Kontrola zopakovateľnosti: #12 s K = 1 na CPU (torch 2.5.1, seed 42) dal val MAE 6,2496 a test MAE 7,3867 – zhoda s B na 4 desatinné miesta, predikcie identické s `pred_gconvgru_h1.csv` (max. rozdiel 0,0000 min). Ablácia sa preto spustila.
- Výsledok (#12 s K = 3, 31 809 parametrov oproti 10 881, val MAE 6,490 oproti 6,250; test, y_mask = 1, n = 5855, rozdiel MAE `gconvgru_k3` − `gconvgru`, 95 % interval z bootstrapu po dňoch): celkovo +0,21 [+0,09; +0,37] min (7,59 vs 7,39); Sneh +1,10 [+0,31; +2,19], Hmla +0,39 [−0,08; +0,80], Dazd_silny +0,02 [−0,98; +0,98], Dazd_slaby +0,01 [−0,47; +0,50], Bez_javov +0,15 [+0,04; +0,29]; východ +0,06 [−0,06; +0,19], západ +0,36 [+0,15; +0,70], východ − západ −0,30 [−0,70; −0,02].
- Záver: graf (ChebConv s K = 3, susedia do vzdialenosti 2) na teste nepomáha – model je celkovo významne horší, najviac pri snehu (ten je v teste hlavne na západe, zápis *Kategória Sneh v teste sú prevažne západné letiská*). Na východe je rozdiel nevýznamný a významne menší ako na západe, čo zodpovedá silnej priestorovej väzbe v koridore PHL–LGA–BOS (notebook 02, časť 5), no ani tam graf presnosť nezlepší. Výber K = 1 podľa val sa na teste potvrdil.
- Na obhajobu: „Priestorovú informáciu sme otestovali vopred stanovenou abláciou: GConvGRU s K = 3 je na teste o 0,21 min horší. Meškanie o hodinu dopredu určuje hlavne vlastná história letiska; susedia pomáhajú najviac tam, kde je väzba silná (východ), ale ani tam nie významne.“ Ide o jeden beh so seed 42.
- Súbory: `src/ablation_gconvgru_k3.py` (A, importuje model a tréning B, kód B bez zmeny; `--check`, `--report`), `results/pred_gconvgru_k3_h1.csv`, `results/gconvgru_k3_{history.csv,summary.json,log.txt}`, `results/eval/comparison_gconvgru_k3_{weather,region}.csv`, notebook 03 (časť 8, graf `03_ablations.png`).

---

## B – GConvGRU

<!-- Zápisy osoby B: architektúra, hyperparametre, problémy s knižnicou, obmedzenia modelu -->

### [Obmedzenie] Tréning na CPU – RTX 5070 nepodporuje torch 2.5.1
- Dátum, autor: 2026-12-06, B
- Čo: RTX 5070 (Blackwell, sm_120) potrebuje CUDA 12.8 build, ktorý existuje až od torch 2.7.0 (index cu128: 2.7.0–2.11.0); buildy 2.5.1+cu121/cu124 nemajú kernely pre sm_120. Používam `torch==2.5.1+cpu`, ostatné balíky presne podľa `requirements.txt` (Python 3.11.9, venv). `check_env.py` pri torch +cu128 navrhuje `torch==2.5.1 --index-url …/cu128`, ktorý neexistuje – nahlásené A.
- Prečo: pravidlo 13 – rovnaká verzia torch pre celý tím (rovnako ako C).
- Dopad: iba dlhší tréning (ladenie 20 konfigurácií 43 min), výsledky nie (rovnaká verzia, seed 42).

### [Rozhodnutie] GConvGRU ručne cez ChebConv namiesto torch_geometric_temporal
- Dátum, autor: 2026-12-06, B
- Čo: `torch_geometric_temporal` 0.56.2 sa nedá importovať: Smart App Control vo Windows blokuje nepodpísané natívne knižnice `torch_sparse` a `torch_scatter` (WinError 4551, wheely +pt25cpu z data.pyg.org) a PyG Temporal importuje `torch_sparse` napevno v `__init__` (cez EvolveGCNO). Podľa záložného postupu z promptu B je GConvGRU v `src/gconvgru.py` napísaný cez `torch_geometric.nn.ChebConv` (`torch_geometric==2.8.1`, ktorý bez `torch_sparse` funguje, iba ho vypne) s rovnakými rovnicami ako `torch_geometric_temporal.nn.recurrent.GConvGRU` (Seo et al. 2018): Z = σ(Cheb(X) + Cheb(H)), R = σ(Cheb(X) + Cheb(H)), H̃ = tanh(Cheb(X) + Cheb(H ⊙ R)), H' = Z ⊙ H + (1 − Z) ⊙ H̃, normalizácia „sym" ako v PyG Temporal. `torch_geometric_temporal`, `torch_scatter` a `torch_sparse` sú odinštalované.
- Prečo: vypnutie Smart App Control je bezpečnostný zásah do systému, ktorý sa nedá ľahko vrátiť; ručná implementácia je krátka a overiteľná (samotest `python src/gconvgru.py`).
- Dopad: `check_env.py --role B` hlási FAIL v teste GConvGRU (importuje `torch_geometric_temporal`) – nahlásené A s návrhom testovať zálohu `src/gconvgru.py`. A pripína iba `torch_geometric==2.8.1` (inštalácia `pip install torch_geometric==2.8.1`, bez ďalších balíkov). `spatial_op` v `best_config.json` = "ChebConv".
- Na obhajobu: architektúra je rovnaká ako v knižnici, iba bez závislosti na `torch_sparse`.

### [Rozhodnutie] Architektúra GConvGRU a príprava dát
- Dátum, autor: 2026-12-06, B
- Čo: vstup [batch, 12, 6, F], 12 časových krokov s prenášaným skrytým stavom, 1–2 vrstvy GConvGRU nad sebou, dropout medzi vrstvami a pred hlavou, posledný skrytý stav → `Linear(hidden → 1)` pre každý uzol → [batch, 6]. Dávka = disjunktný graf s batch × 6 uzlami (edge_index posunutý o 6 pre každú vzorku). Graf (edge_index, edge_weight) z `meta.json`. Cieľ sa normalizuje z train časti iba z hodín s y_mask = 1 (mean 13,40, std 26,33 min, rovnako ako C), loss = maskovaný L1 na normalizovanom y, val MAE a predikcie v minútach, bez orezania predikcií.
- Prečo / dôkaz: prompt B, body 1–3. Samotest `python src/gconvgru.py`: tvary a backward pre 18 kombinácií hidden × K × vrstvy, maska (cieľ s y_mask = 0 nemení loss), dosah K (1 krok, zmena na ORD: K = 1 iba ORD, K = 2 ORD + DTW, K = 3 ORD + DTW + CLE), nezávislosť vzoriek v dávke, preučenie 16 okien (L1 0,849 → 0,019).
- Kontrola úniku: cieľová hodina s = t+1 leží v danej časti, okno s−12..s−1 smie siahať do predchádzajúcej (pravidlo 6); okná train/val/test = 6115/1313/1314. Normalizácia y aj X iba z train. Test sa predikoval raz, po výbere podľa val.

### [Rozhodnutie] Ladenie: 20 zo 72 kombinácií náhodne, najlepšia #12 (K = 1)
- Dátum, autor: 2026-12-06, B
- Čo: mriežka z promptu (hidden {32, 64, 128} × K {1, 2, 3} × vrstvy {1, 2} × lr {1e-3, 5e-4} × dropout {0, 0,2}) má 72 kombinácií, limit je 20 (pravidlo 11) → náhodný výber 20 bez opakovania, `random.Random(42)`. Pevne rovnako ako C (férové porovnanie): Adam, batch 64, najviac 100 epôch, early stopping na val MAE (y_mask = 1), patience 10, seed 42. Výber iba podľa val MAE.
- Výsledok: najlepšia #12 – hidden 32, K 1, 2 vrstvy, lr 1e-3, dropout 0,2; 10 881 parametrov; val MAE 6,250 min (najlepšia epocha 32, spolu 42 = `epochs_trained`). Všetkých 20 konfigurácií má val MAE 6,25–6,59 min. Podľa K: K = 1 (7 konfigurácií) najlepšia 6,250 / priemer 6,294, K = 2 (8) 6,367 / 6,441, K = 3 (5) 6,389 / 6,453. Tabuľka `results/gconvgru_tuning.csv`, krivky `results/gconvgru_history.csv` a `results/gconvgru_training_curves.png`, log `results/gconvgru_train_log.txt`.
- Test (raz, y_mask = 1, n = 5855): MAE 7,39 / RMSE 15,69 / ME −2,78 min (ConvLSTM 7,27 / 15,46 / −2,57, persistence 9,91 / 18,98). Podľa počasia lepší ako ConvLSTM pri Hmla (6,47 vs 6,67) a Dazd_silny (12,20 vs 12,47), horší pri Sneh, Dazd_slaby a Bez_javov.

### [Obmedzenie] Najlepší GConvGRU nepoužíva graf (K = 1)
- Dátum, autor: 2026-12-06, B
- Čo: ChebConv s K = 1 je iba lineárna transformácia vlastných príznakov uzla (T₀ = I), hrany ani ich váhy nepoužíva. Vybraný model je preto v praxi GRU pre každé letisko zvlášť so zdieľanými váhami; informáciu o susedoch má iba nepriamo (avg_arr_delay obsahuje prílety z iných letísk). Všetky konfigurácie s K = 2 a K = 3 mali horšie val MAE.
- Prečo akceptujeme: K = 1 je v mriežke z promptu a výber je iba podľa val (pravidlo 11); dodatočne vynútiť K ≥ 2 by bol výber podľa toho, čo chceme vidieť. Priestorová väzba v koridore PHL–LGA–BOS (zápis A) sa na val (13. 9. – 7. 11.) v presnosti neprejavila – meškanie je silne autokorelované a vlastná minulosť letiska ho vysvetľuje lepšie ako susedia.
- Dopad: ablácia `gconvgru_noweights` (edge_weight = 1) sa nerobí – pri K = 1 by bola s rovnakým seedom identická s hlavným modelom. H1 (výhoda GConvGRU na PHL, LGA, BOS) teda netestuje prínos grafu, ale rozdiel GRU bez priestoru vs ConvLSTM s kernelom cez susedov. Dosah K na ceste so 6 uzlami: K = 3 by v jednom kroku videl dvoch susedov, cez 12 krokov rekurencie celú trasu.
- GRU vs LSTM: GConvGRU má GRU bunku (2 brány), ConvLSTM LSTM (3 brány + pamäťová bunka); rozdiel 0,12 min v teste nemožno pripísať iba priestorovej reprezentácii (zápis A *Modely sa líšia nielen priestorom, ale aj rekurentnou bunkou*).
- Na obhajobu: „V našom ladení graf nepomohol – najlepší GConvGRU má K = 1. Meškanie hodinu dopredu určuje hlavne vlastná história letiska; susedné letiská pridávajú na val dátach skôr šum. Je to výsledok, nie chyba – výber sme robili iba podľa val."

### [Rozhodnutie] Ablácia bez počasia: rovnaké hyperparametre, počasie neprinieslo zlepšenie
- Dátum, autor: 2026-12-06, B
- Čo: `python src/train_gconvgru.py --no-weather` – bez `config.WEATHER_FEATURES` (F = 7), s hyperparametrami hlavného modelu (bez nového ladenia), → `results/pred_gconvgru_noweather_h1.csv`, `model` = `gconvgru_noweather`, súhrn `results/gconvgru_noweather_summary.json`, log `results/gconvgru_noweather_log.txt`.
- Výsledok: val MAE 6,240 min (hlavný 6,250). Test, y_mask = 1, n = 5855: MAE 7,37 vs 7,39 min (hlavný model), RMSE 15,76 vs 15,69, ME −2,81 vs −2,78. Podľa počasia: bez počasia je horšia iba pri Sneh (12,40 vs 12,18, n = 391), mierne lepšia pri Hmla (6,44 vs 6,47), Dazd_silny (12,07 vs 12,20), Dazd_slaby (8,54 vs 8,68) a Bez_javov (6,70 vs 6,72). Štatistickú významnosť (bootstrap po dňoch) počíta notebook 03.
- Na obhajobu: rovnaký záver ako pri ConvLSTM (zápis C) – meteorologické príznaky celkovo nepomáhajú, náznak prínosu je iba pri snehu. Vplyv počasia je z veľkej časti už v meškaní predchádzajúcich hodín. Výsledky sú z jedného behu (seed 42), rozdiely v stotinách minúty sú v rozsahu náhody.

### [Rozhodnutie] Odchýlky od pravidiel a promptu
- Dátum, autor: 2026-12-06, B
- Čo: od pravidiel žiadne. Od promptu: GConvGRU cez ChebConv namiesto `torch_geometric_temporal` (záložný postup z promptu, zápis vyššie) a bez ablácie `noweights` (zápis *Najlepší GConvGRU nepoužíva graf*). Doplnené to, čo prompt nešpecifikuje, rovnako ako C: náhodný výber 20 konfigurácií (seed 42), batch 64, max 100 epôch, ablácia s hyperparametrami hlavného modelu. `python src/evaluate.py --baselines` som overil nad kópiou `results/pred_*.csv` mimo repa, aby sa neprepísali súbory A (`results/eval/`, baselines); prešiel bez chyby a baselines sedia so zápisom A (persistence 9,91, hourmean 13,81). Váhy `results/gconvgru_best.pt` nie sú v gite.

---

## C – ConvLSTM

<!-- Zápisy osoby C: architektúra, hyperparametre, obmedzenia modelu (napr. predpoklad pravidelnej mriežky) -->

### [Obmedzenie] Tréning na CPU – GPU RTX 5060 nepodporuje torch 2.5.1
- Dátum, autor: 2026-12-04, C
- Čo: RTX 5060 Laptop (Blackwell, sm_120) nemá kernely v torch 2.5.1 (buildy cu121/cu124 končia pri sm_90); podpora je až od torch 2.7 + cu128. Používam `torch==2.5.1+cpu` vo venv s Pythonom 3.11.9 (doinštalovaný cez winget), ostatné balíky presne podľa `requirements.txt`.
- Prečo: pravidlo 13 – rovnaká verzia torch pre celý tím; novší torch by menil prostredie.
- Dopad: iba dlhší tréning (ladenie 20 konfigurácií ≈ 30 min), výsledky nie (rovnaká verzia, seed 42). Model je malý (5,6 tis.–263 tis. parametrov).

### [Rozhodnutie] Architektúra ConvLSTM a príprava dát
- Dátum, autor: 2026-12-04, C
- Čo: vlastná `ConvLSTMCell` (`src/convlstm.py`): brány i, f, o, g cez jednu `Conv2d` na spojení [x, h], kernel (1, k), padding (0, k//2), šírka ostáva 6. 1–2 vrstvy, dropout medzi vrstvami a pred hlavou, posledný skrytý stav → `Conv2d 1x1` → [batch, 6]. Vstup [batch, 12, F, 1, 6] (kanály = príznaky, šírka v poradí `config.AIRPORTS`). Cieľ sa normalizuje z train časti, iba hodiny s y_mask = 1 (mean 13,40, std 26,33 min); loss = maskovaný L1 na normalizovanom y (rovnaké optimum ako L1 v minútach, iba škálovaný), val MAE a predikcie sú v minútach. Predikcie sa neorezávajú na [−30, 300] – pravidlo 3 orezáva iba y.
- Prečo / dôkaz: prompt C, body 1–2. Samotest `python src/convlstm.py`: tvary a backward pre všetkých 24 kombinácií architektúry, maska (cieľ s y_mask = 0 nemení loss ani gradient), priestor (k = 3, 1 krok: zmena na ORD ovplyvní iba ORD a DTW), preučenie 16 okien (L1 0,951 → 0,012).
- Kontrola úniku: cieľová hodina s = t+1 leží v danej časti, okno s−12..s−1 smie siahať do predchádzajúcej (pravidlo 6); okná train/val/test = 6115/1313/1314 (train začína až s = 12, aby okno nesiahalo pred začiatok radu). Normalizácia y aj X iba z train. Test sa predikoval raz, po výbere podľa val.

### [Rozhodnutie] Ladenie: 20 z 48 kombinácií náhodne, najlepšia #10
- Dátum, autor: 2026-12-04, C
- Čo: mriežka z promptu (hidden {16, 32, 64} × k {3, 5} × vrstvy {1, 2} × lr {1e-3, 5e-4} × dropout {0, 0,2}) má 48 kombinácií, limit je 20 (pravidlo 11) → náhodný výber 20 bez opakovania, `random.Random(42)`. Pevne: Adam, batch 64, najviac 100 epôch, early stopping na val MAE (y_mask = 1), patience 10, seed 42 pre inicializáciu aj poradie dávok. Výber iba podľa val MAE.
- Výsledok: najlepšia #10 – hidden 16, k 3, 2 vrstvy, lr 1e-3, dropout 0,2; 11 857 parametrov; val MAE 6,210 min (najlepšia epocha 37, spolu 47 epôch; `epochs_trained` v `best_config.json` = 47 vrátane patience). Všetkých 20 konfigurácií má val MAE 6,21–6,33 min, teda väčší model ani širší kernel nepomáhajú; 2 vrstvy s dropoutom vychádzajú mierne najlepšie. Tabuľka `results/convlstm_tuning.csv`, krivky `results/convlstm_history.csv` a `results/convlstm_training_curves.png`, log `results/convlstm_train_log.txt`.
- Na obhajobu: val MAE je nižšie ako train MAE, lebo val (13. 9. – 7. 11.) má nižšie meškania ako train s letným vrcholom (zápis A *Rozdielna úroveň meškania v train a v teste*) a train MAE sa meria so zapnutým dropoutom. Malý rozptyl medzi konfiguráciami ukazuje, že presnosť obmedzujú skôr dáta (autokorelácia meškania, málo príznakov počasia) než kapacita modelu.

### [Obmedzenie] ConvLSTM predpokladá pravidelnú mriežku
- Dátum, autor: 2026-12-04, C
- Čo: trasa ORD–DTW–CLE–PHL–LGA–BOS je 1D mriežka 1×6, kde sú všetci susedia rovnako ďaleko a konvolúcia má pre každú dvojicu susedov rovnaké váhy (zdieľaný kernel). Skutočné vzdialenosti (napr. LGA–BOS vs CLE–PHL) model nevidí, GConvGRU ich má v `edge_weight`. Okrajové letiská ORD a BOS majú zero padding, teda iba jedného suseda, čo zodpovedá trase.
- Dosah kernelu: k = 3 vidí v jednom časovom kroku iba priamych susedov, k = 5 dvoch na každú stranu. Rekurenciou cez stav h sa informácia za 12 krokov dostane cez celú trasu, takže ORD môže nepriamo ovplyvniť aj BOS.
- LSTM vs GRU: ConvLSTM má LSTM bunku (3 brány + pamäťová bunka), GConvGRU GRU (2 brány) – rozdiel v presnosti nemožno celý pripísať mriežke oproti grafu (zápis A *Modely sa líšia nielen priestorom, ale aj rekurentnou bunkou*).
- Na obhajobu: „ConvLSTM berie trasu ako pravidelnú 1D mriežku s rovnakými vzdialenosťami a váhami susedov, graf v GConvGRU používa váhy hrán podľa vzdialenosti.“

### [Rozhodnutie] Ablácia bez počasia: rovnaké hyperparametre, počasie neprinieslo zlepšenie
- Dátum, autor: 2026-12-04, C
- Čo: `python src/train_convlstm.py --no-weather` – bez `config.WEATHER_FEATURES` (F = 7), s hyperparametrami najlepšieho modelu (bez nového ladenia, aby sa líšili iba príznaky), → `results/pred_convlstm_noweather_h1.csv`, `model` = `convlstm_noweather`, súhrn `results/convlstm_noweather_summary.json`.
- Výsledok: val MAE 6,200 min (hlavný 6,210). Test, y_mask = 1, n = 5855: MAE 7,23 vs 7,27 min (hlavný model), RMSE 15,43 vs 15,46, ME −2,76 vs −2,57. Podľa počasia: bez počasia je horšia iba pri Sneh (12,24 vs 11,87, n = 391) a Dazd_silny (12,49 vs 12,47), pri Hmla, Dazd_slaby a Bez_javov mierne lepšia. Rozdiely sú v desatinách minúty; štatistickú významnosť (bootstrap po dňoch) počíta notebook 03.
- Na obhajobu: meteorologické príznaky pri ConvLSTM celkovo nepomáhajú – súlad so zápisom A, že typ počasia vysvetľuje ~3 % variability hodinového meškania. Vplyv počasia je už z veľkej časti obsiahnutý v meškaní predchádzajúcich hodín (avg_dep_delay, avg_arr_delay v okne). Náznak prínosu je iba pri snehu. Výsledky sú z jedného behu (seed 42), rozdiel 0,05 min môže byť v rozsahu náhody inicializácie.

### [Rozhodnutie] Odchýlky od pravidiel a promptu
- Dátum, autor: 2026-12-04, C
- Čo: žiadne. Doplnené iba to, čo prompt nešpecifikuje: náhodný výber 20 konfigurácií (seed 42), batch 64, max 100 epôch, ablácia s hyperparametrami hlavného modelu. `python src/evaluate.py --baselines` som overil nad kópiou `results/pred_*.csv` mimo repa, aby sa neprepísali súbory A (`results/eval/`, baselines); prešiel bez chyby a baselines sedia so zápisom A (persistence 9,91, hourmean 13,81). Váhy `results/convlstm_best.pt` nie sú v gite.
