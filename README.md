# VU-ML4

## Prieš paleidžiant

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## `main.py` paleidimas

`main.py` galimi trys paleidimo būdai:

```bash
python main.py all        # vientisas kodas
python main.py <skyrius>  # visi tam tikro ataskaitos skyriaus skriptai, pvz. python main.py 4
python main.py <skriptas> # paleidžia vieną skriptą, pvz. python main.py 4_knn_testavimas
```

arba:

```bash
python3 main.py all        # vientisas kodas
python3 main.py <skyrius>  # visi tam tikro ataskaitos skyriaus skriptai, pvz. python main.py 4
python3 main.py <skriptas> # paleidžia vieną skriptą, pvz. python main.py 4_knn_testavimas
```

rf parametrai - gali ilgai skaičiuoti.

Galima nurodyti kelis argumentus, pvz. `python main.py 2 5_palyginimas`. Paleidus `python main.py` be argumentų, išvedamas skyrių ir skriptų sąrašas.

| Skyrius | Skriptai |
| --- | --- |
| `2` | `2_duomenys`, `apdorojimas`, `padalijimas` |
| `4` | `4_knn_find_parameters`, `4_knn_testavimas`, `4_nb_parameters`, `4_nb_testavimas`, `4_rf_parameters`, `4_rf_testavimas` |
| `5` | `5_palyginimas` |

Atskirus skriptus galima paleisti ir po vieną, pvz. `python 4_knn_testavimas.py`. `aibes_apdorojimas/apdorojimas.py` reikia leisti iš `aibes_apdorojimas/` aplanko, nes jis skaito ir rašo failus einamajame kataloge.

## Struktūra

| Direktorija / failas | Paskirtis |
| --- | --- |
| `csv/` | Netrinti, reikalingi skaitymui. Pradiniai duomenys (`A24.csv`), išvalyti duomenys (`A24_clean.csv`) ir užfiksuotas padalijimas (`padalijimas.csv`). `main.py` skriptai čia nieko nerašo. |
| `rezultatai/` | Visi skriptų sugeneruoti `.csv` failai. |
| `img/` | Sukurtos vizualizacijos, grafikai. |
| `aibes_apdorojimas/` | Duomenų valymo skriptas (`A24.csv` → `A24_clean.csv`). |
| `common.py` | Bendri keliai, konstantos ir duomenų nuskaitymo funkcijos. |
| `2_*.py`, `4_*.py`, `5_*.py`, `padalijimas.py` | Atskiri kiekvieno skyriaus skriptai. |
| `main.py` | Visi skriptai viename faile. |

## Duomenų padalijimas

`padalijimas.py` vieną kartą padalija duomenis į mokymo ir testavimo aibes (80 / 20, stratifikuotai) ir mokymo aibę į 5 kryžminės validacijos dalis (`RANDOM_STATE = 42`).

`csv/padalijimas.csv` tą padalijimą užfiksuoja. Kiekvienam objektui (`id`) jame nurodyta, kuriai aibei jis priklauso (`aibe`) ir kuriai CV daliai (`dalis`, testavimo objektams `-1`).

Skaitoma per `load_split()` ir `load_cv()`, todėl visi skriptai naudoja lygiai tą patį padalijimą. Paleidus `padalijimas` ar `apdorojimas` per `main.py`, nauji failai įrašomi į `rezultatai/`, o `csv/` failai nekeičiami.

## Priklausomybės

4 skyriaus skriptai skaito `csv/A24_clean.csv` ir `csv/padalijimas.csv`, todėl juos galima paleisti iš karto, nepaleidus 2 skyriaus. `4_knn_testavimas`, `4_nb_testavimas` ir `4_rf_testavimas` naudoja parametrus, kurie jau įrašyti kode (`BEST_PARAMS`), todėl parametrų paieškos paleisti nereikia.

`5_palyginimas` skaito 4 skyriaus rezultatus iš `rezultatai/` (`4_<metodas>_cv.csv` ir `4_<metodas>_prognozes.csv`), todėl prieš jį reikia paleisti 4 skyrių (`python main.py 4 5`). Lyginami trys metodai: kNN, NB ir RF. Jei kurio nors metodo failų nėra, tas metodas praleidžiamas.
