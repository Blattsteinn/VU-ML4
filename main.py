# ======================================================================
# common.py (shared constants and loaders, used by every script)
# ======================================================================
from pathlib import Path

import pandas as pd
from sklearn.model_selection import PredefinedSplit

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "img"
REZ_DIR = ROOT / "rezultatai"  # visi sugeneruoti .csv rezultatai
IMG_DIR.mkdir(exist_ok=True)
REZ_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CLASS_COL = "class"
ID_COL = "id"
TEST_SIZE = 0.2
N_FOLDS = 5

RAW_FILE = CSV_DIR / "A24.csv"
DATA_FILE = CSV_DIR / "A24_clean.csv"
NEW_DATA_FILE = REZ_DIR / "A24_clean.csv"  # apdorojimas iraso cia
SPLIT_FILE = CSV_DIR / "padalijimas.csv"  # skaitoma (csv/ tik skaitymui)
NEW_SPLIT_FILE = REZ_DIR / "padalijimas.csv"  # padalijimas iraso cia

# pvz:
# X_train, X_test, y_train, y_test = load_split()
# search = GridSearchCV(pipe, grid, cv=load_cv(), scoring="f1_macro")
# search.fit(X_train, y_train)
# save_results("knn", search, X_test, y_test)

def load_data():
    df = pd.read_csv(DATA_FILE)
    df.index.name = ID_COL
    y = df[CLASS_COL]
    X = df.drop(columns=CLASS_COL)
    return X, y

def load_split():
    X, y = load_data()
    split = pd.read_csv(SPLIT_FILE, index_col=ID_COL)
    train = split.index[split["aibe"] == "mokymo"]
    test = split.index[split["aibe"] == "testavimo"]
    return X.loc[train], X.loc[test], y.loc[train], y.loc[test]

def load_cv():
    split = pd.read_csv(SPLIT_FILE, index_col=ID_COL)
    folds = split.loc[split["aibe"] == "mokymo", "dalis"]
    return PredefinedSplit(folds.to_numpy())

def save_results(metodas, search, X_test, y_test):
    i = search.best_index_
    cv = pd.DataFrame({
        "dalis": range(N_FOLDS),
        "f1_macro": [search.cv_results_[f"split{k}_test_score"][i] for k in range(N_FOLDS)],
    })
    cv.to_csv(REZ_DIR / f"cv_{metodas}.csv", index=False)

    test = pd.DataFrame({"tikroji": y_test, "prognozuota": search.predict(X_test)}, index=X_test.index)
    proba = pd.DataFrame(
        search.predict_proba(X_test),
        index=X_test.index,
        columns=[f"p_{c}" for c in search.classes_],
    )
    pd.concat([test, proba], axis=1).to_csv(REZ_DIR / f"test_{metodas}.csv")


# 2_duomenys.py
def run_2_duomenys():
    import pandas as pd


    def main():
        df = pd.read_csv(RAW_FILE)
        X = df.drop(columns=CLASS_COL)
        print("Eiluciu:", len(df))
        print("Pozymiu:", X.shape[1])
        print("Klasiu:", df[CLASS_COL].nunique())
        print("Tekstiniai pozymiai:", X.select_dtypes(exclude="number").columns.tolist())

        counts = df[CLASS_COL].value_counts()
        freq = pd.DataFrame({"objektu_sk": counts, "dalis_proc": (counts / len(df) * 100).round(1)})
        print("Klasiu dazniai:")
        print(freq.to_string())
        freq.to_csv(REZ_DIR / "klasiu_dazniai.csv")

        big, small = counts.max(), counts.min()
        print("imb = M / m:", round(big / small, 2))
        print("minority % = m / M * 100:", round(small / big * 100, 2))
        print("Maziausios klases dalis imtyje, %:", round(small / len(df) * 100, 2))

        empty = pd.to_numeric(df["Empty_Index"], errors="coerce")
        from_log = 10 ** df["LogOfAreas"]
        mismatch = ((df["Pixels_Areas"].abs() - from_log).abs() / from_log) > 0.001
        problems = pd.Series({
            "Dublikatai": df.duplicated().sum(),
            "X_Minimum > X_Maximum": (df["X_Minimum"] > df["X_Maximum"]).sum(),
            "Neigiamas Pixels_Areas": (df["Pixels_Areas"] < 0).sum(),
            "|Pixels_Areas| nesutampa su 10^LogOfAreas": mismatch.sum(),
            "Neigiamas ir nesutampa net pakeitus zenkla": ((df["Pixels_Areas"] < 0) & mismatch).sum(),
            "Steel_Plate_Thickness su ' mm'": df["Steel_Plate_Thickness"].str.endswith(" mm").sum(),
            "Neskaitines Empty_Index reiksmes": (df["Empty_Index"].notna() & empty.isna()).sum(),
            "Edges_Index ne intervale [0; 1]": ((df["Edges_Index"] < 0) | (df["Edges_Index"] > 1)).sum(),
        })
        print("Kokybes problemos:")
        print(problems.to_string())

        missing = df.isna().sum()
        print("Praleistos reiksmes:")
        print(missing[missing > 0].to_string())


    main()


# aibes_apdorojimas/apdorojimas.py
def run_apdorojimas():
    import numpy as np
    import pandas as pd


    # ----------------------------------------------------------------------
    # Valymo zingsniai. Kiekvienas zingsnis taiso tik konkrecios eilutes
    # reiksmes pagal taisykle, eiluciu nesalina (isskyrus dublikatus)
    # ir nenaudoja jokios statistikos ar klasiu zymiu.
    # ----------------------------------------------------------------------

    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """1) Pašalinamos visiškai vienodos eilutės, kad tas pats objektas
        nepatektų ir į mokymo, ir į testavimo aibę. Indeksas perrašomas 0..n-1,
        nes jis vėliau naudojamas kaip objekto ID."""
        initial_rows = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"1) Pasalinta dublikatu: {initial_rows - len(df)}")
        return df


    def flag_bad_x_coordinates(df: pd.DataFrame) -> pd.DataFrame:
        mask_x = df["X_Minimum"] > df["X_Maximum"]
        df.loc[mask_x, ["X_Minimum", "X_Maximum"]] = np.nan
        print(f"2) X_Minimum ir X_Maximum -> NaN: {mask_x.sum()}")
        return df


    def abs_pixels_areas(df: pd.DataFrame) -> pd.DataFrame:
        """3) Plotas negali būti neigiamas. Neigiamos Pixels_Areas reikšmės
        laikomos ženklo klaida ir paverčiamos teigiamomis."""
        mask_neg = df["Pixels_Areas"] < 0
        df["Pixels_Areas"] = df["Pixels_Areas"].abs()
        print(f"3) Pakeista neigiamu Pixels_Areas: {mask_neg.sum()}")
        return df


    def flag_bad_pixels_areas(df: pd.DataFrame) -> pd.DataFrame:
        """4) LogOfAreas = log10(Pixels_Areas), todėl tas pats plotas saugomas du kartus.
        Pixels_Areas lyginamas su 10^LogOfAreas. LogOfAreas turi 4 skaitmenis po kablelio,
        todėl dideliems plotams skirtumas gali viršyti 1 pikselį, tad lyginamas santykinis
        skirtumas. Jei jis > 0.001, Pixels_Areas laikomas įvedimo klaida, paverčiamas NaN
        ir vėliau užpildomas Pipeline viduje tik mokymo dalies statistika.
        Žingsnis taip pat patvirtina 3 žingsnį: ženklą pakeitus, buvusios neigiamos
        reikšmės sutampa su 10^LogOfAreas."""
        from_log = 10 ** df["LogOfAreas"]
        rel_diff = (df["Pixels_Areas"] - from_log).abs() / from_log
        mask_log = rel_diff > 0.001
        df.loc[mask_log, "Pixels_Areas"] = np.nan
        print(f"4) Pixels_Areas -> NaN, kai santykinis skirtumas nuo 10^LogOfAreas > 0.001: {mask_log.sum()}")
        return df


    def fix_steel_plate_thickness(df: pd.DataFrame) -> pd.DataFrame:
        """5) Tekstas -> skaičius: '200 mm' paverčiama į 200."""
        df["Steel_Plate_Thickness"] = (
            df["Steel_Plate_Thickness"]
            .str.replace(" mm", "", regex=False)
            .pipe(pd.to_numeric, errors="coerce")
        )
        converted = int(df["Steel_Plate_Thickness"].notna().sum())
        print(f"5) Steel_Plate_Thickness konvertuota i skaicius: {converted}")
        return df


    def parse_empty_index(df: pd.DataFrame) -> pd.DataFrame:
        """6) Neskaitinės Empty_Index reikšmės (pvz. 'error', '?') -> NaN."""
        as_number = pd.to_numeric(df["Empty_Index"], errors="coerce")
        bad = df["Empty_Index"].notna() & as_number.isna()
        print("6) Neskaitines Empty_Index reiksmes:")
        print(df.loc[bad, "Empty_Index"].value_counts().to_string())
        df["Empty_Index"] = as_number
        return df


    def flag_bad_edges_index(df: pd.DataFrame) -> pd.DataFrame:
        """7) Edges_Index pagal aprašą yra intervale [0; 1]. Reikšmės už jo ribų
        laikomos klaida ir paverčiamos NaN (užpildomos Pipeline viduje)."""
        mask_edges = (df["Edges_Index"] < 0) | (df["Edges_Index"] > 1)
        df.loc[mask_edges, "Edges_Index"] = np.nan
        print(f"7) Edges_Index -> NaN, kai reiksme ne intervale [0; 1]: {mask_edges.sum()}")
        return df


    def report_missing(df: pd.DataFrame) -> pd.DataFrame:
        """8) Kiek NaN liko po valymo. Šios reikšmės bus užpildomos Pipeline viduje."""
        missing = pd.DataFrame(
            {
                "Truksta": df.isna().sum(),
                "Proc.": (df.isna().mean() * 100).round(2),
            }
        )
        print("8) Trukstamos reiksmes:")
        print(missing[missing["Truksta"] > 0].to_string())
        return df


    def clean_data(df: pd.DataFrame) -> pd.DataFrame:
        """Vykdo visas valymo pakopas nuosekliai."""
        steps = [
            remove_duplicates,
            flag_bad_x_coordinates,
            abs_pixels_areas,
            flag_bad_pixels_areas,
            fix_steel_plate_thickness,
            parse_empty_index,
            flag_bad_edges_index,
            report_missing,
        ]

        for step in steps:
            df = step(df)

        return df


    def main() -> None:
        df = pd.read_csv(RAW_FILE)
        df = clean_data(df)
        df.to_csv(NEW_DATA_FILE, index=False)
        print(f"Issaugota: {NEW_DATA_FILE}, eiluciu: {len(df)}")


    main()


# padalijimas.py
def run_padalijimas():
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, train_test_split


    def main():
        X, y = load_data()

        train, test = train_test_split(
            X.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )

        split = pd.DataFrame(index=X.index, columns=["aibe", "dalis"])
        split.loc[train, "aibe"] = "mokymo"
        split.loc[test, "aibe"] = "testavimo"
        split.loc[test, "dalis"] = -1

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        for k, (_, val) in enumerate(skf.split(train, y.loc[train])):
            split.loc[train[val], "dalis"] = k

        split["dalis"] = split["dalis"].astype(int)
        split.to_csv(NEW_SPLIT_FILE)

        print(f"Objektu: {len(X)}, mokymo: {len(train)}, testavimo: {len(test)}")
        proportions = pd.DataFrame({
            "visa": y.value_counts(normalize=True),
            "mokymo": y.loc[train].value_counts(normalize=True),
            "testavimo": y.loc[test].value_counts(normalize=True),
        })
        for k in range(N_FOLDS):
            proportions[f"dalis_{k}"] = y.loc[split.index[split["dalis"] == k]].value_counts(normalize=True)
        print("Klasiu proporcijos (%):")
        print((proportions * 100).round(1).to_string())
        print(f"Issaugota: {NEW_SPLIT_FILE}")


    main()


# 4_knn_find_parameters.py
def run_4_knn_find_parameters():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler


    SCORING = "f1_macro"
    TOP_N = 10
    K_VALUES = list(range(1, 32, 1))
    PARAM_GRID = {
        "knn__n_neighbors": K_VALUES,
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("knn", KNeighborsClassifier()),
        ])


    def evaluate_defaults(X_train, y_train):
        return cross_val_score(build_pipeline(), X_train, y_train, cv=load_cv(), scoring=SCORING)


    def search_parameters(X_train, y_train):
        search = GridSearchCV(build_pipeline(), PARAM_GRID, cv=load_cv(), scoring=SCORING)
        search.fit(X_train, y_train)
        return search


    def best_fold_scores(search):
        return np.array([
            search.cv_results_[f"split{fold}_test_score"][search.best_index_]
            for fold in range(search.n_splits_)
        ])


    def search_results_table(search):
        results = search.cv_results_
        table = pd.DataFrame({
            "n_neighbors": results["param_knn__n_neighbors"].astype(int),
            "weights": results["param_knn__weights"],
            "metric": results["param_knn__metric"],
            "vidurkis": results["mean_test_score"],
            "sn": results["std_test_score"],
        })
        return table.sort_values("vidurkis", ascending=False)


    def print_cv_summary(name, scores):
        print(f"{name}: macro-F1 = {scores.mean():.3f} +- {scores.std():.3f}")


    def warn_if_best_k_on_boundary(best_params):
        if best_params["knn__n_neighbors"] in (K_VALUES[0], K_VALUES[-1]):
            print("Geriausias k yra paieskos riboje")


    def save_cv_scores(default_scores, best_scores):
        table = pd.DataFrame({
            "dalis": np.arange(1, len(default_scores) + 1),
            "numatytieji": default_scores,
            "parinkti": best_scores,
        })
        table.to_csv(REZ_DIR / "4_knn_cv.csv", index=False)


    def save_search_results(results):
        results.to_csv(REZ_DIR / "4_knn_paieska_visi.csv", index=False)
        results.head(TOP_N).to_csv(REZ_DIR / "4_knn_paieska_top10.csv", index=False)


    def plot_macro_f1_by_k(results):
        fig, ax = plt.subplots(figsize=(8, 5))
        for (weights, metric), group in results.groupby(["weights", "metric"]):
            group = group.sort_values("n_neighbors")
            ax.errorbar(group["n_neighbors"], group["vidurkis"], yerr=group["sn"],
                        marker="o", capsize=3, label=f"{weights}, {metric}")
        ax.set_title("kNN macro-F1 priklausomybė nuo kaimynų skaičiaus (5 dalių CV)")
        ax.set_xlabel("Kaimynų skaičius k")
        ax.set_ylabel("macro-F1 vidurkis ± SN")
        ax.set_xticks(K_VALUES)
        ax.legend(title="Svoriai, metrika")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_knn_k.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, _, y_train, _ = load_split()

        default_scores = evaluate_defaults(X_train, y_train)
        print_cv_summary("Numatytieji parametrai", default_scores)

        search = search_parameters(X_train, y_train)
        best_scores = best_fold_scores(search)
        print(f"Parinkti parametrai: {search.best_params_}")
        print_cv_summary("Parinkti parametrai", best_scores)
        warn_if_best_k_on_boundary(search.best_params_)

        results = search_results_table(search)
        save_search_results(results)
        print(f"Geriausi {TOP_N} deriniai:")
        print(results.head(TOP_N).to_string(index=False))

        save_cv_scores(default_scores, best_scores)
        plot_macro_f1_by_k(results)


    main()


# 4_knn_testavimas.py
def run_4_knn_testavimas():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, balanced_accuracy_score,
                                 classification_report, f1_score, precision_recall_curve, roc_curve)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler, label_binarize


    BEST_PARAMS = {
        "knn__n_neighbors": 3,
        "knn__weights": "distance",
        "knn__metric": "manhattan",
    }


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("knn", KNeighborsClassifier()),
        ])


    def train_final_model(X_train, y_train):
        model = build_pipeline().set_params(**BEST_PARAMS)
        model.fit(X_train, y_train)
        return model


    def save_predictions(model, X_test, y_test, y_pred, probabilities):
        predictions = pd.DataFrame({"tikroji": y_test, "prognoze": y_pred}, index=X_test.index)
        for column, class_name in enumerate(model.classes_):
            predictions[f"p_{class_name}"] = probabilities[:, column]
        predictions.to_csv(REZ_DIR / "4_knn_prognozes.csv")


    def overall_metrics(y_test, y_pred):
        return pd.DataFrame({
            "matas": ["tikslumas", "macro-F1", "balansuotas tikslumas"],
            "reiksme": [
                accuracy_score(y_test, y_pred),
                f1_score(y_test, y_pred, average="macro"),
                balanced_accuracy_score(y_test, y_pred),
            ],
        })


    def compute_curves(y_test, probabilities, classes):
        y_true = label_binarize(y_test, classes=classes)
        roc, pr = {}, {}
        for column, class_name in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_true[:, column], probabilities[:, column])
            precision, recall, _ = precision_recall_curve(y_true[:, column], probabilities[:, column])
            roc[class_name] = (fpr, tpr, auc(fpr, tpr))
            pr[class_name] = (recall, precision, auc(recall, precision))
        return roc, pr


    def class_table(y_test, y_pred, roc, pr):
        report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        table = report.loc[list(roc), ["precision", "recall", "f1-score", "support"]]
        table.columns = ["preciziskumas", "jautrumas", "f1", "obj_kiekis"]
        table["obj_kiekis"] = table["obj_kiekis"].astype(int)
        table["roc_auc"] = [roc[class_name][2] for class_name in table.index]
        table["pr_auc"] = [pr[class_name][2] for class_name in table.index]
        return table


    def draw_curves(ax, curves, title, xlabel, ylabel, diagonal):
        for class_name, (x, y, area) in curves.items():
            ax.plot(x, y, label=f"{class_name} (AUC = {area:.3f})".replace(".", ","))
        if diagonal:
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(title="Klasė")
        ax.grid(alpha=0.3)


    def plot_roc_pr(roc, pr):
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 6))
        draw_curves(ax_roc, roc, "ROC kreivės", "Klaidingai teigiamų dalis (FPR)", "Jautrumas (TPR)", True)
        draw_curves(ax_pr, pr, "PR kreivės", "Jautrumas (recall)", "Preciziškumas (precision)", False)
        fig.suptitle("kNN ROC ir PR kreivės testavimo imtyje (viena prieš likusias)")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_knn_roc_pr.png", dpi=150)
        plt.close(fig)


    def plot_confusion_matrix(y_test, y_pred, classes):
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=classes, ax=ax,
                                                colorbar=False, xticks_rotation=45)
        ax.set_title("kNN sumaišymo matrica testavimo imtyje")
        ax.set_xlabel("Prognozuota klasė")
        ax.set_ylabel("Tikroji klasė")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_knn_sumaisymo_matrica.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, X_test, y_train, y_test = load_split()

        print(f"Galutinio modelio parametrai: {BEST_PARAMS}")
        model = train_final_model(X_train, y_train)

        y_pred = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        save_predictions(model, X_test, y_test, y_pred, probabilities)

        metrics = overall_metrics(y_test, y_pred)
        metrics.to_csv(REZ_DIR / "4_knn_testas.csv", index=False)
        print("Testavimo imtis:")
        print(metrics.to_string(index=False))

        roc, pr = compute_curves(y_test, probabilities, model.classes_)
        table = class_table(y_test, y_pred, roc, pr)
        table.to_csv(REZ_DIR / "4_knn_klasiu_rodikliai.csv", index_label="klase")
        print("Klasiu rodikliai ir plotai po kreivemis:")
        print(table.round(3).to_string())

        plot_roc_pr(roc, pr)
        plot_confusion_matrix(y_test, y_pred, model.classes_)


    main()


# 4_nb_parameters.py
def run_4_nb_parameters():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler


    SCORING = "f1_macro"
    TOP_N = 10
    VAR_SMOOTHING_VALUES = np.logspace(-15, -3, 13)
    PRIORS_VALUES = [None, [1 / 7] * 7]
    PARAM_GRID = {
        "nb__var_smoothing": VAR_SMOOTHING_VALUES,
        "nb__priors": PRIORS_VALUES,
    }


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("nb", GaussianNB()),
        ])


    def evaluate_defaults(X_train, y_train):
        return cross_val_score(build_pipeline(), X_train, y_train, cv=load_cv(), scoring=SCORING)


    def search_parameters(X_train, y_train):
        search = GridSearchCV(build_pipeline(), PARAM_GRID, cv=load_cv(), scoring=SCORING)
        search.fit(X_train, y_train)
        return search


    def best_fold_scores(search):
        return np.array([
            search.cv_results_[f"split{fold}_test_score"][search.best_index_]
            for fold in range(search.n_splits_)
        ])


    def search_results_table(search):
        results = search.cv_results_
        table = pd.DataFrame({
            "var_smoothing": results["param_nb__var_smoothing"].astype(float),
            "priors": [
                "None" if priors is None else "Vienodi (1/7)"
                for priors in results["param_nb__priors"]
            ],
            "vidurkis": results["mean_test_score"],
            "sn": results["std_test_score"],
        })
        return table.sort_values("vidurkis", ascending=False)


    def print_cv_summary(name, scores):
        print(f"{name}: macro-F1 = {scores.mean():.3f} +- {scores.std():.3f}")


    def save_cv_scores(default_scores, best_scores):
        table = pd.DataFrame({
            "dalis": np.arange(1, len(default_scores) + 1),
            "numatytieji": default_scores,
            "parinkti": best_scores,
        })
        table.to_csv(REZ_DIR / "4_nb_cv.csv", index=False)


    def save_search_results(results):
        results.to_csv(REZ_DIR / "4_nb_paieska_visi.csv", index=False)
        results.head(TOP_N).to_csv(REZ_DIR / "4_nb_paieska_top10.csv", index=False)


    def plot_macro_f1_by_var_smoothing(results):
        fig, ax = plt.subplots(figsize=(8, 5))
        for priors, group in results.groupby("priors"):
            ordered = group.sort_values("var_smoothing")
            ax.errorbar(ordered["var_smoothing"], ordered["vidurkis"], yerr=ordered["sn"],
                        marker="o", capsize=3, label=priors)
        ax.set_xscale("log")
        ax.set_title("Gaussian Naive Bayes macro-F1 pagal var_smoothing ir priors (5 dalių CV)")
        ax.set_xlabel("var_smoothing")
        ax.set_ylabel("macro-F1 vidurkis ± SN")
        ax.set_xticks(VAR_SMOOTHING_VALUES)
        ax.legend(title="Priors")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_nb_var_smoothing.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, _, y_train, _ = load_split()

        default_scores = evaluate_defaults(X_train, y_train)
        print_cv_summary("Numatytieji parametrai", default_scores)

        search = search_parameters(X_train, y_train)
        best_scores = best_fold_scores(search)
        print(f"Parinkti parametrai: {search.best_params_}")
        print_cv_summary("Parinkti parametrai", best_scores)

        results = search_results_table(search)
        save_search_results(results)
        print(f"Geriausi {TOP_N} deriniai:")
        print(results.head(TOP_N).to_string(index=False))

        save_cv_scores(default_scores, best_scores)
        plot_macro_f1_by_var_smoothing(results)


    main()


# 4_nb_testavimas.py
def run_4_nb_testavimas():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, balanced_accuracy_score,
                                 classification_report, f1_score, precision_recall_curve, roc_curve)
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler, label_binarize


    BEST_PARAMS = {
        "nb__var_smoothing": 1e-9,
        "nb__priors": None,
    }


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("nb", GaussianNB()),
        ])


    def train_final_model(X_train, y_train):
        model = build_pipeline().set_params(**BEST_PARAMS)
        model.fit(X_train, y_train)
        return model


    def save_predictions(model, X_test, y_test, y_pred, probabilities):
        predictions = pd.DataFrame({"tikroji": y_test, "prognoze": y_pred}, index=X_test.index)
        for column, class_name in enumerate(model.classes_):
            predictions[f"p_{class_name}"] = probabilities[:, column]
        predictions.to_csv(REZ_DIR / "4_nb_prognozes.csv")


    def overall_metrics(y_test, y_pred):
        return pd.DataFrame({
            "matas": ["tikslumas", "macro-F1", "balansuotas tikslumas"],
            "reiksme": [
                accuracy_score(y_test, y_pred),
                f1_score(y_test, y_pred, average="macro"),
                balanced_accuracy_score(y_test, y_pred),
            ],
        })


    def compute_curves(y_test, probabilities, classes):
        y_true = label_binarize(y_test, classes=classes)
        roc, pr = {}, {}
        for column, class_name in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_true[:, column], probabilities[:, column])
            precision, recall, _ = precision_recall_curve(y_true[:, column], probabilities[:, column])
            roc[class_name] = (fpr, tpr, auc(fpr, tpr))
            pr[class_name] = (recall, precision, auc(recall, precision))
        return roc, pr


    def class_table(y_test, y_pred, roc, pr):
        report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        table = report.loc[list(roc), ["precision", "recall", "f1-score", "support"]]
        table.columns = ["preciziskumas", "jautrumas", "f1", "obj_kiekis"]
        table["obj_kiekis"] = table["obj_kiekis"].astype(int)
        table["roc_auc"] = [roc[class_name][2] for class_name in table.index]
        table["pr_auc"] = [pr[class_name][2] for class_name in table.index]
        return table


    def draw_curves(ax, curves, title, xlabel, ylabel, diagonal):
        for class_name, (x, y, area) in curves.items():
            ax.plot(x, y, label=f"{class_name} (AUC = {area:.3f})".replace(".", ","))
        if diagonal:
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(title="Klasė")
        ax.grid(alpha=0.3)


    def plot_roc_pr(roc, pr):
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 6))
        draw_curves(ax_roc, roc, "ROC kreivės", "Klaidingai teigiamų dalis (FPR)", "Jautrumas (TPR)", True)
        draw_curves(ax_pr, pr, "PR kreivės", "Jautrumas (recall)", "Preciziškumas (precision)", False)
        fig.suptitle("Gaussian Naive Bayes ROC ir PR kreivės testavimo imtyje (viena prieš likusias)")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_nb_roc_pr.png", dpi=150)
        plt.close(fig)


    def plot_confusion_matrix(y_test, y_pred, classes):
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=classes, ax=ax,
                                                colorbar=False, xticks_rotation=45)
        ax.set_title("Gaussian Naive Bayes sumaišymo matrica testavimo imtyje")
        ax.set_xlabel("Prognozuota klasė")
        ax.set_ylabel("Tikroji klasė")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_nb_sumaisymo_matrica.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, X_test, y_train, y_test = load_split()

        print(f"Galutinio modelio parametrai: {BEST_PARAMS}")
        model = train_final_model(X_train, y_train)

        y_pred = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        save_predictions(model, X_test, y_test, y_pred, probabilities)

        metrics = overall_metrics(y_test, y_pred)
        metrics.to_csv(REZ_DIR / "4_nb_testas.csv", index=False)
        print("Testavimo imtis:")
        print(metrics.to_string(index=False))

        roc, pr = compute_curves(y_test, probabilities, model.classes_)
        table = class_table(y_test, y_pred, roc, pr)
        table.to_csv(REZ_DIR / "4_nb_klasiu_rodikliai.csv", index_label="klase")
        print("Klasiu rodikliai ir plotai po kreivemis:")
        print(table.round(3).to_string())

        plot_roc_pr(roc, pr)
        plot_confusion_matrix(y_test, y_pred, model.classes_)


    main()


# 4_rf_parameters.py
def run_4_rf_parameters():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.pipeline import Pipeline


    SCORING = "f1_macro"
    TOP_N = 10
    N_ESTIMATORS_VALUES = [50, 100, 200, 300, 500, 550, 600]


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])


    def build_param_grid(n_features):
        return {
            "rf__n_estimators": N_ESTIMATORS_VALUES,
            "rf__max_features": list(range(1, n_features + 1)),
        }


    def evaluate_defaults(X_train, y_train):
        return cross_val_score(build_pipeline(), X_train, y_train, cv=load_cv(), scoring=SCORING)


    def search_parameters(X_train, y_train, param_grid):
        search = GridSearchCV(build_pipeline(), param_grid, cv=load_cv(), scoring=SCORING, n_jobs=-1)
        search.fit(X_train, y_train)
        return search


    def best_fold_scores(search):
        return np.array([
            search.cv_results_[f"split{fold}_test_score"][search.best_index_]
            for fold in range(search.n_splits_)
        ])


    def search_results_table(search):
        results = search.cv_results_
        table = pd.DataFrame({
            "n_estimators": results["param_rf__n_estimators"].astype(int),
            "max_features": results["param_rf__max_features"].astype(int),
            "vidurkis": results["mean_test_score"],
            "sn": results["std_test_score"],
        })
        return table.sort_values("vidurkis", ascending=False)


    def print_cv_summary(name, scores):
        print(f"{name}: macro-F1 = {scores.mean():.3f} +- {scores.std():.3f}")


    def warn_if_best_on_boundary(best_params, param_grid):
        for name, values in param_grid.items():
            if best_params[name] in (values[0], values[-1]):
                print(f"Geriausia {name} reiksme yra paieskos riboje")


    def save_cv_scores(default_scores, best_scores):
        table = pd.DataFrame({
            "dalis": np.arange(1, len(default_scores) + 1),
            "numatytieji": default_scores,
            "parinkti": best_scores,
        })
        table.to_csv(REZ_DIR / "4_rf_cv.csv", index=False)


    def save_search_results(results):
        results.to_csv(REZ_DIR / "4_rf_paieska_visi.csv", index=False)
        results.head(TOP_N).to_csv(REZ_DIR / "4_rf_paieska_top10.csv", index=False)


    def plot_macro_f1_by_max_features(results):
        fig, ax = plt.subplots(figsize=(8, 5))
        for n_estimators, group in results.groupby("n_estimators"):
            group = group.sort_values("max_features")
            ax.errorbar(group["max_features"], group["vidurkis"], yerr=group["sn"],
                        marker="o", capsize=3, label=str(n_estimators))
        ax.set_title("Atsitiktinio miško macro-F1 priklausomybė nuo max_features (5 dalių CV)")
        ax.set_xlabel("Požymių skaičius mazge (max_features)")
        ax.set_ylabel("macro-F1 vidurkis ± SN")
        ax.set_xticks(sorted(results["max_features"].unique()))
        ax.legend(title="Medžių skaičius")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_rf_max_features.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, _, y_train, _ = load_split()
        param_grid = build_param_grid(X_train.shape[1])

        default_scores = evaluate_defaults(X_train, y_train)
        print_cv_summary("Numatytieji parametrai", default_scores)

        search = search_parameters(X_train, y_train, param_grid)
        best_scores = best_fold_scores(search)
        print(f"Parinkti parametrai: {search.best_params_}")
        print_cv_summary("Parinkti parametrai", best_scores)
        warn_if_best_on_boundary(search.best_params_, param_grid)

        results = search_results_table(search)
        save_search_results(results)
        print(f"Geriausi {TOP_N} deriniai:")
        print(results.head(TOP_N).to_string(index=False))

        save_cv_scores(default_scores, best_scores)
        plot_macro_f1_by_max_features(results)


    main()


# 4_rf_testavimas.py
def run_4_rf_testavimas():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, balanced_accuracy_score,
                                 classification_report, f1_score, precision_recall_curve, roc_curve)
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import label_binarize


    BEST_PARAMS = {
        "rf__n_estimators": 500,
        "rf__max_features": 11,
    }


    def build_pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])


    def train_final_model(X_train, y_train):
        model = build_pipeline().set_params(**BEST_PARAMS)
        model.fit(X_train, y_train)
        return model


    def save_predictions(model, X_test, y_test, y_pred, probabilities):
        predictions = pd.DataFrame({"tikroji": y_test, "prognoze": y_pred}, index=X_test.index)
        for column, class_name in enumerate(model.classes_):
            predictions[f"p_{class_name}"] = probabilities[:, column]
        predictions.to_csv(REZ_DIR / "4_rf_prognozes.csv")


    def overall_metrics(y_test, y_pred):
        return pd.DataFrame({
            "matas": ["tikslumas", "macro-F1", "balansuotas tikslumas"],
            "reiksme": [
                accuracy_score(y_test, y_pred),
                f1_score(y_test, y_pred, average="macro"),
                balanced_accuracy_score(y_test, y_pred),
            ],
        })


    def compute_curves(y_test, probabilities, classes):
        y_true = label_binarize(y_test, classes=classes)
        roc, pr = {}, {}
        for column, class_name in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_true[:, column], probabilities[:, column])
            precision, recall, _ = precision_recall_curve(y_true[:, column], probabilities[:, column])
            roc[class_name] = (fpr, tpr, auc(fpr, tpr))
            pr[class_name] = (recall, precision, auc(recall, precision))
        return roc, pr


    def class_table(y_test, y_pred, roc, pr):
        report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        table = report.loc[list(roc), ["precision", "recall", "f1-score", "support"]]
        table.columns = ["preciziskumas", "jautrumas", "f1", "obj_kiekis"]
        table["obj_kiekis"] = table["obj_kiekis"].astype(int)
        table["roc_auc"] = [roc[class_name][2] for class_name in table.index]
        table["pr_auc"] = [pr[class_name][2] for class_name in table.index]
        return table


    def draw_curves(ax, curves, title, xlabel, ylabel, diagonal):
        for class_name, (x, y, area) in curves.items():
            ax.plot(x, y, label=f"{class_name} (AUC = {area:.3f})".replace(".", ","))
        if diagonal:
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(title="Klasė")
        ax.grid(alpha=0.3)


    def plot_roc_pr(roc, pr):
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 6))
        draw_curves(ax_roc, roc, "ROC kreivės", "Klaidingai teigiamų dalis (FPR)", "Jautrumas (TPR)", True)
        draw_curves(ax_pr, pr, "PR kreivės", "Jautrumas (recall)", "Preciziškumas (precision)", False)
        fig.suptitle("Atsitiktinio miško ROC ir PR kreivės testavimo imtyje (viena prieš likusias)")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_rf_roc_pr.png", dpi=150)
        plt.close(fig)


    def plot_confusion_matrix(y_test, y_pred, classes):
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=classes, ax=ax,
                                                colorbar=False, xticks_rotation=45)
        ax.set_title("Atsitiktinio miško klaidų matrica testavimo imtyje")
        ax.set_xlabel("Prognozuota klasė")
        ax.set_ylabel("Tikroji klasė")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "4_rf_sumaisymo_matrica.png", dpi=150)
        plt.close(fig)


    def main():
        X_train, X_test, y_train, y_test = load_split()

        print(f"Galutinio modelio parametrai: {BEST_PARAMS}")
        model = train_final_model(X_train, y_train)

        y_pred = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        save_predictions(model, X_test, y_test, y_pred, probabilities)

        metrics = overall_metrics(y_test, y_pred)
        metrics.to_csv(REZ_DIR / "4_rf_testas.csv", index=False)
        print("Testavimo imtis:")
        print(metrics.to_string(index=False))

        roc, pr = compute_curves(y_test, probabilities, model.classes_)
        table = class_table(y_test, y_pred, roc, pr)
        table.to_csv(REZ_DIR / "4_rf_klasiu_rodikliai.csv", index_label="klase")
        print("Klasiu rodikliai ir plotai po kreivemis:")
        print(table.round(3).to_string())

        plot_roc_pr(roc, pr)
        plot_confusion_matrix(y_test, y_pred, model.classes_)


    main()


# 5_palyginimas.py
# (ieskomi 4_knn, 4_nb ir 4_rf rezultatai; jei kurio nors nera, jis praleidziamas)
def run_5_palyginimas():
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
    )


    METODAI = {
        "knn": "kNN",
        "nb": "NB",
        "rf": "RF",
    }


    def load_results():
        cv, test = {}, {}
        for failas, pavadinimas in METODAI.items():
            cv_file = REZ_DIR / f"4_{failas}_cv.csv"
            test_file = REZ_DIR / f"4_{failas}_prognozes.csv"
            if cv_file.exists() and test_file.exists():
                cv[pavadinimas] = pd.read_csv(cv_file)["parinkti"]
                test[pavadinimas] = pd.read_csv(test_file, index_col=ID_COL)
            else:
                print(f"Nerasta rezultatu: {failas}")
        return cv, test


    def summary(cv, test):
        rows = []
        for metodas, df in test.items():
            rows.append({
                "metodas": metodas,
                "cv_vidurkis": cv[metodas].mean(),
                "cv_nuokrypis": cv[metodas].std(ddof=0),
                "tikslumas": accuracy_score(df["tikroji"], df["prognoze"]),
                "macro_f1": f1_score(df["tikroji"], df["prognoze"], average="macro"),
                "balansuotas_tikslumas": balanced_accuracy_score(df["tikroji"], df["prognoze"]),
            })
        table = pd.DataFrame(rows).round(3)
        table.to_csv(REZ_DIR / "5_suvestine.csv", index=False)
        print("Suvestine")
        print(table.to_string(index=False))


    def class_f1(test, classes):
        table = pd.DataFrame(
            {m: f1_score(df["tikroji"], df["prognoze"], labels=classes, average=None) for m, df in test.items()},
            index=classes,
        ).round(3)
        table.to_csv(REZ_DIR / "5_klasiu_f1.csv")
        print("Klasiu F1")
        print(table.to_string())


    def boxplot(cv):
        fig, ax = plt.subplots(figsize=(6, 3))
        pd.DataFrame(cv).boxplot(ax=ax, vert=False)
        ax.set_xlabel("macro-F1")
        ax.set_title("Parinktų modelių macro-F1 kryžminės validacijos dalyse")
        fig.tight_layout()
        fig.savefig(IMG_DIR / "5_boxplot.png", dpi=150)
        plt.close(fig)


    def confusion(test, classes):
        fig, axes = plt.subplots(1, len(test), figsize=(4.5 * len(test) + 1, 6), squeeze=False)
        for ax, (metodas, df) in zip(axes[0], test.items()):
            ConfusionMatrixDisplay.from_predictions(
                df["tikroji"], df["prognoze"], labels=classes, ax=ax, colorbar=False, xticks_rotation=45
            )
            ax.set_title(metodas)
            ax.set_xlabel("Prognozuota klasė")
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        axes[0][0].set_ylabel("Tikroji klasė")
        axes[0][0].tick_params(labelleft=True)
        fig.tight_layout()
        fig.savefig(IMG_DIR / "5_klaidu_matricos.png", dpi=150)
        plt.close(fig)


    def errors(test):
        X, y = load_data()
        metodai = list(test)
        df = pd.DataFrame({m: d["prognoze"] for m, d in test.items()})
        df.insert(0, "tikroji", y.loc[df.index])
        wrong = df[metodai].ne(df["tikroji"], axis=0)
        df["klaidingu_sk"] = wrong.sum(axis=1)
        for m, d in test.items():
            df[f"{m}_p"] = d.filter(like="p_").max(axis=1).round(3)
        df = df[df["klaidingu_sk"] > 0].join(X).sort_values("klaidingu_sk", ascending=False)
        df.to_csv(REZ_DIR / "5_klaidos.csv")

        all_methods_wrong = df[df["klaidingu_sk"] == len(metodai)].sort_index()
        all_methods_wrong.to_csv(
            REZ_DIR / "5_klaidos_visi_metodai.csv",
            index_label=ID_COL,
        )

        for m in metodai:
            print(f"{m} klaidu sk.: {wrong[m].sum()}")
        print(f"Visu metodu klaidingai klasifikuota: {(df['klaidingu_sk'] == len(metodai)).sum()}")


    def main():
        cv, test = load_results()
        classes = sorted(next(iter(test.values()))["tikroji"].unique())
        summary(cv, test)
        class_f1(test, classes)
        boxplot(cv)
        confusion(test, classes)
        errors(test)


    main()

# Visi skriptai priklausomybiu tvarka
SCRIPTS = {
    "2_duomenys": run_2_duomenys,
    "apdorojimas": run_apdorojimas,
    "padalijimas": run_padalijimas,
    "4_knn_find_parameters": run_4_knn_find_parameters,
    "4_knn_testavimas": run_4_knn_testavimas,
    "4_nb_parameters": run_4_nb_parameters,
    "4_nb_testavimas": run_4_nb_testavimas,
    "4_rf_parameters": run_4_rf_parameters,
    "4_rf_testavimas": run_4_rf_testavimas,
    "5_palyginimas": run_5_palyginimas,
}


def section_of(name):
    # skyrius = failo pavadinimo prefiksas; apdorojimas.py ir padalijimas.py priklauso 2 skyriui
    return name.split("_", 1)[0] if name[0].isdigit() else "2"


SECTIONS = {}
for _name in SCRIPTS:
    SECTIONS.setdefault(section_of(_name), []).append(_name)


USAGE = """Naudojimas:
  python main.py all          # paleidzia visus skriptus
  python main.py <skyrius>    # paleidzia visus skyriaus skriptus, pvz. python main.py 4
  python main.py <skriptas>   # paleidzia viena skripta, pvz. python main.py 4_knn_testavimas
Galima nurodyti kelis argumentus, pvz. python main.py 2 5_palyginimas"""


def resolve(args):
    selected = []
    for arg in args:
        arg = arg.removesuffix(".py")
        if arg == "all":
            names = list(SCRIPTS)
        elif arg in SECTIONS:
            names = SECTIONS[arg]
        elif arg in SCRIPTS:
            names = [arg]
        else:
            raise SystemExit(f"Nezinomas argumentas: {arg}\n\n{USAGE}")
        selected += [n for n in names if n not in selected]
    return selected


def print_available():
    print(USAGE)
    print("\nSkyriai ir ju skriptai:")
    for section, names in SECTIONS.items():
        print(f"  {section}: {', '.join(names)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print_available()
        sys.exit(1)
    for name in resolve(sys.argv[1:]):
        print(f"\n##### {name} #####")
        SCRIPTS[name]()
