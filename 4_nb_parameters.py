import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from common import IMG_DIR, REZ_DIR, load_cv, load_split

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


if __name__ == "__main__":
    main()
