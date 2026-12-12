import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from common import IMG_DIR, RANDOM_STATE, REZ_DIR, load_cv, load_split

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


if __name__ == "__main__":
    main()