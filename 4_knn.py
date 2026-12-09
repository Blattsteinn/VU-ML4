import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from common import IMG_DIR, REZ_DIR, load_cv, load_split

SCORING = "f1_macro"
K_VALUES = list(range(1, 32, 2))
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


def save_test_predictions(model, X_test, y_test, y_pred):
    predictions = pd.DataFrame({"tikroji": y_test, "prognoze": y_pred}, index=X_test.index)
    probabilities = model.predict_proba(X_test)
    for column, class_name in enumerate(model.classes_):
        predictions[f"p_{class_name}"] = probabilities[:, column]
    predictions.to_csv(REZ_DIR / "4_knn_prognozes.csv")


def print_test_metrics(y_test, y_pred):
    print(f"Testavimo imtis: macro-F1 = {f1_score(y_test, y_pred, average='macro'):.3f}")
    print(f"Testavimo imtis: tikslumas = {accuracy_score(y_test, y_pred):.3f}")
    print(f"Testavimo imtis: balansuotas tikslumas = {balanced_accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred, digits=3))


def main():
    X_train, X_test, y_train, y_test = load_split()

    default_scores = evaluate_defaults(X_train, y_train)
    print_cv_summary("Numatytieji parametrai", default_scores)

    search = search_parameters(X_train, y_train)
    best_scores = best_fold_scores(search)
    print(f"Parinkti parametrai: {search.best_params_}")
    print_cv_summary("Parinkti parametrai", best_scores)
    warn_if_best_k_on_boundary(search.best_params_)

    results = search_results_table(search)
    results.to_csv(REZ_DIR / "4_knn_paieska.csv", index=False)
    print("Geriausi 5 deriniai:")
    print(results.head().to_string(index=False))

    save_cv_scores(default_scores, best_scores)
    plot_macro_f1_by_k(results)

    y_pred = search.predict(X_test)
    save_test_predictions(search, X_test, y_test, y_pred)
    print_test_metrics(y_test, y_pred)


if __name__ == "__main__":
    main()