import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, balanced_accuracy_score,
                             classification_report, f1_score, precision_recall_curve, roc_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, label_binarize

from common import IMG_DIR, REZ_DIR, load_split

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


if __name__ == "__main__":
    main()