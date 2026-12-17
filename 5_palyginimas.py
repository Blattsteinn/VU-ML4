import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

from common import ID_COL, IMG_DIR, REZ_DIR, load_data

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


if __name__ == "__main__":
    main()
    
"""
The script looks for 4_nb_cv.csv and 4_nb_prognozes.csv
"""