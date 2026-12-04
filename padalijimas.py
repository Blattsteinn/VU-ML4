import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import N_FOLDS, NEW_SPLIT_FILE, RANDOM_STATE, TEST_SIZE, load_data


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


if __name__ == "__main__":
    main()
