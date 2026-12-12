import pandas as pd

from common import CSV_DIR, REZ_DIR, CLASS_COL


def main():
    df = pd.read_csv(CSV_DIR / "A24.csv")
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


if __name__ == "__main__":
    main()