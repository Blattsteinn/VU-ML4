import numpy as np
import pandas as pd

INPUT_FILE = "A24.csv"
OUTPUT_FILE = "A24_clean.csv"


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


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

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
    df = pd.read_csv(INPUT_FILE)
    df = clean_data(df)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Issaugota: {OUTPUT_FILE}, eiluciu: {len(df)}")


if __name__ == "__main__":
    main()
