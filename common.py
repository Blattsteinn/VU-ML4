from pathlib import Path

import pandas as pd
from sklearn.model_selection import PredefinedSplit

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "img"
REZ_DIR = ROOT / "rezultatai"
IMG_DIR.mkdir(exist_ok=True)
REZ_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CLASS_COL = "class"
ID_COL = "id"
TEST_SIZE = 0.2
N_FOLDS = 5

DATA_FILE = CSV_DIR / "A24_clean.csv"
SPLIT_FILE = CSV_DIR / "padalijimas.csv"
NEW_SPLIT_FILE = REZ_DIR / "padalijimas.csv"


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
