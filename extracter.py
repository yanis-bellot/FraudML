"""Chargement et préparation générique de datasets CSV pour le ML."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame | None
    X_test: pd.DataFrame
    y_train: pd.Series | None
    y_val: pd.Series | None
    y_test: pd.Series | None
    scaler: StandardScaler | None
    feature_names: list[str] = field(default_factory=list)
    log_cols: list[str] = field(default_factory=list)
    num_medians: dict = field(default_factory=dict)


def load_csv(path: str, **kwargs) -> pd.DataFrame:
    """Lit un CSV en devinant le séparateur (',', ';', tabulation...)."""
    return pd.read_csv(path, sep=None, engine="python", **kwargs)


def _process_time(df, time_col, time_mode, time_period):
    """Trie par temps et crée les features temporelles. Retourne (df, colonnes cycliques)."""
    if not pd.api.types.is_numeric_dtype(df[time_col]):
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.dropna(subset=[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    t = df[time_col]
    cyclic_cols: list[str] = []

    if time_mode == "cyclic":
        if pd.api.types.is_datetime64_any_dtype(t):
            phase = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second) / 86400
        else:
            phase = (t % time_period) / time_period
        df[f"{time_col}_sin"] = np.sin(2 * np.pi * phase)
        df[f"{time_col}_cos"] = np.cos(2 * np.pi * phase)
        cyclic_cols = [f"{time_col}_sin", f"{time_col}_cos"]
        df = df.drop(columns=time_col)
    elif time_mode == "keep":
        if pd.api.types.is_datetime64_any_dtype(t):
            df[time_col] = (t - t.min()).dt.total_seconds()
    else:  # "drop"
        df = df.drop(columns=time_col)
    return df, cyclic_cols


def prepare_dataset(
    path: str,
    target: str | None = None,
    time_col: str | None = None,
    time_mode: str = "drop",
    time_period: float = 86400,
    drop_cols: list[str] | None = None,
    test_size: float = 0.2,
    val_size: float = 0.0,
    log_cols: list[str] | None = None,
    auto_log: bool = False,
    skew_threshold: float = 2.0,
    scale: bool = True,
    max_missing_ratio: float = 0.5,
    max_cardinality: int = 20,
    random_state: int = 42,
    verbose: bool = True,
) -> PreparedData:
    """
    Charge un CSV et le prépare pour l'entraînement.

    Paramètres
    ----------
    path : chemin du CSV.
    target : colonne cible (None si non supervisé).
    time_col : si fourni, split CHRONOLOGIQUE (train = passé, test = futur).
               Sinon split aléatoire (stratifié si la cible est discrète).
    time_mode : traitement de time_col comme feature
        - "drop"   : sert uniquement à trier puis est supprimée (défaut)
        - "cyclic" : remplacée par sin/cos du cycle (ex. heure de la journée)
        - "keep"   : conservée en valeur brute (déconseillé en split temporel)
    time_period : durée d'un cycle, dans l'unité de time_col numérique
                  (86400 = un jour si time_col est en secondes).
    drop_cols : colonnes à supprimer (identifiants, etc.).
    test_size, val_size : fractions du dataset TOTAL (val_size=0 -> pas de validation).
    log_cols : colonnes sur lesquelles appliquer log1p (ex. ["Amount"]).
    auto_log : détecte aussi les colonnes positives très asymétriques
               (skewness > skew_threshold, mesurée sur le train).
    scale : standardise les colonnes numériques (fit sur le train uniquement).
    max_missing_ratio : colonnes avec plus de NaN que ce ratio supprimées.
    max_cardinality : colonnes texte avec plus de modalités supprimées.
    """
    if val_size < 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("Il faut test_size > 0, val_size >= 0 et val_size + test_size < 1.")

    df = load_csv(path)
    if verbose:
        print(f"Chargé : {df.shape[0]} lignes x {df.shape[1]} colonnes")

    # --- Nettoyage de base (sans risque de fuite) ---
    df.columns = df.columns.str.strip()
    df = df.drop(columns=drop_cols or [], errors="ignore")
    n_before = len(df)
    df = df.drop_duplicates()
    if verbose and n_before != len(df):
        print(f"Doublons supprimés : {n_before - len(df)}")

    if target is not None:
        df = df.dropna(subset=[target])

    protected = {c for c in (target, time_col) if c}
    too_empty = [c for c in df.columns
                 if c not in protected and df[c].isna().mean() > max_missing_ratio]
    constant = [c for c in df.columns
                if c not in protected and df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=too_empty + constant)
    if verbose and (too_empty or constant):
        print(f"Colonnes supprimées - trop de NaN : {too_empty} | constantes : {constant}")

    # --- Temps : tri + features cycliques éventuelles ---
    cyclic_cols: list[str] = []
    if time_col is not None:
        df, cyclic_cols = _process_time(df, time_col, time_mode, time_period)

    # Colonnes de dates textuelles -> année / mois / jour de semaine
    for col in df.select_dtypes(include="object").columns:
        if col == target:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.9:
            df[f"{col}_year"] = parsed.dt.year
            df[f"{col}_month"] = parsed.dt.month
            df[f"{col}_dayofweek"] = parsed.dt.dayofweek
            df = df.drop(columns=col)

    # --- Split : chronologique ou aléatoire ---
    n = len(df)
    if time_col is not None:
        i_test = int(n * (1 - test_size))
        i_val = int(n * (1 - test_size - val_size))
        train, val, test = df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:]
        val = val if val_size > 0 else None
    else:
        stratify = df[target] if target and df[target].nunique() <= 20 else None
        rest, test = train_test_split(df, test_size=test_size,
                                      random_state=random_state, stratify=stratify)
        if val_size > 0:
            strat_rest = rest[target] if stratify is not None else None
            train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                          random_state=random_state, stratify=strat_rest)
        else:
            train, val = rest, None

    parts = {"train": train.copy(), "val": val.copy() if val is not None else None,
             "test": test.copy()}
    ys = {k: (p.pop(target) if (target and p is not None) else None)
          for k, p in parts.items()}

    # --- Types de colonnes (déterminés sur le train) ---
    tr = parts["train"]
    num_cols = tr.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in tr.columns if c not in num_cols]
    high_card = [c for c in cat_cols if tr[c].nunique() > max_cardinality]
    if high_card and verbose:
        print(f"Colonnes catégorielles trop riches supprimées : {high_card}")
    for k, p in parts.items():
        if p is not None:
            parts[k] = p.drop(columns=high_card)
    cat_cols = [c for c in cat_cols if c not in high_card]

    # --- log1p (colonnes choisies + détection automatique sur le train) ---
    to_log = [c for c in (log_cols or []) if c in num_cols]
    if auto_log:
        for c in num_cols:
            s = parts["train"][c]
            if (c not in to_log and c not in cyclic_cols and s.nunique() > 2
                    and s.min() >= 0 and s.skew() > skew_threshold):
                to_log.append(c)
    for p in parts.values():
        if p is not None:
            for c in to_log:
                p[c] = np.log1p(p[c].clip(lower=0))
    if verbose and to_log:
        print(f"log1p appliqué à : {to_log}")

    # --- Imputation (stats du train uniquement) ---
    medians = parts["train"][num_cols].median().to_dict()
    for p in parts.values():
        if p is not None:
            p[num_cols] = p[num_cols].fillna(medians)
            for c in cat_cols:
                p[c] = p[c].fillna("missing").astype(str)

    # --- One-hot (colonnes alignées sur celles du train) ---
    parts["train"] = pd.get_dummies(parts["train"], columns=cat_cols, dtype=float)
    ref_cols = parts["train"].columns
    for k in ("val", "test"):
        if parts[k] is not None:
            parts[k] = pd.get_dummies(parts[k], columns=cat_cols, dtype=float)
            parts[k] = parts[k].reindex(columns=ref_cols, fill_value=0.0)

    # --- Normalisation (fit sur le train ; on ignore sin/cos déjà bornés) ---
    scaler = None
    scale_cols = [c for c in num_cols if c not in cyclic_cols]
    if scale and scale_cols:
        scaler = StandardScaler().fit(parts["train"][scale_cols])
        for p in parts.values():
            if p is not None:
                p[scale_cols] = scaler.transform(p[scale_cols])

    # --- Rapport ---
    if verbose:
        for k, p in parts.items():
            if p is not None:
                print(f"{k:>5} : {p.shape}")
        y = ys["train"]
        if y is not None and y.nunique() <= 20:
            print("Part de chaque classe (train / val / test) :")
            for k, yy in ys.items():
                if yy is not None:
                    print(f"  {k:>5} : {yy.value_counts(normalize=True).round(4).to_dict()}"
                          f"  (n={len(yy)})")
            if y.nunique() == 2:
                for k in ("val", "test"):
                    if ys[k] is not None and ys[k].value_counts().min() < 20:
                        print(f"ATTENTION : moins de 20 exemples de la classe rare "
                              f"dans '{k}', métriques instables.")

    return PreparedData(
        X_train=parts["train"], X_val=parts["val"], X_test=parts["test"],
        y_train=ys["train"], y_val=ys["val"], y_test=ys["test"],
        scaler=scaler, feature_names=ref_cols.tolist(),
        log_cols=to_log, num_medians=medians,
    )

