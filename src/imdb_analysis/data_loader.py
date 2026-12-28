"""Load, validate, and clean the IMDb movie dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Title",
    "Genre",
    "Description",
    "Director",
    "Actors",
    "Year",
    "Runtime (Minutes)",
    "Rating",
    "Votes",
    "Revenue (Millions)",
    "Metascore",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Year",
    "Runtime (Minutes)",
    "Rating",
    "Votes",
    "Revenue (Millions)",
    "Metascore",
)


def resolve_dataset_path(path: Path | str | None = None) -> Path:
    """Find IMDB-Movie-Data.csv in an explicit path, local repo, or Colab folder."""
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"IMDb dataset not found at explicit path: {candidate}")

    repo_root = Path(__file__).resolve().parents[2]
    candidates = (
        repo_root / "data" / "raw" / "IMDB-Movie-Data.csv",
        Path.cwd() / "data" / "raw" / "IMDB-Movie-Data.csv",
        Path.cwd() / "IMDB-Movie-Data.csv",
        Path.cwd().parent / "data" / "raw" / "IMDB-Movie-Data.csv",
        Path("/content/IMDB-Movie-Data.csv"),
        Path("/kaggle/input/imdb-data/IMDB-Movie-Data.csv"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n".join(f"  - {c}" for c in candidates)
    raise FileNotFoundError("Could not locate 'IMDB-Movie-Data.csv'. Searched:\n" + searched)


def classify_rating(rating: float) -> str:
    """Map an IMDb score to Excellent (>= 7.0), Good (6.0-6.9), or Average (< 6.0)."""
    if rating >= 7.0:
        return "Excellent (>= 7.0)"
    if rating >= 6.0:
        return "Good (6.0 - 6.9)"
    return "Average (< 6.0)"


def _split_csv_tokens(series: pd.Series) -> pd.Series:
    """Split comma-separated strings into tuples so rows stay hashable."""
    return (
        series.fillna("")
        .astype(str)
        .apply(lambda raw: tuple(token.strip() for token in raw.split(",") if token.strip()))
    )


def _explode_token_column(
    df: pd.DataFrame,
    list_col: str,
    target_col: str,
) -> pd.DataFrame:
    """Explode a tuple-valued column into one row per token."""
    exploded = df.explode(list_col).rename(columns={list_col: target_col}).copy()
    exploded[target_col] = exploded[target_col].astype(str).str.strip()
    return exploded[exploded[target_col] != ""].reset_index(drop=True)


def explode_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (movie, genre) pair."""
    return _explode_token_column(df, list_col="genre_list", target_col="genre_single")


def explode_actors(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (movie, actor) pair."""
    return _explode_token_column(df, list_col="actors_list", target_col="actor_single")


def load_imdb_data(
    path: Path | str | None = None,
    vote_quantile: float = 0.75,
) -> pd.DataFrame:
    """Load the IMDb CSV and add parsed genres, completeness flags, and weighted ratings.

    Keeps all 1,000 rows instead of calling dropna() globally so movies missing
    Metascore or Revenue (such as Dangal at 8.8) remain available for rating and
    genre analysis.
    """
    dataset_path = resolve_dataset_path(path)
    df = pd.read_csv(dataset_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    df = df.copy()
    string_cols = ("Title", "Genre", "Description", "Director", "Actors")
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates().reset_index(drop=True)

    # Two distinct films are titled "The Host" (2006 and 2013), so keep year in unique_title.
    df["title_year"] = df["Title"] + " (" + df["Year"].astype("Int64").astype(str) + ")"
    title_counts = df["Title"].map(df["Title"].value_counts())
    df["unique_title"] = np.where(title_counts > 1, df["title_year"], df["Title"])

    df["has_revenue"] = df["Revenue (Millions)"].notna()
    df["has_metascore"] = df["Metascore"].notna()
    df["is_complete_case"] = df["has_revenue"] & df["has_metascore"]

    df["genre_list"] = _split_csv_tokens(df["Genre"])
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df["genre_count"] = df["genre_list"].apply(len)
    df["actors_list"] = _split_csv_tokens(df["Actors"])

    df["rating_tier"] = df["Rating"].apply(classify_rating)
    df["metascore_scaled"] = df["Metascore"] / 10.0
    df["critic_audience_gap"] = df["Rating"] - df["metascore_scaled"]
    df["revenue_per_minute"] = df["Revenue (Millions)"] / df["Runtime (Minutes)"]
    df["log_votes"] = np.log10(df["Votes"].clip(lower=1))
    df["is_excellent"] = (df["Rating"] >= 7.0).astype(int)

    # IMDb weighted rating formula: WR = (v / (v + m)) * R + (m / (v + m)) * C
    c_mean = float(df["Rating"].mean())
    m_prior = float(df["Votes"].quantile(vote_quantile))
    v_votes = df["Votes"].astype(float)
    r_rating = df["Rating"].astype(float)
    df["weighted_rating"] = (v_votes / (v_votes + m_prior)) * r_rating + (
        m_prior / (v_votes + m_prior)
    ) * c_mean
    df.attrs["bayesian_c_mean"] = c_mean
    df.attrs["bayesian_m_prior"] = m_prior
    df.attrs["dataset_path"] = str(dataset_path)

    return df
