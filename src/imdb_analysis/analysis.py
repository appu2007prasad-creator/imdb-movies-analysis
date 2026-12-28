"""Exploratory queries, statistical tests, and baseline models for the IMDb dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from imdb_analysis.data_loader import explode_actors, explode_genres


def _genre_mask(df: pd.DataFrame, genre: str) -> pd.Series:
    """Return boolean mask matching an exact genre token case-insensitively."""
    target = genre.strip().lower()
    return df["genre_list"].apply(lambda genres: any(g.lower() == target for g in genres))


def data_quality_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Audit missingness, duplicates, and the impact of naive ``dropna()`` filtering."""
    total_rows = int(len(df))
    complete_rows = int(df["is_complete_case"].sum())
    dropped_rows = total_rows - complete_rows

    missing_summary = []
    raw_cols = [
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
    ]
    for col in raw_cols:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            missing_summary.append(
                {
                    "column": col,
                    "missing_count": missing_count,
                    "missing_pct": round(100.0 * missing_count / total_rows, 2),
                }
            )

    duplicate_titles = (
        df[df.duplicated(subset=["Title"], keep=False)]
        .sort_values(["Title", "Year"])[["Title", "Year", "Director", "Rating", "Genre"]]
        .to_dict(orient="records")
    )

    lost_top_movies = (
        df[~df["is_complete_case"]]
        .sort_values(["Rating", "Votes"], ascending=[False, False])
        .head(5)[["Title", "Year", "Rating", "Votes", "Revenue (Millions)", "Metascore"]]
        .to_dict(orient="records")
    )

    yearly_missing = (
        df.groupby("Year", as_index=False)
        .agg(
            total_movies=("Rank", "count"),
            missing_revenue=("has_revenue", lambda s: int((~s).sum())),
            missing_metascore=("has_metascore", lambda s: int((~s).sum())),
            dropped_by_dropna=("is_complete_case", lambda s: int((~s).sum())),
        )
        .sort_values("Year")
    )
    yearly_missing["dropped_pct"] = (
        100.0 * yearly_missing["dropped_by_dropna"] / yearly_missing["total_movies"]
    ).round(1)

    return {
        "total_rows": total_rows,
        "total_columns": 12,
        "complete_case_rows": complete_rows,
        "naive_dropna_rows_lost": dropped_rows,
        "naive_dropna_loss_pct": round(100.0 * dropped_rows / total_rows, 2),
        "exact_row_duplicates": int(df.duplicated(subset=raw_cols).sum()),
        "missing_by_column": missing_summary,
        "duplicate_title_entries": duplicate_titles,
        "top_movies_lost_by_dropna": lost_top_movies,
        "yearly_missingness": yearly_missing.to_dict(orient="records"),
    }


def top_rated_movies(
    df: pd.DataFrame,
    n: int = 5,
    genre: str | None = None,
    min_votes: int = 0,
    sort_by: str = "Rating",
) -> pd.DataFrame:
    """Return top-N highest-rated movies overall or within a genre.

    Ties are broken by Votes, then Metascore, instead of CSV row order.
    """
    subset = df.copy()
    if genre is not None:
        subset = subset[_genre_mask(subset, genre)]
    if min_votes > 0:
        subset = subset[subset["Votes"] >= min_votes]

    if sort_by not in {"Rating", "weighted_rating"}:
        raise ValueError("sort_by must be 'Rating' or 'weighted_rating'")

    sort_cols = [sort_by, "Votes", "Metascore"]
    ascending = [False, False, False]
    ranked = (
        subset.sort_values(by=sort_cols, ascending=ascending, na_position="last")
        .head(n)
        .reset_index(drop=True)
    )
    ranked.insert(0, "Position", range(1, len(ranked) + 1))
    cols = [
        "Position",
        "Rank",
        "Title",
        "unique_title",
        "Year",
        "Genre",
        "Director",
        "Runtime (Minutes)",
        "Rating",
        "weighted_rating",
        "Votes",
        "Revenue (Millions)",
        "Metascore",
    ]
    return ranked[cols]


def top_revenue_movies(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top-N highest-grossing movies with complete revenue data."""
    valid = df[df["has_revenue"]].sort_values(
        by=["Revenue (Millions)", "Votes"], ascending=[False, False]
    )
    result = valid.head(n).reset_index(drop=True)
    result.insert(0, "Position", range(1, len(result) + 1))
    return result[
        [
            "Position",
            "Title",
            "unique_title",
            "Year",
            "Genre",
            "Director",
            "Revenue (Millions)",
            "Rating",
            "Votes",
            "Metascore",
        ]
    ]


def top_lengthy_movies(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top-N longest-runtime movies."""
    result = (
        df.sort_values(by=["Runtime (Minutes)", "Rating", "Votes"], ascending=[False, False, False])
        .head(n)
        .reset_index(drop=True)
    )
    result.insert(0, "Position", range(1, len(result) + 1))
    return result[
        ["Position", "Title", "unique_title", "Year", "Runtime (Minutes)", "Genre", "Director", "Rating"]
    ]


def filter_by_runtime(df: pd.DataFrame, min_minutes: int = 180) -> pd.DataFrame:
    """Return movies with runtime at or above ``min_minutes`` sorted descending."""
    return (
        df[df["Runtime (Minutes)"] >= min_minutes]
        .sort_values(by=["Runtime (Minutes)", "Rating"], ascending=[False, False])
        .reset_index(drop=True)[
            ["Title", "unique_title", "Year", "Runtime (Minutes)", "Genre", "Director", "Rating", "Votes"]
        ]
    )


def count_movies_by_genre(df: pd.DataFrame, genre: str = "Action") -> int:
    """Count movies tagged with the exact given genre (case-insensitive)."""
    return int(_genre_mask(df, genre).sum())


def yearly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute annual release counts, ratings, votes, and revenue statistics."""
    summary = (
        df.groupby("Year", as_index=False)
        .agg(
            movie_count=("Rank", "count"),
            mean_rating=("Rating", "mean"),
            median_rating=("Rating", "median"),
            mean_votes=("Votes", "mean"),
            median_votes=("Votes", "median"),
            total_votes=("Votes", "sum"),
            mean_revenue=("Revenue (Millions)", "mean"),
            median_revenue=("Revenue (Millions)", "median"),
            total_revenue=("Revenue (Millions)", "sum"),
            revenue_reported_count=("has_revenue", "sum"),
            mean_runtime=("Runtime (Minutes)", "mean"),
            mean_metascore=("Metascore", "mean"),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    return summary


def genre_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate count, quality, popularity, and box-office economics across all genres."""
    exploded = explode_genres(df)
    summary = (
        exploded.groupby("genre_single", as_index=False)
        .agg(
            movie_count=("Rank", "count"),
            mean_rating=("Rating", "mean"),
            median_rating=("Rating", "median"),
            mean_weighted_rating=("weighted_rating", "mean"),
            excellent_pct=("is_excellent", lambda s: 100.0 * s.mean()),
            mean_revenue=("Revenue (Millions)", "mean"),
            median_revenue=("Revenue (Millions)", "median"),
            total_revenue=("Revenue (Millions)", "sum"),
            mean_votes=("Votes", "mean"),
            mean_metascore=("Metascore", "mean"),
            mean_runtime=("Runtime (Minutes)", "mean"),
        )
        .rename(columns={"genre_single": "Genre"})
        .sort_values(by=["movie_count", "mean_rating"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary["share_pct"] = (100.0 * summary["movie_count"] / len(df)).round(2)
    return summary


def _talent_benchmarks(
    grouped_df: pd.DataFrame,
    entity_col: str,
    min_movies: int,
) -> pd.DataFrame:
    """Shared aggregator for director and actor performance benchmarks."""
    agg = (
        grouped_df.groupby(entity_col, as_index=False)
        .agg(
            movie_count=("Rank", "count"),
            mean_rating=("Rating", "mean"),
            mean_weighted_rating=("weighted_rating", "mean"),
            mean_metascore=("Metascore", "mean"),
            total_revenue=("Revenue (Millions)", "sum"),
            mean_revenue=("Revenue (Millions)", "mean"),
            total_votes=("Votes", "sum"),
            top_movie=(
                "Title",
                lambda s: grouped_df.loc[s.index]
                .sort_values(["Rating", "Votes"], ascending=[False, False])["unique_title"]
                .iloc[0],
            ),
        )
        .query("movie_count >= @min_movies")
        .sort_values(
            by=["mean_weighted_rating", "mean_rating", "movie_count"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )
    return agg


def director_benchmarks(df: pd.DataFrame, min_movies: int = 3) -> pd.DataFrame:
    """Rank directors with at least ``min_movies`` films by Bayesian-weighted rating."""
    return _talent_benchmarks(df, entity_col="Director", min_movies=min_movies)


def actor_benchmarks(df: pd.DataFrame, min_movies: int = 4) -> pd.DataFrame:
    """Rank billed actors with at least ``min_movies`` films by Bayesian-weighted rating."""
    exploded = explode_actors(df)
    return _talent_benchmarks(exploded, entity_col="actor_single", min_movies=min_movies).rename(
        columns={"actor_single": "Actor"}
    )


def critic_audience_analysis(df: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """Compare IMDb audience ratings against normalized Metascore (critic) scores."""
    valid = df[df["has_metascore"]].copy()
    pearson_r, pearson_p = stats.pearsonr(valid["Metascore"], valid["Rating"])
    spearman_r, spearman_p = stats.spearmanr(valid["Metascore"], valid["Rating"])

    cols = [
        "Title",
        "unique_title",
        "Year",
        "Genre",
        "Rating",
        "Metascore",
        "metascore_scaled",
        "critic_audience_gap",
        "Votes",
        "Revenue (Millions)",
    ]
    audience_favorites = (
        valid.sort_values(["critic_audience_gap", "Votes"], ascending=[False, False])
        .head(top_n)[cols]
        .to_dict(orient="records")
    )
    critic_darlings = (
        valid.sort_values(["critic_audience_gap", "Metascore"], ascending=[True, False])
        .head(top_n)[cols]
        .to_dict(orient="records")
    )

    return {
        "n_with_metascore": int(len(valid)),
        "mean_audience_rating": round(float(valid["Rating"].mean()), 3),
        "mean_metascore_scaled": round(float(valid["metascore_scaled"].mean()), 3),
        "mean_gap_rating_minus_meta": round(float(valid["critic_audience_gap"].mean()), 3),
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": float(pearson_p),
        "spearman_rho": round(float(spearman_r), 4),
        "spearman_p": float(spearman_p),
        "audience_favorites": audience_favorites,
        "critic_darlings": critic_darlings,
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise Pearson correlations over core numeric film metrics."""
    cols = [
        "Rating",
        "Metascore",
        "Votes",
        "Revenue (Millions)",
        "Runtime (Minutes)",
        "Year",
    ]
    return df[cols].corr(method="pearson")


def _pairwise_corr_record(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    label: str,
) -> dict[str, Any]:
    """Compute both Pearson and Spearman correlation statistics on valid pairs."""
    valid = df[[x_col, y_col]].dropna()
    pr, pp = stats.pearsonr(valid[x_col], valid[y_col])
    sr, sp = stats.spearmanr(valid[x_col], valid[y_col])
    return {
        "pair": label,
        "x": x_col,
        "y": y_col,
        "n": int(len(valid)),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(sp),
        "significant_at_0_01": bool(pp < 0.01 and sp < 0.01),
    }


def statistical_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Run formal parametric and non-parametric hypothesis tests on key relationships."""
    correlations = [
        _pairwise_corr_record(df, "Votes", "Revenue (Millions)", "Votes vs Revenue"),
        _pairwise_corr_record(df, "Rating", "Revenue (Millions)", "Rating vs Revenue"),
        _pairwise_corr_record(df, "Metascore", "Rating", "Metascore vs IMDb Rating"),
        _pairwise_corr_record(df, "Runtime (Minutes)", "Rating", "Runtime vs IMDb Rating"),
        _pairwise_corr_record(df, "Runtime (Minutes)", "Revenue (Millions)", "Runtime vs Revenue"),
        _pairwise_corr_record(df, "Metascore", "Revenue (Millions)", "Metascore vs Revenue"),
    ]

    # Hypothesis 1: Do feature films >= 120 min achieve higher IMDb ratings than < 120 min?
    long_films = df[df["Runtime (Minutes)"] >= 120]["Rating"]
    standard_films = df[df["Runtime (Minutes)"] < 120]["Rating"]
    u_runtime, p_runtime = stats.mannwhitneyu(long_films, standard_films, alternative="two-sided")

    # Hypothesis 2: Do R-rated/prestige "Excellent" (>=7.0) movies earn more revenue than <7.0?
    rev_df = df[df["has_revenue"]]
    exc_rev = rev_df[rev_df["Rating"] >= 7.0]["Revenue (Millions)"]
    non_exc_rev = rev_df[rev_df["Rating"] < 7.0]["Revenue (Millions)"]
    u_rev, p_rev = stats.mannwhitneyu(exc_rev, non_exc_rev, alternative="two-sided")

    # Hypothesis 3: Does rating distribution vary across top 6 most common primary genres?
    top_primary_genres = df["primary_genre"].value_counts().head(6).index.tolist()
    genre_groups = [
        df[df["primary_genre"] == g]["Rating"].values for g in top_primary_genres
    ]
    h_genre, p_genre = stats.kruskal(*genre_groups)

    return {
        "correlations": correlations,
        "mann_whitney_runtime_120": {
            "hypothesis": "Films >= 120 min vs < 120 min differ in IMDb Rating",
            "n_ge_120": int(len(long_films)),
            "median_ge_120": round(float(long_films.median()), 2),
            "mean_ge_120": round(float(long_films.mean()), 3),
            "n_lt_120": int(len(standard_films)),
            "median_lt_120": round(float(standard_films.median()), 2),
            "mean_lt_120": round(float(standard_films.mean()), 3),
            "u_stat": float(u_runtime),
            "p_value": float(p_runtime),
        },
        "mann_whitney_excellent_revenue": {
            "hypothesis": "Excellent (>= 7.0) vs < 7.0 films differ in Box Office Revenue",
            "n_excellent": int(len(exc_rev)),
            "median_rev_excellent": round(float(exc_rev.median()), 2),
            "mean_rev_excellent": round(float(exc_rev.mean()), 2),
            "n_other": int(len(non_exc_rev)),
            "median_rev_other": round(float(non_exc_rev.median()), 2),
            "mean_rev_other": round(float(non_exc_rev.mean()), 2),
            "u_stat": float(u_rev),
            "p_value": float(p_rev),
        },
        "kruskal_primary_genre_rating": {
            "hypothesis": "IMDb Rating distributions differ across top 6 primary genres",
            "genres": top_primary_genres,
            "h_stat": round(float(h_genre), 3),
            "p_value": float(p_genre),
        },
    }


def _build_genre_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Expand multi-label genres into binary feature columns safely."""
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df["genre_list"])
    genre_cols = [f"genre_{g.lower().replace('-', '_')}" for g in mlb.classes_]
    genre_df = pd.DataFrame(genre_matrix, columns=genre_cols, index=df.index)
    return genre_df, genre_cols


def train_predictive_models(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Benchmark pre-release vs. full-feature models using 5-fold cross-validation."""
    genre_df, genre_cols = _build_genre_feature_frame(df)
    model_df = pd.concat([df, genre_df], axis=1)

    pre_numeric = ["Year", "Runtime (Minutes)", "genre_count"]
    post_numeric = ["Year", "Runtime (Minutes)", "genre_count", "log_votes", "Rating", "Metascore"]

    # 1. Revenue Regression (filtered to films with reported box-office revenue)
    rev_df = model_df[model_df["has_revenue"]].copy().reset_index(drop=True)
    y_log_rev = np.log1p(rev_df["Revenue (Millions)"].values)
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)

    def _eval_rev_pipeline(feature_cols: list[str], num_cols: list[str], estimator: Any) -> dict[str, float]:
        prep = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                    ),
                    num_cols,
                ),
                ("gen", "passthrough", genre_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("model", estimator)])

        def _mae_millions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
            return float(
                mean_absolute_error(np.expm1(y_true_log), np.expm1(np.clip(y_pred_log, 0, 10)))
            )

        cv = cross_validate(
            pipe,
            rev_df[feature_cols],
            y_log_rev,
            cv=kf,
            scoring={
                "r2": make_scorer(r2_score),
                "neg_rmse": "neg_root_mean_squared_error",
                "mae_millions": make_scorer(_mae_millions),
            },
        )
        return {
            "cv_r2_mean": round(float(cv["test_r2"].mean()), 4),
            "cv_r2_std": round(float(cv["test_r2"].std()), 4),
            "cv_log_rmse": round(float(-cv["test_neg_rmse"].mean()), 4),
            "cv_mae_millions": round(float(cv["test_mae_millions"].mean()), 2),
        }

    pre_features = pre_numeric + genre_cols
    post_features = post_numeric + genre_cols

    rev_pre_ridge = _eval_rev_pipeline(pre_features, pre_numeric, Ridge(alpha=1.0))
    rev_pre_rf = _eval_rev_pipeline(
        pre_features,
        pre_numeric,
        RandomForestRegressor(n_estimators=120, max_depth=8, random_state=random_state, n_jobs=1),
    )
    rev_full_rf = _eval_rev_pipeline(
        post_features,
        post_numeric,
        RandomForestRegressor(n_estimators=120, max_depth=8, random_state=random_state, n_jobs=1),
    )

    # Fit full RF once on all revenue rows solely for interpretable feature importance ranking
    full_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                post_numeric,
            ),
            ("gen", "passthrough", genre_cols),
        ]
    )
    full_rf = Pipeline(
        [
            ("prep", full_prep),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120, max_depth=8, random_state=random_state, n_jobs=1
                ),
            ),
        ]
    )
    full_rf.fit(rev_df[post_features], y_log_rev)
    importances = full_rf.named_steps["model"].feature_importances_
    def _pretty_feature_name(col: str) -> str:
        if col == "log_votes":
            return "Log10(Votes)"
        if col == "genre_count":
            return "Genre Count"
        if col.startswith("genre_"):
            return "Genre: " + col.removeprefix("genre_").replace("_", "-").title()
        return col

    rev_feature_importance = sorted(
        [
            {"feature": _pretty_feature_name(name), "importance": round(float(imp), 4)}
            for name, imp in zip(post_features, importances, strict=True)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:10]

    # 2. High-Rating Classification (Rating >= 7.0)
    clf_numeric = ["Year", "Runtime (Minutes)", "genre_count", "log_votes", "Metascore"]
    clf_features = clf_numeric + genre_cols
    y_cls = model_df["is_excellent"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    def _eval_clf(feature_cols: list[str], num_cols: list[str], estimator: Any) -> dict[str, float]:
        prep = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                    ),
                    num_cols,
                ),
                ("gen", "passthrough", genre_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        cv = cross_validate(
            pipe,
            model_df[feature_cols],
            y_cls,
            cv=skf,
            scoring=["roc_auc", "accuracy", "f1"],
        )
        return {
            "cv_roc_auc": round(float(cv["test_roc_auc"].mean()), 4),
            "cv_accuracy": round(float(cv["test_accuracy"].mean()), 4),
            "cv_f1": round(float(cv["test_f1"].mean()), 4),
        }

    cls_pre_lr = _eval_clf(
        pre_features, pre_numeric, LogisticRegression(max_iter=1000, random_state=random_state)
    )
    cls_full_rf = _eval_clf(
        clf_features,
        clf_numeric,
        RandomForestClassifier(n_estimators=120, max_depth=8, random_state=random_state, n_jobs=1),
    )

    return {
        "revenue_sample_size": int(len(rev_df)),
        "revenue_models": {
            "pre_release_ridge": rev_pre_ridge,
            "pre_release_random_forest": rev_pre_rf,
            "full_engagement_random_forest": rev_full_rf,
        },
        "revenue_top_feature_importances": rev_feature_importance,
        "classification_sample_size": int(len(model_df)),
        "classification_positive_rate_pct": round(100.0 * float(y_cls.mean()), 2),
        "classification_models": {
            "pre_release_logistic_regression": cls_pre_lr,
            "critic_engagement_random_forest": cls_full_rf,
        },
    }


def run_full_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Execute the complete analytical suite and return a structured JSON-serializable summary."""
    audit = data_quality_audit(df)
    top5_overall = top_rated_movies(df, n=5)
    top5_weighted = top_rated_movies(df, n=5, sort_by="weighted_rating")
    top10_comedy = top_rated_movies(df, n=10, genre="Comedy")
    top10_comedy_weighted = top_rated_movies(df, n=10, genre="Comedy", sort_by="weighted_rating")
    top10_rev = top_revenue_movies(df, n=10)
    top10_long = top_lengthy_movies(df, n=10)
    runtime_180 = filter_by_runtime(df, min_minutes=180)
    yearly = yearly_metrics(df)
    genres = genre_summary(df)
    directors = director_benchmarks(df, min_movies=3)
    actors = actor_benchmarks(df, min_movies=4)
    critic_audience = critic_audience_analysis(df, top_n=10)
    stats_summary = statistical_tests(df)
    ml_summary = train_predictive_models(df)

    rating_tier_counts = (
        df["rating_tier"]
        .value_counts()
        .reindex(["Excellent (>= 7.0)", "Good (6.0 - 6.9)", "Average (< 6.0)"], fill_value=0)
        .to_dict()
    )

    kpis = {
        "total_movies": int(len(df)),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "unique_directors": int(df["Director"].nunique()),
        "unique_genres": int(len(genres)),
        "mean_rating": round(float(df["Rating"].mean()), 2),
        "median_rating": round(float(df["Rating"].median()), 2),
        "mean_runtime_min": round(float(df["Runtime (Minutes)"].mean()), 1),
        "median_votes": int(df["Votes"].median()),
        "total_reported_revenue_m": round(float(df["Revenue (Millions)"].sum()), 2),
        "median_reported_revenue_m": round(float(df["Revenue (Millions)"].median()), 2),
        "action_movie_count": count_movies_by_genre(df, "Action"),
        "comedy_movie_count": count_movies_by_genre(df, "Comedy"),
        "bayesian_c_mean": round(float(df.attrs.get("bayesian_c_mean", df["Rating"].mean())), 3),
        "bayesian_m_prior_votes": int(round(float(df.attrs.get("bayesian_m_prior", df["Votes"].quantile(0.75))))),
    }

    return {
        "kpis": kpis,
        "data_quality": audit,
        "rating_tier_counts": {str(k): int(v) for k, v in rating_tier_counts.items()},
        "top_5_overall": top5_overall.to_dict(orient="records"),
        "top_5_overall_bayesian": top5_weighted.to_dict(orient="records"),
        "top_10_comedy": top10_comedy.to_dict(orient="records"),
        "top_10_comedy_bayesian": top10_comedy_weighted.to_dict(orient="records"),
        "top_10_revenue": top10_rev.to_dict(orient="records"),
        "top_10_runtime": top10_long.to_dict(orient="records"),
        "runtime_ge_180": runtime_180.to_dict(orient="records"),
        "yearly_metrics": yearly.round(3).to_dict(orient="records"),
        "genre_summary": genres.round(3).to_dict(orient="records"),
        "top_directors_min3": directors.head(15).round(3).to_dict(orient="records"),
        "top_actors_min4": actors.head(15).round(3).to_dict(orient="records"),
        "critic_audience": critic_audience,
        "statistical_tests": stats_summary,
        "predictive_models": ml_summary,
    }
