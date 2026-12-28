"""Automated tests for IMDb dataset loading, analytical functions, and pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from imdb_analysis.analysis import (
    count_movies_by_genre,
    data_quality_audit,
    director_benchmarks,
    filter_by_runtime,
    genre_summary,
    statistical_tests,
    top_rated_movies,
    train_predictive_models,
)
from imdb_analysis.cli import run_pipeline
from imdb_analysis.data_loader import classify_rating, explode_genres, load_imdb_data


@pytest.fixture(scope="module")
def imdb_df():
    """Load the canonical 1,000-row IMDb dataset once per test module."""
    return load_imdb_data()


def test_dataset_integrity_preserves_all_rows(imdb_df):
    assert len(imdb_df) == 1000
    assert imdb_df["Rating"].isna().sum() == 0
    assert imdb_df["Votes"].isna().sum() == 0
    assert imdb_df["is_complete_case"].sum() == 838


def test_duplicate_title_disambiguation(imdb_df):
    host_rows = imdb_df[imdb_df["Title"] == "The Host"].sort_values("Year")
    assert len(host_rows) == 2
    assert list(host_rows["unique_title"]) == ["The Host (2006)", "The Host (2013)"]


def test_top_5_overall_preserves_dangal_and_breaks_ties(imdb_df):
    top5 = top_rated_movies(imdb_df, n=5)
    assert len(top5) == 5
    titles = list(top5["Title"])
    assert titles[0] == "The Dark Knight"
    assert titles[1] == "Inception"
    assert "Dangal" in titles  # Missing Metascore must NOT drop Dangal
    assert list(top5["Rating"]) == sorted(list(top5["Rating"]), reverse=True)


def test_top_10_comedy_exact_genre_match(imdb_df):
    top10 = top_rated_movies(imdb_df, n=10, genre="comedy")
    assert len(top10) == 10
    assert top10.iloc[0]["Title"] == "The Intouchables"
    assert top10.iloc[1]["Title"] == "3 Idiots"
    assert all("Comedy" in g for g in top10["Genre"])


def test_genre_token_counting_and_explosion(imdb_df):
    action_count = count_movies_by_genre(imdb_df, "Action")
    assert action_count > 250
    # Ensure Music and Musical do not collide
    music_count = count_movies_by_genre(imdb_df, "Music")
    musical_count = count_movies_by_genre(imdb_df, "Musical")
    assert music_count > musical_count > 0

    genres = genre_summary(imdb_df)
    assert len(genres) == 20
    assert int(genres.loc[genres["Genre"] == "Action", "movie_count"].iloc[0]) == action_count
    assert len(explode_genres(imdb_df)) > len(imdb_df)


def test_runtime_filter_and_rating_tiers(imdb_df):
    long_films = filter_by_runtime(imdb_df, min_minutes=180)
    assert not long_films.empty
    assert (long_films["Runtime (Minutes)"] >= 180).all()

    assert classify_rating(7.0) == "Excellent (>= 7.0)"
    assert classify_rating(6.99) == "Good (6.0 - 6.9)"
    assert classify_rating(6.0) == "Good (6.0 - 6.9)"
    assert classify_rating(5.99) == "Average (< 6.0)"


def test_data_quality_audit_and_directors(imdb_df):
    audit = data_quality_audit(imdb_df)
    assert audit["naive_dropna_rows_lost"] == 162
    assert audit["naive_dropna_loss_pct"] == 16.2

    directors = director_benchmarks(imdb_df, min_movies=3)
    assert (directors["movie_count"] >= 3).all()
    assert directors.iloc[0]["Director"] == "Christopher Nolan"


def test_statistical_tests_and_predictive_models(imdb_df):
    stats_res = statistical_tests(imdb_df)
    votes_rev = next(c for c in stats_res["correlations"] if c["pair"] == "Votes vs Revenue")
    assert votes_rev["pearson_r"] > 0.5
    assert 0.0 <= votes_rev["pearson_p"] < 0.01

    ml_res = train_predictive_models(imdb_df)
    assert (
        ml_res["revenue_models"]["full_engagement_random_forest"]["cv_r2_mean"]
        > ml_res["revenue_models"]["pre_release_random_forest"]["cv_r2_mean"]
    )
    assert ml_res["classification_models"]["critic_engagement_random_forest"]["cv_roc_auc"] > 0.8


def test_end_to_end_pipeline_smoke(tmp_path: Path):
    reports_dir = tmp_path / "reports"
    dash_dir = tmp_path / "dashboard"
    result = run_pipeline(reports_dir=reports_dir, dashboard_dir=dash_dir)

    assert len(result["figures"]) == 8
    for fig_path in result["figures"]:
        p = Path(fig_path)
        assert p.is_file()
        assert p.stat().st_size > 10_000

    # Strict RFC 8259 JSON check (reject NaN/Infinity tokens)
    raw_json = Path(result["summary_json"]).read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: pytest.fail(f"Invalid JSON constant: {c}"))
    assert parsed["kpis"]["total_movies"] == 1000
    assert (reports_dir / "summary_tables.md").is_file()
    assert (dash_dir / "report_data.js").is_file()
