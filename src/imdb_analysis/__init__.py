"""IMDb Top 1,000 Movies (2006-2016) exploratory, statistical, and predictive analysis."""

from imdb_analysis.analysis import (
    compute_correlation_matrix,
    count_movies_by_genre,
    critic_audience_analysis,
    data_quality_audit,
    director_benchmarks,
    filter_by_runtime,
    genre_summary,
    run_full_analysis,
    statistical_tests,
    top_rated_movies,
    train_predictive_models,
    yearly_metrics,
)
from imdb_analysis.data_loader import (
    REQUIRED_COLUMNS,
    classify_rating,
    explode_actors,
    explode_genres,
    load_imdb_data,
    resolve_dataset_path,
)

__all__ = [
    "REQUIRED_COLUMNS",
    "classify_rating",
    "compute_correlation_matrix",
    "count_movies_by_genre",
    "critic_audience_analysis",
    "data_quality_audit",
    "director_benchmarks",
    "explode_actors",
    "explode_genres",
    "filter_by_runtime",
    "genre_summary",
    "load_imdb_data",
    "resolve_dataset_path",
    "run_full_analysis",
    "statistical_tests",
    "top_rated_movies",
    "train_predictive_models",
    "yearly_metrics",
]
