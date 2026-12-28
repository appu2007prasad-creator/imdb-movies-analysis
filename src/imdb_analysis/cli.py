"""CLI runner to analyze the IMDb dataset and export charts, JSON, and dashboard data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from imdb_analysis.analysis import run_full_analysis
from imdb_analysis.data_loader import load_imdb_data
from imdb_analysis.visualizations import generate_all_figures


def _json_default(obj: Any) -> Any:
    """Convert pandas/NumPy scalars and NaNs safely for strict JSON output."""
    if pd.isna(obj):
        return None
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _clean_for_json(value: Any) -> Any:
    """Recursively replace float NaNs with ``None`` so JSON stays RFC 8259 compliant."""
    if isinstance(value, dict):
        return {k: _clean_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_for_json(item) for item in value]
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "item"):
        item = value.item()
        return None if (isinstance(item, float) and pd.isna(item)) else item
    return value


def _build_dashboard_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Export lean per-movie records for interactive client-side filtering."""
    cols = [
        "Rank",
        "Title",
        "unique_title",
        "Year",
        "Genre",
        "genre_list",
        "primary_genre",
        "Description",
        "Director",
        "actors_list",
        "Runtime (Minutes)",
        "Rating",
        "weighted_rating",
        "Votes",
        "Revenue (Millions)",
        "Metascore",
        "critic_audience_gap",
        "rating_tier",
    ]
    records = []
    for row in df[cols].to_dict(orient="records"):
        records.append(
            {
                "rank": int(row["Rank"]),
                "title": row["Title"],
                "unique_title": row["unique_title"],
                "year": int(row["Year"]),
                "genre": ", ".join(row["genre_list"]),
                "genres": list(row["genre_list"]),
                "primary_genre": row["primary_genre"],
                "description": row["Description"],
                "director": row["Director"],
                "actors": ", ".join(row["actors_list"]),
                "runtime": int(row["Runtime (Minutes)"]),
                "rating": round(float(row["Rating"]), 2),
                "weighted_rating": round(float(row["weighted_rating"]), 3),
                "votes": int(row["Votes"]),
                "revenue": (
                    None
                    if pd.isna(row["Revenue (Millions)"])
                    else round(float(row["Revenue (Millions)"]), 2)
                ),
                "metascore": None if pd.isna(row["Metascore"]) else int(row["Metascore"]),
                "critic_gap": (
                    None
                    if pd.isna(row["critic_audience_gap"])
                    else round(float(row["critic_audience_gap"]), 2)
                ),
                "rating_tier": row["rating_tier"],
            }
        )
    return records


def _format_markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    """Format a list of dicts as a clean Markdown table."""
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        vals = []
        for key, _ in columns:
            val = row.get(key)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                vals.append("N/A")
            elif isinstance(val, float):
                vals.append(f"{val:.2f}")
            elif isinstance(val, int) and key in {"Votes"}:
                vals.append(f"{val:,}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown_report(summary: dict[str, Any], output_path: Path) -> Path:
    """Write an executive markdown summary of verified tables and test results."""
    top5_cols = [
        ("Position", "#"),
        ("Title", "Title"),
        ("Year", "Year"),
        ("Director", "Director"),
        ("Genre", "Genre"),
        ("Rating", "Rating"),
        ("weighted_rating", "Weighted"),
        ("Votes", "Votes"),
        ("Revenue (Millions)", "Revenue ($M)"),
        ("Metascore", "Metascore"),
    ]
    top5_md = _format_markdown_table(summary["top_5_overall"], top5_cols)
    top10_comedy_md = _format_markdown_table(summary["top_10_comedy"], top5_cols)

    kpis = summary["kpis"]
    dq = summary["data_quality"]
    content = "\n".join(
        [
            "# IMDb Movie Analysis Summary",
            "",
            f"- **Dataset Coverage**: {kpis['total_movies']:,} films ({kpis['year_min']}-{kpis['year_max']}), {kpis['unique_directors']:,} directors, {kpis['unique_genres']} genres",
            f"- **Naive `dropna()` Loss**: {dq['naive_dropna_rows_lost']} films ({dq['naive_dropna_loss_pct']}%) preserved via column-specific filtering",
            f"- **Mean / Median Rating**: {kpis['mean_rating']} / {kpis['median_rating']}",
            f"- **Action Films**: {kpis['action_movie_count']} | **Comedy Films**: {kpis['comedy_movie_count']}",
            "",
            "## Top 5 Rated Movies Overall",
            "",
            top5_md,
            "",
            "## Top 10 Rated Movies in Comedy Genre",
            "",
            top10_comedy_md,
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def run_pipeline(
    data_path: Path | str | None = None,
    reports_dir: Path | str | None = None,
    dashboard_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute full analysis, generate figures, and write JSON/Markdown/dashboard artifacts."""
    repo_root = Path(__file__).resolve().parents[2]
    reports_root = Path(reports_dir) if reports_dir is not None else repo_root / "reports"
    dash_root = Path(dashboard_dir) if dashboard_dir is not None else repo_root / "dashboard"

    df = load_imdb_data(data_path)
    summary = _clean_for_json(run_full_analysis(df))

    reports_root.mkdir(parents=True, exist_ok=True)
    summary_json_path = reports_root / "executive_summary.json"
    summary_json_path.write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
    )

    write_markdown_report(summary, reports_root / "summary_tables.md")
    figures = generate_all_figures(
        df, reports_root / "figures", ml_results=summary["predictive_models"]
    )

    dash_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "movies": _build_dashboard_records(df),
    }
    js_content = (
        "// Auto-generated by imdb_analysis.cli; do not edit manually.\n"
        f"window.IMDB_REPORT_DATA = {json.dumps(payload, default=_json_default)};\n"
    )
    (dash_root / "report_data.js").write_text(js_content, encoding="utf-8")

    return {
        "summary": summary,
        "summary_json": str(summary_json_path),
        "figures": [str(p) for p in figures],
        "dashboard_data": str(dash_root / "report_data.js"),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="imdb-analysis",
        description="Run the IMDb Top 1,000 Movies analysis pipeline and generate figures.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional explicit path to IMDB-Movie-Data.csv.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Directory for JSON, Markdown, and PNG figure outputs.",
    )
    parser.add_argument(
        "--dashboard-dir",
        type=Path,
        default=None,
        help="Directory for interactive dashboard report_data.js output.",
    )
    args = parser.parse_args(argv)
    result = run_pipeline(
        data_path=args.data,
        reports_dir=args.reports_dir,
        dashboard_dir=args.dashboard_dir,
    )
    kpis = result["summary"]["kpis"]
    print(
        f"Completed IMDb analysis on {kpis['total_movies']} movies "
        f"({kpis['year_min']}-{kpis['year_max']})."
    )
    print(f"Generated {len(result['figures'])} figures and exported {result['summary_json']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
