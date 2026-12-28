"""Charts and summary figures for the IMDb dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from imdb_analysis.analysis import (
    compute_correlation_matrix,
    critic_audience_analysis,
    data_quality_audit,
    director_benchmarks,
    genre_summary,
    top_rated_movies,
    train_predictive_models,
    yearly_metrics,
)

PALETTE = {
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "gold": "#EAB308",
    "gold_dark": "#B45309",
    "navy": "#1E293B",
    "teal": "#0D9488",
    "rose": "#E11D48",
    "blue": "#2563EB",
    "slate_light": "#94A3B8",
}


def set_plot_style() -> None:
    """Set Matplotlib and Seaborn defaults for clean charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelcolor": PALETTE["ink"],
            "axes.labelsize": 10.5,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    """Save a figure cleanly and release memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _add_subtitle_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    y_title: float = 0.99,
    y_sub: float = 0.945,
) -> None:
    """Add consistent editorial figure title and analytical subtitle."""
    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        color=PALETTE["ink"],
        x=0.04,
        y=y_title,
        ha="left",
    )
    fig.text(
        0.04,
        y_sub,
        subtitle,
        fontsize=10.5,
        color=PALETTE["muted"],
        ha="left",
    )


def plot_missingness_and_integrity(df: pd.DataFrame, output_dir: Path) -> Path:
    """Visualize missingness concentration in 2016 and impact of naive ``dropna()``."""
    audit = data_quality_audit(df)
    yearly_df = pd.DataFrame(audit["yearly_missingness"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    fig.subplots_adjust(top=0.82, wspace=0.42)

    # Panel A: Complete vs dropped movies per year
    kept = yearly_df["total_movies"] - yearly_df["dropped_by_dropna"]
    dropped = yearly_df["dropped_by_dropna"]
    years = yearly_df["Year"].astype(str)

    ax1.bar(years, kept, label="Complete Records Kept", color=PALETTE["navy"], width=0.65)
    ax1.bar(
        years,
        dropped,
        bottom=kept,
        label="Dropped by Naive dropna()",
        color=PALETTE["rose"],
        width=0.65,
    )
    for idx, row in yearly_df.iterrows():
        if row["dropped_by_dropna"] > 0:
            ax1.text(
                idx,
                row["total_movies"] + 4,
                f"-{int(row['dropped_by_dropna'])}\n({row['dropped_pct']:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
                color=PALETTE["rose"],
                fontweight="bold",
            )
    ax1.set_title("Annual Row Loss Under Naive dropna()", loc="left", pad=10)
    ax1.set_xlabel("Release Year")
    ax1.set_ylabel("Number of Films")
    ax1.set_ylim(0, yearly_df["total_movies"].max() * 1.18)
    ax1.legend(frameon=False, loc="upper left")

    # Panel B: Missing count by field + key casualties callout
    miss_df = pd.DataFrame(audit["missing_by_column"])
    bars = ax2.barh(
        miss_df["column"],
        miss_df["missing_count"],
        color=[PALETTE["rose"], PALETTE["gold_dark"]],
        height=0.45,
    )
    for bar, (_, row) in zip(bars, miss_df.iterrows(), strict=True):
        ax2.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['missing_count'])} films ({row['missing_pct']:.1f}%)",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax2.set_title("Missingness Exists Only in Post-Release Metrics", loc="left", pad=10)
    ax2.set_xlabel("Missing Records (out of 1,000)")
    ax2.set_xlim(0, 180)
    ax2.set_ylim(2.25, -0.55)

    lost_names = ", ".join(
        f"{m['Title']} ({m['Rating']})" for m in audit["top_movies_lost_by_dropna"][:3]
    )
    ax2.text(
        0.02,
        0.08,
        f"Naive dropna() removes {audit['naive_dropna_rows_lost']} rows ({audit['naive_dropna_loss_pct']}%),\n"
        f"dropping top-rated titles such as:\n{lost_names}.",
        transform=ax2.transAxes,
        fontsize=9.2,
        color=PALETTE["muted"],
    )

    _add_subtitle_header(
        fig,
        "Missing Data in the IMDb Dataset (n = 1,000)",
        "Missing Revenue and Metascore values cluster in 2016 releases; Ratings and Votes are 100% populated.",
        y_title=0.98,
        y_sub=0.91,
    )
    return _save_fig(fig, output_dir / "01_missingness_and_data_integrity.png")


def plot_top_rated_overall_and_comedy(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot Top 5 Overall and Top 10 Comedy movies with raw & Bayesian ratings."""
    top5 = top_rated_movies(df, n=5).iloc[::-1].reset_index(drop=True)
    top10_comedy = top_rated_movies(df, n=10, genre="Comedy").iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(top=0.83, wspace=0.45)

    # Panel A: Top 5 Overall
    y1 = np.arange(len(top5))
    ax1.barh(y1, top5["Rating"], height=0.52, color=PALETTE["navy"], label="Raw IMDb Rating")
    ax1.scatter(
        top5["weighted_rating"],
        y1,
        color=PALETTE["gold"],
        edgecolor=PALETTE["ink"],
        s=90,
        zorder=5,
        label="Bayesian Weighted Rating",
    )
    ax1.set_yticks(y1)
    ax1.set_yticklabels(top5["unique_title"], fontsize=10, fontweight="bold")
    for idx, row in top5.iterrows():
        ax1.text(
            row["Rating"] + 0.04,
            idx,
            f"{row['Rating']:.1f}  (WR {row['weighted_rating']:.2f} | {row['Votes']:,} votes)",
            va="center",
            fontsize=8.8,
            color=PALETTE["ink"],
        )
    ax1.set_xlim(6.0, 10.85)
    ax1.set_xlabel("IMDb Rating (0-10)")
    ax1.set_title("Top 5 Rated Movies Overall", loc="left", pad=22)
    ax1.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=2,
        fontsize=8.6,
    )

    # Panel B: Top 10 Comedy
    y2 = np.arange(len(top10_comedy))
    colors = [
        PALETTE["gold_dark"] if r >= 8.3 else PALETTE["teal"]
        for r in top10_comedy["Rating"]
    ]
    ax2.barh(y2, top10_comedy["Rating"], height=0.62, color=colors)
    ax2.scatter(
        top10_comedy["weighted_rating"],
        y2,
        color=PALETTE["gold"],
        edgecolor=PALETTE["ink"],
        s=65,
        zorder=5,
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(top10_comedy["unique_title"], fontsize=9.5)
    for idx, row in top10_comedy.iterrows():
        ax2.text(
            row["Rating"] + 0.04,
            idx,
            f"{row['Rating']:.1f}  (WR {row['weighted_rating']:.2f} | {int(row['Votes']/1000)}k votes)",
            va="center",
            fontsize=8.5,
            color=PALETTE["ink"],
        )
    ax2.set_xlim(6.0, 10.35)
    ax2.set_xlabel("IMDb Rating (0-10)")
    ax2.set_title("Top 10 Rated Movies in Comedy Genre", loc="left", pad=10)

    _add_subtitle_header(
        fig,
        "Top 5 Rated Movies Overall and Top 10 in Comedy",
        "Ranked by IMDb rating then Votes; gold markers show Bayesian weighted rating (m = 75th percentile votes).",
        y_title=0.98,
        y_sub=0.92,
    )
    return _save_fig(fig, output_dir / "02_top_rated_overall_and_comedy.png")


def plot_yearly_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot 2x2 annual trends highlighting the 2016 release surge and mean/median divergence."""
    yr = yearly_metrics(df)
    years = yr["Year"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.subplots_adjust(top=0.86, hspace=0.35, wspace=0.22)

    # 1. Movie Count per Year
    ax = axes[0, 0]
    bar_colors = [PALETTE["gold_dark"] if y == 2016 else PALETTE["navy"] for y in years]
    bars = ax.bar(years, yr["movie_count"], color=bar_colors, width=0.65)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{int(h)}", ha="center", fontsize=8.5)
    ax.set_title("Films in Dataset per Year (2016 Spike)", loc="left")
    ax.set_ylabel("Movie Count")
    ax.set_ylim(0, yr["movie_count"].max() * 1.15)
    ax.set_xticks(years)

    # 2. Mean vs Median Rating
    ax = axes[0, 1]
    ax.plot(years, yr["mean_rating"], marker="o", linewidth=2.2, color=PALETTE["teal"], label="Mean Rating")
    ax.plot(years, yr["median_rating"], marker="s", linestyle="--", linewidth=2, color=PALETTE["navy"], label="Median Rating")
    ax.set_title("Average Rating by Release Year", loc="left")
    ax.set_ylabel("IMDb Rating")
    ax.set_ylim(5.8, 7.6)
    ax.set_xticks(years)
    ax.legend(frameon=False, loc="upper right")

    # 3. Mean vs Median Revenue
    ax = axes[1, 0]
    ax.plot(years, yr["mean_revenue"], marker="o", linewidth=2.2, color=PALETTE["blue"], label="Mean Revenue ($M)")
    ax.plot(years, yr["median_revenue"], marker="s", linestyle="--", linewidth=2, color=PALETTE["gold_dark"], label="Median Revenue ($M)")
    ax.set_title("Box Office Revenue per Film ($M)", loc="left")
    ax.set_ylabel("Revenue ($ Millions)")
    ax.set_xticks(years)
    ax.legend(frameon=False, loc="upper right")

    # 4. Mean vs Median Votes
    ax = axes[1, 1]
    ax.plot(years, yr["mean_votes"] / 1000, marker="o", linewidth=2.2, color=PALETTE["rose"], label="Mean Votes (k)")
    ax.plot(years, yr["median_votes"] / 1000, marker="s", linestyle="--", linewidth=2, color=PALETTE["ink"], label="Median Votes (k)")
    ax.set_title("Audience Engagement (Votes per Film)", loc="left")
    ax.set_ylabel("Votes (Thousands)")
    ax.set_xticks(years)
    ax.legend(frameon=False, loc="upper right")

    _add_subtitle_header(
        fig,
        "Yearly Releases, Ratings, Revenue, and Votes (2006-2016)",
        "2016 accounts for 297 of 1,000 movies (29.7%), pulling down mean votes and box-office revenue.",
        y_title=0.98,
        y_sub=0.935,
    )
    return _save_fig(fig, output_dir / "03_yearly_trends_and_recency_bias.png")


def plot_genre_landscape(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot genre prevalence, quality, and revenue positioning across all 20 genres."""
    gs = genre_summary(df)
    top15 = gs.head(15).iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(top=0.83, wspace=0.32)

    # Panel A: Count by Genre (top 15) colored by Mean Rating
    norm = plt.Normalize(top15["mean_rating"].min(), top15["mean_rating"].max())
    cmap = plt.cm.YlGnBu
    colors = cmap(norm(top15["mean_rating"]))
    bars = ax1.barh(top15["Genre"], top15["movie_count"], color=colors, height=0.68)
    for bar, (_, row) in zip(bars, top15.iterrows(), strict=True):
        ax1.text(
            bar.get_width() + 6,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['movie_count'])}  ({row['mean_rating']:.2f} avg)",
            va="center",
            fontsize=8.5,
            color=PALETTE["ink"],
        )
    ax1.set_title("Top 15 Genres by Volume & Mean Rating", loc="left", pad=10)
    ax1.set_xlabel("Number of Films (Multi-Label Count)")
    ax1.set_xlim(0, top15["movie_count"].max() * 1.28)

    # Panel B: Median Revenue vs Mean Rating across Genres (min 15 films for clarity)
    major = gs[gs["movie_count"] >= 15].copy()
    sizes = major["movie_count"] * 2.2
    ax2.scatter(
        major["mean_rating"],
        major["median_revenue"],
        s=sizes,
        color=PALETTE["teal"],
        alpha=0.72,
        edgecolor=PALETTE["ink"],
        linewidth=1.0,
    )
    ax2.axvline(major["mean_rating"].median(), color=PALETTE["slate_light"], linestyle=":", linewidth=1.2)
    ax2.axhline(major["median_revenue"].median(), color=PALETTE["slate_light"], linestyle=":", linewidth=1.2)

    label_offsets = {
        "Action": (-24, 12),
        "Family": (0, 12),
        "Sci-Fi": (24, -13),
        "Fantasy": (-18, -14),
        "Comedy": (0, 11),
        "Thriller": (-20, 8),
        "Romance": (0, -15),
        "Crime": (0, 10),
        "Mystery": (6, 10),
        "Sport": (0, 9),
        "Music": (-12, -13),
        "History": (12, 9),
        "Drama": (0, -18),
        "Biography": (0, 10),
        "Adventure": (0, 13),
        "Animation": (-10, -15),
        "Horror": (0, 10),
    }
    for _, row in major.iterrows():
        dx, dy = label_offsets.get(row["Genre"], (0, 10))
        ax2.annotate(
            row["Genre"],
            (row["mean_rating"], row["median_revenue"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax2.set_title("Quality vs Box Office Sweet Spot (Genres >= 15 Films)", loc="left", pad=10)
    ax2.set_xlabel("Mean IMDb Rating")
    ax2.set_ylabel("Median Box Office Revenue ($M)")
    ax2.set_xlim(major["mean_rating"].min() - 0.12, major["mean_rating"].max() + 0.14)
    ax2.set_ylim(0, major["median_revenue"].max() * 1.18)

    _add_subtitle_header(
        fig,
        "Genre Breakdown: Volume, Mean Rating, and Median Box Office",
        "Bubble size reflects multi-label count; Animation and Adventure combine strong ratings with high median revenue.",
        y_title=0.98,
        y_sub=0.92,
    )
    return _save_fig(fig, output_dir / "04_genre_landscape_economics.png")


def plot_critic_vs_audience(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot Metascore vs IMDb Rating with divergence callouts."""
    ca = critic_audience_analysis(df, top_n=5)
    valid = df[df["has_metascore"]].copy()

    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    fig.subplots_adjust(top=0.84)

    scatter = ax.scatter(
        valid["Metascore"],
        valid["Rating"],
        c=valid["critic_audience_gap"],
        cmap="coolwarm_r",
        vmin=-2.5,
        vmax=3.0,
        alpha=0.68,
        s=42,
        edgecolor="#FFFFFF",
        linewidth=0.4,
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Audience - Critic Gap (Rating - Metascore/10)", fontsize=9.5)

    # Parity line (Rating == Metascore / 10) and regression line
    x_line = np.linspace(10, 100, 200)
    ax.plot(x_line, x_line / 10.0, linestyle="--", color=PALETTE["slate_light"], linewidth=1.3, label="Parity Line (Rating = Metascore / 10)")

    slope, intercept = np.polyfit(valid["Metascore"], valid["Rating"], 1)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color=PALETTE["ink"],
        linewidth=2.0,
        label=f"Linear Fit (Pearson r = {ca['pearson_r']:.2f}, Spearman rho = {ca['spearman_rho']:.2f})",
    )

    # Annotate top 3 Audience Favorites & top 3 Critic Darlings without overlaps
    aud_offsets = [(-10, 12), (14, -16), (-14, -16)]
    for item, offset in zip(ca["audience_favorites"][:3], aud_offsets, strict=True):
        ax.annotate(
            f"{item['Title']} ({item['Rating']:.1f} vs {int(item['Metascore'])})",
            (item["Metascore"], item["Rating"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#9F1239",
            arrowprops={"arrowstyle": "->", "color": "#9F1239", "lw": 0.8},
        )
    crit_offsets = [(-145, -18), (-145, 16), (-15, -20)]
    for item, offset in zip(ca["critic_darlings"][:3], crit_offsets, strict=True):
        ax.annotate(
            f"{item['Title']} ({item['Rating']:.1f} vs {int(item['Metascore'])})",
            (item["Metascore"], item["Rating"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#1E40AF",
            arrowprops={"arrowstyle": "->", "color": "#1E40AF", "lw": 0.8},
        )

    ax.set_xlabel("Metascore (Critic Consensus, 0-100)")
    ax.set_ylabel("IMDb User Rating (0-10)")
    ax.set_xlim(5, 105)
    ax.set_ylim(1.5, 9.85)
    ax.legend(frameon=False, loc="upper left")

    _add_subtitle_header(
        fig,
        "Metascore vs. IMDb User Rating",
        f"Across {ca['n_with_metascore']} films with Metascore, user ratings average +{ca['mean_gap_rating_minus_meta']:.2f} points above scaled critic scores.",
        y_title=0.97,
        y_sub=0.905,
    )
    return _save_fig(fig, output_dir / "05_critic_vs_audience_divergence.png")


def plot_revenue_drivers_and_correlations(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot correlation matrix and log-Votes vs Box Office Revenue scatter."""
    corr = compute_correlation_matrix(df)
    rev_df = df[df["has_revenue"]].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(top=0.83, wspace=0.28)

    # Panel A: Lower-triangle correlation heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    short_labels = ["Rating", "Metascore", "Votes", "Revenue", "Runtime", "Year"]
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.6,
        vmax=0.8,
        center=0,
        square=True,
        linewidths=0.8,
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"shrink": 0.8},
        ax=ax1,
    )
    ax1.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=9.5)
    ax1.set_yticklabels(short_labels, rotation=0, va="center", fontsize=9.5)
    ax1.set_title("Pairwise Pearson Correlation Matrix", loc="left", pad=10)

    # Panel B: Votes vs Revenue colored by Rating Tier
    tier_colors = {
        "Excellent (>= 7.0)": PALETTE["teal"],
        "Good (6.0 - 6.9)": PALETTE["gold_dark"],
        "Average (< 6.0)": PALETTE["rose"],
    }
    for tier, color in tier_colors.items():
        sub = rev_df[rev_df["rating_tier"] == tier]
        ax2.scatter(
            sub["Votes"],
            sub["Revenue (Millions)"],
            color=color,
            label=tier,
            alpha=0.62,
            s=36,
            edgecolor="#FFFFFF",
            linewidth=0.3,
        )

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}" if x >= 1 else str(x)))
    ax2.set_title("Votes (Log Scale) vs. Box Office Revenue", loc="left", pad=10)
    ax2.set_xlabel("IMDb Votes (Log10 Scale)")
    ax2.set_ylabel("Box Office Revenue ($ Millions)")
    ax2.legend(title="Rating Tier", frameon=False, loc="upper left")

    r_votes_rev = corr.loc["Votes", "Revenue (Millions)"]
    r_rating_rev = corr.loc["Rating", "Revenue (Millions)"]
    ax2.text(
        0.97,
        0.93,
        f"r(Votes, Revenue) = {r_votes_rev:.2f}\nr(Rating, Revenue) = {r_rating_rev:.2f}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    _add_subtitle_header(
        fig,
        "Feature Correlations and Votes vs. Box Office Revenue",
        "Vote volume correlates much more strongly with revenue (r = 0.64) than Rating (r = 0.22) or Metascore (r = 0.14).",
        y_title=0.98,
        y_sub=0.915,
    )
    return _save_fig(fig, output_dir / "06_revenue_drivers_and_correlations.png")


def plot_director_rankings(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot top 12 directors (>= 3 films) by Bayesian-weighted IMDb rating."""
    directors = director_benchmarks(df, min_movies=3).head(12).iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13, 6.8))
    fig.subplots_adjust(top=0.84)

    y = np.arange(len(directors))
    ax.hlines(y=y, xmin=6.4, xmax=directors["mean_weighted_rating"], color=PALETTE["navy"], linewidth=2.5)
    ax.scatter(
        directors["mean_weighted_rating"],
        y,
        s=directors["movie_count"] * 38,
        color=PALETTE["gold"],
        edgecolor=PALETTE["ink"],
        linewidth=1.2,
        zorder=4,
        label="Bayesian Weighted Rating (dot size = film count)",
    )
    ax.scatter(
        directors["mean_rating"],
        y,
        s=45,
        marker="D",
        color=PALETTE["teal"],
        zorder=5,
        label="Unadjusted Mean Rating",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(directors["Director"], fontsize=10, fontweight="bold")
    for idx, row in directors.iterrows():
        rev_txt = f"${row['total_revenue']:.0f}M rev" if pd.notna(row["total_revenue"]) else "N/A rev"
        ax.text(
            max(row["mean_weighted_rating"], row["mean_rating"]) + 0.05,
            idx,
            f"WR {row['mean_weighted_rating']:.2f} | Raw {row['mean_rating']:.2f} | {int(row['movie_count'])} films | {rev_txt}",
            va="center",
            fontsize=8.6,
            color=PALETTE["ink"],
        )

    ax.set_xlim(6.4, 9.85)
    ax.set_xlabel("Rating Score (0-10)")
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=9.2,
    )

    _add_subtitle_header(
        fig,
        "Top Directors (Minimum 3 Films)",
        "Ordered by Bayesian weighted rating to reduce small-sample bias across filmographies.",
        y_title=0.97,
        y_sub=0.905,
    )
    return _save_fig(fig, output_dir / "07_director_power_rankings.png")


def plot_predictive_model_insights(
    df: pd.DataFrame,
    output_dir: Path,
    ml_results: dict[str, Any] | None = None,
) -> Path:
    """Plot cross-validated revenue model comparison and top feature importances."""
    ml = ml_results if ml_results is not None else train_predictive_models(df)
    rev_models = ml["revenue_models"]
    importances = pd.DataFrame(ml["revenue_top_feature_importances"]).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(top=0.82, wspace=0.35)

    # Panel A: 5-Fold CV R2 across modeling tiers
    labels = [
        "Pre-Release\nRidge",
        "Pre-Release\nRandom Forest",
        "Full Engagement\nRandom Forest",
    ]
    r2_vals = [
        rev_models["pre_release_ridge"]["cv_r2_mean"],
        rev_models["pre_release_random_forest"]["cv_r2_mean"],
        rev_models["full_engagement_random_forest"]["cv_r2_mean"],
    ]
    r2_stds = [
        rev_models["pre_release_ridge"]["cv_r2_std"],
        rev_models["pre_release_random_forest"]["cv_r2_std"],
        rev_models["full_engagement_random_forest"]["cv_r2_std"],
    ]
    colors = [PALETTE["slate_light"], PALETTE["blue"], PALETTE["teal"]]
    bars = ax1.bar(labels, r2_vals, yerr=r2_stds, capsize=5, color=colors, width=0.55)
    for bar, val in zip(bars, r2_vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"$R^2$ = {val:.2f}",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("5-Fold CV $R^2$ on log1p(Revenue)")
    ax1.set_title("Pre-Release vs. Full-Signal Predictability", loc="left", pad=10)

    # Panel B: Top 10 Feature Importances
    feat_colors = [
        PALETTE["gold_dark"] if "Votes" in f else PALETTE["navy"]
        for f in importances["feature"]
    ]
    bars2 = ax2.barh(importances["feature"], importances["importance"], color=feat_colors, height=0.62)
    for bar, imp in zip(bars2, importances["importance"], strict=True):
        ax2.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{imp:.3f}",
            va="center",
            fontsize=8.8,
            color=PALETTE["ink"],
        )
    ax2.set_xlim(0, importances["importance"].max() * 1.2)
    ax2.set_xlabel("Random Forest Feature Importance")
    ax2.set_title("Top 10 Features Driving Revenue Predictions", loc="left", pad=10)

    _add_subtitle_header(
        fig,
        "Revenue Regression (5-Fold CV) and Top Predictors",
        f"Comparing pre-release metadata (Year, Runtime, Genre) against full-feature models across {ml['revenue_sample_size']} films.",
        y_title=0.98,
        y_sub=0.91,
    )
    return _save_fig(fig, output_dir / "08_predictive_model_drivers.png")


def generate_all_figures(
    df: pd.DataFrame,
    output_dir: Path | str,
    ml_results: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate all 8 PNG charts and return their file paths."""
    set_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        plot_missingness_and_integrity(df, out),
        plot_top_rated_overall_and_comedy(df, out),
        plot_yearly_trends(df, out),
        plot_genre_landscape(df, out),
        plot_critic_vs_audience(df, out),
        plot_revenue_drivers_and_correlations(df, out),
        plot_director_rankings(df, out),
        plot_predictive_model_insights(df, out, ml_results=ml_results),
    ]
