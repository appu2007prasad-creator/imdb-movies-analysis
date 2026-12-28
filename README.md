# IMDb Movies Analysis (2006-2016)

Exploratory analysis, statistical checks, and box-office modeling on the IMDb Top 1,000 Movies dataset (`IMDB-Movie-Data.csv`). This repository starts from the EdiGlobe/Kaggle starter assignment (`notebookbd3f87ac8b.ipynb`), fixes its data-cleaning and library compatibility bugs, adds the required **Top 5 Overall** and **Top 10 Comedy** rankings, and organizes the code into a testable Python package with a static browser dashboard.

## Key Findings

- **1,000 movies across 2006-2016** (644 directors, 20 genres, $72.34B cumulative reported revenue across 872 films with box-office numbers).
- **Why global `dropna()` breaks rankings:** Calling `data.dropna()` upfront removes **162 rows (16.2%)**, mostly from **2016** (99 of 297 films dropped, 33.3%), and silently deletes **Dangal** (`8.8` rating, missing `Metascore`). Keeping all 1,000 rows and filtering per column avoids that bias.
- **Duplicate title edge case:** Two distinct films share the title *The Host* (Bong Joon Ho in 2006, Andrew Niccol in 2013), so lookups and plot labels use `Title (Year)` when needed.
- **Votes drive revenue far more than ratings:** Vote volume correlates strongly with box-office revenue (`r = 0.64`, Spearman `rho = 0.70`, `p < 0.001`), whereas IMDb rating (`r = 0.22`) and Metascore (`r = 0.14`) have weak linear correlation with gross.
- **Longer films score higher:** Movies at 120 minutes or longer have a higher median IMDb rating (`7.2` vs. `6.6`, Mann-Whitney `p = 2.02e-25`).
- **Genre trade-offs:** Drama is the most frequent genre (513 films, 6.95 mean rating), while Animation (7.32 mean rating, $191.45M median revenue) and Adventure ($115.16M median revenue) lead on box-office return.

## Top Rated Rankings

Rankings sort deterministically by `Rating`, then `Votes`, then `Metascore`. The `Bayesian WR` column applies IMDb's weighted formula using dataset mean $C = 6.723$ and 75th-percentile threshold $m = 239{,}910$ votes.

### Top 5 Rated Movies Overall

| # | Title | Year | Director | Genre | Rating | Bayesian WR | Votes | Revenue ($M) | Metascore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | The Dark Knight | 2008 | Christopher Nolan | Action,Crime,Drama | 9.0 | 8.73 | 1,791,916 | 533.32 | 82 |
| 2 | Inception | 2010 | Christopher Nolan | Action,Adventure,Sci-Fi | 8.8 | 8.53 | 1,583,625 | 292.57 | 74 |
| 3 | Dangal | 2016 | Nitesh Tiwari | Action,Biography,Drama | 8.8 | 7.08 | 48,969 | 11.15 | N/A |
| 4 | Interstellar | 2014 | Christopher Nolan | Adventure,Drama,Sci-Fi | 8.6 | 8.25 | 1,047,747 | 187.99 | 74 |
| 5 | The Intouchables | 2011 | Olivier Nakache | Biography,Comedy,Drama | 8.6 | 8.04 | 557,965 | 13.18 | 57 |

### Top 10 Rated Comedy Movies

Filtered across all **279 Comedy-tagged films** using exact comma-separated token matching (3-way tie at `8.1` resolved by `Votes`):

| # | Title | Year | Director | Genre | Rating | Bayesian WR | Votes | Revenue ($M) | Metascore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | The Intouchables | 2011 | Olivier Nakache | Biography,Comedy,Drama | 8.6 | 8.04 | 557,965 | 13.18 | 57 |
| 2 | 3 Idiots | 2009 | Rajkumar Hirani | Comedy,Drama | 8.4 | 7.56 | 238,789 | 6.52 | 67 |
| 3 | Up | 2009 | Pete Docter | Animation,Adventure,Comedy | 8.3 | 7.91 | 722,203 | 292.98 | 88 |
| 4 | Toy Story 3 | 2010 | Lee Unkrich | Animation,Adventure,Comedy | 8.3 | 7.84 | 586,669 | 414.98 | 92 |
| 5 | La La Land | 2016 | Damien Chazelle | Comedy,Drama,Music | 8.3 | 7.54 | 258,682 | 151.06 | 93 |
| 6 | The Wolf of Wall Street | 2013 | Martin Scorsese | Biography,Comedy,Crime | 8.2 | 7.88 | 865,134 | 116.87 | 75 |
| 7 | Inside Out | 2015 | Pete Docter | Animation,Adventure,Comedy | 8.2 | 7.66 | 416,689 | 356.45 | 94 |
| 8 | PK | 2014 | Rajkumar Hirani | Comedy,Drama,Romance | 8.2 | 7.17 | 103,279 | 10.57 | 51 |
| 9 | The Grand Budapest Hotel | 2014 | Wes Anderson | Adventure,Comedy,Drama | 8.1 | 7.67 | 530,881 | 59.07 | 88 |
| 10 | Zootopia | 2016 | Byron Howard | Animation,Adventure,Comedy | 8.1 | 7.48 | 296,853 | 341.26 | 78 |

## Charts

![Missing Data Breakdown](reports/figures/01_missingness_and_data_integrity.png)
*Missing Revenue and Metascore values cluster in 2016, while Ratings and Votes have zero nulls.*

![Top Rated Overall and Comedy](reports/figures/02_top_rated_overall_and_comedy.png)
*Top 5 overall and top 10 Comedy rankings with Bayesian weighted scores overlaid.*

![Yearly Trends](reports/figures/03_yearly_trends_and_recency_bias.png)
*2016 makes up 29.7% of rows (297 films), diluting average votes and revenue per title.*

![Genre Breakdown](reports/figures/04_genre_landscape_economics.png)
*Multi-label genre volume vs. median box office revenue.*

![Critics vs Audiences](reports/figures/05_critic_vs_audience_divergence.png)
*User ratings correlate with Metascore (`r = 0.63`) while sitting `+0.83` points higher on average.*

![Revenue Drivers](reports/figures/06_revenue_drivers_and_correlations.png)
*Correlation matrix and log-vote volume vs. box office revenue.*

![Top Directors](reports/figures/07_director_power_rankings.png)
*Directors with at least 3 films ordered by Bayesian weighted rating.*

![Predictive Modeling](reports/figures/08_predictive_model_drivers.png)
*5-fold CV revenue model comparison (`log1p(Revenue)`) and feature importance.*

## Statistical & Modeling Summary

| Check / Model | Sample | Result |
| --- | --- | --- |
| Votes vs. Revenue | `n = 872` | Pearson `r = 0.6397`, Spearman `rho = 0.7007` (`p < 1e-100`) |
| Rating vs. Revenue | `n = 872` | Pearson `r = 0.2177`, Spearman `rho = 0.1590` (`p < 1e-5`) |
| Runtime `>= 120m` vs. `< 120m` | `n = 308 vs 692` | Median rating `7.2` vs. `6.6` (Mann-Whitney `p = 2.02e-25`) |
| Excellent (`>= 7.0`) vs. `< 7.0` Revenue | `n = 417 vs 455` | Median `$53.68M` vs. `$44.80M` (Mann-Whitney `p = 4.25e-4`) |
| Top 6 primary genres rating test | `n = 873` | Kruskal-Wallis `H = 72.70` (`p = 2.81e-14`) |
| Revenue regression (pre-release only) | 5-fold CV (`n = 872`) | Ridge `R2 = 0.291`, Random Forest `R2 = 0.296` (MAE `$52.13M`) |
| Revenue regression (+ engagement/ratings) | 5-fold CV (`n = 872`) | Random Forest `R2 = 0.635` (MAE `$38.53M`); `Log10(Votes)` importance `0.612` |
| High-rating classifier (`Rating >= 7.0`) | Stratified 5-fold CV | Pre-release LogReg `ROC-AUC = 0.775`; Full Random Forest `ROC-AUC = 0.908` |

## Fixes Over the Starter Notebook

- Replaced global `data.dropna(axis=0)` with column-specific completeness flags so rating and genre queries keep all 1,000 movies.
- Fixed `The Host` (2006 vs. 2013) collisions by disambiguating duplicate titles with `(Year)`.
- Fixed pandas 2/3 `groupby('Year')[['Year', 'Rating']]` indexing, Seaborn 0.13 positional `barplot` `TypeError`s, blocking `input()`, and the `"Top 5 Lengtly Movies"` plot title typo.
- Replaced hardcoded `/kaggle/input/...` and `PASTE_ABSOLUTE_PATH_HERE` strings with automatic path discovery across local clones and Google Colab.

## Project Layout

```text
imdb-analysis/
├── .github/workflows/ci.yml            # Ruff, pytest, and CLI smoke test
├── data/raw/IMDB-Movie-Data.csv        # 1,000 IMDb movies (2006-2016)
├── src/imdb_analysis/
│   ├── data_loader.py                  # Schema validation, title disambiguation, weighted rating
│   ├── analysis.py                     # Rankings, SciPy tests, 5-fold CV models
│   ├── visualizations.py               # 8 Matplotlib/Seaborn figures (300 DPI)
│   └── cli.py                          # CLI pipeline generating reports and dashboard data
├── notebooks/
│   └── imdb_exploratory_analysis.ipynb # Executed notebook covering Q1-Q21 and extensions
├── dashboard/
│   ├── index.html                      # Static 5-tab browser explorer
│   ├── styles.css
│   ├── app.js                          # SVG charts, filters, detail modal, CSV export
│   └── report_data.js                  # Generated data payload
├── reports/
│   ├── executive_summary.json
│   ├── summary_tables.md
│   └── figures/
├── tests/test_imdb_analysis.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Setup & Usage

Run with `uv`:
```bash
uv sync --extra dev
uv run imdb-analysis
```

Or with `pip`:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
imdb-analysis
```

Run lint and tests:
```bash
uv run ruff check src tests
uv run pytest
```

Serve the interactive dashboard locally and open `http://127.0.0.1:8765/index.html`:
```bash
python -m http.server 8765 --bind 127.0.0.1 --directory dashboard
```

For Google Colab, upload [notebooks/imdb_exploratory_analysis.ipynb](notebooks/imdb_exploratory_analysis.ipynb) and `IMDB-Movie-Data.csv` into `/content/` and run all cells.
