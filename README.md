# Smart Question Bank

An end-to-end data mining, NLP, and machine learning platform built with **Streamlit** and **scikit-learn** to clean, analyze, cluster, and automatically classify exam question banks.

---

## Overview

Large academic question banks often suffer from inconsistent formatting, duplicate entries, missing metadata, and unstandardized labels—making it difficult for educators to filter questions or assemble balanced assessments. Manual tagging across subjects, cognitive levels, and difficulty tiers is time-consuming and error-prone.

**Smart Question Bank** (presented in the app as **Smart Question Bank & Data Studio**) addresses this problem by providing:
- Automated **data cleaning and quality repair** without inventing missing target labels.
- **Exploratory Data Analysis (EDA)** and interactive visualizations to audit subject coverage, question length, Bloom's taxonomy distribution, and usage patterns.
- **NLP feature extraction** and **machine learning pipelines** to predict question attributes (`difficulty`, `subject`, `bloom_level`, `question_type`, and `usage_frequency`) while guarding against data leakage.
- Practical educator tools including **near-duplicate question detection** (TF-IDF + cosine similarity) and a **Balanced Exam Builder** that selects low-usage questions across target difficulty ratios.

---

## Key Features

- **Overview Dashboard (`app.py`)**: Displays 5 KPIs (rows, columns, missing cells, duplicate rows, and Data Quality Score), automatic/editable column role mapping, and three interactive tabs:
  - **Overview**: Detected column roles, missing-values bar chart with a direct link to Data Cleaning, and flexible sample record viewer (first, last, or random rows).
  - **Question Bank**: Composition charts (`difficulty`, `usage_freq`, `bloom_level`, `question_type`, `subject`), label relationship heatmaps, topic coverage with weak-topic and difficulty-gap detection, and usage distribution analysis.
  - **Duplicates & Text**: Exact repeat summary, TF-IDF + cosine similarity near-duplicate finder, word-count histogram, and most frequent words.
- **Data Explorer**: Inspect head/tail records, schema details, and numeric/categorical column summaries.
- **Data Preprocessing**: Configure missing-value imputation strategies, numeric scaling (`standard`, `minmax`), categorical encoding (`onehot`, `ordinal`), and text normalization with before-and-after previews.
- **Data Cleaning & Quality Repair**: Deduplicate normalized question text, impute missing values, detect/handle outliers, enrich missing question-bank labels, merge inconsistent category spellings/typos, remove placeholder tokens (`?`, `unknown`, `none`, `null`), and inspect a cleaning audit log.
- **EDA & Interactive Visualization**: Numeric summary statistics (mean, median, mode, std, min, max), categorical frequency tables, group-by aggregations, and interactive Plotly charts.
- **NLP & Feature Extraction**: Custom text normalization, stopword removal, lightweight suffix stemming, linguistic feature extraction (`word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`), top unigrams/bigrams, and top TF-IDF weighted keywords.
- **ML, Clustering & Similarity**:
  - Train and compare **8 supervised classifiers** (or regression models for numeric targets) using template-grouped train/validation/test splits.
  - Compare **3 clustering algorithms** (K-Means, Agglomerative Clustering, DBSCAN) with 2D `TruncatedSVD` projections, Silhouette Score, and Davies-Bouldin Index.
  - Detect near-duplicate questions via TF-IDF + cosine similarity.
  - Build balanced exams across difficulty ratios (`Easy`, `Medium`, `Hard`), subjects, and low usage counts.
- **Advanced Data Mining**: Additional data mining analysis and visualizations (`src/mining_eda.py`, `src/mining_visualization.py`).
- **Saved Model Predictions**: Load pre-trained `.joblib` model bundles from `models/trained/` for single-question form prediction or batch prediction on the active dataset.
- **Export & Reports**: Download cleaned datasets (CSV, Excel), analysis reports (Markdown, HTML, PDF via ReportLab), and trained model bundles (`.joblib`).

---

## Technologies Used

| Category | Technologies |
| :--- | :--- |
| **Language** | Python |
| **Web Application** | Streamlit (`>=1.49.0,<2`) |
| **Data Processing** | Pandas (`>=2.1.0`), NumPy (`>=2.0.0,<3`), SciPy (`>=1.13.0`) |
| **Machine Learning & NLP** | scikit-learn (`1.8.0`), Joblib (`>=1.3.0`) |
| **Visualization** | Plotly (`>=6.0.0,<7`), Matplotlib (`>=3.8`) |
| **File I/O & Reporting** | OpenPyXL (`>=3.1.0`), xlrd (`>=2.0.1`), ReportLab (`>=4.0.0`), Tabulate (`>=0.9.0`), python-docx (`>=1.1`), python-pptx (`>=1.0`) |

---

## Project Structure

```text
AI-Powered-Question-Bank-Analyzer/
├── app.py                              # Streamlit entry point & Overview Dashboard
├── prepare_questions_dataset.py        # Raw dataset cleaning & template_id generation script
├── train_all_models.py                 # Trains 8 classifiers across 6 benchmark experiments
├── train_question_models.py            # CLI script to train & export a model for a custom target
├── requirements.txt                    # Python dependencies
├── run_app.bat                         # Windows batch launcher for Streamlit
├── PROJECT_REPORT.pdf                  # Full project documentation report
├── data/
│   ├── questions_.csv                  # Raw question bank dataset (76,312 rows)
│   └── questions_enriched.csv          # Cleaned dataset loaded by default (72,975 rows)
├── docs/
│   ├── PROJECT_REPORT.docx             # Editable project report
│   ├── Presentation.pptx               # Project presentation slides
│   └── figures/                        # Generated analysis & evaluation charts (PNG)
├── models/
│   ├── question_bank_metrics.csv       # Recorded model comparison metrics
│   └── trained/                        # Pre-trained .joblib bundles, validation CSVs, test JSONs
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory data analysis notebook
│   ├── 02_nlp_pipeline.ipynb           # NLP preprocessing & feature extraction notebook
│   ├── 03_model_evaluation.ipynb       # Model evaluation notebook
│   └── 04_Integrated_Workflow.ipynb    # End-to-end workflow notebook
├── pages/                              # Multi-page Streamlit modules
│   ├── 1_Data_Explorer.py
│   ├── 2_Data_Preprocessing.py
│   ├── 3_Data_Cleaning.py
│   ├── 4_EDA_and_Visualization.py
│   ├── 5_NLP_and_Feature_Extraction.py
│   ├── 6_ML_Clustering_and_Similarity.py
│   ├── 7_Advanced_Data_Mining.py
│   ├── 8_Saved_Models.py
│   └── 9_Export_and_Reports.py
├── reports/
│   ├── data_cleaning_log.json          # Detailed log of cleaning operations & counts
│   ├── data_quality_report.md          # Generated data quality & ML summary report
│   └── report_stats.json               # Verified dataset & experiment statistics
└── src/                                # Core modular Python package
    ├── app_state.py                    # Session state initialization & shared sidebar
    ├── classification.py               # Preprocessing pipelines, SafeTfidf & individual models
    ├── clustering.py                   # K-Means, Agglomerative, DBSCAN & SVD projection
    ├── dashboard.py                    # Overview Dashboard helpers (column guessing, distributions, topic gaps)
    ├── data_cleaning.py                # Interactive cleaning utilities
    ├── data_loader.py                  # CSV/Excel loading, role inference & quality scoring
    ├── eda.py                          # Summary statistics & aggregations
    ├── ensemble.py                     # Ensemble specs, grouped splitting & model comparison
    ├── feature_extraction.py           # Linguistic features, n-grams, similarity & exam builder
    ├── histogram.py                    # Histogram utilities
    ├── mining_cleaning.py              # Normalized deduplication & template_id extraction
    ├── mining_eda.py                   # Advanced mining EDA functions
    ├── mining_visualization.py         # Advanced mining charts
    ├── question_labeling.py            # Question labeling helpers
    ├── report_generator.py             # CSV, Excel, Markdown, HTML & PDF report builders
    ├── text_preprocessing.py           # Normalization, tokenization, stopwords & light stemming
    ├── usage_simulation.py             # Usage simulation utilities
    └── visualization.py                # Plotly visualization helpers
```

---

## Dataset

The project uses `data/questions_.csv` as its raw input and produces `data/questions_enriched.csv` via `prepare_questions_dataset.py`.

### Dataset Statistics (Verified)

- **Raw dataset (`questions_.csv`)**: `76,312` rows × `11` columns.
- **Cleaned dataset (`questions_enriched.csv`)**: `72,975` rows (with `13,080` unique sentence templates identified by `template_id`).
- **Question length (`word_count`)**: Mean `14.5` words (std `2.7`, min `3`, median `15`, max `21`).
- **Usage count (`usage_count`)**: Mean `8.73` (std `2.94`, min `2`, median `9`, max `14`).

### Features & Target Variables

| Column | Role / Description |
| :--- | :--- |
| `question_id` | Record identifier (`74,312` distinct values in raw data) |
| `question` | Question text (primary NLP input) |
| `subject` | `11` cleaned subjects (Economics, History, Accounting, Psychology, Mathematics, Physics, Geography, Chemistry, Biology, Computer Science, Artificial Intelligence) |
| `topic` | `110` cleaned topics (`10` topics per subject; `335` raw variants before cleaning) |
| `bloom_level` | Cognitive level from `L1` (Remember) to `L6` (Create) |
| `question_type` | `9` types: Recall, Definition, Conceptual, Comparison, Application, Analytical, Case Study, Design, Evaluation |
| `difficulty` | `3` levels: `Easy`, `Medium`, `Hard` |
| `word_count`, `char_count` | Recomputed text length statistics |
| `usage_count`, `usage_frequency` | Usage count and frequency band (`Low`: 2–5, `Medium`: 6–9, `High`: 10–14) |

### Preprocessing & Cleaning Steps (`prepare_questions_dataset.py`)

1. **Deduplication & Normalization**: Standardizes column names, trims whitespace, normalizes label casing, converts placeholders (`?`, `unknown`, `none`, `null`, empty strings) to missing, and removes `2,593` normalized text duplicates (total `3,337` rows removed including missing questions).
2. **Label Standardization**: Reduced inconsistent label spellings across `subject` (`50 → 11`), `bloom_level` (`10 → 6`), `question_type` (`41 → 9`), and `difficulty` (`19 → 3`).
3. **Bloom Level Repair**: Maps `"6"` to `"L6"` and sets `158` invalid values (`L0`, `L7`, `LL`) to missing.
4. **Deterministic Subject Imputation**: Fills `3,143` missing `subject` values from `topic` where topic-to-subject purity is `>= 90%`. Missing target labels are **not** mode-imputed to avoid inventing labels.
5. **Recomputed Text & Usage Fields**: Recomputes `word_count` and `char_count` directly from `question`; replaces `299` sentinel `999` values in `usage_count` with `NaN` and imputes missing counts (`3,896` total) with the median (`9`).
6. **Leakage-Safe Grouping**: Generates `template_id` by stripping topic words from each question so near-identical template questions never appear in both train and test splits.

---

## Machine Learning Workflow

### NLP & Feature Pipeline

- **Text Features (`SafeTfidf`)**: `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1, 2)`), `sublinear_tf=True`, and up to `3,000` features in `train_all_models.py` (`2,500` default in `src/classification.py`).
- **Categorical Features**: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", max_categories=40)` (or `OrdinalEncoder` when selected in UI preprocessing).
- **Numeric Features**: `SimpleImputer(strategy="median")` + `StandardScaler(with_mean=False)` or `MinMaxScaler`.
- **Dimensionality Reduction**: `TruncatedSVD` applied for distance-based models (`KNN`) and clustering (`K-Means`, `Agglomerative`, `DBSCAN`).
- All transformers are fitted inside a `ColumnTransformer` / `Pipeline` exclusively on training splits.

### Algorithms Implemented

`train_all_models.py` and `src/ensemble.py` compare **8 classifiers** per classification task:
1. **Logistic Regression** (Individual)
2. **Linear SVM (`LinearSVC`)** (Individual)
3. **Multinomial Naive Bayes (`MultinomialNB`)** (Individual, when no numeric features are present)
4. **K-Nearest Neighbors (`KNeighborsClassifier`)** (Individual, over SVD-reduced features)
5. **Decision Tree (`DecisionTreeClassifier`)** (Individual)
6. **Random Forest (`RandomForestClassifier`)** (Ensemble — Bagging)
7. **Gradient Boosting (`GradientBoostingClassifier`)** (Ensemble — Boosting, for `<= 15` classes)
8. **Voting Ensemble (`VotingClassifier`)** (Ensemble — Soft voting over Logistic Regression + Random Forest)

*(Regression equivalents—Ridge, Decision Tree Regressor, KNN Regressor, Random Forest Regressor, Gradient Boosting Regressor, and Voting Regressor—are also implemented in `src/classification.py` and `src/ensemble.py` for numeric targets in the Streamlit app.)*

### Evaluation Methodology

- **Sampling & Splitting**: Each benchmark experiment in `train_all_models.py` samples up to `15,000` labeled rows and uses `GroupShuffleSplit` on `template_id` (~60% train, ~20% validation, ~20% test).
- **Model Selection**: Models are compared on the validation split using **weighted F1-score**; the winning pipeline is evaluated once on the held-out test set.
- **Leakage Check**: `difficulty_with_labels` intentionally adds `bloom_level` and `question_type` to demonstrate target leakage, as `difficulty` is largely rule-derived from those two columns in the dataset.

---

## Installation

### Prerequisites

- Python 3.10 or higher
- `pip`

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd AI-Powered-Question-Bank-Analyzer
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### Launch the Streamlit Application

From the project root (`AI-Powered-Question-Bank-Analyzer`):

```bash
python -m streamlit run app.py
```

On Windows, you can also double-click `run_app.bat`, which executes `python -m streamlit run app.py`.

### Optional CLI Scripts

- **Rebuild the cleaned dataset from raw CSV:**
  ```bash
  python prepare_questions_dataset.py --raw data/questions_.csv
  ```

- **Re-run all 6 ML benchmark experiments:**
  ```bash
  python train_all_models.py
  # Or run a single experiment:
  python train_all_models.py --only difficulty
  ```

- **Train a model for a custom target:**
  ```bash
  python train_question_models.py --data data/questions_enriched.csv --target difficulty
  ```

---

## Application Screenshots & Analysis Figures

### UI Screenshots (Placeholders)

> Add captured Streamlit interface screenshots to `docs/screenshots/` using the relative paths below:

- **Overview Dashboard**: `![Overview Dashboard](docs/screenshots/overview_dashboard.png)`
- **Data Cleaning & Quality Repair**: `![Data Cleaning](docs/screenshots/data_cleaning.png)`
- **EDA & Interactive Visualization**: `![EDA Visualization](docs/screenshots/eda_visualization.png)`
- **ML, Clustering & Balanced Exam Builder**: `![ML & Exam Builder](docs/screenshots/ml_clustering.png)`
- **Saved Model Predictions**: `![Saved Models](docs/screenshots/saved_models.png)`

### Generated Analysis Figures

The repository includes pre-generated analytical figures under `docs/figures/`:

| Figure | Description |
| :--- | :--- |
| ![Missing Values](docs/figures/missing_values.png) | Missing cell counts per column before and after cleaning |
| ![Model Comparison](docs/figures/model_comparison.png) | Validation F1-score comparison across the 8 classifiers |
| ![Test Accuracy](docs/figures/test_accuracy.png) | Held-out test accuracy vs. random-guess baseline across all 6 experiments |
| ![Bloom Confusion](docs/figures/bloom_confusion.png) | Row-normalized confusion matrix for the `bloom_level` classifier |

---

## Usage Guide

1. **Load Data (Sidebar)**: On startup, the app loads `data/questions_enriched.csv` automatically. You can also upload any `.csv`, `.tsv`, `.txt`, `.xlsx`, or `.xls` file from the sidebar or reset to the default question bank.
2. **Inspect & Clean (`1_Data_Explorer` → `3_Data_Cleaning`)**: Review column roles and missing counts, configure preprocessing options in `2_Data_Preprocessing`, or apply deduplication, category merging, and outlier handling in `3_Data_Cleaning`.
3. **Explore & Extract NLP Features (`4_EDA_and_Visualization`, `5_NLP_and_Feature_Extraction`)**: View summary statistics, group-by aggregations, top unigrams/bigrams, and TF-IDF keywords.
4. **Train Models, Cluster & Build Exams (`6_ML_Clustering_and_Similarity`)**:
   - Select a target and features to train and compare all 8 models with held-out test metrics.
   - Run K-Means, Agglomerative, or DBSCAN clustering with 2D SVD scatter plots.
   - Detect near-duplicate questions using the similarity threshold slider.
   - Configure total questions, difficulty ratios, and subject filters in the **Balanced Exam Builder**.
5. **Predict with Saved Models (`8_Saved_Models`)**: Choose one of the pre-trained models in `models/trained/` to classify a single new question or run batch predictions on the active dataset.
6. **Export (`9_Export_and_Reports`)**: Download the cleaned dataset (CSV/Excel), generated reports (Markdown/HTML/PDF), or trained `.joblib` model bundles.

---

## Results and Limitations

### Verified Held-Out Test Results (`reports/report_stats.json`)

| Experiment | Input Features | Best Model | Split (Train / Val / Test) | Accuracy | Precision | Recall | Weighted F1 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `difficulty` | `question`, `subject`, `topic` | Logistic Regression | 9,034 / 2,906 / 3,060 | **100.0%** | 1.000 | 1.000 | **1.000** |
| `subject` | `question` | Logistic Regression | 9,014 / 3,017 / 2,969 | **100.0%** | 1.000 | 1.000 | **1.000** |
| `usage_frequency` | `question`, `subject`, `topic` | Random Forest | 8,992 / 2,983 / 3,025 | **56.4%** | 0.556 | 0.564 | **0.558** |
| `bloom_level` | `question`, `subject`, `topic` | Logistic Regression | 9,028 / 3,028 / 2,944 | **39.6%** | 0.400 | 0.396 | **0.395** |
| `question_type` | `question`, `subject`, `topic` | Logistic Regression | 8,984 / 3,049 / 2,967 | **28.0%** | 0.280 | 0.280 | **0.279** |
| `difficulty_with_labels` *(leakage demo)* | `question`, `subject`, `topic`, `bloom_level`, `question_type` | Linear SVM | 9,034 / 2,906 / 3,060 | **100.0%** | 1.000 | 1.000 | **1.000** |

### Limitations

- **Template-Generated Question Text**: Questions in the dataset originate from `13,080` sentence templates. Of the `33` most common question openings (>300 occurrences), `93.9%` map to a single difficulty level, and topic words directly name the subject. Consequently, the `100.0%` test accuracy on `difficulty` and `subject` reflects learning the generator's rules rather than guaranteed generalization to free-form, teacher-written exam questions.
- **Modest Signal for Cognitive & Type Labels**: `bloom_level` (`39.6%` vs. `16.7%` random baseline) and `question_type` (`28.0%` vs. `11.1%` random baseline) outperform random guessing but remain noisy because neighboring levels (e.g., `L2` vs. `L3`, `L4` vs. `L5`) often share similar phrasing.
- **Synthetic Usage Data**: `usage_count` and `usage_frequency` appear synthetically generated rather than logged from real student/exam usage.
- **Sample Size Cap**: By default, `train_all_models.py` samples `15,000` rows per experiment for training speed and memory efficiency (configurable via `--max-rows`).

---

## Future Improvements

The following enhancements are planned for future iterations and are **not** yet implemented:

- **External Validation Set**: Collect and evaluate models on authentic, free-form questions authored by educators to test real-world generalization.
- **Dense Sentence Embeddings**: Replace or augment TF-IDF unigrams/bigrams with pretrained transformer sentence embeddings to better distinguish neighboring Bloom levels and question types.
- **Human-in-the-Loop Review**: Flag low-confidence predictions in the Streamlit UI for manual educator verification before saving to the question bank.
- **Real LMS Usage Tracking**: Integrate actual exam administration logs to replace synthetic `usage_count` and `usage_frequency` fields.
