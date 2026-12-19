# Smart Question Bank Analysis (AI-Powered Question Bank Analyzer)

A Streamlit application that analyses a question bank so educators can build balanced, diverse exams.

| Goal | Where in the app |
|---|---|
| Classify questions by **difficulty**, **topic** and **usage frequency** | Machine Learning & Clustering, Saved Model Predictions |
| Build a **balanced exam** (difficulty mix, topic spread, low usage) | Exam Builder & Insights |
| Detect **repeated / near-duplicate** questions | Exam Builder & Insights -> Duplicates |
| Find **weakly covered topics** | Exam Builder & Insights -> Topic coverage |
| Group similar questions (clustering) | Machine Learning & Clustering -> Clustering |
| NLP features (TF-IDF, n-grams, keywords) | NLP & Feature Extraction |

Algorithms: text classification (TF-IDF + Logistic Regression / SVM / Random Forest / ensembles), K-Means and
hierarchical clustering, TF-IDF cosine similarity, NLP preprocessing.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py            # or double-click run_app.bat on Windows
```

## Pages

1. **Home** - project overview, dataset KPIs, completeness of the three target labels.
2. **Exam Builder & Insights** - exam builder, duplicate finder, topic coverage, usage statistics.
3. **Data Explorer** / **Data Preprocessing** / **Data Cleaning** - audit and prepare the data.
4. **EDA & Visualization** - interactive charts.
5. **NLP & Feature Extraction** - text cleaning and features.
6. **Machine Learning & Clustering** - train and compare models, cluster questions.
7. **Advanced Data Mining** - templates, association rules, PCA, simulated usage.
8. **Saved Model Predictions** - bundled trained models (`models/trained`).
9. **Export & Reports** - CSV/Excel/PDF/HTML/Markdown exports.

## Dataset

`data/questions_enriched.csv` (about 73k questions) has: `question`, `subject`, `topic`, `bloom_level`,
`question_type`, `difficulty`, `word_count`, `char_count`, `usage_count`, `usage_frequency`, `template_id`.
`data/sample_question_bank.csv` is a small uneven set (158 questions) with deliberate weak topics and duplicates,
handy for demonstrating the coverage and duplicate tools.

Note: question labels and usage values in the bundled data are generated, so model scores describe this data
only. Upload your own CSV/Excel file from the sidebar; the Exam Builder page has a **Column mapping** panel to
point the tools at your column names.

## Project layout

```
app.py                  home dashboard
pages/                  Streamlit pages (numbered = menu order)
src/                    data loading, cleaning, NLP, ML, clustering, exam tools, UI helpers
models/                 trained model bundles and metrics
notebooks/              EDA, NLP pipeline, evaluation, integrated workflow
docs/                   report, presentation, figures
.streamlit/config.toml  theme and server settings
```

Retrain models with `python train_all_models.py` (all targets) or `python train_question_models.py`.
