# Smart Question Bank & Data Analysis Report
- **Dataset:** questions_enriched.csv
- **Generated:** 2026-12-19 03:05:48
- **Original Shape:** 73,712 rows x 7 columns
- **Cleaned Shape:** 73,712 rows x 11 columns
- **Data Quality Score:** 100.0 / 100

## Cleaning Operations Applied
- Enriched missing usage_count, usage_frequency, word_count, char_count.

## Numeric Summary Statistics

| column      |   count |    mean |   median |   mode |    std |   min |   q25 |   q75 |   max |
|:------------|--------:|--------:|---------:|-------:|-------:|------:|------:|------:|------:|
| word_count  |   73712 |  14.501 |       15 |     16 |  2.702 |     3 |    13 |    17 |    21 |
| char_count  |   73712 | 103.441 |      106 |    117 | 20.468 |    15 |    90 |   119 |   159 |
| usage_count |   73712 |   8.711 |        9 |      8 |  3.018 |     2 |     7 |    11 |    14 |

## Machine Learning & Ensemble Model Comparison
**Best Performing Model:** Voting Ensemble / Gradient Boosting

| Target          | Model               | Family              |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |   Train_Time_s |
|:----------------|:--------------------|:--------------------|-----------:|------------:|---------:|-----------:|----------:|---------------:|
| difficulty      | Logistic Regression | Individual          |     1      |      1      |   1      |     1      |    1      |           1.4  |
| difficulty      | Linear SVM          | Individual          |     1      |      1      |   1      |     1      |  nan      |           0.75 |
| difficulty      | Voting Ensemble     | Ensemble (Voting)   |     1      |      1      |   1      |     1      |    1      |           1.35 |
| difficulty      | Random Forest       | Ensemble (Bagging)  |     0.9983 |      0.9983 |   0.9983 |     0.9983 |    1      |           1.21 |
| difficulty      | Decision Tree       | Individual          |     0.9883 |      0.9885 |   0.9883 |     0.9883 |    0.9973 |           0.86 |
| difficulty      | Gradient Boosting   | Ensemble (Boosting) |     0.9287 |      0.9295 |   0.9287 |     0.9287 |    0.9908 |          36.02 |
| difficulty      | KNN                 | Individual          |     0.8771 |      0.8784 |   0.8771 |     0.8768 |    0.9729 |           1.33 |
| usage_frequency | Gradient Boosting   | Ensemble (Boosting) |     0.6075 |      0.601  |   0.6075 |     0.6023 |    0.7472 |          41.77 |
| usage_frequency | Random Forest       | Ensemble (Bagging)  |     0.6017 |      0.5964 |   0.6017 |     0.5978 |    0.7471 |           1.18 |
| usage_frequency | Voting Ensemble     | Ensemble (Voting)   |     0.6025 |      0.5956 |   0.6025 |     0.5971 |    0.7486 |           3.13 |
| usage_frequency | Logistic Regression | Individual          |     0.5996 |      0.5923 |   0.5996 |     0.5935 |    0.7418 |           2.57 |
| usage_frequency | Decision Tree       | Individual          |     0.5804 |      0.5732 |   0.5804 |     0.5744 |    0.6974 |           1.13 |
| usage_frequency | Linear SVM          | Individual          |     0.5796 |      0.5725 |   0.5796 |     0.5742 |  nan      |           1.55 |
| usage_frequency | KNN                 | Individual          |     0.5675 |      0.561  |   0.5675 |     0.5616 |    0.7119 |           1.07 |
| topic           | Logistic Regression | Individual          |     1      |      1      |   1      |     1      |    1      |          11.31 |
| topic           | Linear SVM          | Individual          |     1      |      1      |   1      |     1      |  nan      |           7.01 |
| topic           | Voting Ensemble     | Ensemble (Voting)   |     1      |      1      |   1      |     1      |    1      |          11.31 |
| topic           | Random Forest       | Ensemble (Bagging)  |     0.9938 |      0.9961 |   0.9938 |     0.9919 |    1      |           0.84 |
| topic           | Decision Tree       | Individual          |     0.2025 |      0.192  |   0.2025 |     0.1922 |    0.6742 |           0.98 |
| topic           | KNN                 | Individual          |     0.1681 |      0.2911 |   0.1681 |     0.1703 |    0.681  |           0.5  |
| topic           | Gradient Boosting   | Ensemble (Boosting) |     0.0213 |      0.0222 |   0.0213 |     0.021  |    0.5363 |         698.93 |