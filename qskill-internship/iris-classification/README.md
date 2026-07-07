# Task 1: Iris Flower Classification

## Objective
Classify iris flowers into three species — *Setosa*, *Versicolor*, *Virginica* — using petal and sepal measurements.

## Dataset
The classic Iris dataset, loaded directly via `sklearn.datasets.load_iris()` (150 samples, 4 numeric features, 3 balanced classes).

## Approach
1. **Exploration** — summary statistics, class balance check, pairplot and correlation heatmap to understand feature relationships.
2. **Preprocessing** — train/test split (80/20, stratified), feature scaling with `StandardScaler`.
3. **Modeling** — trained and compared three classifiers:
   - Logistic Regression
   - K-Nearest Neighbors (k=5)
   - Decision Tree
4. **Evaluation** — accuracy, macro precision, full classification report, and confusion matrix per model.

## Results

| Model | Accuracy | Precision (macro) |
|---|---|---|
| Logistic Regression | 93.3% | 93.3% |
| K-Nearest Neighbors | 93.3% | 94.4% |
| Decision Tree | 93.3% | 93.3% |

All three models perform comparably well on this small, well-separated dataset. Setosa is perfectly separable from the other two classes in every model; most confusion occurs between Versicolor and Virginica, which is expected given their overlapping measurement ranges.

## How to Run

```bash
pip install -r requirements.txt
python iris_classification.py
```

Generated plots are saved to `outputs/`:
- `pairplot.png` — pairwise feature relationships by species
- `correlation_heatmap.png` — feature correlation matrix
- `confusion_matrix_*.png` — one per model

## Skills Demonstrated
Numeric data analysis, classification modeling, model comparison, evaluation metrics.
