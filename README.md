# Wine Quality Classification - PR2 Practical Assignment

## About

This project applies supervised and unsupervised machine learning algorithms to the **Wine Quality Dataset (Red Wine)** to predict wine quality based on physicochemical properties.

## Dataset

**Wine Quality Dataset** — UCI Machine Learning Repository
- **Source:** [UCI ML Repository](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Creator:** Paulo Cortez, University of Minho, Portugal (2009)
- **License:** CC BY 4.0
- **File:** `winequality-red.csv`
- **Data objects:** 1599
- **Features:** 11 continuous physicochemical properties
- **Target:** Quality score (3–8), categorized into 3 classes: Low (≤5), Medium (6), High (≥7)

| Feature | Description | Range |
|---------|-------------|-------|
| fixed acidity | Tartaric acid (g/dm³) | 4.6 – 15.9 |
| volatile acidity | Acetic acid (g/dm³) | 0.12 – 1.58 |
| citric acid | Citric acid (g/dm³) | 0.0 – 1.0 |
| residual sugar | Residual sugar (g/dm³) | 0.9 – 15.5 |
| chlorides | Sodium chloride (g/dm³) | 0.012 – 0.611 |
| free sulfur dioxide | Free SO₂ (mg/dm³) | 1.0 – 72.0 |
| total sulfur dioxide | Total SO₂ (mg/dm³) | 6.0 – 289.0 |
| density | Density (g/cm³) | 0.990 – 1.004 |
| pH | pH value | 2.74 – 4.01 |
| sulphates | Potassium sulphate (g/dm³) | 0.33 – 2.0 |
| alcohol | Alcohol (% vol) | 8.4 – 14.9 |

## Project Structure

| File | Description |
|------|-------------|
| `PR2_Part1_EN.py` | Part I — Data pre-processing, exploration, visualization, and normalization |
| `PR2_Part2_EN.py` | Part II — Unsupervised ML: K-Means and Hierarchical Clustering |
| `PR2_Part3_EN.py` | Part III — Supervised ML: Neural Network (MLP), Random Forest, kNN |
| `winequality-red.csv` | Red wine quality dataset |

## How to Run

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `winequality-red.csv` to the Colab environment
3. Create 3 code cells and paste each Part file in order:
   - **Cell 1:** `PR2_Part1_EN.py` → Runs preprocessing and saves normalized data
   - **Cell 2:** `PR2_Part2_EN.py` → Runs clustering experiments
   - **Cell 3:** `PR2_Part3_EN.py` → Runs classification experiments
4. Run cells sequentially (Part 1 → Part 2 → Part 3)

## Algorithms Used

### Unsupervised Learning
- **K-Means Clustering** — Silhouette analysis for k = 2 to 10
- **Hierarchical Clustering** — Ward linkage with 2, 3, and 4 clusters

### Supervised Learning
- **Neural Network (MLPClassifier)** — 3 experiments with different architectures
- **Random Forest** — 3 experiments with different tree counts and depths
- **k-Nearest Neighbors (kNN)** — 3 experiments with different k values and metrics

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```
