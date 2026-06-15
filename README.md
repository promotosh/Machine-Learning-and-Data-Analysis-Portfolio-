# Machine Learning & Data Analysis Portfolio

MSc Business Analytics graduate (NHH Norwegian School of Economics, 2025) with hands-on experience in Python, machine learning, and data engineering. This repository showcases end-to-end project work — from raw API data to trained, deployable models.

---

## Projects

### 1. Bergen Bysykkel — Bicycle Traffic Correlation Analysis
**Notebook:** [`01_Bergen_Bysykkel_Analysis.ipynb`](01_Bergen_Bysykkel_Analysis.ipynb)

**Problem:** Can Bergen Bysykkel (city bike) trip data serve as a proxy for the bicycle counters operated by the Norwegian Public Roads Administration (Statens vegvesen)? If yes, Bysykkel data could extend sensor coverage to locations without physical counters.

**Approach:**
- Downloaded data from two public APIs: Vegvesen traffic sensor (Florida bridge) and Bergen Bysykkel trip records
- Cleaned and aligned both datasets to an hourly time resolution
- Computed Pearson and Spearman correlations between hourly ride counts
- Built an automated pipeline that fetches, cleans and merges data for any date — ready to refresh as new data is published

**Result:** Pearson r ≈ 0.96 on 1 August 2023 — the two sources track each other very closely, confirming that Bysykkel trip volume is a viable proxy for general bicycle traffic at this location.

**Tools:** Python, Pandas, Matplotlib, public REST APIs

---

### 2. Dry Bean Classification — Multiclass ML System
**Notebook:** [`02_Dry_Bean_Classification.ipynb`](02_Dry_Bean_Classification.ipynb)

**Problem:** A food processing company uses a camera on its production line to photograph beans. The task is to automatically classify each bean into one of 7 varieties (Seker, Barbunya, Bombay, Cali, Dermason, Horoz, Sira) based on 16 geometric shape features — replacing manual sorting.

**Approach:**
- EDA: class distribution, feature histograms, correlation heatmap, per-class boxplots
- Outlier analysis using IQR method; decision to retain all observations (real physical variation, not errors)
- Feature scaling with `StandardScaler` fitted on training data only (no data leakage)
- Trained and compared three models: Logistic Regression, Random Forest, SVM (RBF kernel)
- Evaluated with accuracy, precision/recall/F1 per class, confusion matrix, 5-fold cross-validation
- Packaged the best model + scaler into a reusable `predict_bean_class()` inference function

**Key finding:** Feature scaling is critical for SVM. Without it: 63% accuracy. With `StandardScaler`: >90% accuracy on the same data and model.

**Tools:** Python, Scikit-learn, Pandas, Matplotlib, Seaborn, joblib

**Dataset:** Koklu & Ozkan (2020), *Multiclass Classification of Dry Beans Using Computer Vision and Machine Learning Techniques*, Computers and Electronics in Agriculture, 174, 105507. Available from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).

---

## Skills Demonstrated

| Area | Details |
|------|---------|
| Data collection | REST API calls, CSV parsing, automated multi-day pipelines |
| Data wrangling | Datetime alignment, timezone conversion, filtering, aggregation |
| EDA | Distributions, correlations, class balance, visualisations |
| Machine learning | Classification, train/test split, cross-validation, hyperparameter tuning |
| Model evaluation | Accuracy, precision, recall, F1-score, confusion matrix |
| Deployment | Saved model artifacts with joblib, reusable inference function |

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/promotosh/machine-learning-and-data-analysis-portfolio-.git
cd machine-learning-and-data-analysis-portfolio-

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn joblib

# Open notebooks
jupyter notebook
```

For Notebook 2, place `beans.csv` in the project root. The dataset is available from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).
