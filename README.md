# Crop Yield Level Prediction using Naive Bayes

A classification project that predicts whether a crop's yield will be **Low, Medium or High** from region, soil, crop, weather and farming data, using two Naive Bayes classifiers from scikit-learn: `CategoricalNB` and `GaussianNB`.

## Overview

The notebook turns the continuous yield into three equal-sized levels, builds one preprocessing pipeline for each Naive Bayes variant, and compares both models against a "no learning" baseline. `GaussianNB` reaches **82.9% accuracy** against a baseline of 33.3%.

## Dataset

- **File:** `crop_yield.csv` (1,000,000 rows, 10 columns, no missing values, no duplicates)
- **Source:** Kaggle crop yield prediction dataset. Download it and place it in the `data/` folder (see [data/README.md](data/README.md)).

| Column | Type | Description |
|---|---|---|
| Region | category | North, South, East, West |
| Soil_Type | category | Sandy, Loam, Chalky, Silt, Clay, Peaty |
| Crop | category | Barley, Cotton, Maize, Rice, Soybean, Wheat |
| Rainfall_mm | float | Rainfall (100 to 1,000 mm) |
| Temperature_Celsius | float | Temperature (15 to 40 °C) |
| Fertilizer_Used | bool | Whether fertilizer was used |
| Irrigation_Used | bool | Whether irrigation was used |
| Weather_Condition | category | Sunny, Rainy, Cloudy |
| Days_to_Harvest | int | Days to harvest (60 to 149) |
| Yield_tons_per_hectare | float | Crop yield, used to build the target |
| **Yield_class** | category | **Target** (created in the notebook): Low, Medium or High |

## Workflow

1. **Load and inspect:** shape, `describe()`, `info()`, null and duplicate checks, and value counts for the categorical columns.
2. **Clean:** remove rows with a negative yield (the minimum was -1.15, which is not possible); about 230 rows are removed.
3. **Create the target:** split `Yield_tons_per_hectare` into three equal-sized groups with `pd.qcut`, labelled Low, Medium and High.
4. **Split:** 80/20 stratified train/test split (`random_state=42`); the test set has 199,954 rows.
5. **Baseline:** `DummyClassifier(strategy="most_frequent")`.
6. **Build two pipelines** on the same 9 features (6 categorical, 3 numeric):
   - **CategoricalNB:** categorical columns ordinal-encoded; numeric columns cut into 10 quantile bins with `KBinsDiscretizer`.
   - **GaussianNB:** categorical columns one-hot encoded; numeric columns left as they are.
7. **Evaluate** with accuracy, a classification report and a confusion matrix.

Preprocessing is fit inside each pipeline on the training data only, so no information from the test set leaks into training.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always predict one class) | 0.333 | n/a |
| CategoricalNB | 0.785 | 0.79 |
| **GaussianNB** | **0.829** | **0.83** |

Per-class precision / recall / F1:

| Yield level | CategoricalNB | GaussianNB |
|---|---|---|
| Low | 0.85 / 0.82 / 0.84 | 0.91 / 0.83 / 0.87 |
| Medium | 0.67 / 0.72 / 0.69 | 0.71 / 0.83 / 0.76 |
| High | 0.85 / 0.82 / 0.84 | 0.91 / 0.83 / 0.87 |

Confusion matrices (rows = true class, columns = predicted class, order Low, Medium, High):

| CategoricalNB | Low | Medium | High |
|---|---|---|---|
| **Low** | 54,682 | 11,929 | 40 |
| **Medium** | 9,594 | 47,674 | 9,383 |
| **High** | 40 | 11,917 | 54,695 |

| GaussianNB | Low | Medium | High |
|---|---|---|---|
| **Low** | 55,196 | 11,450 | 5 |
| **Medium** | 5,631 | 55,251 | 5,769 |
| **High** | 3 | 11,324 | 55,325 |

Key takeaways:
- Both models are far above the 33.3% baseline, so the features clearly carry information about yield.
- Almost all errors are between **neighbouring** levels. Low is almost never confused with High (40 or fewer rows out of about 66,000), and Medium is the hardest class because it sits between the other two.
- `GaussianNB` beats `CategoricalNB`. A likely reason is that yield changes smoothly with numeric features such as rainfall and temperature, and `GaussianNB` uses them directly instead of grouping them into 10 bins.

### Background: an earlier attempt that did not work

The first version of this project tried to predict `Crop` from the other columns. All three Naive Bayes models scored about 17%, which is the same as random guessing for six equally likely crops. The other columns simply carry no information about which crop was grown. Changing the target to yield level, and comparing with a baseline, fixed this.

## Tech Stack

Python 3 · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter / Google Colab

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/naive-bayes-crop-yield-classification.git
cd naive-bayes-crop-yield-classification

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/crop_yield.csv

# 5. Launch the notebook
jupyter notebook notebooks/Naive_bayes_ass.ipynb
```

> **Note:** The notebook was written in Google Colab and reads the CSV from a Google Drive path
> (`/content/drive/MyDrive/archive (2)/`). To run it locally, change the path to
> `../data/crop_yield.csv` and remove the `%cd` cell.

## Project Structure

```
naive-bayes-crop-yield-classification/
├── notebooks/
│   └── Naive_bayes_ass.ipynb
├── data/
│   └── README.md          # where to get crop_yield.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- **Add short markdown notes and a conclusion** in the notebook explaining why the target is yield level and which model won.
- **Compare with other models** (Logistic Regression, Random Forest) or predict yield directly with regression, to see how much the Naive Bayes independence assumption costs.
- **Tune the binning** for `CategoricalNB` (number of bins, `uniform` vs `quantile`).
- **Find out which features matter**, for example with permutation importance.
- **Tidy the imports:** `string`, `CountVectorizer`, `TfidfVectorizer`, `MultinomialNB` and `BernoulliNB` are imported but never used, and `train_test_split` is imported twice.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)
