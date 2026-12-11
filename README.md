# PlayTennis_using_ML

Predicting whether tennis will be played based on weather conditions, using a **Categorical Naive Bayes** classifier built with scikit-learn.

---

## Project Overview

This project trains a probabilistic classifier on the classic *PlayTennis* problem: given the weather outlook, temperature, humidity and wind, should a game of tennis be played? Because every input feature is categorical, the model uses `CategoricalNB`, the Naive Bayes variant designed specifically for discrete, non-numeric features.

The notebook covers the full workflow: data loading, exploration, missing-value handling, encoding, train/test splitting, model training, evaluation, and a reusable prediction function.

---

## Repository Structure

```
PlayTennis_using_ML/
├── PlayTennis_using_Naive_Bayes.ipynb   # Notebook with full implementation
├── playtennis.csv                       # Dataset
└── README.md                            # Project documentation
```

---

## Dataset

**File:** `playtennis.csv`
**Size:** 200 rows × 5 columns

| Column        | Type        | Values                    | Role    |
|---------------|-------------|---------------------------|---------|
| `Outlook`     | Categorical | Sunny, Overcast, Rain     | Feature |
| `Temperature` | Categorical | Hot, Mild, Cool           | Feature |
| `Humidity`    | Categorical | High, Normal              | Feature |
| `Wind`        | Categorical | Weak, Strong              | Feature |
| `PlayTennis`  | Categorical | Yes, No                   | Target  |

### Value Distribution

| Feature       | Counts                                   |
|---------------|------------------------------------------|
| Outlook       | Rain: 74, Sunny: 68, Overcast: 58        |
| Temperature   | Mild: 73, Cool: 66, Hot: 61              |
| Humidity      | Normal: 99, High: 92 (9 missing)         |
| Wind          | Weak: 111, Strong: 79 (10 missing)       |
| PlayTennis    | Yes: 120, No: 80                         |

The target is moderately imbalanced (60% Yes / 40% No).

### Missing Values

| Column      | Missing |
|-------------|---------|
| Humidity    | 9       |
| Wind        | 10      |
| Others      | 0       |

---

## Model Implementation

### 1. Data Loading and Exploration
The dataset is loaded with pandas, then inspected using `head()`, `shape`, `value_counts()`, `isnull().sum()` and `describe(include='O')` to understand category frequencies and missing data.

### 2. Handling Missing Values
Missing values are filled with the **mode** (most frequent value) of each column:

```python
data.loc[data['Humidity'].isnull(), 'Humidity'] = 'Normal'
data.loc[data['Wind'].isnull(), 'Wind'] = 'Weak'
```

### 3. Target Encoding
The `PlayTennis` label is mapped to a binary `Target` column:

```python
data['Target'] = data['PlayTennis'].map({'Yes': 1, 'No': 0})
```

### 4. Feature Encoding
Each feature is converted to integer codes with its own `LabelEncoder`. The encoders are stored in a dictionary so new inputs can be transformed the same way at prediction time.

| Feature     | Encoding                          |
|-------------|-----------------------------------|
| Humidity    | High → 0, Normal → 1              |
| Outlook     | Overcast → 0, Rain → 1, Sunny → 2 |
| Temperature | Cool → 0, Hot → 1, Mild → 2       |
| Wind        | Strong → 0, Weak → 1              |

### 5. Train/Test Split
The data is split 80/20 (160 training rows, 40 test rows):

```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X_df, Y, test_size=0.2, random_state=10)
```

### 6. Model Training
```python
from sklearn.naive_bayes import CategoricalNB

nb = CategoricalNB()
nb.fit(X_train, Y_train)
```

**Why Categorical Naive Bayes?** Naive Bayes applies Bayes' theorem under the assumption that features are conditionally independent given the class:

```
P(Play | Outlook, Temp, Humidity, Wind) ∝ P(Play) × P(Outlook | Play) × P(Temp | Play) × P(Humidity | Play) × P(Wind | Play)
```

`CategoricalNB` estimates each conditional probability directly from category frequencies (with Laplace smoothing), which suits this dataset where every feature is a discrete category. Variants such as `GaussianNB` (continuous data) or `MultinomialNB` (count data) would misinterpret the label-encoded integers.

---

## Results

| Metric            | Value  |
|-------------------|--------|
| Training accuracy | 83.75% |
| Test accuracy     | 85.00% |

### Classification Report (Test Set)

| Class    | Precision | Recall | F1-score | Support |
|----------|-----------|--------|----------|---------|
| No (0)   | 0.69      | 0.82   | 0.75     | 11      |
| Yes (1)  | 0.93      | 0.86   | 0.89     | 29      |
| **Weighted avg** | **0.86** | **0.85** | **0.85** | **40** |

### Confusion Matrix

|              | Predicted No | Predicted Yes |
|--------------|--------------|---------------|
| **Actual No**  | 9            | 2             |
| **Actual Yes** | 4            | 25            |

Training and test accuracy are close, indicating the model generalises well without overfitting. The model is stronger at identifying "Yes" days; "No" has lower precision, partly because fewer "No" samples are available.

---

## Making Predictions

The notebook includes a helper function that takes raw weather values, encodes them with the saved encoders, and returns the prediction along with its probability:

```python
def predict_play(outlook, temperature, humidity, wind):
    sample = pd.DataFrame([{'Humidity': humidity, 'Outlook': outlook,
                            'Temperature': temperature, 'Wind': wind}])
    for col in features:
        sample[col] = encoders[col].transform(sample[col])
    sample = sample[features]

    pred = nb.predict(sample)[0]
    prob = nb.predict_proba(sample)[0][pred]
    return ('Yes' if pred == 1 else 'No'), round(prob, 3)
```

**Example usage:**

```python
predict_play('Sunny', 'Hot', 'High', 'Strong')      # ('No', 0.812)
predict_play('Overcast', 'Cool', 'Normal', 'Weak')  # ('Yes', 0.959)
```

---

## How to Run

1. Open `PlayTennis_using_Naive_Bayes.ipynb` in **Google Colab** or Jupyter Notebook.
2. Upload `playtennis.csv` (the notebook reads it from `/content/playtennis.csv`; update the path if running locally).
3. Run all cells in order.

### Requirements

```
python >= 3.8
pandas
scikit-learn
matplotlib
```

Install with:

```bash
pip install pandas scikit-learn matplotlib
```

---

## Future Improvements

- Use stratified splitting (`stratify=Y`) to preserve the Yes/No ratio in both sets
- Apply k-fold cross-validation for a more reliable accuracy estimate
- Compare with other classifiers such as Decision Tree, Logistic Regression and Random Forest
- Save the trained model and encoders with `joblib` for reuse outside the notebook
- Visualise the confusion matrix and feature-wise class probabilities

---

## Author

**Ayush**
