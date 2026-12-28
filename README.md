# Sentiment Analysis of Customer Reviews Using Machine Learning

**Task 3 — Beginner Level | Natural Language Processing | Binary Classification**

This project uses NLTK's public Movie Reviews corpus to train a reproducible
baseline model that classifies review text as **Positive** or **Negative**.
It demonstrates a complete beginner workflow: data inspection, text cleaning,
exploratory charts, TF-IDF features, Logistic Regression, real test-set
evaluation, and a small interactive Streamlit predictor.

> **Scope note:** Movie reviews are used as a public, labeled proxy dataset.
> Their language and class balance may not represent reviews for any particular
> company. Treat the results as an educational baseline, not a production
> service or a measurement of general customer satisfaction.

## Objectives

- Load labeled positive/negative review data automatically from NLTK.
- Inspect missing values, duplicates, dimensions, and sentiment counts.
- Clean, tokenize, remove stopwords, and stem text consistently.
- Explore sentiment counts, term frequency, word-cloud-style plots, and review length.
- Train TF-IDF + Logistic Regression with an 80:20 stratified split (`random_state=42`).
- Calculate actual test accuracy, precision, recall, F1-score, classification report, and confusion matrix.
- Predict a custom review through Python or the optional Streamlit UI.

## Technologies

| Area | Tools |
|---|---|
| Language/data | Python, Pandas, NumPy |
| NLP | NLTK, TF-IDF |
| Modeling/evaluation | Scikit-learn, Logistic Regression |
| Visualization | Matplotlib, Seaborn |
| Notebook/application | Jupyter Notebook, Streamlit |
| Version control | Git and GitHub |

## Dataset and attribution

The [NLTK Movie Reviews corpus](https://www.nltk.org/nltk_data/) contains 2,000
movie reviews (1,000 positive and 1,000 negative), originally collected by
Bo Pang and Lillian Lee. NLTK downloads the data the first time the notebook or
training script runs. No raw review dataset is included in this repository.

The NLTK data package metadata lists the corpus as **Creative Commons
Attribution 4.0 International (CC BY 4.0)**. Attribute the original authors,
Bo Pang and Lillian Lee, and the NLTK data repository when reusing the dataset.
More details and loading instructions are in [`data/README.md`](data/README.md).

## Project structure

```text
sentiment-analysis-project/
├── data/
│   └── README.md
├── notebooks/
│   └── Sentiment_Analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── predict_sentiment.py
├── app/
│   └── app.py
├── outputs/
│   ├── sentiment_distribution.png
│   ├── positive_wordcloud.png
│   ├── negative_wordcloud.png
│   ├── most_frequent_words.png
│   ├── review_length_distribution.png
│   ├── confusion_matrix.png
│   ├── model_performance.png
│   └── metrics.json
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

`models/` and downloaded NLTK data are generated locally and excluded from Git.
The app and predictor automatically train and save the artifacts the first time
they are needed.

## Installation (VS Code on Windows)

Open the project folder in VS Code, then open **Terminal → New Terminal**. In
PowerShell, create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow it for the current
terminal (`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`) or call
the environment's Python directly:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

In VS Code, choose `.venv` as the Python interpreter. NLTK downloads the corpus
and stopwords on the first run, so an internet connection is needed initially.

## Run the project

### Jupyter notebook

```powershell
jupyter notebook
```

Open `notebooks/Sentiment_Analysis.ipynb` and run all cells from top to bottom.
The notebook generates charts in `outputs/` and displays the actual metrics.

### Train from the command line

From the project root:

```powershell
python src/train_model.py
```

This downloads/loads data, trains the model, prints the computed test metrics,
and creates `models/` plus the charts and `outputs/metrics.json`.

### Predict one custom review in the terminal

```powershell
python src/predict_sentiment.py "The story was engaging and the acting was excellent."
```

The predictor uses the same `clean_review` function as training. It creates
the local model artifacts automatically if they do not yet exist.

### Streamlit application

```powershell
streamlit run app/app.py
```

Enter a review in the browser page and select **Analyze sentiment**. The first
prediction may take longer because it downloads the NLTK data and trains the
baseline model. Predictions are estimates and may be incorrect.

## Data preparation methodology

1. Load both labeled categories from the NLTK corpus into a DataFrame.
2. Inspect the first rows, shape, types, missing values, duplicate pairs, and label counts.
3. Keep valid non-empty reviews and remove exact duplicate review/label pairs.
4. Decode HTML entities, lowercase text, remove HTML tags and non-letter punctuation.
5. Tokenize with NLTK's `RegexpTokenizer`, remove NLTK English stopwords (while keeping `not`, `no`, and `nor` because negation changes polarity), and apply Porter stemming.
6. Preserve both the original and cleaned review text so outputs remain interpretable.

No manually created dataset records or model scores are used.

## Machine learning and metrics

The cleaned text is split into **80% training / 20% testing** using stratification
and `random_state=42`. `TfidfVectorizer` (unigrams and bigrams, up to 10,000
features) is fitted **only on training reviews**; the fitted vectorizer then
transforms the held-out test reviews. Logistic Regression is trained on the
training features.

The project calculates the following from the actual held-out predictions:

- **Accuracy:** share of all test reviews predicted correctly.
- **Precision (Positive):** share of predicted-positive reviews that are actually positive.
- **Recall (Positive):** share of actual positive reviews that the model detects.
- **F1-score (Positive):** harmonic balance of positive precision and recall.
- **Classification report and confusion matrix:** per-label scores and actual/predicted counts.

No performance values are hard-coded. Use the notebook or training command to
see the metrics produced in your environment.

## Visualizations

Run the notebook or training script to generate these figures from the dataset
and model results:

| Chart | Preview |
|---|---|
| Sentiment distribution | ![Sentiment distribution](outputs/sentiment_distribution.png) |
| Positive review terms | ![Positive word cloud](outputs/positive_wordcloud.png) |
| Negative review terms | ![Negative word cloud](outputs/negative_wordcloud.png) |
| Frequent cleaned terms | ![Frequent words](outputs/most_frequent_words.png) |
| Review lengths | ![Review lengths](outputs/review_length_distribution.png) |
| Confusion matrix | ![Confusion matrix](outputs/confusion_matrix.png) |
| Test metrics | ![Model performance](outputs/model_performance.png) |

The word-cloud-style figures are rendered with Matplotlib using term frequency
and a fixed ordering, avoiding extra native build dependencies.

## Business insights and responsible use

Notebook-generated insights summarize actual class counts, frequent cleaned
terms in each class, average review lengths, and model metrics. As a starting
point, a business could use validated sentiment trends to identify recurring
complaints, track changes after service improvements, and prioritize feedback
for human review. The corpus is balanced and about movies, so its label share
does not estimate the sentiment of a real customer base.

Automated classification can miss sarcasm, context, mixed sentiment, and
domain-specific phrases. It can also drift as language or products change.
Validate on representative, consented, labeled business data; review errors;
and keep people involved in consequential decisions.

## Grading criteria mapping

| Criterion | Evidence in this repository |
|---|---|
| Data preparation (4) | Raw-data checks, duplicate handling, HTML/text cleaning, NLTK tokenization, stopwords, stemming, before/after example |
| Analysis/model quality (5) | EDA, leakage-safe TF-IDF, reproducible Logistic Regression split, test predictions and computed metrics |
| Visualization (3) | Sentiment chart, positive/negative term clouds, frequent words, review length, confusion matrix, metric chart |
| Insights/documentation (3) | Dataset attribution, workflow instructions, computed insights, limitations, business context, GitHub setup |

## Conclusion and future enhancements

This repository provides a fully reproducible classroom baseline, shared
preprocessing for notebook and application, and clear test-set evaluation.
Potential next steps include validating on a domain-specific labeled dataset,
comparing Multinomial Naive Bayes, tuning thresholds, analyzing error examples,
tracking sentiment over time, and adding model/data drift monitoring.

## Publish to a public GitHub repository

1. On GitHub, choose **New repository**, give it a name such as
   `sentiment-analysis-project`, set visibility to **Public**, and create it
   **without** initializing it with a README, license, or `.gitignore` (these
   files already exist here).
2. In the VS Code terminal opened at this project folder, run:

```powershell
git init
git add .
git commit -m "Completed Task 3 Sentiment Analysis Project"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the HTTPS URL shown by GitHub, for
example `https://github.com/YOUR_USERNAME/sentiment-analysis-project.git`.
GitHub will use its normal browser/device sign-in flow if authentication is
needed. **Never put a password or access token in the repository or command.**
#   S e n t i m e n t - A n a l y s i s  
 