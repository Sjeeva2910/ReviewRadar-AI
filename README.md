# 🛒 Amazon Product Review Sentiment Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sjeeva2910/Amazon-Review-Sentiment-Analysis/blob/main/Amazon_Review_Sentiment_Analysis.ipynb)

A machine-learning application that reads an Amazon product review and classifies it as **Positive** or **Negative**. Built with **Python, Pandas, NumPy and Scikit-learn** in **Google Colab** as my Week 3 internship project.

**Author:** Jeeva S
**GitHub:** [Sjeeva2910](https://github.com/Sjeeva2910)
**LinkedIn:** [sjeeva2910](https://www.linkedin.com/in/sjeeva2910/)
**Repository:** [Amazon-Review-Sentiment-Analysis](https://github.com/Sjeeva2910/Amazon-Review-Sentiment-Analysis)

---

## Project Description

Online shoppers read reviews before buying, and sellers need to know quickly what customers feel. This project turns raw review text into a prediction:

> *"This is not good at all, a complete waste of money."* → **Negative**
> *"Great sound quality and very comfortable to wear."* → **Positive**

The notebook walks through the full machine-learning workflow: loading data, exploring it, cleaning the text, converting text into numbers with **TF-IDF**, splitting into training and test sets, comparing three models, tuning the best one, evaluating it with **Accuracy and F1-score**, explaining its decisions, predicting new reviews and saving the trained model.

## Dataset

**Sentiment Labelled Sentences, Amazon part** (`amazon_cells_labelled.txt`) from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences).

- 1,000 review sentences from amazon.com: 500 positive and 500 negative
- Format: `review text <TAB> label` (`1` = positive, `0` = negative)
- Licence: CC BY 4.0
- The notebook **downloads the dataset automatically**. If the UCI server is unavailable, Colab asks you to upload the file manually.

> Citation: Kotzias, D., Denil, M., de Freitas, N., Smyth, P. (2015). *From Group to Individual Labels using Deep Features.* KDD 2015. Dataset DOI: 10.24432/C57604.

## Features

- Automatic dataset download with a manual-upload fallback
- Exploratory data analysis with charts (class balance, review length)
- Text cleaning that **keeps negation words** (`not`, `no`, `never`), which are essential for sentiment
- TF-IDF features with 1-word and 2-word combinations (n-grams)
- Leak-free workflow using Scikit-learn **Pipelines** and a stratified 80/20 split
- Comparison of **Logistic Regression, Naive Bayes and Linear SVM** with 5-fold cross-validation
- Hyperparameter tuning with `GridSearchCV`
- Evaluation with **Accuracy, Precision, Recall, F1-score**, classification report and confusion matrix
- Error analysis (which reviews were misclassified) and model explanation (most influential words)
- `predict_sentiment()` function for new reviews, plus an interactive input cell
- Trained model saved with `joblib`

## Technologies Used

- Python 3
- Pandas and NumPy (data handling)
- Scikit-learn (TF-IDF, models, cross-validation, metrics)
- Matplotlib (visualizations)
- Google Colab / Jupyter Notebook

## Project Structure

```
Amazon-Review-Sentiment-Analysis/
├── Amazon_Review_Sentiment_Analysis.ipynb   # Main notebook
├── charts/                                  # Chart images created by the notebook
│   ├── 01_class_distribution.png
│   ├── 02_review_length.png
│   ├── 03_model_comparison.png
│   ├── 04_confusion_matrix.png
│   └── 05_top_words.png
├── model_metrics.csv                        # Final test-set metrics
├── sentiment_model.joblib                   # Saved trained model
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### Option 1: Google Colab (recommended, no installation)

1. Click the **Open in Colab** badge at the top of this README.
2. Choose **Runtime → Run all**.
3. The dataset downloads automatically. If it fails, click **Choose Files** when asked and upload `amazon_cells_labelled.txt`.

### Option 2: On your computer

```bash
git clone https://github.com/Sjeeva2910/Amazon-Review-Sentiment-Analysis.git
cd Amazon-Review-Sentiment-Analysis
pip install -r requirements.txt
jupyter notebook Amazon_Review_Sentiment_Analysis.ipynb
```

## Environment

The notebook was executed in Google Colab with Python, **Pandas 2.2.3, NumPy 2.4.6 and scikit-learn 1.6.1**. A fixed `random_state=42` is used everywhere, so the split and the results are reproducible.

## Methodology

| Stage | What was done | Why |
|---|---|---|
| 1. Load | Read the tab-separated file with Pandas | Get review text and labels |
| 2. Explore | Checked missing values, duplicates, class balance and review length | Understand the data before modelling |
| 3. Clean | Lowercase, removed HTML/links/punctuation/numbers, expanded `n't` to `not`, removed duplicates | Reduce noise; keep negations because *"not good"* means the opposite of *"good"* |
| 4. Features | TF-IDF with unigrams and bigrams | Convert text to numbers and give rare, informative words more weight |
| 5. Split | 80% train / 20% test, stratified, `random_state=42` | Test on reviews the model has never seen |
| 6. Compare | Logistic Regression vs Naive Bayes vs Linear SVM, 5-fold CV on training data | Choose the model fairly without touching the test set |
| 7. Tune | `GridSearchCV` over n-gram range, `min_df` and the model's main parameter | Get the best settings for the chosen model |
| 8. Evaluate | Accuracy, Precision, Recall, F1-score, confusion matrix on the test set | Measure real-world performance |
| 9. Explain | Most influential positive and negative words, misclassified reviews | Understand what the model learned and where it fails |
| 10. Predict and save | `predict_sentiment()` and `joblib` | Reuse the model without retraining |

**Metrics:** *Accuracy* is the share of correctly classified reviews. *F1-score* balances Precision (how many predicted positives are correct) and Recall (how many real positives were found).

## Results

The final model is a tuned **Linear SVM**. It was evaluated once, on a held-out test set of **197 unseen reviews**. (The dataset had 1,000 reviews; 18 empty or duplicate rows were removed during cleaning, leaving 982, split 785 for training and 197 for testing with `random_state=42`.)

| Metric | Score |
|---|---|
| Model | Linear SVM (tuned) |
| Accuracy | **81.22%** |
| Precision (Positive) | 79.61% |
| Recall (Positive) | 83.67% |
| F1-score (Positive) | **81.59%** |
| Macro F1-score | 81.21% |
| Baseline accuracy (always predict the majority class) | 50.25% |

Best settings found by `GridSearchCV`: `{'clf__C': 5, 'tfidf__min_df': 1, 'tfidf__ngram_range': (1, 2)}`

### Model comparison (5-fold cross-validation on the training set)

| Model | CV Accuracy | CV F1-score |
|---|---|---|
| **Linear SVM** | 82.29% | 82.27% |
| Naive Bayes | 80.51% | 81.02% |
| Logistic Regression | 79.62% | 79.54% |

Linear SVM had the best cross-validation F1-score, so it was selected and then tuned.

### What the results show

- The model is about **31 percentage points better than the 50.25% baseline**.
- **Confusion matrix:** 78 negative and 82 positive reviews were classified correctly; 21 negative reviews were wrongly called positive and 16 positive reviews were wrongly called negative. In total **37 of 197** reviews were misclassified.
- Recall (83.67%) is higher than precision (79.61%), so the model finds most positive reviews but also labels some negative reviews as positive.
- The words that push the prediction most towards **Positive** include *great, good, works, best, excellent, easy, nice*; towards **Negative** they include *not, poor, bad, not good, worst, disappointed, horrible*.

## Visualizations

### Class distribution
![Class distribution](charts/01_class_distribution.png)

### Review length
![Review length](charts/02_review_length.png)

### Model comparison
![Model comparison](charts/03_model_comparison.png)

### Confusion matrix
![Confusion matrix](charts/04_confusion_matrix.png)

### Most influential words
![Top words](charts/05_top_words.png)

## Predicting New Reviews

Inside the notebook, `predict_sentiment()` cleans a review in the same way as the training data, runs it through the saved pipeline and returns the predicted sentiment:

```python
predict_sentiment("Fast delivery and the charger works perfectly.")
# returns ("Positive", None)
```

A Linear SVM does not output probabilities, so the confidence value is `None` (shown as `n/a` in the notebook's prediction table). The function shows a confidence percentage automatically if you switch to a model that supports `predict_proba`, such as Logistic Regression.

In the executed notebook, all 8 sample reviews (4 positive and 4 negative) were classified as expected, and the interactive cell correctly returned *Positive* for a typed-in positive review.

### Using the saved model

`sentiment_model.joblib` is the complete trained pipeline (TF-IDF + Linear SVM). It was trained in Colab with **scikit-learn 1.6.1**; loading it with a different scikit-learn version may show an `InconsistentVersionWarning`. Review text must be cleaned with the notebook's `clean_text()` function before prediction.

```python
import joblib
model = joblib.load("sentiment_model.joblib")
model.predict(["this is not good at all a complete waste of money"])   # array([0]) = Negative
```

## Limitations

- Small dataset (about 1,000 sentences) and a small test set (197 reviews, where one review is about 0.5 percentage points), so scores can change with a different random split.
- Only clearly positive or negative sentences, with no neutral or mixed reviews.
- TF-IDF cannot understand sarcasm or long-range context.
- English only.

## Future Enhancements

- Train on a larger Amazon review dataset (for example Amazon Polarity or Fine Food Reviews)
- Add a **Neutral** class using star ratings
- Try word embeddings or a transformer model (BERT)
- Deploy the model as a web app (Streamlit or Flask)
- Add a small test suite for the cleaning function

## Author

**Jeeva S**
GitHub: [github.com/Sjeeva2910](https://github.com/Sjeeva2910)
LinkedIn: [linkedin.com/in/sjeeva2910](https://www.linkedin.com/in/sjeeva2910/)
