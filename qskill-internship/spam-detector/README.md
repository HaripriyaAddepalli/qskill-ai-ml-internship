# Task 2: Spam Mail Detector

## Objective
Build a classifier that distinguishes spam from ham (legitimate) SMS/email messages using textual data.

## Dataset
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI) — 5,572 labeled SMS messages (4,825 ham, 747 spam). The script auto-downloads the dataset on first run and caches it to `data/spam.csv`.

## Approach
1. **Preprocessing** — lowercasing, punctuation/number stripping, stopword removal, tokenization.
2. **Feature extraction** — TF-IDF vectorization (top 3,000 features).
3. **Modeling** — trained and compared:
   - Multinomial Naive Bayes
   - Logistic Regression
4. **Evaluation** — accuracy, precision, F1 score, classification report, and confusion matrix per model.

## Results

| Model | Accuracy | Precision | F1 Score |
|---|---|---|---|
| Naive Bayes | 97.4% | 99.2% | 89.3% |
| Logistic Regression | 97.2% | 100.0% | 88.4% |

Both models achieve high precision on spam detection, meaning very few legitimate messages get misclassified as spam. Naive Bayes edges out slightly on recall/F1 — a common pattern for this dataset given the class imbalance (spam is only ~13% of messages).

## How to Run

```bash
pip install -r requirements.txt
python spam_detector.py
```

Generated plots are saved to `outputs/`:
- `class_distribution.png` — spam vs. ham counts
- `message_length_dist.png` — message length distribution by class
- `confusion_matrix_*.png` — one per model

## Skills Demonstrated
Text preprocessing, TF-IDF feature extraction, basic NLP, classification, handling class imbalance.
