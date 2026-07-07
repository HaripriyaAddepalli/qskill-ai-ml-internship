# QSkill Internship — AI & ML Domain

**Duration:** 6th July 2026 – 6th August 2026
**Track:** Artificial Intelligence & Machine Learning

This repository contains my submission for the QSkill AI & ML Internship. As per the internship guidelines, 2 of the 3 given tasks have been completed.

## Tasks Completed

| # | Task | Type | Folder |
|---|------|------|--------|
| 1 | Iris Flower Classification | Multi-class classification | [`iris-classification/`](./iris-classification) |
| 2 | Spam Mail Detector | Text classification / NLP | [`spam-detector/`](./spam-detector) |

## Tech Stack

- Python 3
- scikit-learn
- pandas / numpy
- matplotlib / seaborn

## How to Run

Each task folder is self-contained. From within a task folder:

```bash
pip install -r requirements.txt
python <script_name>.py
```

Outputs (plots, confusion matrices) are saved to each task's `outputs/` folder.

## Results Summary

**Iris Classification** — Logistic Regression, KNN, and Decision Tree all achieve ~93% accuracy on the held-out test set.

**Spam Detector** — Naive Bayes achieves ~97.4% accuracy and 99% precision on spam detection using TF-IDF features on the SMS Spam Collection dataset.

See each task's own README for full details, methodology, and results.

## Author

Hari Priya Addepalli
B.Tech CSE (AI & ML), ANITS
[GitHub](https://github.com/HaripriyaAddepalli)
