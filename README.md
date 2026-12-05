# Multiclass Intent Classification (NLP Project)

A multiclass text classification system that predicts the intent of a user sentence, deployed as a Streamlit web app.

**Live App:** <will be added after deployment>
**Dataset:** SNIPS Intent Classification (7 classes) - <https://github.com/snipsco/nlu-benchmark/tree/master/2017-06-custom-intent-engines?utm_source=chatgpt.com>

## Intent Classes
AddToPlaylist, BookRestaurant, GetWeather, PlayMusic, RateBook, SearchCreativeWork, SearchScreeningEvent

## Workflow
1. Dataset exploration, missing value and duplicate handling
2. Text cleaning (lowercase, accent normalization, punctuation removal)
3. TF-IDF vectorization (unigrams + bigrams)
4. Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM
5. Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrix
6. Best model (Linear SVM, 98.23% accuracy) saved with joblib
7. Streamlit app for live predictions with confidence scores

## Results
| Model | Accuracy | F1-Score |
|---|---|---|
| Linear SVM | 0.9823 | 0.9823 |
| Multinomial Naive Bayes | 0.9779 | 0.9779 |
| Logistic Regression | 0.9779 | 0.9779 |

## Project Structure
- `app.py` - Streamlit app
- `best_model.pkl`, `tfidf_vectorizer.pkl` - trained model and vectorizer
- `NLP_Project.ipynb` - complete code
- `data/` - dataset
- `results/` - confusion matrices and model comparison
- `requirements.txt` - required libraries

## Run Locally
```
pip install -r requirements.txt
streamlit run app.py
```

Name: Alyna Ayaz 
Roll number: FA24-BBD-011
Section: A 
