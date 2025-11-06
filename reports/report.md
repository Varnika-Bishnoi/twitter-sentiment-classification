# Twitter Sentiment Classification

## 1. Overview
The goal is to build a sentiment classification system that analyzes tweets and classifies them as Positive or Negative(1 or 0).


## 2. Dataset
- Sentiment140 Dataset  
- 1.6 million tweets  
- Columns:
  - 'target': sentiment label (0 = Negative, 1 = Positive)  
  - 'clean_text': preprocessed tweet text  

### Data Preprocessing
- Removed URLs, mentions, hashtags, and special characters  
- Converted text to lowercase  
- Removed stopwords  
- Tokenized for deep learning and transformer models  

---

## 3. Models Implemented

### a) Logistic Regression (Baseline ML)
- Vectorized text using **TF-IDF**
- Trained Logistic Regression and optimized with **Grid Search**
- Accuracy: 0.64  
- F1 Score: 0.63

Class-wise performance:

Class	     Precision	Recall	F1-score	Support
Negative (0)	0.79	0.75	0.77	159,664
Positive (1)	0.76	0.80	0.78	159,597






### b) LSTM Model
- Used tokenized and padded tweet sequences
- Embedding layer + BiLSTM + Dense output
- Accuracy: 0.70  
- F1 Score: 0.69

### c) DistilBERT (Transformer)
- Fine-tuned `distilbert-base-uncased` on 1,000 samples
- Lightweight version due to compute limits
- Accuracy: 0.68  
- F1 Score: 0.68


## 4. Model Comparison

| Model Type   |Accuracy|Precision|Recall|F1 Score|
|------------- |--------|---------|------|--------|
| Logistic Reg | 0.77   | 0.77    | 0.77 | 0.77   |
| LSTM         | 0.65   | 0.69    | 0.70 | 0.69   |
| DistilBERT   | 0.68   | 0.68    | 0.68 | 0.68   |


## 6. Deployment
**Streamlit web app** used tweet sentiment prediction using the DistilBERT model.

App file: `app.py`


## 7. Results & Insights
- Deep learning and Transformer models outperform classical ML.  
- LSTM provides balanced trade-off between accuracy and computational cost.  
- DistilBERT offers strong contextual understanding even on smaller datasets.


## 10. Conclusion
This project demonstrates an end-to-end sentiment analysis workflow — from preprocessing and model comparison to deployment — using Logistic Regression, LSTM, and Transformer architectures.

