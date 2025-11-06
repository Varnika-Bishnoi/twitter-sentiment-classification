from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import streamlit as st
model_path = r"C:\PROJECTS\twitter_sentiment_app\models\distilbert_small_trained"

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)


# Streamlit interface
st.title("Twitter Sentiment Classifier")

tweet = st.text_area("Enter a tweet:")

if st.button("Predict"):
    if not tweet.strip():
        st.write("Please enter some text.")
    else:
        inputs = tokenizer(tweet, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred = torch.argmax(probs, dim=1).item()

        if pred == 0:
            label = "Negative"
        elif pred == 1:
            label = "Positive"
        else:
            label = "Neutral"

        st.write(f"Predicted Sentiment: **{label}**")
