import streamlit as st
import pandas as pd
from pycaret.classification import load_model, predict_model

model = load_model('hotel_sentiment_best_model')

st.title('🏨 Hotel Reviews Sentiment Analyzer')

title = st.text_input('Title')
text = st.text_area('Review Text')

if st.button('Predict'):
    merged = ((title or '') + ' ' + (text or '')).strip()
    inp = pd.DataFrame({'text_full':[merged]})
    preds = predict_model(model, data=inp)
    label = preds['Label'].iloc[0]
    score = preds['Score'].iloc[0] if 'Score' in preds.columns else None
    st.write(f'Prediction: {label}')
    if score is not None:
        st.write(f'Confidence: {score:.3f}')