import streamlit as st
import joblib

vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

st.title("FAKE NEWS DETECTOR")
st.write("ENTER A NEWS ARTICLE BELOW TO CHECK WHETHER IT IS FAKE OR REAL.")

news_input = st.text_area("News Article:","")

if st.button("Check News"):
    if news_input.strip():
        transform_input = vectorizer.transform([news_input])
        prediction = model.predict(transform_input)

        if prediction[0]==1:
            st.success("The News is REAL!")
        else:
            st.error("The News is FAKE!")
    else:
        st.warning("PLEASE ENTER SOME TEXT TO ANALYZE.")