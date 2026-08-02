import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖")

st.title("🤖 CodeAlpha FAQ Chatbot")

st.write("Ask any question related to the CodeAlpha Internship.")

faq = pd.read_csv("faq.csv")

questions = faq["Question"]
answers = faq["Answer"]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

user_question = st.text_input("Enter your question")

if st.button("Get Answer"):

    if user_question.strip() == "":
        st.warning("Please enter a question.")

    else:

        user_vector = vectorizer.transform([user_question])

        similarity = cosine_similarity(user_vector, question_vectors)

        index = similarity.argmax()

        if similarity[0][index] > 0.2:
            st.success("Answer:")
            st.write(answers[index])
        else:
            st.error("Sorry! I couldn't find a matching answer.")
            