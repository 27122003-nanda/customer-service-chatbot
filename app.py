import streamlit as st
import numpy as np
import json
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

# 🔹 Download NLTK data (required for Streamlit Cloud)
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# 🔹 Load trained model and data
model = load_model("chatbot_model.h5")
words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))

with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)


# -----------------------------------------
# CLEANING & BAG OF WORDS
# -----------------------------------------
def clean_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words


def create_bow(sentence):
    sentence_words = clean_sentence(sentence)
    bag = [0] * len(words)

    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array(bag)


# -----------------------------------------
# PREDICTION
# -----------------------------------------
def predict_class(sentence):
    bow = create_bow(sentence)
    res = model.predict(np.array([bow]))[0]
    confidence = max(res)
    index = np.argmax(res)
    return classes[index], confidence


def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return np.random.choice(intent["responses"])
    return "Sorry, I couldn't understand that."


# -----------------------------------------
# STREAMLIT UI
# -----------------------------------------
st.title("🤖 Customer Service Chatbot")
st.write("Ask me anything related to orders, delivery, refunds, payments, etc.")

# Store conversation
if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.text_input("Type your message:")

if user_input:
    # Display user message
    st.session_state.messages.append(("You", user_input))

    tag, confidence = predict_class(user_input)

    if confidence < 0.50:
        bot_reply = "Sorry, I didn't understand that. Can you rephrase? 😊"
    else:
        bot_reply = get_response(tag)

    # Store bot message
    st.session_state.messages.append(("Chatbot", bot_reply))

# Display conversation
for sender, msg in st.session_state.messages:
    if sender == "You":
        st.markdown(f"🙂 *You:* {msg}")
    else:
        st.markdown(f"🤖 *Chatbot:* {msg}")
