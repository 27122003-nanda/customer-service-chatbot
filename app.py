import streamlit as st
import json
import random
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from nltk.stem import WordNetLemmatizer

# -----------------------------
# LOAD MODEL + DATA
# -----------------------------

lemmatizer = WordNetLemmatizer()

# Load your trained model
model = load_model("chatbot_model.h5")

# Load pickle files
words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))

# Load intents
with open("intents.json", "r", encoding="utf-8") as file:
    intents = json.load(file)


# -----------------------------
# FUNCTIONS
# -----------------------------

def clean_sentence(sentence):
    sentence_words = sentence.split()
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


def predict_class(sentence):
    bow = create_bow(sentence)
    res = model.predict(np.array([bow]))[0]
    confidence = max(res)
    index = np.argmax(res)
    return classes[index], confidence


def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I didn’t understand that."


# -----------------------------
# STREAMLIT UI
# -----------------------------

st.set_page_config(page_title="Customer Service Chatbot")

st.title("🤖 Customer Service Chatbot")
st.write("Ask me anything related to orders, delivery, refunds, payments, etc.")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("Type your message:")

if user_input:
    tag, confidence = predict_class(user_input)

    if confidence < 0.50:
        bot_reply = "Sorry, I didn't understand that. Can you rephrase? 😊"
    else:
        bot_reply = get_response(tag)

    # save chat
    st.session_state.history.append(("You", user_input))
    st.session_state.history.append(("Chatbot", bot_reply))

# display chat history
for sender, msg in st.session_state.history:
    if sender == "You":
        st.markdown(f"🧑 *You:* {msg}")
    else:
        st.markdown(f"🤖 *Chatbot:* {msg}")