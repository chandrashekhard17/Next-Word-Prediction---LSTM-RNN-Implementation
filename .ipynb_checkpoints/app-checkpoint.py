import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import time

# -------------------------------
# Must be the first Streamlit command
# -------------------------------
st.set_page_config(
    page_title="Next Word Prediction App",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------
# Load the Model and Tokenizer
# -----------------------------------------------
@st.cache_resource
def load_resources():
    model = load_model('next_word_lstm.h5')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_resources()

# -----------------------------------------------
# Prediction Function
# -----------------------------------------------
def predict_next_words(model, tokenizer, text, max_sequence_len, top_n=3):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    predicted = model.predict(token_list, verbose=0)[0]
    
    # Get top N predictions
    top_indices = np.argsort(predicted)[-top_n:][::-1]
    predictions = [(word, predicted[index]) for word, index in tokenizer.word_index.items() if index in top_indices]
    predictions = sorted(predictions, key=lambda x: x[1], reverse=True)
    return predictions

# -----------------------------------------------
# Streamlit App Layout
# -----------------------------------------------
st.title("🧠 Next Word Prediction using LSTM + Early Stopping")
st.write("Enter a short phrase below, and the model will predict the most likely **next words** based on Shakespeare’s *Hamlet* text.")

st.markdown("---")

# User input section
col1, col2 = st.columns([3, 1])
with col1:
    input_text = st.text_input("📝 Enter a sequence of words:", "To be or not to")
with col2:
    st.write("")  # spacing
    st.write("")
    clear = st.button("🔁 Clear")

if clear:
    input_text = ""

# Prediction button
if st.button("🔮 Predict Next Word"):
    if input_text.strip() == "":
        st.warning("⚠️ Please enter some text before predicting.")
    else:
        max_sequence_len = model.input_shape[1] + 1
        with st.spinner("Thinking... 🤔"):
            time.sleep(1.5)  # Simulate loading time
            predictions = predict_next_words(model, tokenizer, input_text, max_sequence_len, top_n=5)

        if predictions:
            st.success("✨ Prediction Complete!")
            st.subheader("Top Suggested Next Words:")
            for word, prob in predictions:
                st.markdown(f"👉 **{word.capitalize()}** — Probability: `{prob:.4f}`")

            best_word = predictions[0][0]
            completed_sentence = input_text + " " + best_word
            st.markdown("---")
            st.subheader("💬 Completed Sentence:")
            st.markdown(f"✅ *{completed_sentence.capitalize()}*")
        else:
            st.error("😔 Sorry, no prediction could be made. Try a different phrase!")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>Developed by <b>Chandrashekhar D</b> 🚀 | Powered by LSTM & Streamlit</p>",
    unsafe_allow_html=True,
)
