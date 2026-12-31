
import streamlit as st
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #101827;
}
h1 {
    color: #E2E8F0;
}
.subtitle {
    color: #94A3B8;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# FAQ database
faqs = {
    "What are the college timings?": "College timings are from 9 AM to 4 PM.",
    "Where is the library?": "The library is located on the first floor.",
    "When do exams start?": "Please check the official examination timetable.",
    "How long can I keep a borrowed book?": "Please check with the librarian for the book return period.",
    "When should I return my library book?": "Please check the due date provided by the library.",
    "How can I contact the college?": "You can contact the college office during working hours.",
    "How do I pay my fees?": "You can get fee payment details from the accounts section.",
    "Where is the principal office?": "The principal's office is in the administrative block.",
    "Is there a canteen in college?": "Yes, the college has a canteen.",
    "How do I get my ID card?": "Contact the college office for ID card-related queries.",
    "Where can I find the timetable?": "Check the college notice board or official website.",
    "How do I apply for leave?": "Contact your department office for leave application procedures.",
    "Does the college have WiFi?": "Please contact the college administration for WiFi access details.",
    "Where is the placement cell?": "Contact the college office to know the placement cell location."
}

# Text preprocessing
stop_words = {
    'the', 'is', 'a', 'an', 'are', 'am',
    'in', 'on', 'at', 'to', 'for', 'of',
    'and', 'do', 'does', 'can', 'i', 'my'
}

stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    words = re.findall(r'\b[a-z]+\b', text)

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Prepare FAQ data
questions = list(faqs.keys())
answers = list(faqs.values())

vectorizer = TfidfVectorizer(
    preprocessor=preprocess,
    token_pattern=r'(?u)\b\w+\b'
)

faq_vectors = vectorizer.fit_transform(questions)

# Generate response
def get_response(user_question):
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]

    best_match = similarities.argmax()

    if similarities[best_match] < 0.25:
        return "Sorry, I don't have an answer to that question."

    return answers[best_match]

# Header
st.title("🎓 College FAQ Chatbot")
st.markdown(
    '<p class="subtitle">Your virtual assistant for college-related queries.</p>',
    unsafe_allow_html=True
)

st.divider()

# Clear chat button
col1, col2 = st.columns([4, 1])

with col2:
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Conversation history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Welcome. How can I help you today?"
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Suggested questions
st.markdown("#### Suggested questions")

suggestions = [
    "Where is the library?",
    "What are the college timings?",
    "How do I pay my fees?"
]

cols = st.columns(3)

selected_question = None

for i, question in enumerate(suggestions):
    if cols[i].button(question, key=f"suggestion_{i}"):
        selected_question = question

# Chat input
user_question = st.chat_input("Ask your question...")

if user_question:
    selected_question = user_question

# Process question
if selected_question:
    st.session_state.messages.append({
        "role": "user",
        "content": selected_question
    })

    response = get_response(selected_question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()
