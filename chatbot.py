
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# FAQ database with different question variations
faqs = {
    "What are the college timings?": {
        "variations": [
            "What are the college timings?",
            "When does college open?",
            "When does college close?",
            "What time do classes start?",
            "Tell me the college working hours"
        ],
        "answer": "College timings are from 9 AM to 4 PM."
    },

    "Where is the library?": {
        "variations": [
            "Where is the library?",
            "Where can I find the library?",
            "Tell me the library location",
            "How do I reach the library?"
        ],
        "answer": "The library is located on the first floor."
    },

    "How do I pay my fees?": {
        "variations": [
            "How do I pay my fees?",
            "How can I make a fee payment?",
            "Where can I pay my college fees?",
            "Tell me about fee payment"
        ],
        "answer": "You can get fee payment details from the accounts section."
    },

    "Is there a canteen in college?": {
        "variations": [
            "Is there a canteen in college?",
            "Does the college have a canteen?",
            "Where can I get food?",
            "Is food available in college?"
        ],
        "answer": "Yes, the college has a canteen."
    },

    "How do I get my ID card?": {
        "variations": [
            "How do I get my ID card?",
            "Where can I collect my identity card?",
            "What is the process for getting an ID card?"
        ],
        "answer": "Contact the college office for ID card-related queries."
    }
}

# Text preprocessing
stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)

def preprocess(text):
    text = text.lower()
    words = re.findall(r'\b[a-z]+\b', text)

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Prepare question variations and corresponding answers
all_questions = []
all_answers = []

for faq in faqs.values():
    for question in faq["variations"]:
        all_questions.append(question)
        all_answers.append(faq["answer"])

# Convert questions into numerical data
vectorizer = TfidfVectorizer(preprocessor=preprocess)
faq_vectors = vectorizer.fit_transform(all_questions)

# Chatbot loop
print("FAQ Chatbot is ready! Type 'exit' to stop.")

while True:
    user_question = input("\nYou: ").strip()

    if user_question.lower() == "exit":
        print("Bot: Goodbye!")
        break

    if not user_question:
        print("Bot: Please enter a question.")
        continue

    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]

    best_match = similarities.argmax()
    best_score = similarities[best_match]
    
    if best_score < 0.40:
        print("Bot: Sorry, I don't have an answer to that question.")
    else:
        print("Bot:", all_answers[best_match])
