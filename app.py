faq_data = {
    "What are the requirements to make the Dean's List?":
    "To qualify for the Dean's List, you must maintain a semester GPA of 3.5 or higher while completing a minimum of 12 graded credit hours.",

    "How do I apply for an official academic transcript?":
    "You can request an official transcript online through the Student Portal.",

    "What is the policy for dropping or withdrawing from a course?":
    "You can drop a course without penalty during the first two weeks of the semester.",

    "Where can I find my final exam schedule?":
    "Final exam schedules are published on the university website.",

    "How do I join an on-campus student club or organization?":
    "You can browse all registered student organizations on the Student Life website."
}

# Phase 4 - NLTK Downloads



import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

# Phase 5: Text Preprocessing
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

stop_words = set(stopwords.words('english'))

def preprocess(text):

    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word.isalnum() and word not in stop_words
    ]

    return " ".join(tokens)

# phase 6

# Phase 6 - Prepare FAQ Questions

questions = list(faq_data.keys())
answers = list(faq_data.values())

processed_questions = [
    preprocess(q)
    for q in questions
]

#phase 7

# Phase 7 - TF-IDF Vectorization

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    processed_questions
)


# Phase 8,9,10 - Chatbot Logic

from sklearn.metrics.pairwise import cosine_similarity

def chatbot_response(user_input):

    processed_input = preprocess(user_input)

    user_vector = vectorizer.transform(
        [processed_input]
    )

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match = similarity_scores.argmax()

    return answers[best_match]

# print(chatbot_response("How can I get my transcript?"))
from flask import Flask, render_template, request

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():

    response = ""

    if request.method == "POST":

        question = request.form["question"]

        response = chatbot_response(question)

    return render_template(
        "index.html",
        response=response
    )

if __name__ == "__main__":
    app.run(debug=True)