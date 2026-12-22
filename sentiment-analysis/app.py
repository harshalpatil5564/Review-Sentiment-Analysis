import nltk
from nltk.corpus import stopwords
import string
from flask import Flask, render_template, request
import joblib

# ====================== NLTK SETUP (same as model.py) ======================
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """Same cleaning function used during training"""
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    return ' '.join(tokens)

# ====================== FLASK APP ======================
app = Flask(__name__)

# Load trained model & vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        user_text = request.form.get('text', '').strip()
        if user_text:
            # Preprocess exactly like training data
            cleaned = clean_text(user_text)
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]
            result = prediction
    
    return render_template('index.html', result=result)

if __name__ == '__main__':
    print("Starting Sentiment Analysis Web App...")
    print("   Open your browser at http://127.0.0.1:5000")
    app.run(debug=True)