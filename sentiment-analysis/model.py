import nltk
from nltk.corpus import stopwords
import string
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """Clean text using NLTK: lowercase, tokenize, remove stopwords & punctuation"""
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    # Keep only meaningful words
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    return ' '.join(tokens)


positive_texts = [
    "I love this product it works perfectly",
    "This is the best thing I have ever bought",
    "Absolutely amazing service",
    "Fantastic quality and very reliable",
    "I am extremely satisfied with my purchase",
    "Wonderful experience overall",
    "This exceeded all my expectations",
    "Great value for the money"
]

negative_texts = [
    "I hate this product it broke immediately",
    "Terrible quality and very disappointing",
    "Worst purchase ever made",
    "Awful customer service",
    "Completely useless and a waste of money",
    "Very poor performance",
    "Do not recommend at all",
    "Extremely frustrating to use"
]

neutral_texts = [
    "This product is okay I guess",
    "It's average nothing special",
    "The service was fine but not great",
    "Decent quality for the price",
    "It works as expected but nothing more",
    "Not bad but not good either",
    "Standard product nothing stands out",
    "Mediocre experience"
]

texts = positive_texts + negative_texts + neutral_texts
labels = ['positive'] * len(positive_texts) + \
         ['negative'] * len(negative_texts) + \
         ['neutral'] * len(neutral_texts)


print("Cleaning texts and training model...")

cleaned_texts = [clean_text(text) for text in texts]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(cleaned_texts)

model = MultinomialNB()
model.fit(X, labels)


joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("Model and vectorizer trained and saved successfully!")
print("   Files created: model.pkl and vectorizer.pkl")