# 💬 Review Sentiment Analysis Web App

A clear and meaningful **Review Sentiment Analysis** web application that reads customer feedback, preprocesses raw text data using Natural Language Processing (NLP), and classifies sentiments into **Positive**, **Negative**, or **Neutral** tones through an interactive web interface.

---

## ✨ Key Features

* **Text Preprocessing & Vectorization:** Cleans raw user reviews and transforms text into numerical features using a saved vectorizer (`vectorizer.pkl`).
* **Machine Learning Classification:** Predicts sentiment tone accurately using a trained classification model (`model.py`).
* **Interactive Web Interface:** Clean, responsive frontend (`index.html` & `style.css`) allowing users to test live reviews instantly.
* **Actionable Insights:** Turns everyday customer feedback into clear satisfaction trends and practical takeaways.

---

## 📂 Project Structure

```text
Review-Sentiment-Analysis/
├── sentiment-analysis/
│   ├── model.py              # Main application & ML model prediction logic
│   ├── vectorizer.pkl        # Saved vectorizer for text feature transformation
│   ├── templates/
│   │   └── index.html        # Frontend HTML page for user input & results
│   └── static/
│       └── style.css         # CSS styling for the web interface
├── requirements.txt          # Project dependencies
├── .gitignore                # Excludes virtual environment and local IDE files
└── README.md                 # Project documentation
```

---

## 🛠️ Tech Stack

* **Backend & Machine Learning:** Python, Scikit-learn, Pickle, Flask
* **Frontend:** HTML5, CSS3
* **Development & Version Control:** VS Code, Git, GitHub

---

## ▶️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd -Review-Sentiment-Analysis
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   cd sentiment-analysis
   python model.py
   ```
   *(Open your browser and visit `http://127.0.0` to test live reviews.)*

---

## 👨‍💻 Author

* **Harshal Patil** — [@harshalpatil5564](https://github.com)
