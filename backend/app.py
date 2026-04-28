from flask import Flask, request, jsonify
import joblib
import re

# Load model and vectorizer
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

app = Flask(__name__)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get("text", "")
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    cleaned = clean_text(text)
    transformed = vectorizer.transform([cleaned])
    prediction = model.predict(transformed)[0]
    confidence = model.predict_proba(transformed)[0].max()
    return jsonify({
        "prediction": "Fake" if prediction == 1 else "Real",
        "confidence": round(confidence * 100, 2)
    })

if __name__ == '__main__':
    app.run(debug=True)
