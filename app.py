from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pickle
import os

app = Flask(__name__)
CORS(app)

# ── Load models ────────────────────────────────────────────────────────────────

BASE = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    with open(os.path.join(BASE, filename), 'rb') as f:
        return pickle.load(f)

email_model      = load('email_data.pkl')
email_vectorizer = load('vector_email.pkl')

text_model       = load('text_model.pkl')
text_vectorizer  = load('textvectorizer.pkl')

url_model        = load('url_data.pkl')
url_vectorizer   = load('vec_url.pkl')

print("All 3 models loaded.")

# ── Serve the HTML page ────────────────────────────────────────────────────────

@app.route('/')
def home():
    try:
        with open(os.path.join(BASE, 'community_board.html'), 'r', encoding='utf-8') as f:
            return render_template_string(f.read())
    except FileNotFoundError:
        return "community_board.html not found.", 404

# ── Predict: Toxicity ──────────────────────────────────────────────────────────

@app.route('/predict/text', methods=['POST'])
def predict_text():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    vec  = text_vectorizer.transform([data['text']])
    pred = int(text_model.predict(vec)[0])
    return jsonify({'result': 'Toxic' if pred == 1 else 'Not Toxic', 'label': pred})

# ── Predict: Spam ──────────────────────────────────────────────────────────────

@app.route('/predict/email', methods=['POST'])
def predict_email():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    vec  = email_vectorizer.transform([data['text']])
    pred = int(email_model.predict(vec)[0])
    return jsonify({'result': 'Spam' if pred == 1 else 'Ham', 'label': pred})

# ── Predict: Malicious URL ─────────────────────────────────────────────────────

@app.route('/predict/url', methods=['POST'])
def predict_url():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    vec  = url_vectorizer.transform([data['text']])
    pred = int(url_model.predict(vec)[0])
    return jsonify({'result': 'Not Safe' if pred == 1 else 'Safe', 'label': pred})

# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app.run(debug=True, port=5000)
