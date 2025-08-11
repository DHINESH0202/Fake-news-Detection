import joblib

model = joblib.load('models/best_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')
label_map = joblib.load('models/label_map.pkl')
reverse_label_map = {v: k for k, v in label_map.items()}

def predict_news(text: str) -> str:
    X = vectorizer.transform([text.lower()])
    pred_num = model.predict(X)[0]
    return reverse_label_map[pred_num]

if __name__ == "__main__":
    samples = [
        "NASA confirms successful launch of Artemis II Moon mission.",
        "Aliens land in downtown New York and offer to trade gold for soda.",
        "Stock markets rally after better-than-expected earnings reports."
    ]

    for s in samples:
        print(f"News: {s}\nPrediction: {predict_news(s)}\n")
