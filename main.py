import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
from src.data_preprocessing import clean_data

if __name__ == "__main__":
    df = pd.read_csv('data/train.csv')
    df = clean_data(df)

    label_map = {"FAKE": 0, "REAL": 1}
    df['label'] = df['label'].map(label_map)

    print("\nClass distribution before balancing:")
    print(df['label'].value_counts())

    # Balance dataset
    min_size = df['label'].value_counts().min()
    df_balanced = pd.concat([
        df[df['label'] == 0].sample(min_size, random_state=42),
        df[df['label'] == 1].sample(min_size, random_state=42)
    ]).sample(frac=1, random_state=42)  # shuffle

    print("\nClass distribution after balancing:")
    print(df_balanced['label'].value_counts())

    X_text = df_balanced['text']
    y = df_balanced['label']

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, stratify=y, random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = MultinomialNB()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print(f"\nAccuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["FAKE", "REAL"]))

    # Save artifacts
    joblib.dump(model, 'models/best_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    joblib.dump(label_map, 'models/label_map.pkl')

    print("\n✅ Model, vectorizer, and label map saved.")
