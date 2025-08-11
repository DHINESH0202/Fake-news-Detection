from sklearn.feature_extraction.text import TfidfVectorizer

def prepare_features(df):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X = vectorizer.fit_transform(df['text'])
    return X, df['label'], vectorizer
