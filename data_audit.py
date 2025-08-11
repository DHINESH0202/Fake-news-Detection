import pandas as pd

df = pd.read_csv('data/train.csv')

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df['label'].value_counts())

print("\nChecking for duplicate texts:")
duplicates = df[df.duplicated(subset=['text'], keep=False)]
print(f"Number of duplicates: {duplicates.shape[0]}")
print(duplicates[['text', 'label']].head(10))

print("\nSample FAKE messages:")
print(df[df['label'] == 'FAKE']['text'].sample(5, random_state=42).tolist())

print("\nSample REAL messages:")
print(df[df['label'] == 'REAL']['text'].sample(5, random_state=42).tolist())
