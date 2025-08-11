import pandas as pd
from sklearn.model_selection import train_test_split

# Load datasets
fake = pd.read_csv('Fake.csv')
real = pd.read_csv('True.csv')

# Label them
fake['label'] = 'FAKE'
real['label'] = 'REAL'

# Merge
df = pd.concat([fake, real])

# Split into train/test
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Save
train_df.to_csv('data/train.csv', index=False)
test_df.to_csv('data/test.csv', index=False)

print("✅ train.csv and test.csv saved in /data")
