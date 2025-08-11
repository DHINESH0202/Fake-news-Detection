import pandas as pd

def clean_data(df):
    df = df.dropna(subset=['text'])
    df = df.drop_duplicates(subset=['text'])
    df['text'] = df['text'].str.lower()
    return df
