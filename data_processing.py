import pandas as pd
import spacy
import re
from sklearn.model_selection import train_test_split
from tqdm import tqdm

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_entities(nlp, text_series):
    entities_list = []
    
    for doc in tqdm(nlp.pipe(text_series, batch_size=50), total=len(text_series)):
        ents = [ent.text for ent in doc.ents]
        entities_list.append(" ".join(ents))
    return entities_list

def add_nlp_features(df):
    try:
        print("Extracting entities...")
        nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger"])
        df['entities'] = extract_entities(nlp, df['cleaned_address'])
        df['combined_text'] = df['cleaned_address'] + " " + df['entities']
    except Exception as e:
        print(f"Warning: NER extraction failed ({e}). Proceeding without entities.")
        df['combined_text'] = df['cleaned_address']
    return df

def load_and_process_data(filepath, test_size=0.2, random_state=42):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)

    print("Cleaning text...")
    df['cleaned_address'] = df['property_address'].apply(clean_text)

    df = add_nlp_features(df)

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['categories']
    )

    return train_df, test_df

def process_file(filepath):
    df = pd.read_csv(filepath)

    df['cleaned_address'] = df['property_address'].apply(clean_text)
    
    df = add_nlp_features(df)
    
    return df

if __name__ == "__main__":
    train, test = load_and_process_data("data_train.csv")
    print(train.head())
