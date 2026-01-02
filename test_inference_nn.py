import pandas as pd
import torch
import spacy
import re
import argparse
import sys
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import torch.nn.functional as F

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_one(address, nlp_model=None):
    cleaned_address = clean_text(address)
    
    if nlp_model is None:
        try:
            nlp_model = spacy.load("en_core_web_sm", disable=["parser", "tagger", "lemmatizer", "attribute_ruler"])
        except OSError:
            print("Warning: spaCy model 'en_core_web_sm' not found. Skipping NER.")
            return cleaned_address

    doc = nlp_model(cleaned_address)
    ents = [ent.text for ent in doc.ents]
    entities_text = " ".join(ents)
    
    return cleaned_address + " " + entities_text

def get_label_encoder(train_data_path="data_train.csv"):
    """
    Reconstructs the LabelEncoder used during training by reading the training data.
    """
    try:
        df = pd.read_csv(train_data_path)
        le = LabelEncoder()
        le.fit(df['categories'])
        return le
    except FileNotFoundError:
        print(f"Error: {train_data_path} not found. Cannot reconstruct label encoder.")
        sys.exit(1)

def predict_address(address, model, tokenizer, le, nlp_model, device):
    combined_text = preprocess_one(address, nlp_model)
    
    inputs = tokenizer(combined_text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = F.softmax(outputs.logits, dim=-1)
    confidence, predicted_class_idx = torch.max(probs, dim=-1)
    
    predicted_label = le.inverse_transform([predicted_class_idx.item()])[0]
    return predicted_label, confidence.item()

def process_csv_file(file_path, model, tokenizer, le, nlp, device):
    print(f"\nProcessing file: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return

    if 'property_address' not in df.columns:
        print("Error: CSV must contain a 'property_address' column.")
        return

    y_true = []
    y_pred = []
    
    print("\n--- Live Predictions (Neural Network) ---")
    print(f"{'Address':<50} | {'Prediction':<20} | {'Conf':<6} | {'Actual'}")
    print("-" * 90)

    for _, row in df.iterrows():
        address = row['property_address']
        prediction, prob = predict_address(address, model, tokenizer, le, nlp, device)
        
        actual = row.get('categories', "N/A")
        if 'categories' in df.columns:
            y_true.append(actual)
            y_pred.append(prediction)
        
        display_addr = (address[:47] + '...') if len(address) > 47 else address
        print(f"{display_addr:<50} | {prediction:<20} | {prob:.2f}   | {actual}")

    if y_true:
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_true, y_pred))

def main():
    parser = argparse.ArgumentParser(description="Teal India Property Address Classifier Inference (Neural Network)")
    parser.add_argument('--file', type=str, help="Path to a CSV file containing 'property_address' and optionally 'categories' columns.")
    parser.add_argument('--model_dir', type=str, default='./nn_model', help="Path to the trained model directory.")
    args = parser.parse_args()

    # Reconstruct Label Encoder
    print("Reconstructing Label Encoder from training data...")
    le = get_label_encoder()
    print(f"Classes: {le.classes_}")

    # Load Model & Tokenizer
    print(f"Loading model from {args.model_dir}...")
    try:
        tokenizer = DistilBertTokenizer.from_pretrained(args.model_dir)
        model = DistilBertForSequenceClassification.from_pretrained(args.model_dir)
    except OSError:
        print(f"Error: Model not found at {args.model_dir}. Please run train_nn.py first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Load SpaCy
    print("Loading spaCy model...")
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "lemmatizer", "attribute_ruler"])
    except OSError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        return

    if args.file:
        process_csv_file(args.file, model, tokenizer, le, nlp, device)
    else:
        print("\n--- Running Default Test Cases ---")
        test_cases = [
            "Flat No 101, Springfield Apartments, Bangalore, Karnataka",
            "Plot No 45, Industrial Area, Phase 2, Gurgaon",
            "Shop 12, Main Market, Sector 15",
            "Agricultural land survey no 23/1, Village Khed",
            "Unknown random text that is not a property"
        ]
        
        for case in test_cases:
            pred, prob = predict_address(case, model, tokenizer, le, nlp, device)
            print(f"\nProcessing: '{case}'")
            print(f"Prediction: {pred} (Confidence: {prob:.2f})")

if __name__ == "__main__":
    main()
