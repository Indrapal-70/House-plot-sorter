import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
import os
import sys


try:
    from src.data_processing import load_and_process_data
except ImportError:
    from data_processing import load_and_process_data

class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_nn_model():
    train_df, test_df = load_and_process_data("data_train.csv")
    
    le = LabelEncoder()
    train_labels = le.fit_transform(train_df['categories'])
    test_labels = le.transform(test_df['categories'])
    
    num_labels = len(le.classes_) 
    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    
    train_encodings = tokenizer(
        list(train_df['combined_text']), 
        truncation=True, 
        padding=True, 
        max_length=128
    )
    test_encodings = tokenizer(
        list(test_df['combined_text']), 
        truncation=True, 
        padding=True, 
        max_length=128
    )
    
    train_dataset = ReviewDataset(train_encodings, train_labels)
    test_dataset = ReviewDataset(test_encodings, test_labels)
    
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )
    
    
    trainer.train()
    
    print(trainer.evaluate())
    
    model.save_pretrained("./nn_model")
    tokenizer.save_pretrained("./nn_model")
    print("Model saved to ./nn_model")
    
if __name__ == "__main__":
    train_nn_model()
