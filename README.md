# Neural Network Model for Property Address Classification

This guide explains how to set up the environment, train the Neural Network model, and run inference from scratch.

## 1. Prerequisites

Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.

### Set up Virtual Environment (Optional but Recommended)

```powershell
python -m venv venv
.\venv\Scripts\activate
```


### Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### Download spaCy Model

The inference script uses `spacy` for Named Entity Recognition (NER). You must download the English small model:

```bash
python -m spacy download en_core_web_sm
```

## 2. Data Preparation

Ensure the following data files are present :

- `data_train.csv`: Used for training and for reconstructing the Label Encoder during inference.
- `data_val.csv` : Used for testing after training.



## 3. Training the Model

To train the Neural Network (DistilBERT) model from scratch:

1. Navigate to the project root.
2. Run the training script:

```bash
python train_nn.py
```

**What this does:**
- Loads `data_train.csv`.
- Fine-tunes a `distilbert-base-uncased` model.
- Saves the trained model and tokenizer to the `./nn_model` directory.
- Saves training logs to `./results` and `./logs`.

## 4. Running Inference

Once the model is trained and saved in `./nn_model`, you can run inference.
To run predictions on a specific CSV file (e.g., `data_val.csv` or a new dataset):

```bash
python test_inference_nn.py --file data_val.csv
```


**Requirements for CSV:**
- The CSV file must have a column named `property_address`.
- If it has a `categories` column, the script will also generate a classification report comparing predictions vs actuals.

## 5. Troubleshooting

- **`OSError: Model not found at ./nn_model`**: You must run `src/train_nn.py` first to generate the model.
- **`FileNotFoundError: ... data_train.csv not found`**: The inference script needs the training data to know the mapping of labels (e.g., 0 -> 'flat', 1 -> 'house'). Ensure `data_train.csv` is in the working directory.
- **`OSError: [E050] Can't find model 'en_core_web_sm'`**: Run `python -m spacy download en_core_web_sm`.
