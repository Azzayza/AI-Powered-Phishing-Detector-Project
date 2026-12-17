# AI-Powered Phishing Detector

A modular Python project demonstrating email classification with **NLTK preprocessing, TF-IDF feature extraction, Scikit-learn Logistic Regression, and Flask**.

> **Reconstruction note:** This is a reference implementation reconstructed from the available project description and a screenshot of the original VS Code workspace. The screenshot revealed module names and part of an NLTK preprocessor, but not the complete original source code. This repository is therefore not claimed to be the original implementation.

## What it does

The application accepts email subject/body text and predicts a class such as `safe`, `phishing`, or `promotional`, based on the labels present in the training dataset. It displays the predicted class and model probability scores.

## Architecture

The code is separated into adapters, core interfaces, and use cases so that preprocessing, feature extraction, classification, persistence, and the web layer can be maintained independently.

```text
phishing_detection/
├── src/
│   ├── adapters/
│   │   ├── classification/
│   │   │   └── sklearn_model.py
│   │   ├── feature_extraction/
│   │   │   └── tfidf_extractor.py
│   │   ├── persistence/
│   │   │   └── file_storage.py
│   │   ├── preprocessing/
│   │   │   └── text_cleaner.py
│   │   └── web/
│   │       └── flask_app.py
│   ├── core/
│   │   └── interfaces.py
│   └── use_cases/
│       ├── predict_email.py
│       └── train_detector.py
├── data/
│   └── README.md
├── models/                 # generated model artifacts
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── tests/
│   └── test_text_cleaner.py
├── main.py
├── requirements.txt
└── .gitignore
```

## Technology stack

- **Python** — application and ML workflow.
- **NLTK** — tokenization, English stopword removal, and punctuation filtering.
- **Scikit-learn** — TF-IDF vectorization and Logistic Regression classification.
- **Pandas** — reading and preparing labeled email data.
- **Flask** — web interface and prediction endpoint.
- **Joblib** — saving and loading trained components.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Azzayza/AI-Powered-Phishing-Detector-Project.git
cd AI-Powered-Phishing-Detector-Project
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The NLTK preprocessor downloads the required tokenizer and stopword resources on first use. An internet connection may be needed the first time it initializes.

### 4. Prepare the dataset

Place `emails.csv` in the `data/` directory. Required columns:

| Column | Description |
|---|---|
| `text` | Email content (subject/body or combined) |
| `label` | Ground-truth class |

Suggested labels are `safe`, `phishing`, and `promotional`. See [data/README.md](data/README.md). The dataset is not included; verify its license and do not use private email data.

### 5. Train the model

```bash
python main.py --train
```

This creates the following artifacts in `models/`:

- `preprocessor.joblib`
- `tfidf_extractor.joblib`
- `sklearn_model.joblib`
- `evaluation_metrics.json`

The training workflow uses a stratified train/test split and reports accuracy, precision, recall, F1-score, and a confusion matrix. Actual metrics depend on the dataset; no performance claim is made in advance.

### 6. Start the Flask application

```bash
python main.py --serve
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

The web adapter also exposes a `POST /predict` endpoint. Submit form data using the `email_text` field; JSON requests receive a JSON prediction response.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Workflow

1. Read email text.
2. Normalize the text with the NLTK preprocessor.
3. Convert cleaned text into numerical TF-IDF features.
4. Classify the feature vector with Logistic Regression.
5. Return the predicted class and class probabilities.

## Limitations and responsible use

This is an educational prototype, not a production email security gateway. Text-only classification does not inspect sender authentication, full email headers, link destinations, attachments, or website behavior. Model confidence is not a guarantee of correctness. Never treat a `safe` prediction as proof that an email is legitimate, and do not make security decisions solely from this tool. Do not submit sensitive or confidential emails.

Before production deployment, add authentication, CSRF protection, secure hosting, privacy controls, model monitoring, and independent security testing. The built-in Flask server is for local development only.

## Portfolio note

This is a reconstructed reference implementation based on the available project evidence. Update the contributors section and describe your actual contribution accurately before presenting it as an individual project. Add the original team members and their roles if this was collaborative work.

## License

No license is specified. Add one only after confirming the project owners' agreement and the rights to all included materials and datasets.
