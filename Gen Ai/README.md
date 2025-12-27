        # Spam Detector (LSTM)

        Author: Praveen Arella

        A simple LSTM-based spam detector with a FastAPI web app (HTML UI + JSON API). This repo demonstrates an end-to-end pipeline: dataset loading & cleaning, tokenization, LSTM training, model/tokenizer export, and production inference via FastAPI.

        ---

        ## Project Structure (Detailed)

        - app.py — FastAPI application handling inference (JSON + web UI) and model loading.
        - MAX_LEN, MODEL_PATH, TOKENIZER_PATH constants used by inference to match training.
        - NLTK stopwords + PorterStemmer used in `clean_text`.
        - `encode()` uses `tokenizer.pkl` + `pad_sequences(maxlen=MAX_LEN)`.
        - Endpoints:
            - GET / -> UI (templates/index.html)
            - POST /predict -> JSON API
            - POST /predict_form -> Form UI
        - lstm_training.py — Training script: loads CSV, balances dataset, cleans text, builds LSTM model, trains & evaluates, saves model and tokenizer.
        - tokenizer.pkl — Tokenizer saved after training (used at inference).
        - spam_lstm_model_tf/ OR spam_lstm_model.h5 — Saved model artifact produced by training.
        - templates/index.html — Web UI template using POST form.
        - static/ — Static assets (CSS or JS).
        - requirements.txt — Python package dependencies.
        - README.md — This document.

        ---

        ## Metrics (Detailed)

        Metrics below were obtained from the training & evaluation run executed on the provided dataset (6 epochs):

        - Training logs summary:
        - Epochs: 6
        - Final training accuracy: 0.9966
        - Final validation accuracy: ~0.9749

        - Test set evaluation:
        - Accuracy: 0.9765886287625418

        - Classification report:
        - HAM (class 0): precision 0.97, recall 0.98, f1-score 0.98, support 149
        - SPAM (class 1): precision 0.98, recall 0.97, f1-score 0.98, support 150
        - Macro / Weighted average f1 ≈ 0.98

        Notes on metrics:
        - Precision: fraction of predicted positive instances that were actually positive. For SPAM, precision ≈ 0.98 means few false positives.
        - Recall: fraction of actual positive instances that were found. For SPAM, recall ≈ 0.97 means most spam are detected.
        - F1-score: harmonic mean of precision and recall — 0.98 indicates balanced performance.
        - Accuracy: overall fraction of correct predictions.
        - Be careful: high accuracy alone doesn't guarantee generalization; always check class balance, data leakage, and test split methodology.

        Suggested checks to ensure reported metrics are valid:
        - Verify no overlap between training and test sets.
        - Consider stratified splits if classes are imbalanced.
        - Add cross-validation or k-fold to get robust metrics.
        - If you want, scale up evaluation with a hold-out dataset or real-world samples.

        ---

        ## How to Run (Windows PowerShell)

        1. Create and enable a virtual environment:
        ```powershell
        python -m venv .venv
        .\.venv\Scripts\Activate
        python -m pip install --upgrade pip

        2.Install requirements:
        python -m nltk.downloader stopwords
        3.(Optional) Download NLTK stopwords (if not present):
        python -m nltk.downloader stopwords
        4.Train the model:
        python [lstm_training.py](http://_vscodecontentref_/1)
        This trains the model, evaluates, and saves:
        tokenizer.pkl
        spam_lstm_model_tf/ (SavedModel) or spam_lstm_model.h5 (HDF5)
        Training logs will display epoch progress and final evaluation metrics.
        Run the API + Web UI:
        uvicorn app:app --reload --host 0.0.0.0 --port 8000
        UI: http://127.0.0.1:8000
        JSON API: POST http://127.0.0.1:8000/predict
        API example (cURL):

        Troubleshooting & Common Issues
        ValueError: Unrecognized keyword arguments passed to LSTM: {'time_major': False}

        Cause: Mismatch between Keras/TensorFlow versions used for training and inference (legacy config keys like time_major included in saved model).
        Quick fix: Use a compatibility wrapper when loading, or re-create and save your model using current TF/Keras.
        Example wrapper in app.py:
        Long-term fix:
        Re-train and save model in native Keras format: model.save("spam_lstm_model.keras").
        Pin TF version used for training in requirements.txt.
        NLTK stopwords not found:

        Run python -m nltk.downloader stopwords or ensure the app downloads them on startup (app attempts download automatically the first time).
        Embedding input length warnings:

        Newer Keras APIs can use Input(shape=(MAX_LEN,)) before Embedding. Warnings are non-fatal but can be cleaned up by refactoring the model.
        Production Considerations
        Environment and reproducibility:
        Pin TensorFlow and other package versions in requirements.txt for reproducibility.
        Optionally add a Dockerfile for consistent runtime.
        Model lifecycle:
        Include versioning for saved models (timestamped file/dir).
        Add an endpoint to show model metadata (version, training date).
        Testing:
        Add unit tests for clean_text(), tokenization, and API endpoints.
        Consider adding integration tests that load the saved model and make sample predictions.
        Security:
        Validate incoming JSON; sanitize strings.
        Restrict CORS as necessary for production.
        Next Steps & Improvements
        Add more data and test on real-world datasets.
        Use cross-validation to prevent overfitting.
        Try Transformer-based models for potentially improved performance.
        Add more metrics (ROC-AUC, precision-recall curve) and confusion matrix visualization.
        Contact & License
        Author: Praveen Arella
        License: Add a license of choice (e.g., MIT, Apache 2.0) if you want to open-source the project.

        Raptor mini (Preview) • 1x