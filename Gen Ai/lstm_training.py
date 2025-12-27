import pandas as pd
import numpy as np
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


# ----------------------------------------------------
# 0. NLTK Setup (only needed if doing cleaning again)
# ----------------------------------------------------
nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))
ps = PorterStemmer()


# ----------------------------------------------------
# 1. Load PREPROCESSED Dataset
# ----------------------------------------------------
print("[INFO] Loading preprocessed dataset...")
df = pd.read_csv("processed_spam_dataset.csv")

# The dataset already contains:
# - Category
# - Message
# - Clean
# - Label


# ----------------------------------------------------
# 2. Prepare Data
# ----------------------------------------------------
print("[INFO] Preparing training data...")

X_text = df["Clean"].astype(str)     # cleaned text
y = df["Label"].values               # 0 or 1


# ----------------------------------------------------
# 3. Tokenizer + Padding
# ----------------------------------------------------
MAX_WORDS = 10000       # vocab size
MAX_LEN = 200           # sequence length

print("[INFO] Tokenizing and padding...")

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_text)

X = tokenizer.texts_to_sequences(X_text)
X = pad_sequences(X, maxlen=MAX_LEN, padding="pre")


# ----------------------------------------------------
# 4. Train-Test Split
# ----------------------------------------------------
print("[INFO] Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ----------------------------------------------------
# 5. Build LSTM Model (same architecture)
# ----------------------------------------------------
print("[INFO] Building LSTM model...")

model = Sequential([
    Embedding(MAX_WORDS, 64, input_length=MAX_LEN),
    LSTM(64),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()


# ----------------------------------------------------
# 6. Train LSTM Model
# ----------------------------------------------------
print("[INFO] Training LSTM model...")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)


# ----------------------------------------------------
# 7. Evaluate Model
# ----------------------------------------------------
print("[INFO] Evaluating model...")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ----------------------------------------------------
# 8. Save Model + Tokenizer
# ----------------------------------------------------
print("[INFO] Saving model and tokenizer...")

# Save model in HDF5 format (required for FastAPI)
model.save("spam_lstm_model.h5")

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("[SUCCESS] Model and tokenizer saved successfully!")

