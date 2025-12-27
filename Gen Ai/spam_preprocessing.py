import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# TensorFlow for one-hot encoding + padding
from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download stopwords safely
nltk.download("stopwords")

ps = PorterStemmer()


# ----------------------------- #
# 1. Load Dataset
# ----------------------------- #
def load_dataset(path):
    print("[INFO] Loading dataset...")
    df = pd.read_csv(path, encoding="latin-1")
    return df


# ----------------------------- #
# 2. Clean Columns
# ----------------------------- #
def clean_columns(df):
    print("[INFO] Cleaning unnecessary columns and renaming...")

    df = df.drop(["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], axis=1)

    df = df.rename(columns={"v1": "Category", "v2": "Message"})
    return df


# ----------------------------- #
# 3. Undersampling
# ----------------------------- #
def undersample(df):
    print("[INFO] Performing undersampling...")

    spam = df[df["Category"] == "spam"]
    ham = df[df["Category"] == "ham"].sample(len(spam), random_state=42)

    df_balanced = pd.concat([spam, ham], axis=0)
    df_balanced = df_balanced.sample(frac=1).reset_index(drop=True)

    df_balanced["Label"] = df_balanced["Category"].map({"ham": 0, "spam": 1})

    print(f"[INFO] Balanced dataset shape: {df_balanced.shape}")
    return df_balanced


# ----------------------------- #
# 4. Text Cleaning
# ----------------------------- #
def clean_text(msg):
    msg = re.sub("[^a-zA-Z]", " ", msg)
    msg = msg.lower()
    words = msg.split()
    words = [ps.stem(w) for w in words if w not in stopwords.words("english")]
    return " ".join(words)


# ----------------------------- #
# 5. One-Hot Encoding + Padding
# ----------------------------- #
def encode_text(corpus):
    print("[INFO] Applying One-Hot Encoding + Padding...")

    vocab_size = 10000
    encoded_docs = [one_hot(text, vocab_size) for text in corpus]

    max_len = 200
    padded_docs = pad_sequences(encoded_docs, maxlen=max_len, padding="pre")

    print("[INFO] Encoding & padding complete.")
    return padded_docs


# ----------------------------- #
# Main Execution
# ----------------------------- #
def main():
    # Step 1: Load dataset
    df = load_dataset("sms_dataset.csv")

    # Step 2: Clean columns
    df = clean_columns(df)

    # Step 3: Undersample
    df_balanced = undersample(df)

    # Step 4: Clean text
    print("[INFO] Cleaning messages (stemming + stopwords)...")
    df_balanced["Clean"] = df_balanced["Message"].apply(clean_text)

    # Build corpus for encoding
    corpus = df_balanced["Clean"].tolist()

    # Step 5: Encode text → one-hot + pad
    embedded_matrix = encode_text(corpus)

    # Convert to DataFrame
    extract_features = pd.DataFrame(embedded_matrix)
    target = df_balanced["Label"]

    # Combine into final dataset
    df_final = pd.concat([extract_features, target], axis=1)

    # Save outputs
    df_balanced.to_csv("processed_spam_dataset.csv", index=False)
    df_final.to_csv("spam_features_final.csv", index=False)

    print("[INFO] Saved cleaned dataset → processed_spam_dataset.csv")
    print("[INFO] Saved final feature dataset → spam_features_final.csv")
    print("[INFO] Processing Complete!")


if __name__ == "__main__":
    main()
