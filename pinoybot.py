"""
pinoybot.py

PinoyBot: Filipino Code-Switched Language Identifier

This module provides the main tagging function for the PinoyBot project, which identifies the language of each word in a code-switched Filipino-English text. The function is designed to be called with a list of tokens and returns a list of tags ("ENG", "FIL", or "OTH").

Model training and feature extraction should be implemented in a separate script. The trained model should be saved and loaded here for prediction.
"""

import os
import pickle
import string
from typing import List

from features import extract_features, clean

# Main tagging function
def tag_language(tokens: List[str]) -> List[str]:
    """
    Tags each token in the input list with its predicted language.
    Args:
        tokens: List of word tokens (strings).
    Returns:
        tags: List of predicted tags ("ENG", "FIL", or "OTH"), one per token.
    """
    # 1. Load your trained model from disk (e.g., using pickle or joblib)
    #    Example: with open('trained_model.pkl', 'rb') as f: model = pickle.load(f)
    #    (Replace with your actual model loading code)

    # pang retrieve lang ng folder kung asan ung files (minirror ko lang sa import os na nakalagay na)
    _HERE = os.path.dirname(os.path.abspath(__file__))

    # loading of the files
    with open(os.path.join(_HERE, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(_HERE, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(_HERE, "label_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)

    # 2. Extract features from the input tokens to create the feature matrix
    #    Example: features = ... (your feature extraction logic here)
    feats = []
    for i in range(len(tokens)):
        feats.append(clean(extract_features(tokens, i)))

    feature_matrix = vectorizer.transform(feats)

    # 3. Use the model to predict the tags for each token
    #    Example: predicted = model.predict(features)
    predicted = model.predict(feature_matrix)

    # 4. Convert the predictions to a list of strings ("ENG", "FIL", or "OTH")
    #    Example: tags = [str(tag) for tag in predicted]
    tags = [str(tag) for tag in encoder.inverse_transform(predicted)]

    # 5. Return the list of tags
    #    return tags
    return tags

    # You can define other functions, import new libraries, or add other Python files as needed, as long as
    # the tag_language function is retained and correctly accomplishes the expected task.

    # Currently, the bot just tags every token as FIL. Replace this with your more intelligent predictions.

if __name__ == "__main__":
    # Example usage

    tokens = input("Enter a sentence: ")
    for punctuation in string.punctuation:
        if punctuation not in ("'", "-"):
            tokens = tokens.replace(punctuation, f" {punctuation} ")
    tokens = tokens.split()
    tags = tag_language(tokens)
    print("Tags:", tags)
