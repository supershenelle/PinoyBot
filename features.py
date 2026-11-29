"""
FEATURES.PY

- Shared feature extraction. 
- Both the bot and the training script use this file to extract features from the data.
"""

from pyexpat import features


def extract_features(tokens, i):
    word = tokens[i]
    lower_word = word.lower()
    features = {}

    # Feature 1: Word length =============================================
    features["length"] = len(word)

    # Feature 2: Is the word capitalized? ================================
    features["is_capitalized"] = word[0].isupper()
    features["is_all_caps"] = word.isupper()

    # Feature 3: Does the word contain digits? ============================
    features["contains_digit"] = any(char.isdigit() for char in word)

    # Feature 4: Does the word contain special characters? ================
    features["contains_special_char"] = any(not char.isalnum() for char in word)

    # Feature 5: Context of neighboring words =============================
    if i > 0:
        features["prev_word"] = tokens[i - 1].lower() 
    else:
        features["prev_word"] = "" # guard incase start siya nung sentence

    if i < len(tokens) - 1:
        features["next_word"] = tokens[i + 1].lower()
    else:
        features["next_word"] = "" # guard incase end siya nung sentence

    # Feature 6: Does the word contain hyphens or apostrophes? =============
    features["contains_hyphen"] = '-' in word
    features["contains_apostrophe"] = "'" in word

    # Feature 7: Filipino language patterns ================================
    #add nlng kau guys if may namiss out ako
    filipino_starts = ("nag", "mag", "pag", "ipa", "ka", "ma", "na")
    features["fil_start"] = lower_word.startswith(filipino_starts)
    
    # Feature 8: English language patterns =================================
    english_endings = ("tion", "ing", "ly", "ed", "er")
    features["eng_end"] = lower_word.endswith(english_endings)  
    