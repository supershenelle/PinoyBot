"""
FEATURES.PY

- Shared feature extraction. 
- Both the bot and the training script use this file to extract features from the data.
"""


def extract_features(tokens, i):
    word = tokens[i]
    lower_word = word.lower()
    features = {}
    
    NON_ABAKADA = ("cfjqvxzñ") # a set lang that has letters that arent in the filo alphabet

    # Feature 1: Word length =============================================
    features["length"] = len(word)

    # Feature 2: Is the word capitalized? ================================
    features["is_capitalized"] = word[:1].isupper() # incase of an empty string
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
    filipino_starts = (
        "nag", "mag", "pag", "ipa", "ka", "ma", "na", "ng",
        "pang", "nang", "mang", "naka", "maka", "taga", "ika",
        "napaka", "magka", "pinag", "pina")
    filipino_endings = ("ng", "an", "hin", "han", "in")
    features["fil_start"] = lower_word.startswith(filipino_starts)
    features["fil_end"] = lower_word.endswith(filipino_endings)
    
    # Feature 8: English language patterns =================================
    english_starts = ( "str", "th", "wh", "spl", "spr", "scr")
    english_endings = ("tion", "ing", "ly", "ed", "er", "ment", 
                       "ness", "less", "ity", "ful", "able", "ive", "sion", "ous")
    features["eng_start"] = lower_word.startswith(english_starts)
    features["eng_end"] = lower_word.endswith(english_endings)  
    
    # Feature 9: Non-Abakada letters =================================
    features["non_abakada"] = any(char in NON_ABAKADA for char in lower_word)

    # Feature 11: if non-alphabetic word yung string (punctuation only)
    features["is_non_alphabetic"] = bool(word) and not any(char.isalpha() for char in word)

    # Feature 12: Reduplication (kakain, pupunta, araw-araw, etc.)
    parts = lower_word.split("-")
    features["hyphen_redup"] = len(parts) == 2 and parts[0] == parts[1]
    features["syllable_redup"] = len(lower_word) >= 4 and lower_word[:2] == lower_word[2:4]
    
    # Feature 13: Capitalization of name and non-name proper nouns 
    features["is_first"] = i == 0
    features["mid_capitalized"] = word[:1].isupper() and i > 0
    # this just helps divide yung english words from real names
    
    # Feature 14: Checks the beginning and ending letters of each words
    for n in (1,2,3):
        features[f"pre{n}"] = lower_word[:n]
        features[f"suf{n}"] = lower_word[-n:]
    #what this does lang is it helps with the start and end checkers kasi minsan nagkakaoverlap sa letters and nalilito yung bot

    return features

# helper func para tanggalin ung prev_word at next_word before ivectorize
def clean(d):
    return {k: v for k, v in d.items() if k not in ("prev_word", "next_word")}
