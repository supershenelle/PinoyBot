"""
TRAIN.PY

- To be ran once to train and save the model
- Not called by the bot. only pinoybot.py is called by the bot
"""

# for reference ito ginamit q: https://medium.com/@techwithpraisejames/decision-trees-in-python-scikit-learn-a-complete-guide-for-beginners-15cb0540180f

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier 
from sklearn.model_selection import train_test_split #Splits the dataset into training and test sets.
from sklearn.metrics import accuracy_score,confusion_matrix, classification_report #Evaluates the model’s accuracy
from sklearn.preprocessing import LabelEncoder #Converts categorical labels into numeric labels
from sklearn.tree import plot_tree

from features import extract_features #Visualizes the trained decision tree



# Determine labels using majority voting 
def get_majority_label(row):
    votes = row[["Group 1", "Group 2", "Group 3"]].dropna() #drops missing values
    counts = votes.value_counts()

    # if walang linagay na label yung 3 groups (i think lahat naman linagyan nila label so pwede natin to tanggalin)
    if len(counts) == 0:
        return None

    if (counts == counts.max()).sum() > 1: 
        return None  # if may tie, return none

    return counts.index[0] #return label with highest count

# collects the x = features and y = labels
def collect(id_list):
    X, y = [], []
    # loops through the list of sentence IDs and extracts features and labels for each word in the sentences
    for id in id_list:
        for features, label in sentences[id]:
            if label is not None:
                X.append(features); y.append(label)
    return X, y



# DONT FORGET LAGAY YUNG PATH
csv_file_path = "GUYS HINDI KO ALAM ANO PATH NG DATASET NATIN" #specify the file path
language_prediction = pd.read_csv(csv_file_path) # Read the CSV file into a DataFrame
language_prediction.head() # Display the first five rows of the DataFrame
language_prediction.info() # displays the info lang den of our dataset

# Create a copy to preserve the original dataset
data = language_prediction.copy()

#append the final label to the dataframe
data["final_label"] = data.apply(get_majority_label, axis=1)

# drop n/a values in final_label column
data = data.dropna(subset=["final_label"]).copy()

#dictionary kung saan istostore mga extracted na features
sentences = {}

# groups the dataset by sentence_id and applies the extract_features function to each group
for sentence_id, group in data.sort_values(["sentence_id", "word_id"]).groupby("sentence_id"):
    tokens = group["word"].astype(str).tolist() # converts the words col in to a list of strings
    labels = group["final_label"].tolist() # converts the labels col in to a list of strings

                                                                                # pos of words sa sentence
    sentences[sentence_id] = [(extract_features(tokens, i), labels[i]) for i in range(len(tokens))] #goes through every word in the sentence and extracts its features

# this returns yung dictionary keys of sentences which is yung sentence id(0, 1, 2, 3, ...)
ids = list(sentences)

# we used random_state = 42 dahil yun daw default value in data science
# this divides training and testing data into 70% training and 30% testing
train_ids, temp_ids = train_test_split(ids, test_size=0.30, random_state=42)

# this divides the temp_ids into 50% validation and 50% testing (which makes it 15% validation and 15% testing of the original dataset)
val_ids, test_ids = train_test_split(temp_ids, test_size=0.50, random_state=42)

# features and labels for training, validation, and testing sets
X_train, y_train = collect(train_ids)
X_val, y_val = collect(val_ids)
X_test, y_test = collect(test_ids)
 

decision_tree = DecisionTreeClassifier(random_state=42)
# d2 na nagtratrain
decision_tree.fit(X_train, y_train)
# get parameters of the decision tree (rn its default)
decision_tree.get_params()
# predict gamit test set
y_pred = decision_tree.predict(X_test)
print(y_pred)

########parameters we can change for decision tree###################
# max_depth
# min_samples_split
# min_samples_leaf
# min_weight_fraction_leaf
# max_leaf_nodes
# min_impurity_decrease
# min_impurity_split
#########################

# displays if accurate ba prediction (performance matrix)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))





#------------------------------------------------------------------------------------------------------------------------------
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # groups the dataset by sentence_id and applies the extract_features function to each group
# for sentence_id, group in data.groupby("sentence_id", sort=False):

#     # Extract features for each word in the sentence
#     tokens = group["word"].astype(str).tolist() # converts the words in to a list of strings
#     sentence_features = extract_features(tokens) # extract features for every word sa sentence

#     for index, features in zip(group.index, sentence_features): 
#         sentences[index] = features


# Initialize the LabelEncoder
#encoder = LabelEncoder()