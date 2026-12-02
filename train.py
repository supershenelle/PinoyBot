"""
TRAIN.PY

- To be ran once to train and save the model
- Not called by the bot. only pinoybot.py is called by the bot
"""

# for reference ito ginamit q: https://medium.com/@techwithpraisejames/decision-trees-in-python-scikit-learn-a-complete-guide-for-beginners-15cb0540180f

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree 
from sklearn.model_selection import train_test_split #Splits the dataset into training and test sets.
from sklearn.metrics import accuracy_score,confusion_matrix, classification_report #Evaluates the model’s accuracy
from sklearn.preprocessing import LabelEncoder #Converts categorical labels into numeric labels

import pickle #para masave yung trained model into .pkl file na babasahin ni sokobot.py later
from sklearn.feature_extraction import DictVectorizer #gagamitin para maconvert yung dict features to numeric matrix for the model to understand


from features import extract_features, clean #Visualizes the trained decision tree

import matplotlib.pyplot as plt # para lang mavisualize natin yung decision tree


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
csv_file_path = "final_dataset.csv" #specify the file path
language_prediction = pd.read_csv(csv_file_path) # Read the CSV file into a DataFrame
print("----------- language prediction dataset ----------------")
language_prediction.head() # Display the first five rows of the DataFrame
language_prediction.info() # displays the info lang den of our dataset

# Create a copy to preserve the original dataset
data = language_prediction.copy()

#append the final label to the dataframe
data["final_label"] = data.apply(get_majority_label, axis=1)

# drop n/a values in final_label column
data = data.dropna(subset=["final_label"]).copy()

print("-------------- w/final label dataset -----------------")
data.head() # Display the first five rows of the DataFrame
data.info() # displays the info lang den of our dataset
#dictionary kung saan istostore mga extracted na features
sentences = {}
# this is used for creating the table like don sa specs (mas readable). it will collect one dictionary per word
rows = [] 

# groups the dataset by sentence_id and applies the extract_features function to each group
for sentence_id, group in data.sort_values(["sentence_id", "word_id"]).groupby("sentence_id"):
    tokens = group["word"].astype(str).tolist() # converts the words col in to a list of strings
    labels = group["final_label"].tolist() # converts the labels col in to a list of strings

    # pos of words sa sentence
    # used yung clean na func before storing kasi if not di siya ma vevectorize since DictVectorize can only read numbers
    sentences[sentence_id] = [(clean(extract_features(tokens, i)), labels[i]) for i in range(len(tokens))] #goes through every word in the sentence and extracts its features and labels

    # goes through every word in the sentence and extracts its features and labels
    for i in range(len(tokens)):
        row = {"sentence_id": sentence_id, "word": tokens[i]} #this just adds the sentence_id and word kasi don sa sentences na dict, di na sya sinama
        row.update(clean(extract_features(tokens, i))) # this adds the features, cleans it, and merges it into row
        row["label"] = labels[i] # inadd nya lang yung label
        rows.append(row) # appends the row to rows 

features_df = pd.DataFrame(rows) # this turns rows into a dataframe/table
print("----------------- features table -------------------")
print(features_df.head()) #to check if gumagana lang it just prints the dataframe
features_df.to_csv("features_table.csv", index=False)   # save dataframe to csv file

# this returns yung dictionary keys of sentences which is yung sentence id(0, 1, 2, 3, ...)
ids = list(sentences)

# we used random_state = 42 dahil yun daw default value in data science
# this seperates training and testing data into 70% training and 30% testing
train_ids, temp_ids = train_test_split(ids, test_size=0.30, random_state=42)

# this seperates the temp_ids into 50% validation and 50% testing (which makes it 15% validation and 15% testing of the original dataset)
val_ids, test_ids = train_test_split(temp_ids, test_size=0.50, random_state=42)

# features and labels for training, validation, and testing sets
X_train, y_train = collect(train_ids)
X_val, y_val = collect(val_ids)
X_test, y_test = collect(test_ids)

# dito gagawin yung vectorization(kinukuha yung numeric matrix from dict features)
vectorizer = DictVectorizer(sparse = False)
# fit_transform for the train para it will learn the columns
X_train_vec = vectorizer.fit_transform(X_train)
# transform lang for val and test para same layout
X_val_vec = vectorizer.transform(X_val)
X_test_vec = vectorizer.transform(X_test)

# for encoding where yung labels gagawing numbers (ENG/FIL/OTH to 0/1/2)
encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train)
y_val_enc = encoder.transform(y_val)
y_test_enc = encoder.transform(y_test)


decision_tree = DecisionTreeClassifier(random_state=42)
# d2 na nagtratrain
decision_tree.fit(X_train_vec, y_train_enc)
# predict gamit test set
y_pred = decision_tree.predict(X_test_vec)
print(y_pred)

# displays if accurate ba prediction
print("\n--------------- model performance -----------------------")
print("Accuracy:", accuracy_score(y_test_enc, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test_enc, y_pred))
print("\nClassification Report:\n", classification_report(y_test_enc, y_pred, target_names=encoder.classes_))
# note: y_test_enc nalang para it prints ENG/FI/OTH instead of its numerical equivalents 0/1/2

# gets most important feature
importances = decision_tree.feature_importances_ #gets gini 
names = vectorizer.get_feature_names_out() #gets the column names of the features
importance_df = pd.DataFrame({"feature": names, "importance": importances}) #creates the table
importance_df = importance_df.sort_values("importance", ascending=False) #sort from higest to lowest importance
print(importance_df.head(10)) #prints the top 10 most important feature


# para mavisualize yung decision tree
# plt.figure(figsize=(20, 8))
# plot_tree(decision_tree, max_depth=3, feature_names=vectorizer.get_feature_names_out(), class_names=encoder.classes_, filled=True, rounded=True, fontsize=8)
# plt.title("PinoyBot Decision Tree (Top 3 Levels)")
# plt.savefig("tree_top.png", dpi=200, bbox_inches="tight")
# plt.show()

# pang save ng model, vectorizer, and encoder as .pkl files para maload sa pinoybot.py once i call yung tag_language
with open("model.pkl", "wb") as f:
    pickle.dump(decision_tree, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)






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
