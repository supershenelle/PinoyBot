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
from sklearn.tree import plot_tree #Visualizes the trained decision tree



# Determine labels using majority voting 
def get_majority_label(row):
    votes = row[["Group 1", "Group 2", "Group 3"]].dropna()
    counts = votes.value_counts()

    # if walang linagay na label yung 3 groups (i think lahat naman linagyan nila label so pwede natin to tanggalin)
    if len(counts) == 0:
        return None

    if (counts == counts.max()).sum() > 1: 
        return None  # if may tie, return none

    return counts.index[0] #return label with highest count





# DONT FORGET LAGAY YUNG PATH
csv_file_path = "GUYS HINDI KO ALAM ANO PATH NG DATASET NATIN" #specify the file path
language_prediction = pd.read_csv(csv_file_path) # Read the CSV file into a DataFrame
language_prediction.head() # Display the first five rows of the DataFrame
language_prediction.info() # displays the info lang den of our dataset

# Create a copy to preserve the original dataset
data = language_prediction.copy()

data["final_label"] = data.apply(get_majority_label, axis=1)

# Initialize the LabelEncoder
encoder = LabelEncoder()