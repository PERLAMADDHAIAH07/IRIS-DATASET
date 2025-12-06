# classification.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# load dataset
df = pd.read_csv('iris.csv')

# split into X (features) and y (labels)
X = df.drop('species', axis=1)
Y = df['species']

# convert species names into numbers
le = LabelEncoder()
Y = le.fit_transform(Y)

# split into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# train model
model = DecisionTreeClassifier()
model.fit(X_train, Y_train)

# test model
Y_pred = model.predict(X_test)

# accuracy
accuracy = accuracy_score(Y_test, Y_pred)
print(f"Accuracy: {accuracy}")
