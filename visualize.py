# visualize.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# load dataset
df = pd.read_csv('iris.csv')

# convert species to numbers so graph can use colors
le = LabelEncoder()
Y = le.fit_transform(df['species'])

# scatter plot
plt.scatter(df['sepal_length'], df['sepal_width'], c=Y, cmap='viridis')
plt.xlabel('sepal_length')
plt.ylabel('sepal_width')
plt.title("Iris Dataset Visualization")
plt.show()
