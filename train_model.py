import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle
import os

# Generate dummy dataset with 10 features and multi-career labels
X = np.random.randint(1, 11, (100, 10))  # 100 rows, 10 features

# Assign careers based on sample logic
y = []
for row in X:
    if row[0] > 7 and row[5] > 7:
        y.append("Software Engineer, Data Scientist")
    elif row[2] > 7 and row[3] > 6:
        y.append("Doctor, Biologist")
    elif row[6] > 7:
        y.append("Historian, Writer")
    elif row[8] > 6:
        y.append("Economist, Analyst")
    else:
        y.append("Artist, Designer")

# Convert to DataFrame
df = pd.DataFrame(X, columns=[f"subject{i+1}" for i in range(10)])
df["career"] = y

# Train model
X_train = df.drop("career", axis=1)
y_train = df["career"]

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
os.makedirs("model", exist_ok=True)
with open("model/career_model.pkl", "wb") as f:
    pickle.dump(model, f)
