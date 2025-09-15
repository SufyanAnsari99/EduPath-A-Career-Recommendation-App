import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# Sample training data (replace this with your own CSV if you have one)
data = {
    'Mathematics': [85, 70, 60, 40, 90, 65, 55, 30, 75, 82],
    'Physics': [80, 65, 58, 35, 88, 60, 50, 25, 72, 85],
    'Chemistry': [78, 60, 55, 30, 84, 58, 45, 20, 70, 83],
    'Biology': [60, 80, 70, 85, 40, 55, 65, 90, 50, 45],
    'Computer Science': [95, 70, 65, 40, 99, 85, 60, 30, 80, 91],
    'English': [75, 80, 72, 60, 68, 78, 70, 58, 77, 82],
    'Economics': [55, 60, 65, 70, 50, 75, 80, 85, 90, 95],
    'Geography': [45, 50, 55, 60, 65, 70, 75, 80, 85, 90],
    'History': [35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
    'Psychology': [65, 70, 75, 80, 85, 90, 95, 60, 55, 50],
    'Career': [
        'Data Scientist', 'Engineer', 'Doctor', 'Doctor',
        'Software Developer', 'Data Analyst', 'Economist', 'Psychologist',
        'Professor', 'Software Developer'
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Features and labels
X = df.drop('Career', axis=1)
y = df['Career']

# Model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save the model
joblib.dump(model, 'career_model.pkl')

print("Model trained and saved as career_model.pkl")
