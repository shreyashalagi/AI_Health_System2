from sklearn.linear_model import LogisticRegression
import numpy as np

# Training data
X = np.array([
    [1],
    [2],
    [3],
    [4]
])

# Output labels
y = np.array([0, 0, 1, 1])

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict
prediction = model.predict([[3]])

print("Prediction:", prediction)