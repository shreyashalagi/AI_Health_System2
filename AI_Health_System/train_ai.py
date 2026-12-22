import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle, os

# Dummy Data for 5 states: Healthy, Diabetes, Hypertension, Flu, Malaria
data = {
    'fever': [0, 1, 0, 1, 1], 'cough': [0, 0, 0, 1, 1],
    'fatigue': [0, 1, 1, 1, 1], 'high_bp': [0, 0, 1, 0, 0],
    'sugar': [0, 1, 0, 0, 0], 
    'result': ['Healthy', 'Diabetes', 'Hypertension', 'Flu', 'Malaria']
}
df = pd.DataFrame(data)

print(df)

model = RandomForestClassifier().fit(df.drop('result', axis=1), df['result'])

os.makedirs('model', exist_ok=True)
with open('model/model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model created successfully!")

