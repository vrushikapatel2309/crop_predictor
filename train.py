import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

print("Loading dataset...")
# 1. Load the dataset
df = pd.read_csv('Crop_Predictor_Ultimate_Dataset.csv')

# 2. Preprocessing
print("Preparing data...")
le = LabelEncoder()
df['Land_Type_Encoded'] = le.fit_transform(df['Land_Type'])

X = df[['Land_Type_Encoded', 'pH_Value', 'Rainfall_mm', 'Moisture_pct', 
        'Temperature_C', 'Humidity_pct', 'Nitrogen_N', 'Phosphorus_P', 'Potassium_K', 'Acres']]
y = df['Best_Crop']

# 3. TRAIN / TEST SPLIT (This is how we check accuracy!)
# We keep 80% for training the AI, and 20% for testing the AI
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Model
print("Training the Random Forest Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
# Notice we are only training it on the 80% (X_train, y_train)
model.fit(X_train, y_train) 

# 5. CHECK ACCURACY
print("Calculating Accuracy...")
# Make the model guess the answers for the 20% it hasn't seen
y_prediction = model.predict(X_test)
# Compare its guesses to the actual real answers
accuracy = accuracy_score(y_test, y_prediction)

print("=======================================")
print(f"🎯 MODEL ACCURACY: {accuracy * 100:.2f}%")
print("=======================================")

# 6. Save the Model
print("Saving files...")
pickle.dump(model, open('crop_model.pkl', 'wb'))
pickle.dump(le, open('label_encoder.pkl', 'wb'))

print("✅ Training complete! Models are saved and ready for the web app.")