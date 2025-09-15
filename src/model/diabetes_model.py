import pickle
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load Diabetes data and split into train/test sets
data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)
print("Data loaded and split into train/test sets")
# Train a Random Forest regressor
reg = RandomForestRegressor(random_state=42)
reg.fit(X_train, y_train)
print("Model trained successfully")
# Save the trained model to a file
with open('artifacts\\diabetes_model.pkl', 'wb') as f:
    pickle.dump(reg, f)
print("Model saved to 'diabetes_model.pkl'")