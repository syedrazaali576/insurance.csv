# MedicalCost(insurance) Prediction using Random Forest + RandomizedSearchCV

import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from scipy.stats import randint

data = pd.read_csv("insurance.csv")

print(data.head())
print(data.shape)

# print(data.describe)

# Encode Categorical Columns

le = LabelEncoder()
for col in ['sex', 'smoker', 'region']:
    data[col] = le.fit_transform(data[col])


# Split Dataset

X = data.drop('charges', axis=1)
y = data['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define Random Forest + RandomizedSearchCV #(model tuning and training)

param_dist = {
    'n_estimators': randint(50, 200),
    'max_depth': randint(2, 10),
    'min_samples_split': randint(2, 10),
    'min_samples_leaf': randint(1, 5)
}

rf = RandomForestRegressor(random_state=42)

random_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)


# Evaluate

best_model = random_search.best_estimator_
print("Best Parameters:", random_search.best_params_)

y_pred = best_model.predict(X_test)
print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))


# Take Input from User & Predict

# --- Take user inputs ---
print("Enter details to predict medical cost:")

age = int(input("Age: "))
sex = input("Sex (male/female): ").lower()
bmi = float(input("BMI: "))
children = int(input("Number of children: "))
smoker = input("Smoker (yes/no): ").lower()
region = input("Region (northeast/northwest/southeast/southwest): ").lower()

# --- Convert categorical inputs to numeric (same encoding as training) ---
sex = 1 if sex == 'male' else 0
smoker = 1 if smoker == 'yes' else 0

region_map = {
    'northeast': 0,
    'northwest': 1,
    'southeast': 2,
    'southwest': 3
}
region = region_map.get(region, 0)

# --- Make prediction ---

new_sample = [[age, sex, bmi, children, smoker, region]]
predicted_cost = best_model.predict(new_sample)

print("\n Predicted Medical Cost(insurance cost): ₹{:.2f}".format(predicted_cost[0]))
