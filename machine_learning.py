import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

#----------load the cleaned file---------------
df = pd.read_csv("clean_car_data.csv")
#------------split data to avoid leakage------------
X = df.drop('Price ($)', axis=1)
y = df['Price ($)']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#------------Identify column types------------------------------
numeric_cols = ["Annual Income"]
categorical_cols = ["Transmission","Body Style","Company_Type"]

preprocessor = ColumnTransformer(transformers=[("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),]
        ,remainder="drop")
#-------------build the pipeline-------------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("rf", RandomForestRegressor(n_estimators=200, random_state=42))
])
#----------------------fit the model---------------------
model.fit(X_train, y_train)
#-----------------predict on test data------------------
y_pred = model.predict(X_test)
#----------------Evalute-----------------------------
print("evaluate RandomForest")
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R² :", r2)
#---------------------------try XGBOOST--------------------
print("evaluate XGB:")
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("xgb", XGBRegressor(
        n_estimators=400,      # number of trees
        learning_rate=0.05,    # how fast it learns
        max_depth=6,           # depth of trees
        subsample=0.9,         # use 90% of rows per tree
        colsample_bytree=0.9,  # use 90% of columns per tree
        random_state=42,
        objective="reg:squarederror"  # regression loss
    ))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R² :", r2)

