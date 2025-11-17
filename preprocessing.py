import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
#----------load the cleaned file---------------
df = pd.read_csv("clean_car_data.csv")
#------------split data to avoid leakage------------
X = df.drop('Price ($)', axis=1)
y = df['Price ($)']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#------------encoding------------------------------


#-------------check colloration-----------------
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
