import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('car_data.csv')
print("info:",df.info())
print("NUll check:\n",df.isnull().sum())
# there is one null value
df.dropna(inplace=True)
print("check after drop :", df.isnull().sum().sum())
#-------------check Duplicates--------------------
print("car duplicate for car id : ",df['Car_id'].duplicated().sum())
print("Rows Duplicate :", df.duplicated().sum())
#----------------fix engine column-------------
print("values in Engine column : ",df['Engine'].value_counts())
df.replace({'Â' : ' '}, regex=True,inplace=True)
print("values in Engine column after fixing :",df['Engine'].value_counts())
#---------------check gender-----------------
print("Gender values:",df['Gender'].nunique())
print(df['Gender'].unique())
# all is good for gender 
#--------------------fix data type-----------------
df['Date'] = pd.to_datetime(df['Date'])
df['Phone'] = df['Phone'].astype('string')
# -------------checking outliers -----------------
sns.boxplot(data =df['Annual Income'])
print(df['Annual Income'].max())
print(df['Annual Income'].min())
plt.show()   
sns.boxplot(data = df['Price ($)'])
plt.show()   
#----fix the outliers in income and price--------
q1 = df['Annual Income'].quantile(0.25)
q3 = df['Annual Income'].quantile(0.75)
iqr = q3 -q1
upper_bound = q3 + 1.5 * iqr
print("upper bound for annual income =", upper_bound)
lower_bound = q1 - 1.5 * iqr
print("lower bound for annual income = ", lower_bound)
df['Annual Income'] = np.where(df['Annual Income'] > upper_bound, upper_bound,df['Annual Income'])
df['Annual Income'] = np.where(df['Annual Income'] < lower_bound, lower_bound,df['Annual Income'])
q1 = df['Price ($)'].quantile(0.25)
q3 = df['Price ($)'].quantile(0.75)
print("min price = ",df['Price ($)'].min())
iqr = q3 -q1
upper_bound = q3 + 1.5 * iqr
print("upper bound for Price ($) =", upper_bound)
lower_bound = q1 - 1.5 * iqr
print("lower bound for Price ($) = ", lower_bound)
df['Price ($)'] = np.where(df['Price ($)'] > upper_bound, upper_bound,df['Price ($)'])
df['Price ($)'] = np.where(df['Price ($)'] < lower_bound, lower_bound,df['Price ($)'])
# #---------checking after fixing------------------
sns.boxplot(data =df['Annual Income'])
plt.show()   
sns.boxplot(data = df['Price ($)'])
plt.show() 
#----------checking distribution---------------
sns.histplot(df['Annual Income'])
plt.title("histplot for Annual Income")
plt.show()
sns.histplot(df['Price ($)'])
plt.title("histplot for Price")
plt.show()
#---------apply transformation-----------------
df['Annual Income'] = np.log1p(df['Annual Income'])
df['Price ($)'] = np.log1p(df['Price ($)'])
sns.histplot(df['Annual Income'])
plt.title("Annual income after transformation")
plt.show()
sns.histplot(df['Price ($)'])
plt.title("Price after transformation")
plt.show()
#-----------drop te unnecessary columns------------
df.drop('Gender',axis=1, inplace=True)
df.drop('Car_id',axis=1, inplace=True)
df.drop('Color',axis=1, inplace=True)
df.drop('Customer Name',axis=1, inplace=True)
df.drop('Dealer_No ',axis=1, inplace=True)
df.drop('Dealer_Region',axis=1, inplace=True)
df.drop('Dealer_Name',axis=1, inplace=True)
df.drop('Phone',axis=1, inplace=True)
df.drop('Date',axis=1, inplace=True)
#----------grouping company column to use it later in encoding part-------
#----create mapping dictionary-------------------------
brand_group = {
    'Toyota': 'Economy','Honda': 'Economy','Hyundai': 'Economy',
    'Nissan': 'Economy','Kia': 'Economy','Mazda': 'Economy',
    'Subaru': 'Economy',
    
    'Ford': 'MidRange','Chevrolet': 'MidRange','Volkswagen': 'MidRange',
    'Chrysler': 'MidRange',
    
    'BMW': 'Luxury','Mercedes': 'Luxury','Audi': 'Luxury','Lexus': 'Luxury',
    'Infiniti': 'Luxury','Cadillac': 'Luxury','Acura': 'Luxury',
    
    'GMC': 'Utility','Ram': 'Utility','Dodge': 'Utility'
}
df['Company_Type'] = df['Company'].map(brand_group)
df['Company_Type'] = df['Company_Type'].fillna("Other")
df.drop('Company', axis=1 , inplace= True)
# The 'Model' column contains hundreds of unique car model names.
# Encoding it would create too many columns and add noise.
# We already grouped car manufacturers into company segments (Economy, MidRange, Luxury, Utility),
# which captures the price/category patterns far better than raw model names.
# Therefore, 'Model' is dropped to keep the dataset simple and avoid high dimensionality.
df.drop('Model', axis=1 , inplace= True)
temp_df = pd.get_dummies(df.copy(), drop_first=True)
sns.heatmap(temp_df.corr(),annot=True)
plt.title("Correlation Heatmap")
plt.show()
#-----------since transmission and engine have 1 colloration----
df.drop('Engine',axis=1,inplace=True)
print(df.info())
#---------saved the cleaned data------------
df.to_csv("clean_car_data.csv", index=False)


