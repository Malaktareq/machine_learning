import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

#------------encoding------------------------------
#-----grouping company column----------------------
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
df.drop('Company', axis=1 , inplace= True)
print(df.info())
# The 'Model' column contains hundreds of unique car model names.
# Encoding it would create too many columns and add noise.
# We already grouped car manufacturers into company segments (Economy, MidRange, Luxury, Utility),
# which captures the price/category patterns far better than raw model names.
# Therefore, 'Model' is dropped to keep the dataset simple and avoid high dimensionality.
df.drop('Model', axis=1 , inplace= True)
# for engine column I decide to use one hot encode----------------
#-------------check colloration-----------------
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
