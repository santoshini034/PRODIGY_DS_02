import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#load dataset andcheck few rows
df = pd.read_csv('train.csv')
print(df.head())

#find missing values
print("-----------------------------------null values----------------------------------------")
print(df.isnull())
print('-----------------------------------describe--------------------------------------------')
print(df.describe())
print('-----------------------------------shape--------------------------------------------')
print(df.shape)
print('-----------------------------------info------------------------------------------------')
print(df.info())

# Fill missing Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Create new binary feature for Cabin info
df['HasCabin'] = df['Cabin'].notnull().astype(int)

# Drop less useful columns
cleaned_df = df.drop(columns=['PassengerId','Name','Ticket','Cabin'])
print(cleaned_df.head())


# Survival count
sns.countplot(x='Survived', data=cleaned_df)
plt.title("Survival Count")
plt.show()

# Survival by Gender
sns.countplot(x='Sex', hue='Survived', data=cleaned_df)
plt.title("Survival by Gender")
plt.show()

# Survival by Passenger Class
sns.countplot(x='Pclass', hue='Survived', data=cleaned_df)
plt.title("Survival by Class")
plt.show()

# Age distribution vs Survival
sns.histplot(data=cleaned_df, x="Age", hue="Survived", bins=30, kde=True)
plt.title("Age Distribution vs Survival")
plt.show()

# Fare vs Survival
sns.histplot(data=cleaned_df, x="Fare", hue="Survived", bins=40, kde=True)
plt.title("Fare vs Survival")
plt.show()

# Embarked vs Survival
sns.countplot(x='Embarked', hue='Survived', data=cleaned_df)
plt.title("Survival by Port of Embarkation")
plt.show()

# Cabin availability vs Survival
sns.countplot(x='HasCabin', hue='Survived', data=cleaned_df)
plt.title("Survival by Cabin Info")
plt.show()
