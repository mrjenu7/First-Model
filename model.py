import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


#1. Load and inspect data 
df = pd.read_csv('netflix_titles.csv')



print("Original Shape: ", df.shape)
#print(df.head())
#print(df.info())
print("Nulls per columns:\n", df.isnull().sum())
#print(df['date_added'].head(20))
#print(df['date_added'].unique())

#2. Preprocess
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
df['year_added'] = df['date_added'].dt.year

df = df[['type', 'director','country', 'rating', 'duration', 'year_added']]
df = df.drop('director', axis=1)

def extract_duration(dur):
    if pd.isna(dur):
        return 0
    
    parts = dur.split()

    if len(parts) > 0 and parts[0].isdigit():
        return int(parts[0])
    return 0

df['duration_numeric'] = df['duration'].apply(extract_duration)
df = df.drop('duration', axis=1)

df['year_added'] = df['year_added'].fillna(df['year_added'].median())



df['type_encoded'] = df['type'].map({'Movie':1, 'TV Show': 0})
df = df.drop('type', axis = 1)

df = pd.get_dummies(df, columns=['rating', 'country'], drop_first=True)

df = df.dropna()

print("After Preprocessing shape:", df.shape)
print("Sample data:\n", df.head())

X = df.drop('type_encoded', axis=1)
y = df['type_encoded']

print("X dtypes:\n", X.dtypes)
assert X.select_dtypes(include=['object']).empty, "X contains non-numeric columns!"

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, 'netflix_model.joblib')
print("Model Saved as 'netflix_model.joblib")
#print(df.head())

