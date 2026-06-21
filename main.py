import pandas as pd

df = pd.read_csv('train.csv')

print(df.head())
print(df.info())

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

print(df[['Sex']].head)

rata_umur = df['Age'].mean()
df['Age'] = df['Age'].fillna(rata_umur)

print(df[['Age']].info())

df = df.drop(['Name', 'Ticket', 'Cabin'], axis=1)

df = df.dropna(subset=['Embarked'])

df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print(df.info())

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

prediksi = model.predict(X_test)

akurasi = accuracy_score(y_test, prediksi)
print(f"Akurasi Model AI: {akurasi * 100:.2f}%")