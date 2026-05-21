import pandas as pd
import pickle
 
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
 
 
 
df = pd.read_csv("spam_nb (1).csv")
 
# Features
X = df[['EmailLength', 'Links', 'SpamWords']]
 
# Target
y = df['Spam']
 
# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
 
# Train Model
model = GaussianNB()
model.fit(X_train, y_train)
 
# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)
 
# Save Model
pickle.dump(model, open("model.pkl", "wb"))
 
print("Model Saved Successfully!")
 