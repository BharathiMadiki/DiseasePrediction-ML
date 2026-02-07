import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from disease_data import symptoms, diseases

# Create DataFrame
data = pd.DataFrame({
    "Symptoms": symptoms,
    "Disease": diseases
})

# Convert text symptoms into numbers
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(data["Symptoms"])
y = data["Disease"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train the model
model = MultinomialNB()
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Test with new symptoms
new_symptoms = ["fever cough headache"]


new_vector = vectorizer.transform(new_symptoms)
prediction = model.predict(new_vector)

print("Predicted Disease:", prediction[0])
