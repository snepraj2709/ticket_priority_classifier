import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def clean_text(text):
    """Basic text cleaning"""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def train_model():
    # Load training data
    df = pd.read_csv('./data/training_data.csv')
    
    # Clean text
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['priority'], test_size=0.2, random_state=42
    )
    
    # Vectorize
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    X_train_vector = vectorizer.fit_transform(X_train)
    X_test_vector = vectorizer.transform(X_test)
    
    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vector, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_vector)
    print("Model Performance:")
    print(classification_report(y_test, y_pred))
    
    # Save model and vectorizer
    joblib.dump(model, './data/model.pkl')
    joblib.dump(vectorizer, './data/vectorizer.pkl')
    print("\nModel saved to model.pkl")
    print("Vectorizer saved to vectorizer.pkl")
def main():
    train_model()

if __name__ == '__main__':
    main()