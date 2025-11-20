import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import re
import pickle
import os
from train_model import clean_text, train_model

def predict(input_file, output_file):
    # Load model and vectorizer
    with open('./data/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('./data/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    # Load input data
    df = pd.read_csv(input_file)
    
    # Clean text
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Vectorize
    X = vectorizer.transform(df['clean_text'])
    
    # Predict
    df['priority'] = model.predict(X)
    probabilities = model.predict_proba(X)
    df['score'] = probabilities.max(axis=1)
    
    # Save results
    df[['id', 'text', 'priority', 'score']].to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Predict ticket priority')

    parser.add_argument(
        '--input',
        default='./data/input_tickets.csv',
        help='Input CSV file (default: ./data/input_tickets.csv)'
    )

    parser.add_argument(
        '--output',
        default='./data/predicted_tickets.csv',
        help='Output CSV file (default: ./data/predicted_tickets.csv)'
    )

    parser.add_argument(
        '--train',
        action='store_true',
        help='Train model first'
    )

    args = parser.parse_args()

    # Train if requested or model doesn't exist
    if args.train or not os.path.exists('model.pkl'):
        train_model()

    predict(args.input, args.output)


if __name__ == "__main__":
    main()

