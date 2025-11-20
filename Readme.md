# Ticket Priority Classification System

A minimal text classification pipeline that automatically labels support tickets as `Low`, `Medium`, or `High` priority.

---

## Setup

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Generate training data:**
```bash
python generate_data.py
```

**3. Train the model:**
```bash
python train_model.py
```

---

## Usage

**Predict priorities for new tickets:**
```bash
python predict_priority.py
```

**Input format** (`tickets.csv`):
```
id,text
1,how do i reset my password
2,critical system outage entire team down
3,dashboard not loading properly
```

**Output format** (`labeled.csv`):
```
id,text,priority,score
1,how do i reset my password,Low,0.92
2,critical system outage entire team down,High,0.88
3,dashboard not loading properly,Medium,0.85
```

---

## How It Works

**Model:** Logistic Regression with TF-IDF features

**Process:**
1. Clean text (lowercase, remove special characters)
2. Convert to TF-IDF vectors (top 500 features, English stopwords removed)
3. Classify into Low/Medium/High priority
4. Return prediction with confidence score

**Training data:** 1,500 synthetic tickets (500 per class)
---

## Test Example

**Create a test file** (`test_tickets.csv`):
```
id,text
1,how to reset password
2,entire system crashed urgent help needed
3,upload feature running slow
```

**Run prediction:**
```bash
python predict_priority.py --input test_tickets.csv --output results.csv
```

---

## Limitations & Fairness Considerations

**Language Bias:**
- Model trained only on English text
- Will perform poorly on non-English tickets
- May misclassify tickets with heavy jargon or slang

**Word Bias:**
- Keywords like "urgent", "critical", "down" strongly influence High priority
- Polite phrasing may be misclassified as Low priority even if urgent
- Technical terminology varies by domain

**Training Data:**
- Synthetic templates may not capture real-world complexity
- Limited vocabulary coverage (only 15 templates per class)
- May not generalize to different business contexts

---