import pandas as pd
import random

# Seed for reproducibility
random.seed(42)

# Keywords for each priority level
low_keywords = [
    "question about", "how do i", "general inquiry", "information request",
    "where can i find", "documentation", "tutorial", "guide needed",
    "clarification", "help understanding", "faq", "curious about"
]

medium_keywords = [
    "feature not working", "issue with", "problem accessing", "bug found",
    "error message", "unexpected behavior", "slow performance", "login issue",
    "can't upload", "display problem", "sync issue", "notification not working"
]

high_keywords = [
    "system down", "critical failure", "data loss", "security breach",
    "cannot access account", "payment failed", "service outage", "urgent",
    "emergency", "complete failure", "production down", "data corruption", "transaction failed"
]

low_templates = [
    "I have a {0}, can someone help?",
    "{0} the new feature",
    "Quick {0}",
    "Need {0} on dashboard",
    "Simple {0} about settings"
]

medium_templates = [
    "Experiencing {0} in my account",
    "There's a {0} that needs attention",
    "{0} since yesterday",
    "Getting {0} when trying to save",
    "Multiple users reporting {0}"
]

high_templates = [
    "{0}! Need immediate assistance",
    "URGENT: {0} affecting all users",
    "{0} - critical issue",
    "Production {0}, please help ASAP",
    "{0} causing business disruption"
]

# Generate data
data = []
id_counter = 1

# Generate Low priority tickets (400 samples)
for _ in range(500):
    keyword = random.choice(low_keywords)
    template = random.choice(low_templates)
    text = template.format(keyword)
    data.append({'id': id_counter, 'text': text, 'priority': 'Low'})
    id_counter += 1

# Generate Medium priority tickets (400 samples)
for _ in range(500):
    keyword = random.choice(medium_keywords)
    template = random.choice(medium_templates)
    text = template.format(keyword)
    data.append({'id': id_counter, 'text': text, 'priority': 'Medium'})
    id_counter += 1

# Generate High priority tickets (400 samples)
for _ in range(500):
    keyword = random.choice(high_keywords)
    template = random.choice(high_templates)
    text = template.format(keyword)
    data.append({'id': id_counter, 'text': text, 'priority': 'High'})
    id_counter += 1

# Shuffle data
df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
df.to_csv('./data/training_data.csv', index=False)
print(f"Generated {len(df)} training samples")
print(df['priority'].value_counts())
