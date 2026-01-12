from transformers import pipeline

# 1. Load zero-shot classification pipeline
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# 2. Define your custom labels
labels = ["school", "gaming", "AI", "sports", "music"]

# 3. Some example texts
texts = [
    "I have a math test tomorrow and I still need to finish my homework.",
    "Been grinding ranked all night on my favorite FPS.",
    "I'm training a neural network on my new GPU and it's really fast.",
    "We played basketball after class and I hit a crazy three.",
    "Listening to this new album while I code."
]

for t in texts:
    result = classifier(t, candidate_labels=labels)
    top_label = result["labels"][0]
    top_score = result["scores"][0]
    print(f"Text: {t}")
    print(f"  → {top_label} (confidence: {top_score:.3f})")
    print()
