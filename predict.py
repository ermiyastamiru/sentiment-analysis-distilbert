"""Run the fine-tuned model on new text.

    python predict.py "This movie was surprisingly good!"
"""
import sys

from transformers import pipeline

classifier = pipeline("text-classification", model="sentiment-model")

if __name__ == "__main__":
    texts = sys.argv[1:] or ["I loved it.", "Worst purchase ever."]
    for text, result in zip(texts, classifier(texts)):
        print(f"{result['label']:<9} {result['score']:.3f}  {text}")
