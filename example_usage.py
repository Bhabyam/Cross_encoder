from minizerank import CrossEncoderReranker
from transformers import AutoTokenizer


def main():
    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    try:
        model = CrossEncoderReranker.from_pretrained("models/minizerank.pt")
    except FileNotFoundError:
        print("No saved model found. Using random weights for now.")
        model = CrossEncoderReranker(vocab_size=tokenizer.vocab_size)

    query = "What is the best way to learn machine learning?"

    documents = [
        "Start with Python and statistics, then study supervised learning algorithms.",
        "Machine learning is a subset of artificial intelligence.",
        "The weather is very nice in California during summer.",
        "Build projects and participate in Kaggle competitions to gain practical experience.",
        "Deep learning uses neural networks with many layers."
    ]

    print(f"\nQuery: {query}\n")
    print("Scoring documents...\n")

    scores = model.score(query, documents, tokenizer)

    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

    print("Ranked results (best first):\n")
    for i, (doc, score) in enumerate(ranked, 1):
        print(f"{i}. Score: {score:.3f}")
        print(f"   {doc}\n")


if __name__ == "__main__":
    main()
