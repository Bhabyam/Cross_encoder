import gradio as gr
import torch
from transformers import AutoTokenizer

from minizerank import CrossEncoderReranker


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading Mini Cross-Encoder model...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

try:
    model = CrossEncoderReranker.from_pretrained("models/minizerank.pt").to(DEVICE)
    print("Model loaded.")
except FileNotFoundError:
    print("No trained model found. Using random init for demo.")
    model = CrossEncoderReranker(
        vocab_size=tokenizer.vocab_size,
        embed_size=384,
        num_layers=6,
        num_heads=6
    ).to(DEVICE)


def rerank_documents(query: str, documents: str, top_k: int = 5):
    if not query.strip():
        return "Please enter a query."

    doc_list = [d.strip() for d in documents.strip().split("\n") if d.strip()]

    if len(doc_list) == 0:
        return "Please enter at least one document."

    scores = model.score(query, doc_list, tokenizer)
    ranked = sorted(zip(doc_list, scores), key=lambda x: x[1], reverse=True)

    output = f"**Query:** {query}\n\n"
    output += f"**Top {min(top_k, len(ranked))} results:**\n\n"

    for i, (doc, score) in enumerate(ranked[:top_k], 1):
        output += f"**{i}. Score: {score:.3f}**\n"
        output += f"{doc}\n\n"

    return output


demo = gr.Interface(
    fn=rerank_documents,
    inputs=[
        gr.Textbox(label="Query", placeholder="What is machine learning?"),
        gr.TextArea(
            label="Documents (one per line)",
            placeholder="Machine learning is a field of AI...\nDeep learning uses neural networks...",
            lines=8
        ),
        gr.Slider(1, 10, value=5, step=1, label="Show top K")
    ],
    outputs=gr.Markdown(label="Reranked Results"),
    title="Mini Cross-Encoder Reranker",
    description="Small from-scratch cross-encoder for reranking. Same idea used in production RAG systems.",
    examples=[
        [
            "What is the capital of France?",
            "Paris is the capital of France.\nFrance is a country in Europe.\nThe Eiffel Tower is in Paris.\nLondon is the capital of UK.",
            4
        ],
        [
            "How to learn Python programming?",
            "Python is a popular programming language.\nStart with basic syntax and data structures.\nBuild small projects to practice.\nThe weather is sunny today.",
            3
        ]
    ]
)

if __name__ == "__main__":
    demo.launch(share=False)
