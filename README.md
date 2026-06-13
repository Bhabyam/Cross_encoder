# Mini Cross-Encoder

Small from-scratch cross-encoder reranker for RAG.

I built this because I wanted to understand how rerankers actually work without just importing from Hugging Face. Most from-scratch tutorials stick to decoder-only models, so I figured I'd try making a small encoder version.

It's not meant to beat production models. It's just a clean, minimal implementation (~12-15M params) that you can actually read end to end.

## What's in here

Everything important is in `minizerank.py`:
- The full model (MiniEncoder + CrossEncoderReranker)
- Training loop with synthetic data
- `score()` method for inference
- `from_pretrained` / save helpers

There's also a tiny Gradio demo in `app.py` and a simple usage example in `example_usage.py`.

## Quick start

```bash
pip install -r requirements.txt

# Train on the toy dataset (just to check if everything runs)
python minizerank.py

# Try inference
python example_usage.py

# Or launch the web demo
python app.py
```

## Using it in your own code

```python
from minizerank import CrossEncoderReranker
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = CrossEncoderReranker.from_pretrained("models/minizerank.pt")

query = "What is the capital of France?"
docs = [
    "Paris is the capital of France.",
    "France is a country in Europe.",
    "The weather is nice today."
]

scores = model.score(query, docs, tokenizer)
print(scores)
```

## Notes

- The synthetic dataset in the code is tiny (just 6 patterns). The model will overfit it hard. Replace it with real data (MS MARCO etc.) if you want something useful.
- Token type embeddings are included — they help the model know which part is the query and which is the document.
- I added gradient clipping because training blew up a couple of times without it.

## Model details

- 6 layers, 6 heads, hidden size 384
- Sinusoidal positional embeddings
- GELU feed-forward
- Pre-layer norm
- [CLS] token pooling → small MLP head → sigmoid

Trained with binary cross-entropy.

If you're learning how cross-encoders work, this should be decent to study. If you're looking for something production-ready, use something like `cross-encoder/ms-marco-MiniLM-L6-v2` instead.

---

Made while trying to understand rerankers. Probably has rough edges.