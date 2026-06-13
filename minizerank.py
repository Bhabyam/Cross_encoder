import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import random
from tqdm import tqdm
from transformers import AutoTokenizer


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, drop=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.hdim = d_model // n_heads

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.scale = self.hdim ** -0.5

    def forward(self, x, mask=None):
        B, L, _ = x.shape
        q = self.wq(x).view(B, L, self.n_heads, self.hdim).transpose(1, 2)
        k = self.wk(x).view(B, L, self.n_heads, self.hdim).transpose(1, 2)
        v = self.wv(x).view(B, L, self.n_heads, self.hdim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, drop=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ff_dim)
        self.fc2 = nn.Linear(ff_dim, d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim=1536, drop=0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, drop)
        self.ff = FeedForward(d_model, ff_dim, drop)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class MiniEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_layers=6, n_heads=6,
                 ff_dim=1536, max_len=512, drop=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEmbedding(d_model, max_len)
        self.type_emb = nn.Embedding(2, d_model)
        self.drop = nn.Dropout(drop)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, ff_dim, drop)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        x = self.tok_emb(input_ids)
        x = self.pos_emb(x)

        if token_type_ids is not None:
            x = x + self.type_emb(token_type_ids)
        else:
            x = x + self.type_emb(torch.zeros_like(input_ids))

        x = self.drop(x)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
        else:
            mask = None

        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class CrossEncoderReranker(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_layers=6, n_heads=6,
                 ff_dim=1536, drop=0.1):
        super().__init__()
        self.encoder = MiniEncoder(vocab_size, d_model, n_layers, n_heads, ff_dim, drop=drop)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        hidden = self.encoder(input_ids, attention_mask, token_type_ids)
        cls = hidden[:, 0, :]
        return self.sigmoid(self.classifier(cls))

    @torch.no_grad()
    def score(self, query, documents, tokenizer, max_length=256, batch_size=32):
        self.eval()
        device = next(self.parameters()).device
        all_scores = []

        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            enc = tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                max_length=max_length,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )
            input_ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            token_type_ids = enc.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            batch_scores = self.forward(input_ids, mask, token_type_ids).squeeze(-1)
            all_scores.extend(batch_scores.tolist())

        return all_scores

    def save(self, path):
        import os, json
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)
        config = {
            "vocab_size": self.encoder.tok_emb.num_embeddings,
            "d_model": self.encoder.tok_emb.embedding_dim,
            "n_layers": len(self.encoder.layers),
            "n_heads": self.encoder.layers[0].attn.n_heads,
            "ff_dim": self.encoder.layers[0].ff.fc1.out_features,
        }
        config_path = path.replace(".pt", "_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        import json
        config_path = path.replace(".pt", "_config.json")
        try:
            with open(config_path) as f:
                config = json.load(f)
            config.update(kwargs)
        except FileNotFoundError:
            config = {"vocab_size": 30522, **kwargs}
        model = cls(**config)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model


class SyntheticDataset(Dataset):
    def __init__(self, tokenizer, num_samples=3000):
        self.tokenizer = tokenizer
        self.data = self._make_data(num_samples)

    def _make_data(self, n):
        pos = [
            ("What is the capital of France?", "Paris is the capital of France.", 1.0),
            ("Who wrote Harry Potter?", "J.K. Rowling wrote Harry Potter.", 1.0),
            ("Explain machine learning.", "Machine learning lets computers learn from data.", 1.0),
        ]
        neg = [
            ("What is the capital of France?", "The weather is nice today.", 0.0),
            ("Who wrote Harry Potter?", "Python is a programming language.", 0.0),
            ("Explain machine learning.", "I like eating pizza.", 0.0),
        ]
        samples = []
        for _ in range(n):
            q, d, label = random.choice(pos if random.random() > 0.5 else neg)
            samples.append((q, d, label))
        return samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        q, d, label = self.data[idx]
        enc = self.tokenizer(
            q, d,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float)
        }


def train(epochs=5, batch_size=16, lr=2e-5):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CrossEncoderReranker(vocab_size=tokenizer.vocab_size).to(device)
    dataset = SyntheticDataset(tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["label"].to(device)

            scores = model(input_ids, mask, token_type_ids).squeeze()
            loss = criterion(scores, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f}")

    model.save("models/minizerank.pt")
    return model


if __name__ == "__main__":
    train(epochs=3)
