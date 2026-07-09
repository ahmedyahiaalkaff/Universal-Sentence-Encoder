import torch
import torch.nn.functional as F
import torch.nn as nn
import math

def calculate_sentences_word_to_index(vocabulary, sentences, word2idx):
  wordidxs = []
  max_length = 0
  for sentence in sentences:
    max_length = max(max_length, len(sentence.split()))
  for sentence in sentences:
    wordidx = torch.tensor([word2idx[w.strip().lower()] if w.strip().lower() in word2idx else word2idx['[UNK]'] for w in sentence.split()])
    wordidx = F.pad(wordidx, (0, max_length-len(wordidx)), value=word2idx['[UNK]'])
    wordidxs.append(wordidx)
  return wordidxs, max_length

class TransformerEncoderBlock(nn.Module):
    """Single transformer encoder block: multi-head attention + FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        # Multi-head self-attention with residual connection
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Feedforward with residual connection
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding from Vaswani et al. (2017)."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerSentenceEncoder(nn.Module):
    """
    Transformer-based Universal Sentence Encoder (Section 3.1).

    Uses the encoding sub-graph of the Transformer architecture.
    Sentence embedding = element-wise sum of token representations / √(length).
    """

    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, max_len=60, dropout=0.1, word2idx=None, vocabulary=None):
        super().__init__()
        self.word2idx = word2idx
        self.vocabulary = vocabulary
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, input_ids, lengths):
        """
        Args:
            input_ids: (batch, seq_len) token indices
            lengths: (batch,) actual sentence lengths
        Returns:
            (batch, d_model) sentence embeddings
        """
        # Create padding mask: True where padded
        pad_mask = (input_ids == 0)  # (batch, seq_len)

        # Token embedding scaled by √d_model (Vaswani et al., 2017)
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # Pass through transformer encoder layers
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)

        # Element-wise sum of token representations (paper Section 3.1)
        # Zero out padding positions before summing
        mask = (~pad_mask).unsqueeze(-1).float()  # (batch, seq_len, 1)
        x = x * mask
        sentence_emb = x.sum(dim=1)  # (batch, d_model)

        # Divide by √(sentence_length) as described in the paper footnote 3
        lengths_tensor = torch.tensor(lengths, dtype=torch.float, device=sentence_emb.device)
        sentence_emb = sentence_emb / torch.sqrt(lengths_tensor).unsqueeze(-1)

        return sentence_emb

    def get_embeddings(self, sentences, lengths):
      indices, _ = calculate_sentences_word_to_index(self.vocabulary, sentences, self.word2idx)
      indices = torch.stack(indices)
      embeddings = self.forward(indices, lengths) 
      return embeddings.detach().numpy()