
from USD.Transformer.Transformer import TransformerSentenceEncoder
from USD.Tasks.STS import run, sentences, load_training_dataset, heatmap
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch
import math
import matplotlib.pyplot as plt
import numpy as np

# prepare dataset
print("Loading dataset...")
word2idx, vocabulary, vocab_size, df = load_training_dataset()
sentences1 = df.loc[:, 'sentence1'].values
sentences2 = df.loc[:, 'sentence2'].values
scores = df.loc[:, 'score'].values
print("sentences1.shape", sentences1.shape)
print("sentences2.shape", sentences2.shape)
print("scores.shape", scores.shape)

# loading the model
print("Loading the model ...")
model = TransformerSentenceEncoder(
    vocab_size=vocab_size,
    d_model=512,
    n_heads=8,
    n_layers=2,      # Paper uses 6, reduced for training speed
    d_ff=1024,        # Paper uses 2048
    max_len=60,
    dropout=0.1,
    word2idx=word2idx,
    vocabulary=vocabulary
)
model.load_state_dict(torch.load("Transformer_enc.pth"))




if __name__ == "__main__":
  sims = run(model.get_embeddings, transformer=True)
  fig, ax = plt.subplots()

  im, cbar = heatmap(np.array(sims), sentences, sentences, ax=ax,
                    cmap="YlOrBr", cbarlabel="similarity score")
  # im, cbar = heatmap(np.array(sims), STS.sentences, STS.sentences)
  # texts = annotate_heatmap(im, valfmt="{x:.1f} t")

  fig.tight_layout()
  plt.savefig('heatmap_transformer_encoder.png')
  plt.show()
