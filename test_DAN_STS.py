
from USD.DAN.DAN import DAN_enc_2
from USD.Tasks.STS import run, sentences, load_training_dataset, heatmap
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
import math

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
model = DAN_enc_2(vocab_size, 512, word2idx, vocabulary)
model.load_state_dict(torch.load("DAN_enc_2.pth"))


if __name__ == "__main__":
  sims = run(model.get_embeddings_for_sentences)
  fig, ax = plt.subplots()

  im, cbar = heatmap(np.array(sims), sentences, sentences, ax=ax,
                    cmap="YlOrBr", cbarlabel="similarity score")
  # im, cbar = heatmap(np.array(sims), STS.sentences, STS.sentences)
  # texts = annotate_heatmap(im, valfmt="{x:.1f} t")

  fig.tight_layout()
  plt.savefig('heatmap_dan_encoder.png')
  plt.show()
