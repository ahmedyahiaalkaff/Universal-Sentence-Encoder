
import numpy as np
import math
from datasets import load_dataset
import pandas as pd
import torch

sentences = [
        "I like my phone.",
        "Your cellphone looks great.",
        "Will it snow tomorrow?",
        "Hurricanes have hit the USA.",
        "How old are you?",
        "What is your age?",
    ]

def run(encoder, transformer=False):
  print("Embedding sentences ...")
  if transformer:
    embeddings = encoder(sentences, lengths=torch.tensor([len(s.split()) for s in sentences]))
  else:
    embeddings = encoder(sentences)
  print("embeddings.shape", embeddings.shape)
  similarities = []
  print("Calculating similarities ...")
  for i in range(len(sentences)):
      similarities.append([])
      for j in range(len(sentences)):
          sim = calculate_similarity(embeddings[i], embeddings[j])
          similarities[i].append(sim)

  return similarities



def calculate_similarity(sentence1, sentence2):
  cos_sim = round(np.dot(sentence1, sentence2) / (np.linalg.norm(sentence1) * np.linalg.norm(sentence2)),2)
  return 1 - (math.acos(cos_sim) / math.pi)


def load_training_dataset():
  """
  Load STS-B dataset and return the word2idx dictionary, vocabulary size, and the training dataframe.    
  """
  # Load the standard English STS-B dataset
  dataset = load_dataset("mteb/stsbenchmark-sts")
  sentences_set1 = set(dataset['train']['sentence1'])
  sentences_set2 = set(dataset['train']['sentence2'])
  sentences_set = set()
  sentences_set = sentences_set.union(sentences_set1, sentences_set2)
  # sentences_size = len(sentences_set)
  # sentence2idx = dict(zip(sentences_set, range(len(sentences_set))))
  vocabulary = set()
  for sentence in sentences_set:
      for word in sentence.split(" "):
        if word.strip() != '':
          vocabulary.add(word.lower())
  vocabulary.add('[UNK]')

  word2idx = {word: i for i, word in enumerate(vocabulary)}
  word2idx['[UNK]'] = len(word2idx)-1
  vocab_size = len(word2idx)
  df = dataset['train'].to_pandas()
  df['score'] = df['score']/df['score'].max()
  df = df.sample(frac=1).reset_index(drop=True)
  return word2idx, vocabulary, vocab_size, df

def heatmap(data, row_labels, col_labels, ax=None,
            cbar_kw=None, cbarlabel="", **kwargs):
    """
    Create a heatmap from a numpy array and two lists of labels.

    Parameters
    ----------
    data
        A 2D numpy array of shape (M, N).
    row_labels
        A list or array of length M with the labels for the rows.
    col_labels
        A list or array of length N with the labels for the columns.
    ax
        A `matplotlib.axes.Axes` instance to which the heatmap is plotted.  If
        not provided, use current Axes or create a new one.  Optional.
    cbar_kw
        A dictionary with arguments to `matplotlib.Figure.colorbar`.  Optional.
    cbarlabel
        The label for the colorbar.  Optional.
    **kwargs
        All other arguments are forwarded to `imshow`.
    """

    if ax is None:
        ax = plt.gca()

    if cbar_kw is None:
        cbar_kw = {}

    # Plot the heatmap
    im = ax.imshow(data, **kwargs)

    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax, **cbar_kw)
    cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")

    # Show all ticks and label them with the respective list entries.
    ax.set_xticks(range(data.shape[1]), labels=col_labels,
                  rotation=-30, rotation_mode="anchor")
    ax.set_yticks(range(data.shape[0]), labels=row_labels)

    # Let the horizontal axes labeling appear on top.
    ax.tick_params(top=True, bottom=False,
                   labeltop=True, labelbottom=False)

    # Turn spines off and create white grid.
    ax.spines[:].set_visible(False)

    ax.set_xticks(np.arange(data.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar