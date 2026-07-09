
from USD.PreTrainedEncoder.encoder import load_pretrained_model
from USD.Tasks.STS import run, sentences, heatmap
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
  encoder = load_pretrained_model()
  print("Run similarity test ...")
  sims = run(encoder)

  print("Show Results ...")
  fig, ax = plt.subplots()

  im, cbar = heatmap(np.array(sims), sentences, sentences, ax=ax,
                    cmap="YlOrBr", cbarlabel="similarity score")
  # im, cbar = heatmap(np.array(sims), STS.sentences, STS.sentences)
  # texts = annotate_heatmap(im, valfmt="{x:.1f} t")

  fig.tight_layout()
  plt.savefig('heatmap_paper_pretrained_encoder.png')
  plt.show()
