from USD.Transformer.Transformer import TransformerSentenceEncoder
import USD.Tasks.STS as STS

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch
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

def calculate_similarity(sentence1, sentence2):
  cos_sim = torch.round(torch.dot(sentence1, sentence2) / (torch.linalg.norm(sentence1) * torch.linalg.norm(sentence2)), decimals=2)
  # cos_sim = torch.dot(sentence1, sentence2) / (torch.linalg.norm(sentence1) * torch.linalg.norm(sentence2))
  return 1 - (math.acos(cos_sim) / math.pi)
  # return cos_sim.detach().numpy()

# prepare dataset
print("Loading dataset...")
word2idx, vocabulary, vocab_size, df = STS.load_training_dataset()
sentences1 = df.loc[:, 'sentence1'].values
sentences2 = df.loc[:, 'sentence2'].values
scores = df.loc[:, 'score'].values
print("sentences1.shape", sentences1.shape)
print("sentences2.shape", sentences2.shape)
print("scores.shape", scores.shape)

# model definitions
print("Defining model...")
loss_function = nn.CosineEmbeddingLoss()
print("loss_function", loss_function)
model = TransformerSentenceEncoder(
    vocab_size=vocab_size,
    d_model=512,
    n_heads=8,
    n_layers=2,      # Paper uses 6, reduced for training speed
    d_ff=1024,        # Paper uses 2048
    max_len=60,
    dropout=0.1,
)
optimizer = optim.Adam(model.parameters(), lr=0.1)
print(model)
model.train()
model.zero_grad()



wordidx1, max_length = calculate_sentences_word_to_index(vocabulary, sentences1, word2idx)
wordidx2,max_length = calculate_sentences_word_to_index(vocabulary, sentences2, word2idx)
scores_y = scores
wordidx1 = torch.stack(wordidx1)
wordidx2 = torch.stack(wordidx2)
scores_y = torch.tensor(scores_y)
print("wordidx1.shape", wordidx1.shape)
print("wordidx2.shape", wordidx2.shape)
print("scores_y.shape", scores_y.shape)


# Training the model
print("Training the model ...")
EPOCHS = 40
batch_size = 200
losses = []
for epoch in range(EPOCHS):
  total_loss = 1
  similar = 0
  for batch in range(0, scores_y.shape[0], batch_size):
    to = batch+batch_size if batch+batch_size < scores_y.shape[0] else scores_y.shape[0]
    model.zero_grad()
    sent_embed1 =model(wordidx1[batch:to], lengths=torch.tensor([len(s.split()) for s in sentences1[batch:to]]))
    sent_embed2 =model(wordidx2[batch:to], lengths=torch.tensor([len(s.split()) for s in sentences2[batch:to]]))

    threshold = 0.6
    y = [1 if s >= threshold else -1 for s in scores_y[batch:to]]
    # print(sent_embed1.shape)
    # print(sent_embed2.shape)
    pred_score = []
    for i in range(len(sent_embed1)):
      s = calculate_similarity(sent_embed1[i], sent_embed2[i]) - scores_y[i] <= (1-threshold)
      if s:
        similar += 1


    loss = loss_function(sent_embed1, sent_embed2, torch.tensor(y))
    #print("loss", loss)
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
  accuracy = similar/wordidx1.shape[0]
  print(f"Epoch {epoch}/{EPOCHS}, Loss: {total_loss}, Accuracy: {accuracy}")
  losses.append(total_loss)
print("losses",losses)

# Saving the model
print("Saving the model ...")
torch.save(model.state_dict(), "Transformer_enc.pth")



