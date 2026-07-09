import torch
import torch.nn.functional as F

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

class DAN_enc_2(torch.nn.Module):

  def __init__(self, vocab_size, embeddings_dim, word2idx, vocabulary):
    super().__init__()
    self.word2idx = word2idx
    self.vocabulary = vocabulary
    self.word_embeddings = torch.nn.Embedding(vocab_size, embeddings_dim)
    self.linear1 = torch.nn.Linear(embeddings_dim, embeddings_dim*2)
    self.activation1 = torch.nn.ReLU()
    self.linear2 = torch.nn.Linear(embeddings_dim*2, embeddings_dim*3)
    self.activation2 = torch.nn.ReLU()
    self.output_layer = torch.nn.Linear(embeddings_dim*3, embeddings_dim)
    self.output_activation = torch.nn.Softmax(dim=1)

  def forward(self, x):
    
    # averaging 
    word_embeds = self.word_embeddings(x)
    # print("word_embeds",word_embeds.shape)
    # avg_we = torch.tensor(torch.mean(word_embeds, 1))
    # avg_we = torch.mean(word_embeds, 0, True) #-> last correct
    avg_we = torch.mean(word_embeds, 1)
    # print("avg_we",avg_we.shape)
    # sen_embeds = self.sentence_embeddings(avg_we).view((1, -1))
    # print("sen_embeds.shape",sen_embeds.shape)
    # apply linear 1 and activiation1
    y = self.linear1(avg_we)
    # print("y after layer1",y.shape)
    y = self.activation1(y)
    # print("y after layer1 act",y.shape)
    # apply linear 2 and activation2
    y = self.linear2(y)
    y = self.activation2(y)
    # print("y after layer2",y.shape)
    # apply softmax_layer 
    y = self.output_layer(y)
    y = self.output_activation(y)
    # print("y after layer3",y.shape)
    return y
  
  def get_embeddings(self, indices):
    word_embeds = self.word_embeddings.weight[indices]
    avg_we = torch.mean(word_embeds, 1)
    return avg_we

  def get_embeddings_for_sentences(self, sentences):
    indices, _ = calculate_sentences_word_to_index(self.vocabulary, sentences, self.word2idx)
    indices = torch.stack(indices)
    word_embeds = self.word_embeddings.weight[indices]
    avg_we = torch.mean(word_embeds, 1)
    return avg_we.detach().numpy()