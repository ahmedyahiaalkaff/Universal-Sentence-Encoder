import stanza
import torch
from torch import nn
from torch import optim
from torch import linalg

HEADS = 8
ATTN_SIZE = 4

#Initilaize device
device = {
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
}

print(f"Using device {device}")

device = device.pop()


class AddAndNormalize(nn.Module):
  def __init__(self):
    super().__init__()
    # self.norm = nn.LayerNorm(ATTN_SIZE)

  def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    r = x + z
    n = linalg.norm(r, dim=1)
    r = torch.transpose(torch.div(torch.transpose(r, 0 ,1), n), 0, 1)
    return r

class FeedForward(nn.Module):
  def __init__(self, output_len):
    super().__init__()
    self.model = nn.Sequential(
      nn.Linear(output_len, output_len, bias=False),
      nn.ReLU(),
      nn.Linear(output_len, output_len, bias=False),
      nn.ReLU(),
      nn.Linear(output_len, output_len, bias=False),
      nn.Softmax(dim=0))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.model(x)

class SingleHeadAttention(nn.Module):
  def __init__(self,input_len):
    super().__init__()
    self.w_q = nn.Linear(input_len, ATTN_SIZE, bias=False)
    self.w_k = nn.Linear(input_len, ATTN_SIZE, bias=False)
    self.w_v = nn.Linear(input_len, ATTN_SIZE, bias=False)
    self.sm = nn.Softmax(dim=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    q = self.w_q(x)
    k = self.w_k(x)
    v = self.w_v(x)
    d = Math.sqrt(ATTN_SIZE)
    return torch.mul(self.sm(q.outer(torch.transpose(k, 0, 1))/d), v)


class SelfAttention(nn.Module):
  def __init__(self, input_len):
    super().__init__()
    self.single_heads = []
    for i in range(0, HEADS):
      self.single_heads.append(SingleHeadAttention( input_len))
    self.W_O = nn.Linear(HEADS * input_len, input_len, bias=False)

  def setKV(self, from_attn):
    for i,a in enumerate(self.single_heads):
      a.w_k = from_attn.single_heads[i].w_k
      a.w_v = from_attn.single_heads[i].w_v
    
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    z = []
    for a in self.single_heads:
      z.append(a(x))
    zr = torch.zeros(HEADS * input_len)
    torch.cat(z, dim=1, out=zr)
    return self.W_O(zr)

class Encoder(nn.Module):
  def __init__(self, input_len, output_nr, output_len):
    super().__init__()
    self.attention = SelfAttention(input_len)
    self.feedfwd = []
    for i in range(0, output_nr):
      self.feedfwd.append(FeedForward(output_len))
    self.add_norm = AddAndNormalize()

  def forward(self, x:torch.Tensor) -> torch.Tensor:
    z = self.attention(x)
    z = self.add_norm(x, z)

    y = []
    for f,i in self.feedfwd:
      y.append(f(z[i]))
    yr = torch.zeors(HEADS * input_len)
    torch.cat(y, dim=1, out=yr)
    yr = self.add_norm(z, yr)
    return yr

class Decoder(nn.Module):
  def __init__(self, input_len, output_nr, output_len, last_encoder):
    super().__init__()
    self.last_encoder = last_encoder
    self.attention = SelfAttention(input_len)
    self.add_norm = AddAndNormalize()
    self.encoder_decoder_attention = SelfAttention(input_len)
    self.encoder_decoder_attention.setKV(last_encoder.attention)
    self.feedfwd = []
    for i in range(0, output_nr):
      self.feedfwd.append(FeedForward(output_len))


  def forward(self, x:torch.Tensor, k:torch.Tensor, v:torch.Tensor) -> torch.Tensor:
    z = self.attention(x)
    z2 = self.add_norm(x, z)
    z3 = self.encoder_decoder_attention(z, k, v)
    z = self.add_norm(z3, z2)

    y = []
    for f,i in self.feedfwd:
      y.append(f(z[i]))
    yr = torch.zeors(HEADS * input_len)
    torch.cat(y, dim=1, out=yr)
    yr = self.add_norm(z, yr)
    return yr


class Transformer(nn.Module):
  def __init__(self, input_len, output_nr, output_len, encoder_nr, vocab_size):
    super().__init__()
    encoders = []
    decoders = []
    linear_and_sm = []
    for l in range(0, output_nr):
      linear_and_sm.append(LinearAndSoftmax(input_len, vocab_size))
    for i in range(0, encoder_nr):
      encoders.append(Encoder(input_len, output_nr, output_len))
    for i in range(0, encoder_nr):
      decoders.append(Decoder(input_len, output_nr, output_len, encoders[encoder_nr - 1]))
    
    self.encoders = nn.ModuleList(encoders)
    self.decoders = nn.ModuleList(decoders)
    self.linear_and_sm = nn.ModuleList(linear_and_sm)

  def forward(self, x:torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    z = x
    for i in range(0, len(self.encoders)):
      z = self.encoders[i](z)


    dz = xx
    for i in range(0, len(self.decoders)):
      dz = self.decoders[i](dz)
    y = []
    for l,i in self.linear_and_sm:
      y.append(l(dz[i]))

    yr = torch.zeors(HEADS * input_len)
    torch.cat(y, dim=1, out=yr)
    return yr

class LinearAndSoftmax(nn.Module):
  def __init__(self, input_len, output_len):
    super().__init__()
    self.linear = nn.Linear(input_len, output_len, bias=False)
    self.sm = nn.Softmax(dim=0)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    logits = self.linear(x)
    log_probs = self.sm(logits)
    return log_probs

# enc = Encoder(4, 3, 4)

nlp = stanza.Pipeline(lang='en', processors='tokenize,mwt,pos,lemma,depparse')

f = open("cats.txt", "r")
txt = f.read()

#doc = nlp('A black cat tears a white mouse. The mouse screams.')
doc = nlp(txt)

vocabulary = []

for i, sentence in enumerate(doc.sentences):
    for token in sentence.words:
        t = token.text.lower()
        #print("token", token)
        l = token.lemma.lower()

        if t not in vocabulary:
            vocabulary.append(t)

vocab_size = len(vocabulary)
print("vocab size", vocab_size)

embeddings = {}

def getEmbedding(word):
  return [0, 0, 0 ,0]

for w in vocabulary:
  embeddings[w] = getEmbedding(w)

tf = Transformer(4, 3, 4, 2, vocab_size)
# print("tf parameters")
# for parameter in tf.parameters():
#   print(parameter)

# Training loop
lossFn = nn.MSELoss()
optimizer = optim.Adamax(tf.parameters(), lr=0.4)
tf.train()
tf.zero_grad()
cnt = 0
BATCH_SIZE = 5
y = torch.zeros(3, 4).to(device)
yy = torch.zeros(3, 4).to(device)
for i, sentence in enumerate(doc.sentences):
  l = len(sentence.words)
  for i, token in enumerate(sentence.words):

    if i+6 > l-1:
      break
    
    xh = []
    xh.append(getEmbedding(token.text))
    for j in range(i+1, i+3):
      xh.append(getEmbedding(sentence.words[j].text))

    x = torch.tensor(xh)
    # print(x)

    yh = []
    for j in range(i+3, i+6):
      yh.append(getEmbedding(sentence.words[j].text))

    y_old = y
    y = torch.tensor(yh)
    # print("y:", y)
    # print("y_old:", y_old)
    y = y + y_old

    yy = tf(x) + yy

    if (cnt % BATCH_SIZE) == 0:
        loss = lossFn(y, yy)
        y = torch.zeros(4, 3).to(device)
        yy = torch.zeros(4, 3).to(device)
        print(loss)

        loss.backward()
        optimizer.step() 
        optimizer.zero_grad()  

    cnt += 1










cnt = 0
BATCH_SIZE = 5
y = torch.zeros((N-1)*l).to(device)
yy = torch.zeros((N-1)*l).to(device)

for ngram in ngrams:
    x = dict[ngram[int((N-1)/2)]]
    #print(x)
    y_old = y
    y = torch.zeros((N-1)*l) 
    torch.cat([dict[ngram[0]],dict[ngram[1]],dict[ngram[3]],dict[ngram[4]]],dim=-1,out=y)
    #print(y)
    y = y + y_old

    yy = tf(x, y) + yy

    if (cnt % BATCH_SIZE) == 0:
        loss = lossFn(y,yy)
        y = torch.zeros((N-1)*l).to(device)
        yy = torch.zeros((N-1)*l).to(device)
        print(loss)

        loss.backward()
        optimizer.step() 
        optimizer.zero_grad()  

    cnt += 1

# test = torch.randn(2,3)
# print("input", test)

# n = linalg.norm(test, dim=1)
# print("normalized", n)
# n=torch.transpose(n,0 , 1)
# print(n)

# test = torch.div(test, n)
# print(test)
