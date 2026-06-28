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
    for a,i in self.single_heads:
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
    toch.cat(y, dim=1, out=yr)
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
    toch.cat(y, dim=1, out=yr)
    yr = self.add_norm(z, yr)
    return yr


class Transformer(nn.Module):
  def __init__(self, input_len, output_nr, output_len, encoder_nr, vocab_size):
    super().__init__()
    self.encoders = []
    self.decoders = []
    self.linear_and_sm = []
    for l in range(0, output_nr):
      self.linear_and_sm.append(LinearAndSoftmax(input_len, vocab_size))
    for i in range(0, encoder_nr):
      self.encoders.append(Encoder(input_len, output_nr, output_len))
    for i in range(0, encoder_nr):
      self.decoders.append(Decoder(input_len, output_nr, output_len, self.encoders[encoder_nr - 1]))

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
    toch.cat(y, dim=1, out=yr)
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


tf = Transformer(4, 3, 4, 2, vocab_size)



# test = torch.randn(2,3)
# print("input", test)

# n = linalg.norm(test, dim=1)
# print("normalized", n)
# n=torch.transpose(n,0 , 1)
# print(n)

# test = torch.div(test, n)
# print(test)
