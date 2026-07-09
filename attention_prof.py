import stanza
import torch
from torch import nn
from torch import optim
from torch import linalg
import math

HEADS = 8
ATTN_SIZE = 3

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


class FeedForward(nn.Module):
    def __init__(self,output_length,vocab_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(output_length,output_length,bias=False),
            nn.ReLU(),
            nn.Linear(output_length,output_length,bias=False),
            nn.ReLU(),
            nn.Linear(output_length,vocab_size,bias=False),
            nn.Softmax(dim=0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class AddAndNormalize(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        r = x + z
        n = torch.linalg.norm(r,dim=1)
        r = torch.transpose(torch.div(torch.transpose(r,0,1),n),0,1)
        return r


class SingleHeadAttention(nn.Module):
    def __init__(self,input_len):
        super().__init__()
        self.w_q = nn.Linear(input_len,ATTN_SIZE,bias=False)
        self.w_k = nn.Linear(input_len,ATTN_SIZE,bias=False)
        self.w_v = nn.Linear(input_len,ATTN_SIZE,bias=False)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)
        d = math.sqrt(ATTN_SIZE)
        return torch.mul(self.sm(q.outer(torch.transpose(k, 0, 1))/d),v)


class SelfAttention(nn.Module):
    def __init__(self,input_len):
        super().__init__()
        self.singleheads = []
        for i in range(0,HEADS):
            self.singleheads.append(SingleHeadAttention(input_len))
        self.w_o = nn.Linear(HEADS*input_len,input_len,bias=False)
        self.input_len = input_len 

    def setKV(self, from_attn):
        for i, a in enumerate(self.singleheads):
            a.w_k = from_attn.singleheads[i].w_k
            a.w_v = from_attn.singleheads[i].w_v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = []
        for a in self.singleheads:
            z.append(a(x))
        zr = torch.zeros(HEADS*self.input_len) 
        torch.cat(z,dim=-1,out=zr)                    
        return self.w_o(zr)


class Encoder(nn.Module):
    def __init__(self,input_len,output_nr,output_length):
        super().__init__()    
        self.attn = SelfAttention(input_len)
        
        self.feedfwd = []
        for i in range(0,output_nr):
            self.feedfwd.append(FeedForward(output_length,output_length))

        self.addnorm = AddAndNormalize()
        self.input_len = input_len 

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        z = self.attn(x)
        z = self.addnorm(x,z)

        y = []
        for f,i in self.feedfwd:
            y.append(f(z[i]))
            
        yr = torch.zeros(HEADS*self.input_len) 
        torch.cat(y,dim=-1,out=yr)     

        yr = self.addnorm(yr,z)
        return yr


class Decoder(nn.Module):
    def __init__(self,input_len,output_nr,output_length,last_enc):
        super().__init__()    
        self.attn = SelfAttention(input_len)
        self.encdec_attn = SelfAttention(input_len)
        self.encdec_attn.setKV(last_enc.attn)

        self.feedfwd = []
        
        for i in range(0,output_nr):
            self.feedfwd.append(FeedForward(output_length,output_length))

        self.addnorm = AddAndNormalize()
        self.input_len = input_len 

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        z = self.attn(x)
        z = self.addnorm(x,z)

        z2 = self.encdec_attn(z)
        z2 = self.addnorm(z,z2)

        y = []
        for f,i in self.feedfwd:
            y.append(f(z2[i]))
            
        yr = torch.zeros(HEADS*self.input_len) 
        torch.cat(y,dim=-1,out=yr)     

        yr = self.addnorm(yr,z)
        return yr


class Transformer(nn.Module):
    def __init__(self,input_len,output_nr,output_length,vocab_size):
        super().__init__()        
        self.encs = nn.ModuleList()
        self.encs.append(Encoder(input_len,output_nr,output_length))
        self.encs.append(Encoder(input_len,output_nr,output_length))
        self.decs = nn.ModuleList()
        self.decs.append(Decoder(input_len,output_nr,output_length,self.encs[1]))        
        self.decs.append(Decoder(input_len,output_nr,output_length,self.encs[1]))  
        self.lin = nn.ModuleList()
        for i in range(0,output_nr):
            self.lin.append(FeedForward(output_length,vocab_size))  

        self.input_len = input_len    

    def forward(self,x: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        h = x
        for e in self.encs:
            h = e(h)

        h = xx
        for d in self.decs:
            h = d(h)

        y = []
        for l,i in self.lin:
            y.append(l(h[i]))
            
        yr = torch.zeros(HEADS*self.input_len) 
        torch.cat(y,dim=-1,out=yr)     
        return yr



nlp = stanza.Pipeline(lang='en', processors='tokenize')

f = open("cats.txt", "r")
txt = f.read()

#doc = nlp('A black cat tears a white mouse. The mouse screams.')

doc = nlp(txt)

vocabulary = []

for i,sentence in enumerate(doc.sentences):
    for token in sentence.words:
        t = token.text.lower()
        print(t)

        if t not in vocabulary:
            vocabulary.append(t)

voc_size = len(vocabulary)
print(voc_size)

def getEmbedding(word):
    # Dummy impl
    return [ 0.0, 0.0, 0.0, 0.0 ]

embeddings = {}
for w in vocabulary:
    embeddings[w] = getEmbedding(w)

tf = Transformer(4,3,4,voc_size).to(device)

# Training loop
lossFn = nn.MSELoss()
optimizer = optim.Adamax(tf.parameters(), lr=0.4)
tf.train()
tf.zero_grad()

cnt = 0
BATCH_SIZE = 5
y = torch.zeros(3,4).to(device)
yy = torch.zeros(3,4).to(device)

for i,sentence in enumerate(doc.sentences):
    l = len(sentence.words)
    for i,token in enumerate(sentence.words):
        if i+5 > l-1:
            break

        xh = []
        xh.append(getEmbedding(token.text))
        for j in range(i+1,i+3):
            xh.append(getEmbedding(sentence.words[j].text))

        x = torch.tensor(xh) 
        print(x)

        yh = []
        for j in range(i+3,i+6):
            yh.append(getEmbedding(sentence.words[j].text))

        y_old = y
        y = torch.tensor(yh)
        print(y)

        y = y + y_old

        yy = tf(x,y) + yy

        if (cnt % BATCH_SIZE) == 0:
            loss = lossFn(y,yy)
            y = torch.zeros(3,4).to(device)
            yy = torch.zeros(3,4).to(device)
            print(loss)

            loss.backward()
            optimizer.step() 
            optimizer.zero_grad()  

        cnt += 1
