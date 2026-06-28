import stanza
import torch
from torch import nn
from torch import optim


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


N = 5


class Word2Vec(nn.Module):
    def __init__(self,voc_size,vector_size,window_size):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(voc_size,voc_size,bias=False),
            nn.ReLU(),
            nn.Linear(voc_size,vector_size,bias=False),
            nn.ReLU(),
            nn.Linear(vector_size,(window_size-1)*voc_size,bias=False),
            nn.Softmax(dim=0)
        )
    
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    

#Loading and preparing data with help of stanza

f = open("cats.txt", "r")
txt = f.read()

pipeline = stanza.Pipeline(lang='en', processors='tokenize')
doc = pipeline(txt)

vocabulary = []
ngrams = []
n = 0;

ngram = []
for i, sentence in enumerate(doc.sentences):
    for token in sentence.words:
        t = token.text.lower()
        if len(ngram) < N:
            ngram.append(t)
        else: 
            print(ngram)
            ngrams.append(ngram)
            ngram = ngram[1:]
            ngram.append(t)

        if not t in vocabulary:
            vocabulary.append(t)

l = len(vocabulary)
print(vocabulary)
print(str(l))

dict = {}

# Create One-Hot encoded vectors
for i in range(0,l):
    dict[vocabulary[i]] = torch.zeros(l).to(device)
    dict[vocabulary[i]][i] = 1

#print(dict)

# Start model training
w2v = Word2Vec(l,5,N).to(device)

lossFn = nn.MSELoss()
optimizer = optim.Adamax(w2v.parameters(), lr=0.4)
w2v.train()
w2v.zero_grad()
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

    yy = w2v(x) + yy

    if (cnt % BATCH_SIZE) == 0:
        loss = lossFn(y,yy)
        y = torch.zeros((N-1)*l).to(device)
        yy = torch.zeros((N-1)*l).to(device)
        print(loss)

        loss.backward()
        optimizer.step() 
        optimizer.zero_grad()  

    cnt += 1






