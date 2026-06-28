import stanza

nlp = stanza.Pipeline(lang='en', processors='tokenize,mwt,pos,lemma,depparse')
f = open("cats.txt", "r")
txt = f.read()
#doc = nlp('A black cat tears a white mouse. The mouse screams.')
doc = nlp(txt)
#doc = nlp('A white mouse gets eaten by a balck cat. ')
vocabArray = []
verbs = []
nouns = []
for i, sentence in enumerate(doc.sentences):
    print(f'====== Sentence {i+1} tokens =======')
    print(*[f'id: {token.id}\ttext: {token.text}' for token in sentence.tokens], sep='\n')
    for token in sentence.words:
      #print(token)
      tokenStr = token.text.lower()
      l = token.lemma.lower()
      if token.upos == 'VERB' and l not in verbs:
        verbs.append(l) 
      if token.upos == 'NOUN' and l not in nouns:
        nouns.append(l)
      if tokenStr not in vocabArray:
        vocabArray.append(tokenStr)

#print(f'vocab size: {len(vocabArray)}')
#print(vocabArray)
print(f'Verbs: {verbs}')
print(f'Nouns: {nouns}')

for i, sentence in enumerate(doc.sentences):
  #print("sentence", sentence)
  vec = [0, 0 , 0]
  for token in sentence.words:
    #print("token",token)
    #print(token)
    l = token.lemma.lower()
    if token.deprel == 'nsubj':
      if l in nouns:
        vec[0] = nouns.index(l)+1
    if token.deprel == 'root':
      if l in verbs:
        vec[1] = verbs.index(l)+1
    if token.deprel == 'obj':
      if l in nouns:
        vec[2] = nouns.index(l)+1
  print(vec)
  