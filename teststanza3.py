import stanza
import math

nlp = stanza.Pipeline(lang='en', processors='tokenize,mwt,pos,lemma,depparse')

f = open("cats.txt", "r")
txt = f.read()

#doc = nlp('A black cat tears a white mouse. The mouse screams.')
doc = nlp(txt)

vocabulary = []
nouns = []
verbs = []

for i, sentence in enumerate(doc.sentences):
    for token in sentence.words:
        t = token.text.lower()
        #print("token", token)
        l = token.lemma.lower()

        if token.upos == "VERB" and not l in verbs:
            verbs.append(l)

        if token.upos == "NOUN" and not l in nouns:
            nouns.append(l)

        if t not in vocabulary:
            vocabulary.append(t)

#print("nouns:", nouns)
#print("verbs:", verbs)

def getEmbedding(sentence):
    vec = [ 0,0,0 ]
    for token in sentence.words:
        l = token.lemma.lower()

        if token.deprel == "nsubj":
            if l in nouns:
                vec[0] = nouns.index(l)+1

        if token.deprel == "root":
            if l in verbs:
                vec[1] = verbs.index(l)+1

        if token.deprel == "obj":
            if l in nouns:
                vec[2] = nouns.index(l)+1

    # norm = math.sqrt(vec[0]*vec[0]+vec[1]*vec[1]+vec[2]*vec[2])
    # if norm > 0:
    #     nvec = [ vec[0]/norm, vec[1]/norm, vec[2]/norm]
    #     print(vec, norm, nvec)
    # else:
    #     nvec = [ 0, 0, 0 ]

    # return nvec
    return vec

vectors = {}

for i, sentence in enumerate(doc.sentences):
    ev = getEmbedding(sentence)
    vectors[tuple(ev)] = sentence

# print("vectors:", vectors)
q = "Does a cat tear mouses?"
doc = nlp(q)

for i, sentence in enumerate(doc.sentences):
    ev = getEmbedding(sentence)
    for key, value in vectors.items():
        prod = 0
        for ele1, ele2 in zip(key, ev):
            if ele1 == ele2:
              prod += 1
        if prod > 1:
            print("output", prod, value.text)

