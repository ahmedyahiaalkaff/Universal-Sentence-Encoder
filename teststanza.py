import stanza

txt = "Well, I wouldn’t really call it a 'date' – at least not if I don’t want to end up as a coat for Miss Piggy. Y’see, I just gave Lady Gaga a ride to the VMAs, and when Lady Gaga left her credentials in the limo, I had to bring them to her. (On the off-chance security didn t recognize her. Hey, it could happen.) Of course, after Lady Gaga and I were seen on the red carpet together, well Miss Piggy got a little jealous. But I definitely did get a ride home – in the trunk!"
txt = txt.replace("n’t"," not")
txt = txt.replace("didn t","did not")
print(txt)


pipeline = stanza.Pipeline(lang='en', processors='tokenize,mwt,pos,lemma,depparse')
doc = pipeline(txt)

#Output
for i, sentence in enumerate(doc.sentences):
    #print(*[f'Token: {token}' for token in sentence.tokens], sep='\n')

    #print(f'====== Sentence {i+1} tokens =======')
    verb = ""
    subj = ""
    obj = ""

    for token in sentence.words:
        if token.deprel=="root":
            verb = token.lemma
            for propn in sentence.words:
                if propn.head == token.id and propn.upos == "AUX":
                    verb = propn.lemma + verb
                if propn.head == token.id and propn.lemma == "not" and propn.deprel=="advmod":
                    verb = verb + propn.lemma 
            #print(verb)

        if token.deprel=="nsubj":
            subj = token.lemma
            for propn in sentence.words:
                if propn.head == token.id and propn.upos == "PROPN":
                    subj = subj + propn.lemma
            #print(subj)

        if token.deprel=="obj":
            obj = token.lemma
            for propn in sentence.words:
                if propn.head == token.id and propn.upos == "PROPN":
                    obj = obj + propn.lemma
            #print(obj)

    if obj == "":
        print(verb.lower()+"("+subj.lower()+").")
    else:
        print(verb.lower()+"("+subj.lower()+","+obj.lower()+").")
