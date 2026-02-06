def get_tokenized_data(sentence_data :list[list],tokenized_vocab,tokenized_tags):
    'replaces the words with the tokens'
    for i in sentence_data:
        for j in i:
            if j[0] in tokenized_vocab:
                j[0] = tokenized_vocab[j[0]]
            elif '<UNK>' in tokenized_vocab:
                j[0] = tokenized_vocab['<UNK>']
            
            j[1] = tokenized_tags[j[1]]