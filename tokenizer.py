def tokenize(vocab):
    '''
    Docstring for tokenize
    
    :param vocab: vocabulary list
    :returns tokenized vocabulary
    { vocab[i]:i for i in range(len(vocab))}

    '''
    vocab = { vocab[i]:i for i in range(len(vocab))}
    if '<UNK>' not in vocab:
        vocab.append('<UNK>')
    return vocab

print('tokenization complete')
if __name__ == "__main__" :
    print('tokenized ')