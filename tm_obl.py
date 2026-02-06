import numpy as np
def transition_probablity_matrix(tokenized_sentence_data: list[list], vocab_len: int, numtags: int):
    '''
    returns the transition probability matrix
    P(tag_j | tag_i)
    '''
    # Create matrix of size (numtags, numtags)
    count_matrix = np.zeros(shape=(numtags, numtags))
    
    for i in tokenized_sentence_data:
        for j in range(len(i)-1):
            count_matrix[i[j][1], i[j+1][1]] += 1
            
    # Normalize rows
    for i in range(count_matrix.shape[0]):
        row_sum = sum(count_matrix[i, :])
        count_matrix[i, :] /= row_sum
            
    return count_matrix

def observation_likelihood(tokenized_sentence_data: list[list], vocab_len: int, numtags: int):
    '''
    returns the emission probability matrix (Observation Likelihood)
    P(word | tag)
    Shape: (vocab_len, numtags) where cell [w, t] is P(w | t)
    '''
    obs_lik_matrix = np.zeros(shape=(vocab_len, numtags))
    
    for i in tokenized_sentence_data:
        for j in i:
            obs_lik_matrix[j[0], j[1]] += 1
            
    # Normalize columns (sum over all words for a given tag)
    # P(w|t) = Count(w, t) / Count(t)
    for j in range(numtags):
        col_sum = sum(obs_lik_matrix[:, j])
        obs_lik_matrix[:, j] /= col_sum
            
    return obs_lik_matrix

def initial_probabilities(tokenized_sentence_data: list[list], numtags: int):
    '''
    returns initial probability distribution (Pi)
    P(tag | start)
    '''
    pi = np.zeros(numtags)
    
    for sentence in tokenized_sentence_data:
        if sentence:
            first_tag_idx = sentence[0][1]
            pi[first_tag_idx] += 1
            
    total_sentences = sum(pi)
    if total_sentences > 0:
        pi /= total_sentences
        
    return pi
    
if __name__ == '__main__' :
    pass