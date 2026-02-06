import numpy as np
import pandas as pd
from parse import parse_conllu

def viterbi(transition_matrix, emission_matrix, initial_probs, test_data_path, tokenized_vocab, tokenized_tags):
    """
    Runs Viterbi algorithm on the test data.
    
    Args:
    transition_matrix (numpy.ndarray): (numtags, numtags) P(tag_j | tag_i)
    emission_matrix (numpy.ndarray): (vocab_len, numtags) P(word | tag)
    initial_probs (numpy.ndarray): (numtags,) P(tag | start)
    test_data_path (str): Path to .conllu test file
    tokenized_vocab (dict): Map word -> index
    tokenized_tags (dict): Map tag -> index
    
    Returns:
    tuple: (accuracy, predicted_tags_list)
    """
    
    # 1. Parse and Tokenize Test Data
    raw_test_data = parse_conllu(test_data_path)
    # Deep copy to avoid modifying original if we needed it, but here we just need structure
    test_data = [[list(token) for token in sent] for sent in raw_test_data]
    
    # Identify indices
    unk_idx = tokenized_vocab.get('<UNK>', -1)
    
    test_sentences_indices = []
    test_tags_indices = []
    
    idx_to_tag = {v: k for k, v in tokenized_tags.items()}
    
    for sentence in test_data:
        sent_word_idxs = []
        sent_tag_idxs = []
        
        for form, upos in sentence:
            # Map Word
            if form in tokenized_vocab:
                sent_word_idxs.append(tokenized_vocab[form])
            else:
                sent_word_idxs.append(unk_idx)
                
            # Map Tag (Ground Truth) 
            if upos in tokenized_tags:
                sent_tag_idxs.append(tokenized_tags[upos])
            else:
                sent_tag_idxs.append(-1)
                
        test_sentences_indices.append(sent_word_idxs)
        test_tags_indices.append(sent_tag_idxs)

    # 2. Viterbi Algorithm
    num_tags = transition_matrix.shape[0]
    total_correct = 0
    total_tokens = 0
    
    predicted_sentences = []
    
    # Add epsilon to avoid log(0)
    epsilon = 1e-12
    log_pi = np.log(initial_probs + epsilon)
    log_A = np.log(transition_matrix + epsilon)
    # emission_matrix is (vocab, tags) -> P(w|t) corresponds to column `t`, row `w`
    # We will compute log_B for each word on the fly or precompute?
    # Precomputing specific words is easier.
    
    for sent_idx, sentence in enumerate(test_sentences_indices):
        T = len(sentence)
        if T == 0:
            continue
            
        # dp[t, state] = max log probability
        dp = np.full((T, num_tags), -np.inf)
        backpointer = np.zeros((T, num_tags), dtype=int)
        
        # Initialization
        first_word = sentence[0]
        # emission vector for first word: P(w_0 | tag_s) for all s
        log_B = np.log(emission_matrix[first_word, :] + epsilon)
        
        dp[0, :] = log_pi + log_B
        
        # Recursion
        for t in range(1, T):
            word_idx = sentence[t]
            log_B_t = np.log(emission_matrix[word_idx, :] + epsilon)
            
            # Vectorized update
            # dp[t-1] shape (num_tags, ) -> view as (num_tags, 1)
            # log_A shape (num_tags, num_tags) -> [prev, curr]
            # probs shape (num_tags, num_tags) -> [prev, curr]
            
            # We want max over 'prev' for each 'curr'
            # (num_tags, 1) + (num_tags, num_tags) broadcasts to (num_tags, num_tags) where rows are prev, cols are curr
            # then max(axis=0) gives max prob for each curr state
            
            scores = dp[t-1, :][:, None] + log_A
            best_prev = np.argmax(scores, axis=0) # shape (num_tags,)
            
            # dp[t, s] = max_prev (dp[t-1, prev] + log_A[prev, s]) + log_B[s]
            dp[t, :] = scores[best_prev, np.arange(num_tags)] + log_B_t
            backpointer[t, :] = best_prev
                
        # Termination
        best_last_tag = np.argmax(dp[T-1, :])
        
        # Backtracking
        pred_tags = [0] * T
        pred_tags[T-1] = best_last_tag
        
        for t in range(T-2, -1, -1):
            pred_tags[t] = backpointer[t+1, pred_tags[t+1]]
            
        predicted_sentences.append([idx_to_tag[i] for i in pred_tags])
        
        # Evaluation
        ground_truth = test_tags_indices[sent_idx]
        for t in range(T):
            if ground_truth[t] != -1:
                total_tokens += 1
                if pred_tags[t] == ground_truth[t]:
                    total_correct += 1

    accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
    print(f"Accuracy: {accuracy:.4f}")
    
    return accuracy, predicted_sentences