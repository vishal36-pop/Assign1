import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from parse import parse_conllu

def plot_confusion_matrix(test_path, predictions):
    """
    Computes and plots the confusion matrix given ground truth from test_path and model predictions.
    """
    # 1. Get Ground Truth Tags
    test_data_raw = parse_conllu(test_path)
    y_true = []
    y_pred = []

    # Flatten the lists
    # Viterbi might skip empty sentences, so we iterate and match indices
    pred_idx = 0
    for sent in test_data_raw:
        if not sent: continue
        
        # sent is list of (form, upos)
        sent_tags = [token[1] for token in sent] # upos is index 1
        
        if pred_idx < len(predictions):
            pred_tags = predictions[pred_idx]
            
            # Extend lists
            y_true.extend(sent_tags)
            y_pred.extend(pred_tags)
            
            pred_idx += 1

    # 2. Creating Confusion Matrix
    # Get unique labels from both to ensure the matrix is square
    unique_labels = sorted(list(set(y_true) | set(y_pred)))

    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)

    # 3. Plotting
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix for POS Tagging')
    plt.colorbar()
    
    tick_marks = range(len(unique_labels))
    plt.xticks(tick_marks, unique_labels, rotation=45)
    plt.yticks(tick_marks, unique_labels)
    
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.show()

if __name__ == "__main__":
    pass
