import sys

#!/usr/bin/env python3

def parse_conllu(path):
    """
    Parse a .conllu file and return a list of sentences,
    where each sentence is a list of (word, upos) tuples.
    """
    sentences = []
    current = []

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()

            # Sentence boundary
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue

            # Skip comments
            if line.startswith("#"):
                continue

            cols = line.split("\t")
            if len(cols) < 4:
                continue  # malformed line

            token_id = cols[0]
            # Skip multi-word tokens (e.g., "1-2") and empty nodes (e.g., "3.1")
            if "-" in token_id or "." in token_id:
                continue

            form = cols[1]
            upos = cols[3] if len(cols) > 3 else "_"
            current.append((form, upos))

    # Capture last sentence if file doesn't end with a blank line
    if current:
        sentences.append(current)

    return sentences

def print_sentences(sentences):
    """
    Print sentences in the format:
    sentences[sentence1 (word) (tag)]
    sentences[sentence2 (word) (tag) ...]
    """
    for i, sent in enumerate(sentences, start=1):
        parts = ["sentences[sentence{}".format(i)]
        for word, tag in sent:
            parts.append("({}) ({})".format(word, tag))
        parts.append("]")
        print(" ".join(parts))

if __name__ == "__main__":
    pass