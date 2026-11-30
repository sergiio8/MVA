import numpy as np
import re
from nltk.stem.porter import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

def load_file(filename):
    labels = []
    docs =[]

    with open(filename, encoding='utf8', errors='ignore') as f:
        for line in f:
            content = line.split(':')
            labels.append(content[0])
            docs.append(content[1][:-1])
    
    return docs,labels  


def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)     
    string = re.sub(r"\'s", " \'s", string) 
    string = re.sub(r"\'ve", " \'ve", string) 
    string = re.sub(r"n\'t", " n\'t", string) 
    string = re.sub(r"\'re", " \'re", string) 
    string = re.sub(r"\'d", " \'d", string) 
    string = re.sub(r"\'ll", " \'ll", string) 
    string = re.sub(r",", " , ", string) 
    string = re.sub(r"!", " ! ", string) 
    string = re.sub(r"\(", " \( ", string) 
    string = re.sub(r"\)", " \) ", string) 
    string = re.sub(r"\?", " \? ", string) 
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower().split()


def preprocessing(docs): 
    preprocessed_docs = []
    n_sentences = 0
    stemmer = PorterStemmer()

    for doc in docs:
        clean_doc = clean_str(doc)
        preprocessed_docs.append([stemmer.stem(w) for w in clean_doc])
    
    return preprocessed_docs
    
    
def get_vocab(train_docs, test_docs):
    vocab = dict()
    
    for doc in train_docs:
        for word in doc:
            if word not in vocab:
                vocab[word] = len(vocab)

    for doc in test_docs:
        for word in doc:
            if word not in vocab:
                vocab[word] = len(vocab)
        
    return vocab


path_to_train_set = 'datasets/train_5500_coarse.label'
path_to_test_set = 'datasets/TREC_10_coarse.label'

# Read and pre-process train data
train_data, y_train = load_file(path_to_train_set)
train_data = preprocessing(train_data)

# Read and pre-process test data
test_data, y_test = load_file(path_to_test_set)
test_data = preprocessing(test_data)

# Extract vocabulary
vocab = get_vocab(train_data, test_data)
print("Vocabulary size: ", len(vocab))


import networkx as nx
import matplotlib.pyplot as plt

# Task 11

def create_graphs_of_words(docs, vocab, window_size):
    graphs = list()
    for idx,doc in enumerate(docs):
        G = nx.Graph()
    
        ##################
        # your code here #
        ##################
        
        # Cannot run the code because of the vocabulary size, each graph would be too big
        # and kernels would take too long to compute.
        '''for word in vocab:
            G.add_node(word, label=word)'''

        for word in set(doc):
            G.add_node(word, label=word)

        i = 0
        while i < len(doc):
            for j in range(i + 1, min(i + window_size + 1, len(doc))):
                if doc[i] != doc[j]: G.add_edge(doc[i], doc[j])
            i += 1
        
        graphs.append(G)
    
    return graphs


# Create graph-of-words representations
G_train_nx = create_graphs_of_words(train_data, vocab, 3) 
G_test_nx = create_graphs_of_words(test_data, vocab, 3)

print("Example of graph-of-words representation of document")
nx.draw_networkx(G_train_nx[3], with_labels=True)
plt.show()


from grakel.utils import graph_from_networkx
from grakel.kernels import WeisfeilerLehman, VertexHistogram
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score



# Task 12

# Transform networkx graphs to grakel representations
G_train = list(graph_from_networkx(G_train_nx, node_labels_tag='label')) # your code here #
G_test = list(graph_from_networkx(G_test_nx, node_labels_tag='label')) # your code here #

# Initialize a Weisfeiler-Lehman subtree kernel
gk = WeisfeilerLehman(n_iter=1, normalize=False, base_graph_kernel=VertexHistogram) # your code here #


# Construct kernel matrices
K_train = gk.fit_transform(G_train) # your code here #
K_test  = gk.transform(G_test)  # your code here #

#Task 13

# Train an SVM classifier and make predictions

##################
# your code here #
##################

clf = SVC(kernel='precomputed')
clf.fit(K_train, y_train)
pred = clf.predict(K_test)

# Evaluate the predictions
print("WL kernel Accuracy:", accuracy_score(pred, y_test))


#Task 14


##################
# your code here #
##################

from grakel.kernels import (
    GraphletSampling,
    VertexHistogram,
    RandomWalk,
    ShortestPath,
    SubgraphMatching,
    Propagation,
    NeighborhoodHash,
)

graph_kernels = [
    VertexHistogram(normalize=False),
    GraphletSampling(k=4, normalize=False),
    ShortestPath(normalize=False),
    RandomWalk(normalize=False),
    NeighborhoodHash(normalize=False),
]

for gk in graph_kernels:
  K_train = gk.fit_transform(G_train)
  K_test = gk.transform(G_test)

  clf = SVC(kernel='precomputed')
  clf.fit(K_train, y_train)
  pred = clf.predict(K_test)

  print(f'{type(gk).__name__} Accuracy: {accuracy_score(pred, y_test):.4f}')