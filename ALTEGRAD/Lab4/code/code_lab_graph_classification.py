"""
Graph Mining - ALTEGRAD - Nov 2024
"""

import networkx as nx
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_networkx

############## Task 7


#load Mutag dataset
def load_dataset():

    ##################
    # your code here #
    ##################

    dataset = TUDataset(root='./datasets/MUTAG', name='MUTAG')
    Gs = [to_networkx(data, to_undirected=True) for data in dataset]
    y = [data.y.item() for data in dataset]
    return Gs, y


Gs,y = load_dataset()

#Gs, y = create_dataset()
G_train, G_test, y_train, y_test = train_test_split(Gs, y, test_size=0.2, random_state=42)

# Compute the shortest path kernel
def shortest_path_kernel(Gs_train, Gs_test):    
    all_paths = dict()
    sp_counts_train = dict()
    
    for i,G in enumerate(Gs_train):
        sp_lengths = dict(nx.shortest_path_length(G))
        sp_counts_train[i] = dict()
        nodes = G.nodes()
        for v1 in nodes:
            for v2 in nodes:
                if v2 in sp_lengths[v1]:
                    length = sp_lengths[v1][v2]
                    if length in sp_counts_train[i]:
                        sp_counts_train[i][length] += 1
                    else:
                        sp_counts_train[i][length] = 1

                    if length not in all_paths:
                        all_paths[length] = len(all_paths)
                        
    sp_counts_test = dict()

    for i,G in enumerate(Gs_test):
        sp_lengths = dict(nx.shortest_path_length(G))
        sp_counts_test[i] = dict()
        nodes = G.nodes()
        for v1 in nodes:
            for v2 in nodes:
                if v2 in sp_lengths[v1]:
                    length = sp_lengths[v1][v2]
                    if length in sp_counts_test[i]:
                        sp_counts_test[i][length] += 1
                    else:
                        sp_counts_test[i][length] = 1

                    if length not in all_paths:
                        all_paths[length] = len(all_paths)

    phi_train = np.zeros((len(Gs_train), len(all_paths)))
    for i in range(len(Gs_train)):
        for length in sp_counts_train[i]:
            phi_train[i,all_paths[length]] = sp_counts_train[i][length]
    
  
    phi_test = np.zeros((len(Gs_test), len(all_paths)))
    for i in range(len(Gs_test)):
        for length in sp_counts_test[i]:
            phi_test[i,all_paths[length]] = sp_counts_test[i][length]

    K_train = np.dot(phi_train, phi_train.T)
    K_test = np.dot(phi_test, phi_train.T)

    return K_train, K_test



############## Task 8
# Compute the graphlet kernel
def graphlet_kernel(Gs_train, Gs_test, n_samples=200):
    graphlets = [nx.Graph(), nx.Graph(), nx.Graph(), nx.Graph()]
    
    graphlets[0].add_nodes_from(range(3))

    graphlets[1].add_nodes_from(range(3))
    graphlets[1].add_edge(0,1)

    graphlets[2].add_nodes_from(range(3))
    graphlets[2].add_edge(0,1)
    graphlets[2].add_edge(1,2)

    graphlets[3].add_nodes_from(range(3))
    graphlets[3].add_edge(0,1)
    graphlets[3].add_edge(1,2)
    graphlets[3].add_edge(0,2)

    
    phi_train = np.zeros((len(G_train), 4))
    
    ##################
    # your code here #
    ##################

    triplet_samples_train = [[np.random.choice(G.nodes(), 3) for _ in range(n_samples)] for G in Gs_train]
    for i in range(len(Gs_train)):
        for triplet in triplet_samples_train[i]:
            for j in range(len(graphlets)):
                if nx.is_isomorphic(Gs_train[i].subgraph(triplet), graphlets[j]): 
                    phi_train[i][j] += 1
                    break


    phi_test = np.zeros((len(G_test), 4))
    
    ##################
    # your code here #
    ##################

    triplet_samples_test = [[np.random.choice(G.nodes(), 3) for _ in range(n_samples)] for G in Gs_test]
    for i in range(len(Gs_test)):
        for triplet in triplet_samples_test[i]:
            for j in range(len(graphlets)):
                if nx.is_isomorphic(Gs_test[i].subgraph(triplet), graphlets[j]): 
                    phi_test[i][j] += 1
                    break

    
    K_train = np.dot(phi_train, phi_train.T)
    K_test = np.dot(phi_test, phi_train.T)

    return K_train, K_test


K_train_sp, K_test_sp = shortest_path_kernel(G_train, G_test)



############## Task 9

##################
# your code here #
##################

K_train_graphlet, K_test_graphlet = graphlet_kernel(G_train, G_test)


############## Task 10

##################
# your code here #
##################

clf_1 = SVC(kernel='precomputed')
clf_2 = SVC(kernel='precomputed')
clf_1.fit(K_train_sp, y_train)
clf_2.fit(K_train_graphlet, y_train)

y_1 = clf_1.predict(K_test_sp)
y_2 = clf_2.predict(K_test_graphlet)


print(f"Shortest path kernel classifier accuracy: {accuracy_score(y_test, y_1)}")
print(f"Graphlet kernel classifier accuracy: {accuracy_score(y_test, y_2)}")