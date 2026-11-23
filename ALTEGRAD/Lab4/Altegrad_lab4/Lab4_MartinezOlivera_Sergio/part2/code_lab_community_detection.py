"""
Graph Mining - ALTEGRAD - Nov 2024
"""

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigs
from scipy.sparse import diags, eye
from random import randint
from sklearn.cluster import KMeans
from collections import defaultdict



############## Task 3
# Perform spectral clustering to partition graph G into k clusters
def spectral_clustering(G, k):

    ##################
    # your code here #
    ##################

    V = G.number_of_nodes()
    A = nx.adjacency_matrix(G)
    D = diags([G.degree(node) for node in G.nodes()])

    L = eye(G.number_of_nodes()) - diags([1/G.degree(node) for node in G.nodes()]) @ A
    w, v = eigs(L, k=k, which = 'SM')
    w = np.real(w)
    v = np.real(v)
    
    idx = np.argsort(w)
    d_v = v[:, idx]                

    kmeans = KMeans(k, init='k-means++', random_state = 42).fit(d_v)

    clustering = dict(zip(G.nodes(), kmeans.labels_))
    
    return clustering


############## Task 4

##################
# your code here #
##################

G = nx.read_edgelist("datasets/CA-HepTh.txt", comments = "#", delimiter = "\t")
connected_components = [G.subgraph(c).copy() for c in nx.connected_components(G)]
number_connected_components = len(connected_components)

giant = connected_components[np.argmax([cc.number_of_nodes() for cc in connected_components])]
giant_nodes = giant.number_of_nodes()
giant_edges = giant.number_of_edges()

giant_clustering = spectral_clustering(giant, 50)



############## Task 5
# Compute modularity value from graph G based on clustering
def modularity(G, clustering):
    
    ##################
    # your code here #
    ##################
    E = G.edges()
    m = len(E)
    clusters_nodes = {}
    for node, c in clustering.items():
        if c not in clusters_nodes: clusters_nodes[c] = [node]
        else: clusters_nodes[c].append(node)

    clusters_edges = {}
    for a,b in E:
        if clustering[a] == clustering[b]:
            if clustering[a] not in clusters_edges: clusters_edges[clustering[a]] = 1
            else: clusters_edges[clustering[a]] += 1


    modularity = 0
    for c, node_list in clusters_nodes.items():
        d_c = 0
        for node in node_list:
            d_c += G.degree(node)
        if c not in clusters_edges: modularity -= (d_c/(2*m))**2
        else: modularity += clusters_edges[c]/m - (d_c/(2*m))**2
        

    return modularity



############## Task 6

##################
# your code here #
##################

random_clustering = dict([(node, randint(0,49)) for node in giant.nodes()])

print(f"Modularity with spectral clustering: {modularity(giant, giant_clustering)}")
print(f"Modularity with random clustering: {modularity(giant, random_clustering)}")









