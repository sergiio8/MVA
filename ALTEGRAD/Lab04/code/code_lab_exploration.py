"""
Graph Mining - ALTEGRAD - Nov 2024
"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


############## Task 1
G = nx.read_edgelist("datasets/CA-HepTh.txt", comments = "#", delimiter = "\t")
N = G.number_of_nodes()
E = G.number_of_edges()
print(f"Total number of nodes: {N}")
print(f"Total number of edges: {E}")

############## Task 2
connected_components = [G.subgraph(c).copy() for c in nx.connected_components(G)]
number_connected_components = len(connected_components)
print(f"Number of connected components: {number_connected_components}")

if number_connected_components > 1:
    giant = connected_components[np.argmax([cc.number_of_nodes() for cc in connected_components])]
    giant_nodes = giant.number_of_nodes()
    giant_edges = giant.number_of_edges()
    print(f"Total number of nodes of the giant connected component: {giant_nodes}")
    print(f"Total number of edges of the giant connected component: {giant_edges}")
    print(f"Fraction of nodes from the whole graph: {giant_nodes/N}")
    print(f"Fraction of nodes from the whole graph: {giant_edges/E}")
else: print("The graph is connected")





