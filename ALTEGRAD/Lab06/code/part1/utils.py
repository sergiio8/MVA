"""
Learning on Sets and Graph Generative Models - ALTEGRAD - Nov 2026
"""

import numpy as np
import torch


def create_train_dataset():
    n_train = 100000
    max_train_card = 10

    
    ############## Task 1
    
    ##################
    # your code here #
    ##################

    X_train = np.zeros((n_train, max_train_card), dtype=int)
    y_train = np.zeros(n_train, dtype=float)

    for i in range(n_train):
        size_x = np.random.randint(1, max_train_card + 1)
        elems = np.random.randint(1, max_train_card + 1, size=size_x)
        X_train[i, -size_x:] = elems  
        y_train[i] = np.sum(elems)

    return X_train, y_train


def create_test_dataset():
    
    ############## Task 2
    
    ##################
    # your code here #
    ##################
    max_train_card = 10
    samples = 10000
    X_test = []
    y_test = []

    for n in range(5, 101, 5):
        x_n = np.random.randint(1, max_train_card + 1, size=(samples, n))
        X_test.append(torch.LongTensor(x_n))
        y_test.append(torch.FloatTensor(np.sum(x_n, axis=1)))

    return X_test, y_test