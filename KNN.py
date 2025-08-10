__authors__ = ['1671164','1639543']
__group__ = '301'

import numpy as np
import math
import operator
from scipy.spatial.distance import cdist


class KNN:
    def __init__(self, train_data, labels):
        self._init_train(train_data)
        self.labels = np.array(labels)
        self.neighbors = []

    def _init_train(self, train_data):
        """
        initializes the train data
        :param train_data: PxMxNx3 matrix corresponding to P color images
        :return: assigns the train set to the matrix self.train_data shaped as PxD (P points in a D dimensional space)
        """
        self.train_data = np.reshape(train_data, (train_data.shape[0], -1))

    def get_k_neighbours(self, test_data, k):
        """
        given a test_data matrix calculates de k nearest neighbours at each point (row) of test_data on self.neighbors
        :param test_data: array that has to be shaped to a NxD matrix (N points in a D dimensional space)
        :param k: the number of neighbors to look at
        :return: the matrix self.neighbors is created (NxK)
                 the ij-th entry is the j-th nearest train point to the i-th test point
        """
        
        if test_data.ndim == 1:
            test_data = test_data.reshape(1, -1)
        elif test_data.ndim == 3:
            test_data = test_data.reshape(test_data.shape[0], -1)

        dist = cdist(test_data, self.train_data)
        result = np.argsort(dist, axis=1)[:, :k]
        self.neighbors = self.labels[result]

        return result

    def get_class(self):
        """
        Get the class by maximum voting
        :return: 1 array of Nx1 elements. For each of the rows in self.neighbors gets the most voted value
                (i.e. the class at which that row belongs)
        """

        results = np.zeros(len(self.neighbors), dtype=int)
        for i in range(len(self.neighbors)):
            choice = {}
            for j in range(len(self.neighbors[i])):
                label = self.neighbors[i][j]
                index = list(self.labels).index(label)
                if index in choice:
                    choice[index] += 1
                else:
                    choice[index] = 1
            order = sorted(choice.items(), key=operator.itemgetter(1), reverse=True)
            results[i] = order[0][0]
        return [self.labels[index] for index in results]

    def predict(self, test_data, k):
        """
        predicts the class at which each element in test_data belongs to
        :param test_data: array that has to be shaped to a NxD matrix (N points in a D dimensional space)
        :param k: the number of neighbors to look at
        :return: the output form get_class a Nx1 vector with the predicted shape for each test image
        """

        self.get_k_neighbours(np.reshape(test_data, (test_data.shape[0], -1)), k)
        return self.get_class()
