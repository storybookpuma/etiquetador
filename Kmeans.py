__authors__ = ['1671164', '1639543','1718192']
__group__ = '301'

import numpy as np
from numpy.linalg import norm
import utils

class KMeans:
    def __init__(self, X, K=1, options=None):
        self.num_iter = 0
        self.K = K
        self._init_X(X)
        self._init_options(options)
        self.centroids = None
        self.old_centroids = None
        self.labels = None
        self.WCD = None

    def _init_X(self, X):
        np_x = np.array(X)
        if np_x.dtype != float:
            np_x = np_x.astype(float)
        if np_x.ndim > 2:
            shape = np_x.shape
            np_x = np.reshape(np_x, (shape[0] * shape[1], shape[2]))
        self.X = np_x

    def _init_options(self, options=None):
        if options is None:
            options = {}
        if 'km_init' not in options:
            options['km_init'] = 'first'
        if 'verbose' not in options:
            options['verbose'] = False
        if 'tolerance' not in options:
            options['tolerance'] = 0
        if 'max_iter' not in options:
            options['max_iter'] = np.inf
        if 'fitting' not in options:
            options['fitting'] = 'WCD'
        self.options = options

    def _init_centroids(self):
        if self.options['km_init'].lower() == 'first':
            self.first_init()
        elif self.options['km_init'].lower() == 'random':
            self.init_random()
        elif self.options['km_init'].lower() == 'kmeans++':
            self.init_kmeans_plusplus()
        elif self.options['km_init'].lower() == 'first_plus':
            self.init_first_plus()
        else:
            raise ValueError("Método de inicialización no soportado")

    def first_init(self):
        self.centroids = []
        self.centroids.append(self.X[0])
        centroids_ini = 1
        for k in self.X:
            repeted = False
            for centroid in self.centroids:
                if np.array_equal(k, centroid):
                    repeted = True
            if not repeted:
                self.centroids.append(k)
                centroids_ini += 1
                if centroids_ini == self.K:
                    break
        self.old_centroids = self.centroids

    def init_random(self):
        indices = np.random.choice(self.X.shape[0], self.K, replace=False)
        self.centroids = self.X[indices]
        self.old_centroids = np.zeros_like(self.centroids)

    def init_kmeans_plusplus(self):
        self.centroids = [self.X[np.random.choice(self.X.shape[0])]]
        for _ in range(1, self.K):
            dist_sq = np.array([np.min([np.sum((x - c) ** 2) for c in self.centroids]) for x in self.X])
            probs = dist_sq / dist_sq.sum()
            cumulative_probs = np.cumsum(probs)
            r = np.random.rand()
            next_centroid = self.X[np.searchsorted(cumulative_probs, r)]
            self.centroids.append(next_centroid)
        self.centroids = np.array(self.centroids)
        self.old_centroids = np.zeros_like(self.centroids)

    def init_first_plus(self):
        self.centroids = [self.X[i] + np.random.uniform(-0.01, 0.01, self.X.shape[1]) for i in range(self.K)]
        self.old_centroids = np.zeros_like(self.centroids)

    def get_labels(self):
        X = np.array(self.X)
        centroids = np.array(self.centroids)
        diferencia = X[:, np.newaxis] - centroids
        result = np.linalg.norm(diferencia, axis=2)
        self.labels = np.argmin(result, axis=1)

    def get_centroids(self):
        self.old_centroids = self.centroids
        actual_centroids = [[] for k in range(self.K)]
        for X in range(len(self.X)):
            actual_centroids[self.labels[X]].append(self.X[X])
        for X_group in range(len(actual_centroids)):
            actual_centroids[X_group] = np.average(np.array(actual_centroids[X_group]), axis=0)
        self.centroids = actual_centroids

    def converges(self):
        return np.allclose(self.centroids, self.old_centroids, rtol=self.options['tolerance'], atol=self.options['tolerance'])

    def fit(self):
        self._init_centroids()
        iterations = self.options['max_iter']
        while iterations > 0:
            self.get_labels()
            self.get_centroids()
            if self.converges():
                break
            iterations -= 1

    def withinClassDistance(self):
        suma = 0
        for X in range(len(self.X)):
            centroid = self.labels[X]
            pixel = self.X[X]
            class_distance = norm(np.array(pixel) - np.array(self.centroids[centroid])) ** 2
            suma += class_distance
        self.WCD = (suma / len(self.X))

    def find_bestK(self, max_K):
        self.K = 2
        self.fit()
        self.withinClassDistance()
        old_wcd = self.WCD
        test_k = 3
        lim = 20
        while test_k <= max_K:
            self.K = test_k
            self.fit()
            self.withinClassDistance()
            decrease = 100 * self.WCD / old_wcd
            if 100 - decrease < lim:
                ideal_k = test_k - 1
                self.K = ideal_k
                break
            old_wcd = self.WCD
            test_k += 1

def distance(X, C):
    distance = []
    for pixel in X:
        pixel_distance = []
        for centroid in C:
            pixel_distance.append(norm(np.array(pixel) - np.array(centroid)))
        distance.append(pixel_distance)
    return distance

def get_colors(centroids):
    color_probabilities = utils.get_color_prob(centroids)
    color_labels = []
    for centroid in range(len(centroids)):
        higher_probability = 0
        color_index = -1
        for probability_index in range(len(color_probabilities[centroid])):
            probability = color_probabilities[centroid][probability_index]
            if probability > higher_probability:
                higher_probability = probability
                color_index = probability_index
        color_labels.append(utils.colors[color_index])
    return color_labels

