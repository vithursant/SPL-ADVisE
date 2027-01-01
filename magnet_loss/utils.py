from itertools import chain

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import offsetbox
from mpl_toolkits.axes_grid1 import ImageGrid
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


# Visualization
def moving_average(a, n=3):
    # Adapted from http://stackoverflow.com/questions/14313510/does-numpy-have-a-function-for-calculating-moving-average
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


def plot_smooth(history, name, n=20):
    plt.figure()
    if len(history) >= n:
        plt.plot(history, 'c', moving_average(history, n), 'b')
    else:
        plt.plot(history, 'c')
    plt.savefig(str(name) + '.pdf')
    plt.close()


def show_images(H):
    # make a square grid
    num = H.shape[0]
    rows = int(np.ceil(np.sqrt(float(num))))

    fig = plt.figure(1, [10, 10])
    grid = ImageGrid(fig, 111, nrows_ncols=[rows, rows])

    for i in range(num):
        grid[i].axis('off')
        grid[i].imshow(H[i], cmap='Greys')

    # Turn any unused axes off
    for j in range(i, len(grid)):
        grid[j].axis('off')


def plot_embedding(X, y, name, imgs=None, title=None):
    """Scatter the first two embedding dimensions, labeled by class."""
    # Adapted from http://scikit-learn.org/stable/auto_examples/manifold/plot_lle_digits.html
    X = np.asarray(X)[:, :2]
    y = np.asarray(y)
    x_min, x_max = np.min(X, 0), np.max(X, 0)
    X = (X - x_min) / np.maximum(x_max - x_min, 1e-12)

    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111)
    for i in range(X.shape[0]):
        plt.text(X[i, 0], X[i, 1], str(y[i]),
                 color=plt.cm.Set1(y[i] / 10.),
                 fontdict={'weight': 'bold', 'size': 9})

    if imgs is not None and hasattr(offsetbox, 'AnnotationBbox'):
        shown_images = np.array([[1., 1.]])  # just something big
        for i in range(X.shape[0]):
            dist = np.sum((X[i] - shown_images) ** 2, 1)
            if np.min(dist) < 4e-3:
                # don't show points that are too close
                continue
            shown_images = np.r_[shown_images, [X[i]]]
            imagebox = offsetbox.AnnotationBbox(
                offsetbox.OffsetImage(imgs[i], cmap=plt.cm.gray_r), X[i])
            ax.add_artist(imagebox)

    plt.xticks([]), plt.yticks([])
    if title is not None:
        plt.title(title)

    plt.savefig(str(name) + '.pdf')
    plt.close()


def zip_chain(a, b):
    return list(chain(*zip(a, b)))


# Evaluation
def compute_rand_index(emb, labels):
    """
    https://en.wikipedia.org/wiki/Rand_index
    """
    labels = np.asarray(labels)
    n = len(emb)
    k = np.unique(labels).size

    emb_labels = KMeans(n_clusters=k, n_init=10).fit_predict(emb)

    same_emb = emb_labels[:, None] == emb_labels[None, :]
    same_gt = labels[:, None] == labels[None, :]
    iu = np.triu_indices(n, 1)
    agreements = np.sum(same_emb[iu] == same_gt[iu])
    return float(agreements) / (n * (n - 1) / 2)


def unsupervised_clustering_accuracy(emb, labels):
    """Accuracy of k-means on the embedding under the best cluster-to-class
    assignment (Hungarian matching)."""
    labels = np.asarray(labels)
    k = np.unique(labels).size
    emb_labels = KMeans(n_clusters=k, max_iter=35, n_init=15).fit_predict(emb)
    G = np.zeros((k, k))
    for i in range(k):
        lbl, counts = np.unique(labels[emb_labels == i], return_counts=True)
        G[i, lbl] = -counts
    rows, cols = linear_sum_assignment(G)
    return -G[rows, cols].sum() / float(len(labels))
