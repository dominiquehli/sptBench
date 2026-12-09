from sklearn.neighbors import KNeighborsClassifier

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'KNN:{k}': sklearn_model(KNeighborsClassifier, n_neighbors=k, n_jobs=1) for k in (3, 5)
}
