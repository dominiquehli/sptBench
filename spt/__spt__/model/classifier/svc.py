from sklearn.svm import SVC

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'SVC:rbf:{cost}': sklearn_model(SVC, stochastic=True, C=cost, kernel='rbf', gamma='scale', probability=True)
    for cost in (1, 10, 100)
}
