from sklearn.svm import SVR

from .. import sklearn_model


REGRESSION_MODELS = {
    f'SVR:rbf:{cost}': sklearn_model(SVR, kernel='rbf', C=cost, gamma='scale', epsilon=0.1) for cost in (1, 10, 100)
}
