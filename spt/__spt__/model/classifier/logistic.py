from sklearn.linear_model import LogisticRegression

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'Logistic:{cost}': sklearn_model(LogisticRegression, C=cost, solver='lbfgs', max_iter=1000)
    for cost in (0.1, 1, 10)
}
