from sklearn.linear_model import Lasso

from .. import sklearn_model


REGRESSION_MODELS = {
    f'Lasso:{alpha}': sklearn_model(Lasso, alpha=alpha, selection='cyclic', max_iter=10000)
    for alpha in (0.01, 0.1)
}
