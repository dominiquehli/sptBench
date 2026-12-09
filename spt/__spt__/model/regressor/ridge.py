from sklearn.linear_model import Ridge

from .. import sklearn_model


REGRESSION_MODELS = {
    f'Ridge:{alpha}': sklearn_model(Ridge, alpha=alpha) for alpha in (0.1, 1, 10)
}
