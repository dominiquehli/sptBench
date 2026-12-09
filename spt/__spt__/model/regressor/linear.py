from sklearn.linear_model import LinearRegression

from .. import sklearn_model


REGRESSION_MODELS = {
    'Linear': sklearn_model(LinearRegression),
}
