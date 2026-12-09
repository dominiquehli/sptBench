from sklearn.ensemble import ExtraTreesRegressor

from .. import sklearn_model


REGRESSION_MODELS = {
    f'ET:200:{depth or "none"}': sklearn_model(ExtraTreesRegressor, stochastic=True, n_estimators=200,
                                          max_depth=depth, n_jobs=1)
    for depth in (4, None)
}
