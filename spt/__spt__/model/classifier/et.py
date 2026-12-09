from sklearn.ensemble import ExtraTreesClassifier

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'ET:200:{depth or "none"}': sklearn_model(ExtraTreesClassifier, stochastic=True, n_estimators=200,
                                          max_depth=depth, n_jobs=1)
    for depth in (4, None)
}
