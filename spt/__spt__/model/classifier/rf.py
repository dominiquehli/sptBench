from sklearn.ensemble import RandomForestClassifier

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'RF:200:{depth or "none"}': sklearn_model(RandomForestClassifier, stochastic=True, n_estimators=200,
                                          max_depth=depth, n_jobs=1)
    for depth in (4, None)
}
