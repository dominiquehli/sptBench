from sklearn.tree import DecisionTreeClassifier

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    f'DT:{depth or "none"}': sklearn_model(DecisionTreeClassifier, stochastic=True, max_depth=depth)
    for depth in (4, None)
}
