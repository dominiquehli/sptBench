from sklearn.naive_bayes import GaussianNB

from .. import sklearn_model


CLASSIFICATION_MODELS = {
    'GNB': sklearn_model(GaussianNB),
}
