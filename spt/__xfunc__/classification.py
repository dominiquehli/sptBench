import numpy as np
from sklearn import metrics


def __log_loss(y_true, y_pred):
    return float(metrics.log_loss(y_true, y_pred, labels=np.arange(np.shape(y_pred)[1])))


def log_loss(y_true, y_pred):
    return __log_loss(y_true, y_pred)


def __balanced_accuracy(y_true, predicted):
    return metrics.recall_score(y_true, predicted, labels=np.unique(y_true), average='macro', zero_division=0)


def __macro_f1(y_true, predicted, count):
    return metrics.f1_score(y_true, predicted, labels=np.arange(count), average='macro', zero_division=0)


def accuracy_loss(y_true, y_pred):
    return 1.0 - metrics.accuracy_score(y_true, np.argmax(y_pred, axis=1))


def balanced_accuracy_loss(y_true, y_pred):
    return 1.0 - __balanced_accuracy(y_true, np.argmax(y_pred, axis=1))


def f1_macro_loss(y_true, y_pred):
    return 1.0 - __macro_f1(y_true, np.argmax(y_pred, axis=1), np.shape(y_pred)[1])


def classification_scores(y_true, probabilities):
    predicted = np.argmax(probabilities, axis=1)
    return dict(accuracy=metrics.accuracy_score(y_true, predicted),
                balanced_accuracy=__balanced_accuracy(y_true, predicted),
                macro_f1=__macro_f1(y_true, predicted, np.shape(probabilities)[1]),
                log_loss=__log_loss(y_true, probabilities))
