from sklearn.kernel_ridge import KernelRidge

from .. import sklearn_model


REGRESSION_MODELS = {
    f'KRR:rbf:{alpha}': sklearn_model(KernelRidge, kernel='rbf', alpha=alpha) for alpha in (0.01, 0.1, 1)
}
