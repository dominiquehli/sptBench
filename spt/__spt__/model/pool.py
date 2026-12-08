from functools import partial
from typing import Callable, NamedTuple

from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from .classifier.xgboost import xgb_classifier
from .nn.gru import GRU
from .nn.tcn import TCN
from .nn.mlp import MLP


class ModelSpec(NamedTuple):
    backend: str
    factory: Callable
    stochastic: bool
    protocols: tuple

    def __call__(self, *args, **kwargs):
        return self.factory(*args, **kwargs)


def __network(cls, input_size, output_size, window=1, **params):
    if cls is MLP:
        params['window'] = window
    return cls(input_size, output_size, **params)


def __torch(cls, **params):
    return ModelSpec('torch', partial(__network, cls, **params), True, ('temporal', 'static'))


def __sklearn(cls, stochastic=False, **params):
    return ModelSpec('sklearn', partial(cls, **params), stochastic, ('static',))


MODELS = {
    'GRU:32:1': __torch(GRU, hidden_size=32, num_layers=1),
    'TCN:64-64:2:1-2': __torch(TCN, num_channels=[64, 64], kernel_size=2, dilations=[1, 2]),
    'MLP:32-16': __torch(MLP, hidden=(32, 16)),
    'MLP:64-32': __torch(MLP, hidden=(64, 32)),
    'Linear': __sklearn(LinearRegression),
}
DEFAULT_MODELS = ['GRU:32:1', 'TCN:64-64:2:1-2']

for alpha in (0.1, 1, 10):
    MODELS[f'Ridge:{alpha}'] = __sklearn(Ridge, alpha=alpha)
for alpha in (0.01, 0.1):
    MODELS[f'Lasso:{alpha}'] = __sklearn(Lasso, alpha=alpha, selection='cyclic', max_iter=10000)
for alpha in (0.01, 0.1, 1):
    MODELS[f'KRR:rbf:{alpha}'] = __sklearn(KernelRidge, kernel='rbf', alpha=alpha)
for cost in (1, 10, 100):
    MODELS[f'SVR:rbf:{cost}'] = __sklearn(SVR, kernel='rbf', C=cost, gamma='scale', epsilon=0.1)
for name, kernel in [('RBF', RBF()), ('Matern32', Matern(nu=1.5))]:
    MODELS[f'GPR:{name}'] = __sklearn(GaussianProcessRegressor, kernel=ConstantKernel() * kernel + WhiteKernel(),
                                     n_restarts_optimizer=0, normalize_y=False)
for name, estimator in [('RF', RandomForestRegressor), ('ET', ExtraTreesRegressor)]:
    for depth in (4, None):
        MODELS[f'{name}:200:{depth or "none"}'] = __sklearn(estimator, stochastic=True, n_estimators=200,
                                                          max_depth=depth, n_jobs=1)


CLASSIFICATION_MODELS = {name: spec for name, spec in MODELS.items()
                         if spec.backend == 'torch'}
for cost in (0.1, 1, 10):
    CLASSIFICATION_MODELS[f'Logistic:{cost}'] = __sklearn(LogisticRegression, C=cost, solver='lbfgs', max_iter=1000)
for name, estimator in [('RF', RandomForestClassifier), ('ET', ExtraTreesClassifier)]:
    for depth in (4, None):
        CLASSIFICATION_MODELS[f'{name}:200:{depth or "none"}'] = __sklearn(
            estimator, stochastic=True, n_estimators=200, max_depth=depth, n_jobs=1)

for cost in (1, 10, 100):
    CLASSIFICATION_MODELS[f'SVC:rbf:{cost}'] = __sklearn(SVC, stochastic=True, C=cost, kernel='rbf',
                                                        gamma='scale', probability=True)
for name, kernel in [('RBF', RBF()), ('Matern32', Matern(nu=1.5))]:
    CLASSIFICATION_MODELS[f'GPC:{name}'] = __sklearn(GaussianProcessClassifier, kernel=ConstantKernel() * kernel,
                                                    n_restarts_optimizer=0, n_jobs=1)
for k in (3, 5):
    CLASSIFICATION_MODELS[f'KNN:{k}'] = __sklearn(KNeighborsClassifier, n_neighbors=k, n_jobs=1)
CLASSIFICATION_MODELS['GNB'] = __sklearn(GaussianNB)
for depth in (4, None):
    CLASSIFICATION_MODELS[f'DT:{depth or "none"}'] = __sklearn(DecisionTreeClassifier, stochastic=True, max_depth=depth)
CLASSIFICATION_MODELS['XGB:500:6'] = __sklearn(xgb_classifier, stochastic=True, n_estimators=500, learning_rate=0.01,
                                              max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                                              device='cpu', n_jobs=1)

MODEL_POOLS = {'regression': MODELS, 'classification': CLASSIFICATION_MODELS}
