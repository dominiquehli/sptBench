from copy import deepcopy

import joblib
import numpy as np
import sklearn
import torch
from sklearn.gaussian_process.kernels import Kernel
from sklearn.multioutput import MultiOutputRegressor

from .pool import MODELS


def __array(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def __features(X):
    values = __array(X)
    n, window, features = values.shape
    return values.reshape(n, window * features)


def fit_model(name, X, y, seed, device):
    spec = MODELS[name]
    if spec.backend == 'torch':
        from ..regression._train import train_candidate
        return train_candidate(name, seed, torch.as_tensor(X, dtype=torch.float32),
                               torch.as_tensor(y, dtype=torch.float32), device)

    estimator = spec.factory()
    if spec.stochastic:
        # RandomState accepts uint32 integers or a sequence of uint32 seed words.
        random_state = seed
        if seed is not None and seed >= 1 << 32:
            random_state = np.random.RandomState([seed & 0xffffffff, seed >> 32])
        estimator.set_params(random_state=random_state)
    return MultiOutputRegressor(estimator, n_jobs=1).fit(__features(X), __array(y))


def _predict_torch(model, X, device, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch.to(device)).cpu() for batch in X.split(batch_size)]).numpy()


def predict_model(name, model, X, device, batch_size=None):
    if MODELS[name].backend == 'torch':
        return _predict_torch(model, torch.as_tensor(X, dtype=torch.float32), device, batch_size or max(len(X), 1))
    return model.predict(__features(X))


def _flatten_parameters(model):
    flatten = getattr(model, 'flatten_parameters', None)
    if callable(flatten):
        flatten()


def copy_model(name, model):
    copied = deepcopy(model)
    if MODELS[name].backend == 'torch':
        _flatten_parameters(copied)
    return copied


def __kernel_params(kernel):
    return dict(kernel=type(kernel).__name__, **{
        key: __kernel_params(value) if isinstance(value, Kernel) else value
        for key, value in kernel.get_params(deep=False).items()
    })


def model_metadata(name, model):
    spec = MODELS[name]
    if spec.backend == 'torch':
        return dict(backend='torch', model_format='pt', target_mode='native_multioutput',
                    model_parameters=spec.factory.keywords, library_version=str(torch.__version__))

    params = model.estimator.get_params(deep=False)
    if isinstance(params.get('random_state'), np.random.RandomState):
        state = params['random_state'].get_state(legacy=False)
        state['state']['key'] = state['state']['key'].tolist()
        params['random_state'] = state
    meta = dict(backend='sklearn', model_format='joblib', target_mode='independent',
                model_parameters=params, library_version=sklearn.__version__)
    if isinstance(params.get('kernel'), Kernel):
        params['kernel'] = __kernel_params(params['kernel'])
        meta['fitted_kernels'] = [__kernel_params(est.kernel_) for est in model.estimators_]
    return meta


def save_model(name, model, path):
    if MODELS[name].backend == 'torch':
        torch.save(model.state_dict(), path)
    else:
        joblib.dump(model, path)


def load_model(name, path, meta, device):
    spec = MODELS[name]
    if meta.get('backend', 'torch') != spec.backend:
        raise ValueError(f'Checkpoint backend does not match registered model {name!r}')
    if spec.backend == 'sklearn':
        return joblib.load(path)
    model = spec(meta['dimensions'], len(meta['targets']), meta['window']).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model
