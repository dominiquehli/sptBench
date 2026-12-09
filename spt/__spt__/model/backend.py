from copy import deepcopy

import joblib
import numpy as np
import sklearn
import torch
from sklearn.multioutput import MultiOutputRegressor


def __spec(name, objective):
    from .pool import MODEL_POOLS
    return MODEL_POOLS[objective][name]


def __model_spec(name, model):
    objective = 'classification' if hasattr(model, 'spt_classes_') else 'regression'
    return __spec(name, objective)


def __array(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def __features(X):
    values = __array(X)
    n, window, features = values.shape
    return values.reshape(n, window * features)


def fit_model(name, X, y, seed, device, objective='regression', classes=None):
    spec = __spec(name, objective)
    classification = objective == 'classification'
    if classification:
        labels = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
        if classes is None or labels.ndim != 2 or labels.shape[1] != 1 or labels.dtype.kind not in 'iu':
            raise ValueError('Classification requires declared classes and an integer (N, 1) target')
        if not np.array_equal(np.unique(labels), np.arange(len(classes))):
            raise ValueError('Training labels must cover every declared class index')
    if spec.backend == 'torch':
        from ..train._train import train_candidate
        labels = torch.as_tensor(y, dtype=torch.int64 if classification else torch.float32)
        model = train_candidate(name, seed, torch.as_tensor(X, dtype=torch.float32), labels, device,
                                classes=classes if classification else None)
        if classification:
            model.spt_classes_ = tuple(classes)
        return model

    estimator = spec.factory()
    if spec.stochastic:
        estimator.set_params(random_state=spec.seed_value(seed))
    if classification:
        estimator.fit(__features(X), labels[:, 0])
        estimator.spt_classes_ = tuple(classes)
        return estimator
    return MultiOutputRegressor(estimator, n_jobs=1).fit(__features(X), __array(y))


def _predict_torch(model, X, device, batch_size):
    model.eval()
    with torch.no_grad():
        predictions = []
        for batch in X.split(batch_size):
            output = model(batch.to(device))
            if hasattr(model, 'spt_classes_'):
                output = output.softmax(dim=1, dtype=torch.float64)
            predictions.append(output.cpu())
        return torch.cat(predictions).numpy()


def predict_model(name, model, X, device, batch_size=None):
    classes = getattr(model, 'spt_classes_', None)
    if __model_spec(name, model).backend == 'torch':
        return _predict_torch(model, torch.as_tensor(X, dtype=torch.float32), device, batch_size or max(len(X), 1))
    if classes is not None:
        probabilities = np.zeros((len(X), len(classes)), dtype=np.float64)
        probabilities[:, model.classes_] = model.predict_proba(__features(X))
        return probabilities
    return model.predict(__features(X))


def _flatten_parameters(model):
    flatten = getattr(model, 'flatten_parameters', None)
    if callable(flatten):
        flatten()


def copy_model(name, model):
    copied = deepcopy(model)
    if __model_spec(name, copied).backend == 'torch':
        _flatten_parameters(copied)
    return copied


def model_metadata(name, model):
    classes = getattr(model, 'spt_classes_', None)
    spec = __model_spec(name, model)
    extra = {} if classes is None else dict(objective='classification', classes=list(classes),
                                          class_encoding={str(label): i for i, label in enumerate(classes)})
    if spec.backend == 'torch':
        return dict(**extra, backend='torch', model_format='pt',
                    target_mode='single_label' if classes is not None else 'native_multioutput',
                    model_parameters=spec.factory.keywords, library_version=str(torch.__version__))

    params = (model if classes is not None else model.estimator).get_params(deep=False)
    if isinstance(params.get('random_state'), np.random.RandomState):
        state = params['random_state'].get_state(legacy=False)
        state['state']['key'] = state['state']['key'].tolist()
        params['random_state'] = state
    meta = dict(**extra, backend='sklearn', model_format='joblib',
                target_mode='single_label' if classes is not None else 'independent',
                model_parameters=params, library_version=sklearn.__version__)
    if spec.metadata is not None:
        meta.update(spec.metadata(model, params))
    return meta


def save_model(name, model, path):
    if __model_spec(name, model).backend == 'torch':
        torch.save(model.state_dict(), path)
    else:
        joblib.dump(model, path)


def load_model(name, path, meta, device):
    spec = __spec(name, meta.get('objective', 'regression'))
    if meta.get('backend', 'torch') != spec.backend:
        raise ValueError(f'Checkpoint backend does not match registered model {name!r}')
    if spec.backend == 'sklearn':
        if spec.require_dependency is not None:
            spec.require_dependency()
        return joblib.load(path)
    model = spec(meta['dimensions'], meta.get('output_size', len(meta['targets'])), meta['window']).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    if meta.get('objective') == 'classification':
        model.spt_classes_ = tuple(meta['classes'])
    model.eval()
    return model
