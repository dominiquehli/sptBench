import math

from .. import sklearn_model


def xgboost_module():
    try:
        import xgboost
    except ModuleNotFoundError as error:
        if error.name != 'xgboost':
            raise
        raise ModuleNotFoundError('XGBoost classification requires xgboost. Install it with: python -m pip install xgboost') from error
    return xgboost


def xgb_classifier(**params):
    return xgboost_module().XGBClassifier(**params)


def __metadata(model, params):
    if math.isnan(params['missing']):
        params['missing'] = 'NaN'
    return {'xgboost_version': xgboost_module().__version__}


CLASSIFICATION_MODELS = {
    'XGB:500:6': sklearn_model(xgb_classifier, stochastic=True, n_estimators=500, learning_rate=0.01, max_depth=6,
                               subsample=0.8, colsample_bytree=0.8, tree_method='hist', device='cpu', n_jobs=1,
                               seed_value=lambda seed: seed, metadata=__metadata, require_dependency=xgboost_module)
}
