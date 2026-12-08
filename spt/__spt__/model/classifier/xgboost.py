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
