from . import ModelSpec as ModelSpec
from .nn import gru, tcn, mlp
from .regressor import linear, ridge, lasso, krr, svr, gpr, rf as reg_rf, et as reg_et
from .classifier import logistic, rf as cls_rf, et as cls_et, svc, gpc, knn, gnb, dt, xgboost


MODELS = {
    **gru.REGRESSION_MODELS,
    **tcn.REGRESSION_MODELS,
    **mlp.REGRESSION_MODELS,
    **linear.REGRESSION_MODELS,
    **ridge.REGRESSION_MODELS,
    **lasso.REGRESSION_MODELS,
    **krr.REGRESSION_MODELS,
    **svr.REGRESSION_MODELS,
    **gpr.REGRESSION_MODELS,
    **reg_rf.REGRESSION_MODELS,
    **reg_et.REGRESSION_MODELS,
}

CLASSIFICATION_MODELS = {
    **gru.CLASSIFICATION_MODELS,
    **tcn.CLASSIFICATION_MODELS,
    **mlp.CLASSIFICATION_MODELS,
    **logistic.CLASSIFICATION_MODELS,
    **cls_rf.CLASSIFICATION_MODELS,
    **cls_et.CLASSIFICATION_MODELS,
    **svc.CLASSIFICATION_MODELS,
    **gpc.CLASSIFICATION_MODELS,
    **knn.CLASSIFICATION_MODELS,
    **gnb.CLASSIFICATION_MODELS,
    **dt.CLASSIFICATION_MODELS,
    **xgboost.CLASSIFICATION_MODELS,
}

DEFAULT_MODELS = ['GRU:32:1', 'TCN:64-64:2:1-2']
MODEL_POOLS = {'regression': MODELS, 'classification': CLASSIFICATION_MODELS}
