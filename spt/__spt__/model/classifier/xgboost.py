import xgboost as xgb


def model(y_train):
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.01,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
    )
    return model
