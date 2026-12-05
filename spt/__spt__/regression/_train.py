import os
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from spt.task.regression import (
    __xtrain_batch,
    __xtrain_epochs_warm,
    __xtrain_epochs_warm_loss_delta,
    __xtrain_epochs_warm_patience,
    __xtrain_learning_rate,
    __xtrain_loss_function,
    __xtrain_loss_function_param,
)


def __set_seed(seed):
    if seed is not None:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)


def __flatten_parameters(model):
    flatten = getattr(model, 'flatten_parameters', None)
    if callable(flatten):
        flatten()


def __train_epochs(
        model,
        loader,
        criterion,
        optim,
        device,
        epochs=32,
        loss_delta=0.05,
        patience=3
):
    best_loss = float('inf')
    epochs_no_improve = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for xi, yi in loader:
            xi, yi = xi.to(device), yi.to(device)
            optim.zero_grad()
            loss = criterion(model(xi), yi)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(yi)
            total_count += len(yi)
        avg_loss = total_loss / total_count
        if best_loss == float('inf') or (best_loss - avg_loss) > loss_delta * best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    return model


def __train_incremental(
        model: nn.Module,
        train_X: torch.Tensor,
        train_y: torch.Tensor,
        test_X: torch.Tensor,
        test_y: torch.Tensor,
        device: torch.device
) -> Tuple[
    list,
    list
]:
    criterion = nn.HuberLoss(delta=__xtrain_loss_function_param) if __xtrain_loss_function == 'huber' \
        else nn.MSELoss()

    model.to(device)

    X_hist = list(train_X)
    y_hist = list(train_y)
    preds = []
    actls = []

    for i in range(len(test_X)):
        y_i = test_y[i]

        model.eval()
        __flatten_parameters(model)
        with torch.no_grad():
            pred = model(test_X[i:i + 1].to(device)).cpu().numpy()[0]
        preds.append(pred.tolist())
        actls.append(y_i.cpu().numpy().tolist())

        X_hist.append(test_X[i])
        y_hist.append(test_y[i])
        loader = DataLoader(
            TensorDataset(torch.stack(X_hist), torch.stack(y_hist)),
            batch_size=__xtrain_batch,
            shuffle=True,
            pin_memory=True
        )
        optim = torch.optim.Adam(model.parameters(), lr=__xtrain_learning_rate)
        model = __train_epochs(
            model,
            loader,
            criterion,
            optim,
            device,
            epochs=__xtrain_epochs_warm,
            loss_delta=__xtrain_epochs_warm_loss_delta,
            patience=__xtrain_epochs_warm_patience,
        )

    return preds, actls


def predict_frozen(model, X, device):
    model.eval()
    with torch.no_grad():
        predictions = []
        for batch in X.split(__xtrain_batch):
            predictions.extend(model(batch.to(device)).cpu().tolist())
        return predictions
