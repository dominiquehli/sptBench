import os
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from spt.__spt__.model.pool import MODEL_POOLS
from spt.__spt__.model.backend import _predict_torch, _flatten_parameters as __flatten_parameters
from spt.task.regression import (
    __xtrain_batch,
    __xtrain_epochs_cold,
    __xtrain_epochs_cold_loss_delta,
    __xtrain_epochs_cold_patience,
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


def train_candidate(name, seed, train_X, train_y, device, classes=None):
    if classes is None:
        pool = MODEL_POOLS['regression']
        output_size = train_y.shape[1]
        criterion = nn.HuberLoss(delta=__xtrain_loss_function_param) if __xtrain_loss_function == 'huber' else nn.MSELoss()
    else:
        pool = MODEL_POOLS['classification']
        output_size = len(classes)
        train_y = train_y.reshape(-1)
        criterion = nn.CrossEntropyLoss()
    __set_seed(seed)
    model = pool[name](train_X.shape[2], output_size, train_X.shape[1]).to(device)
    loader = DataLoader(TensorDataset(train_X, train_y), batch_size=__xtrain_batch, shuffle=True, pin_memory=True)
    optim = torch.optim.Adam(model.parameters(), lr=__xtrain_learning_rate)
    return __train_epochs(
        model,
        loader,
        criterion,
        optim,
        device,
        epochs=__xtrain_epochs_cold,
        loss_delta=__xtrain_epochs_cold_loss_delta,
        patience=__xtrain_epochs_cold_patience,
    )


def __train_incremental(
        model: nn.Module,
        train_X: torch.Tensor,
        train_y: torch.Tensor,
        next_X: torch.Tensor,
        next_y: torch.Tensor,
        device: torch.device
) -> Tuple[
    list,
    list
]:
    classification = hasattr(model, 'spt_classes_')
    if classification:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.HuberLoss(delta=__xtrain_loss_function_param) if __xtrain_loss_function == 'huber' else nn.MSELoss()
    model.to(device)

    X_hist = list(train_X)
    y_hist = list(train_y)
    preds = []
    actls = []

    for i in range(len(next_X)):
        __flatten_parameters(model)
        pred = _predict_torch(model, next_X[i:i + 1], device, 1)
        preds.append(pred[0].tolist())

        y_i = next_y[i]
        actls.append(y_i.cpu().numpy().tolist())
        X_hist.append(next_X[i])
        y_hist.append(y_i)
        labels = torch.stack(y_hist)
        if classification:
            labels = labels.reshape(-1)
        loader = DataLoader(
            TensorDataset(torch.stack(X_hist), labels),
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
    return _predict_torch(model, X, device, __xtrain_batch).tolist()
