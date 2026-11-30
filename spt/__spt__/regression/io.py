import csv
import json
import os

import pandas as pd
import torch
from torch import nn

from spt.__spt__.model.pool import MODELS


def save_model_checkpoint(
        target: str,
        step: int,
        tag: str,
        model,
        model_name: str,
        model_dir: str,
        window: int,
        cluster: str,
        min_values, max_values,
        lr: float,
        epochs: int,
        epochs_retrain: int,
        features: list,
        targets: list,
        seed=None,
        trial=None,
        pseudo_label=None
):
    base_name = f"{target}_s{step}_w{window}_{cluster}_{tag.lower()}_{model_name.replace(':', '-')}"
    meta_file = os.path.join(model_dir, f"{base_name}.json")
    model_file = os.path.join(model_dir, f"{base_name}.pt")

    # Save model
    torch.save(model.state_dict(), model_file)

    # Save meta data
    meta = {
        'step': step,
        'window': window,
        'cluster': cluster,
        'tag': tag,
        'dimensions': len(features),
        'features': features,
        'target': target,
        'targets': targets,
        'scaler': {'max': max_values, 'min': min_values},
        'model_name': model_name,
        'train_parameters': {
            'lr': lr,
            'epochs': epochs,
            'epochs_retrain': epochs_retrain,
            'seed': seed,
            'trial': trial,
            'pseudo_label': pseudo_label
        }
    }
    with open(meta_file, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)


def save_predictions_to_csv(actuals: dict, predictions: dict, csv_file: str, targets: list, key: str = '', keys=None):
    keys = list(range(1, len(predictions[targets[0]]) + 1)) if keys is None else keys
    data = {'Key' if not key else key: keys}
    for t in targets:
        data[f"{t}Actual"] = actuals[t]
        data[f"{t}Predicted"] = predictions[t]
    df = pd.DataFrame(data)
    df.to_csv(csv_file, index=False)


def save_errors_to_csv(errors, path, targets):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(targets)
        writer.writerow(errors[target] for target in targets)


def load_model_checkpoint(path_prefix: str) -> tuple[nn.Module, dict]:
    pt_path = path_prefix + ".pt"
    json_path = path_prefix + ".json"

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta['model_name']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = MODELS[model_name](meta['dimensions'], len(meta['targets'])).to(device)
    state_dict = torch.load(pt_path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.eval()

    return net, meta
