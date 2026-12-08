import numpy as np


def class_metadata(classes):
    return {'objective': 'classification', 'classes': list(classes),
            'class_encoding': {str(label): i for i, label in enumerate(classes)}}


def probability_columns(classes):
    return tuple(f'probability_{i}' for i in range(len(classes)))


def decoded_prediction(classes, probabilities):
    return classes[int(np.argmax(probabilities))]
