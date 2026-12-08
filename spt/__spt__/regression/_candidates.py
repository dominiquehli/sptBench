import csv
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

from spt._classification import decoded_prediction, probability_columns
from spt.task.cfg import __protocol
from spt.task.path import get_model_dir
from spt.task.regression import CLASSES, MODEL_POOL, __xtrain_save_candidates


__scores = ('candidate_id', 'step', 'cluster', 'window', 'tag', 'model_name', 'backend', 'trial',
            'seed', 'target', 'selection_measure', 'selection_score', 'fit_seconds')
__predictions = ('candidate_id', 'target', 'sample_key', 'actual', 'prediction')


@contextmanager
def candidate_output(symbol, allocate=None):
    if allocate is not None or not __xtrain_save_candidates:
        yield allocate
        return

    with TemporaryDirectory(prefix='spt-candidates-') as directory:
        shards = []

        def new_shard():
            path = Path(directory) / str(len(shards) + 1)
            shards.append(path)
            return path

        def merge():
            # Workers have closed their shards. Keep completed scores even if training raised.
            if shards:
                dest = Path(get_model_dir(symbol))
                columns = __predictions + (('origin',) if __protocol == 'temporal' else ())
                if CLASSES is not None:
                    columns += probability_columns(CLASSES)
                for kind, header in [('scores', __scores), ('predictions', columns)]:
                    with (dest / f'candidate_{kind}.csv').open('w', encoding='utf-8', newline='') as output:
                        csv.writer(output).writerow(header)
                        for shard in shards:
                            path = shard.with_suffix('.' + kind)
                            if path.exists():
                                with path.open(encoding='utf-8', newline='') as source:
                                    copyfileobj(source, output)

        try:
            yield new_shard
        except BaseException as error:
            try:
                merge()
            except Exception as merge_error:
                error.add_note(f'Candidate CSV merge also failed: {merge_error!r}')
            raise
        else:
            merge()


@contextmanager
def candidate_writer(shard, step, cluster, window, tag, meta):
    if shard is None:
        yield None
        return

    if __protocol == 'temporal':
        sample = meta['samples'][f's{step}'][f'w{window}']
        keys, origins = sample['selection_keys'], sample.get('selection_origins')
        if origins is None:
            origins = (None,) * len(keys)
    else:
        keys, origins = meta['selection_keys'], None

    with (shard.with_suffix('.scores').open('w', encoding='utf-8', newline='') as scores,
          shard.with_suffix('.predictions').open('w', encoding='utf-8', newline='') as predictions):
        score_csv, prediction_csv = csv.writer(scores), csv.writer(predictions)
        sequence = count(1)

        def candidate(name, trial, seed, measure, seconds, actuals, preds):
            candidate_id = f'{shard.name}-{next(sequence)}'
            identity = (candidate_id, step, cluster, window, tag, name, MODEL_POOL[name].backend, trial, seed)

            def record(idx, target, score):
                value = score.item() if hasattr(score, 'item') else score
                score_csv.writerow((*identity, target, measure, value, seconds))
                if CLASSES is not None:
                    for i, (key, actual, pred) in enumerate(zip(keys, actuals, preds, strict=True)):
                        origin = () if origins is None else (origins[i],)
                        prediction_csv.writerow((candidate_id, target, key, CLASSES[actual[0]],
                                                 decoded_prediction(CLASSES, pred), *origin, *pred))
                    return
                rows = ((candidate_id, target, key, actual[idx], pred[idx])
                        for key, actual, pred in zip(keys, actuals, preds, strict=True))
                if origins is None:
                    prediction_csv.writerows(rows)
                else:
                    prediction_csv.writerows((*row, origin) for row, origin in zip(rows, origins, strict=True))

            return record

        yield candidate
