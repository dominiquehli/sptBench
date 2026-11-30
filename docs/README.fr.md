# sptBench — Swarm Prediction Tensors

[English](README.md) · Français · [中文](README.zh-CN.md)

sptBench compare des prévisions de séries temporelles en faisant varier les groupes de pairs, les fenêtres temporelles, les jeux de variables, les architectures et les essais aléatoires. Le mode public `basic` entraîne des modèles GRU et TCN et retient un modèle pour chaque cible. Les tâches boursières suivent le calendrier des séances.

## Préparer un entraînement sur CPU

Exécutez les commandes suivantes à la racine du dépôt, dans un shell Linux. L’environnement de référence utilise Linux x86-64 et CPython 3.13.18. Le fichier [requirements.txt](../requirements.txt) fixe les versions des six dépendances nécessaires à l’entraînement. L’essai de référence a utilisé PyTorch 2.8.0+cu129 avec les périphériques CUDA masqués.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
export CUDA_VISIBLE_DEVICES="" SPT_GPU=false MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Exécuter une tâche boursière sur des données locales

La ligne de commande attend un nom de tâche, un indice de prévision entier et un symbole. Pour la [tâche CAC40 lite](../spt.tasks/cac40-lite.json), placez le calendrier dans `work/data/stock/cac40/pool/__date__.txt` (une séance par ligne) et les données du titre dans `_day_csv/AIR.PA.csv` sous ce même répertoire. L’en-tête du CSV est `Date,Open,Close,High,Low,Volume`. Les dates journalières sont codées en `YYYYMMDD`. Le lecteur accepte aussi l’ancien format `YYYY-MM-DD`. La configuration journalière fixe la colonne d’entrée `INDEX` à `Date`. Une tâche peut remplacer ce nom. L’indice entier passé en ligne de commande fixe la borne temporelle. La tâche lite utilise uniquement le titre cible. Les tâches avec des pairs lisent aussi `__index__.txt` (un symbole par ligne) et les CSV des pairs.

```bash
python spt-train.py cac40-lite 20261125 AIR.PA
```

Cet exemple reprend l’environnement CPU ci-dessus. Pour utiliser un GPU, ouvrez un nouveau shell, activez un environnement équipé de PyTorch avec CUDA et rendez le GPU visible. Conservez avec les résultats le périphérique utilisé, les versions des bibliothèques, le JSON de la tâche, les paramètres hérités, les données et le calendrier. Pour les tâches boursières, la graine de base vaut 24. Chaque essai y ajoute son indice, à partir de zéro. Comparez les exécutions à graine fixée sur le même matériel et dans le même environnement logiciel.

## Prévisions par point de mesure pour les batteries

Les tâches migrées couvrent CALB (5 fichiers) et UofM cycling (6). Chaque exécution prévoit les mesures d’une seule cellule sur un axe entier. Placez le CSV de la cellule dans `<:pool>/<symbol>.csv`, selon le chemin de la tâche. Les paramètres de [CALB](../spt.tasks/__domain__/battery/calb/point.json) et d’[UofM](../spt.tasks/__domain__/battery/uofm/point.json) définissent `INDEX` comme `dataPoint`. Conservez les colonnes et les unités propres à chaque jeu de données, par exemple `currentA` et `currentmA`.

```bash
python spt-train.py CALB-dischargeCapacityAh-auto 47000 B247
```

L’exemple en ligne de commande utilise les fichiers CALB locaux. Les tâches dont le chemin contient `_c` ou `_c_a10` attendent les fichiers prétraités correspondants. Les listes de variables migrées sont fixes. `A_->_B` désigne le rapport de B au point courant à A au point précédent, diminué de un. Chaque `>` supplémentaire ajoute un point de retard. L’origine de prévision est le dernier point observé au plus tard à la borne demandée. Dans les noms de fichiers, `p1` désigne un horizon d’un point. Pour une nouvelle comparaison scientifique, choisissez les variables indépendamment de la période d’évaluation.

## Configurer une évaluation indépendante

La configuration charge successivement les paramètres du domaine et du niveau, ceux du mode, puis le JSON de la tâche. Chaque valeur ultérieure remplace intégralement la précédente, y compris pour les listes et les dictionnaires. Les noms de méthodes sont insensibles à la casse. Un nom inconnu, une chaîne vide ou une valeur de type incorrect provoque une erreur de configuration avant l’entraînement.

| Paramètre | Valeurs acceptées | Comportement si le paramètre est absent à tous les niveaux ou vaut `null` |
| --- | --- | --- |
| `__xtrain_normalizer` | `default` ou `standard` (centrage-réduction), `minmax`, `log1p`, `disable` | Centrage-réduction |
| `__xtrain_loss_function` | `mse`, `huber` | Erreur quadratique moyenne |

L’évaluation indépendante est désactivée par défaut (`__xtrain_evaluation = 0`). Pour l’activer, copiez `spt.tasks/cac40-lite.json` vers `spt.tasks/cac40-eval.json`, puis renseignez les champs suivants à la racine de la copie en conservant les autres champs.

```json
{
  ":root": "work/targets/cac40-eval",
  "__xtrain_samples": 240,
  "__xtrain_tail": 20,
  "__xtrain_evaluation": 40,
  "WINDOWS": [5],
  "STEPS": [1]
}
```

```bash
python spt-train.py cac40-eval 20261125 AIR.PA
```

Avec 240 séances alignées et complètes, on obtient **175 échantillons pour Cold, 20 pour Warm et 40 pour Evaluation**. Seules les valeurs observées des cibles servent d’étiquettes. Lorsque l’évaluation est activée, la sélection des pairs et l’ajustement des paramètres de normalisation utilisent les informations disponibles à l’origine de la première prévision Warm. Les prévisions de la phase Warm déterminent le modèle retenu pour chaque cible. Pour chaque échantillon d’évaluation successif, ce modèle prédit, observe la cible, puis met à jour ses poids. Le choix du modèle reste fixé. Viennent ensuite l’entraînement facultatif sur pseudo-étiquettes et la prévision finale. Si l’ajustement OHLC est activé, il utilise les scores de la phase Warm pour ajuster les prévisions d’évaluation avant le calcul de la TMAE. L’évaluation indépendante exige actuellement `STEPS = [1]`.

## Lire les résultats

Pour cet exemple, ouvrez `work/targets/cac40-eval/AIR.PA/20261125/`. Utilisez un répertoire de sortie distinct pour chaque expérience afin de pouvoir en identifier les résultats.

| Chemin dans le répertoire de l’expérience | Contenu |
| --- | --- |
| `datasets/` | Tenseurs et métadonnées JSON, dont l’ordre des variables, les clés temporelles, les origines de prévision et la borne d’ajustement de la normalisation |
| `models_basic/*_d1_m_basic.csv`, `*_d1_error_basic.csv` | Prévisions de la période de sélection Warm et moyenne tronquée des erreurs absolues (TMAE) par cible |
| `models_basic/*_d1_eval_basic.csv`, `*_d1_eval_error_basic.csv` | Prévisions de l’évaluation indépendante, observations et clés temporelles entières, ainsi que la TMAE par cible |
| `models_basic/*.pt`, `*.json` | Poids finaux et métadonnées du modèle retenu par cible, dont l’indice et la graine de l’essai |
| `results_basic/*_d1_p_basic.csv` | Prévision finale. Chaque nouvelle exécution de la même tâche ajoute une ligne |
