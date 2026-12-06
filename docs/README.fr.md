# sptBench — Swarm Prediction Tensors

[English](README.md) · Français · [中文](README.zh-CN.md)

**Un cadre de recherche modulaire et déclaratif pour la prévision temporelle et l'étude comparative des méthodes d'apprentissage supervisé.**

sptBench a été conçu pour séparer la définition d'une expérience d'apprentissage de sa mise en œuvre. Le chercheur décrit la représentation des données, les modèles candidats et le protocole d'évaluation au moyen de fichiers de configuration JSON. Le cadre fournit les mécanismes communs de construction des jeux de données, d'entraînement, de sélection des modèles et d'évaluation. Il permet ainsi d'étudier différentes représentations et méthodes d'apprentissage sans réécrire l'infrastructure expérimentale pour chaque application.

L'implémentation actuelle prend en charge la régression numérique sur des séries temporelles et des données tabulaires statiques. Elle réunit les réseaux de neurones PyTorch et les estimateurs scikit-learn dans un même processus de sélection par variable cible. sptBench s'adresse notamment aux travaux dans lesquels le choix de la représentation, de la méthode d'apprentissage et du protocole d'évaluation constitue lui-même une question scientifique.

## Principales fonctionnalités

- **Expérimentation déclarative :** l'espace des candidats est défini par des sous-ensembles nommés de variables, des fenêtres historiques, des groupes de séries associées, des configurations de modèles et des essais aléatoires.
- **Architecture modulaire :** les fonctions propres au domaine (xfunc) sont séparées des mécanismes de construction des données, d'apprentissage et d'évaluation. Chaque projet de recherche peut fournir ses propres fonctions et fichiers de tâches.
- **Deux protocoles d'apprentissage :** prévision temporelle incrémentale et apprentissage supervisé sur données statiques avec paramètres figés lors de la prédiction, et réentraînement facultatif.
- **Évaluation flexible :** partitionnement chronologique, glissant, aléatoire, par groupes, K-fold et Group K-fold, avec séparation entre sélection et évaluation indépendante.
- **Sélection de modèles hétérogènes :** réseaux de neurones, modèles linéaires, méthodes à noyaux, processus gaussiens et ensembles d'arbres comparés selon un critère commun.
- **Exécution efficace :** un seul entraînement par configuration déterministe et partitionnement ; exécution parallèle des candidats statiques sur CPU et sélection dans l'ordre de déclaration.
- **Reproductibilité :** graines configurables, clés entières, métadonnées des partitions et de la normalisation, sauvegarde des modèles et enregistrement facultatif des scores et prédictions de tous les candidats.

## Architecture et espace des candidats

```mermaid
flowchart TD
    A[Données et fonctions du domaine] --> C[Construction et partitionnement des données]
    B[Configuration JSON de la tâche] --> C
    C --> D[Espace des candidats]
    D --> E[Protocole temporel]
    D --> F[Protocole statique]
    E --> G[PyTorch]
    F --> H[PyTorch et scikit-learn]
    G --> I[Sélection par variable cible]
    H --> I
    I --> J[Évaluation indépendante]
    I --> K[Enregistrement facultatif des candidats]
    J --> L[Prédictions et sauvegarde des modèles]
```

Pour chaque décalage de prévision et chaque partitionnement, l'espace expérimental résulte de la combinaison des groupes de séries associées, des longueurs de fenêtres, des jeux de variables, des configurations de modèles et des essais aléatoires. Le cadre entraîne les candidats et retient un modèle pour chaque variable cible selon le score de sélection configuré. Des représentations, des familles de modèles ou des initialisations différentes peuvent donc être retenues pour différentes cibles.

L'interface commune utilise des tenseurs d'entrée de dimensions `(N, W, F)` et des tenseurs cibles de dimensions `(N, D)`, où `N` désigne le nombre d'échantillons, `W` la longueur de fenêtre, `F` le nombre de variables d'entrée et `D` le nombre de cibles. Le backend scikit-learn aplatit chaque fenêtre et ajuste un estimateur indépendant par cible ; les réseaux de neurones conservent leur structure native à sorties multiples.

Pour l'apprentissage statique, `WINDOWS = [1]`, `STEPS = [0]` et `CLUSTERS = [0]`. L'espace des candidats se réduit alors aux jeux de variables, aux modèles et aux essais aléatoires. Un seul essai est nécessaire pour les modèles déterministes.

## Protocoles d'apprentissage

Les trois partitions sont nommées **Train**, **Selection** et **Validation**. Validation désigne la partition d'évaluation indépendante ; la sélection des modèles repose uniquement sur les scores de Selection. Le protocole d'apprentissage détermine l'utilisation de chaque partition.

| Phase | Temporel (`temporal`) | Statique (`static`) |
|---|---|---|
| Train | Entraînement supervisé initial de chaque candidat | Ajustement de chaque candidat |
| Selection | Prévoir, observer et mettre à jour chaque candidat ; sélectionner par cible | Prédire à paramètres figés ; sélectionner par cible |
| Réentraînement facultatif | — | Réajuster les configurations retenues et la normalisation sur Train + Selection |
| Validation | Prévoir, observer et mettre à jour uniquement les modèles retenus | Évaluer les modèles retenus à paramètres figés |
| Phase finale | Entraînement facultatif sur pseudo-étiquettes, puis prévision finale | Sauvegarder les modèles retenus ou réentraînés |

L'évaluation temporelle est séquentielle (prequential evaluation) : chaque prévision précède l'observation et la mise à jour correspondantes. L'identité du modèle retenu reste fixe, tandis que ses paramètres peuvent évoluer. Le protocole statique évalue au contraire des modèles dont les paramètres sont figés. Lorsque le réentraînement statique (Refit) est activé, les configurations retenues sont réentraînées depuis leur initialisation, avec les graines sélectionnées et une normalisation estimée sur Train + Selection.

L'apprentissage temporel utilise des clés entières ordonnées, par exemple `YYYYMMDD` pour les observations financières journalières ou un indice d'enregistrement pour les mesures de batteries. `WINDOWS` définit la longueur de l'historique et `STEPS` le décalage en positions sur l'axe des enregistrements. Une prévision à un enregistrement d'avance ne correspond pas nécessairement à une durée physique constante. La disponibilité des observations cibles et des informations de normalisation est contrôlée par rapport à chaque origine de prévision. Le partitionnement temporel glissant utilise `STEPS = [1]`.

## Partitionnement des données et évaluation indépendante

| `__xtrain_split_type` | Temporel | Statique | Définition |
|---|:---:|:---:|---|
| `chronological` | ✓ | ✓ | Trois partitions consécutives en fin d'axe des enregistrements admissibles |
| `rolling` | ✓ | ✓ | Partitions chronologiques successives, avec Train de taille fixe ou croissante |
| `random` | — | ✓ | Partitionnement aléatoire par enregistrement, éventuellement répété |
| `group` | — | ✓ | Partitionnement par groupes entiers, éventuellement répété |
| `kfold` | — | ✓ | Plis externes de Validation ; Train et Selection sont constitués à partir des enregistrements restants |
| `group_kfold` | — | ✓ | Plis externes de Validation et partition interne de Selection constitués de groupes entiers |

Dans les partitionnements par groupes, tous les enregistrements d'un groupe appartiennent à la même partition au sein d'un pli. Le groupe peut représenter un objet expérimental, un sujet ou toute autre unité de dépendance. Pour les protocoles K-fold, chaque enregistrement ou groupe appartient une fois à la partition externe de Validation par répétition du partitionnement, avant exclusion des données manquantes.

Les effectifs de Train, Selection et Validation sont exprimés en positions d'enregistrement, ou en nombres de groupes pour le partitionnement par groupes. Par exemple, 200 positions de Train, 20 de Selection et 40 de Validation sont définies par :

```json
{
  "__xtrain_split_type": "chronological",
  "__xtrain_split_train": 200,
  "__xtrain_split_selection": 20,
  "__xtrain_split_validation": 40
}
```

En apprentissage temporel, l'historique nécessaire aux fenêtres et aux décalages précède les positions cibles prévues. Les étiquettes manquantes sont exclues de leur partition, sans imputation ni déplacement vers une autre partition. Pour les données statiques, les candidats utilisent un ensemble commun d'enregistrements complets sur l'union des variables d'entrée retenues et des cibles. Les effectifs prévus et effectifs réels sont enregistrés séparément.

La normalisation est estimée indépendamment pour chaque partitionnement : sur les enregistrements de Train dans le cas statique et sur les observations disponibles à la première origine de prévision prévue de Selection dans le cas temporel. Validation est exclue de la sélection des modèles et du réentraînement statique. Un effectif de Validation nul désactive l'évaluation indépendante dans les protocoles de partitionnement sans K-fold.

## Bibliothèque de modèles

Le registre contient 22 configurations réparties en 11 familles de modèles. Les modèles PyTorch prennent en charge les deux protocoles ; les modèles scikit-learn sont actuellement réservés au protocole statique. Les candidats par défaut restent `GRU:32:1` et `TCN:64-64:2:1-2`. Les autres candidats sont choisis explicitement dans `MODELS`.

| Famille | Configurations enregistrées |
|---|---|
| GRU | `GRU:32:1` |
| Réseau convolutif temporel | `TCN:64-64:2:1-2` |
| Perceptron multicouche | `MLP:32-16`, `MLP:64-32` |
| Régression linéaire | `Linear` |
| Ridge | `Ridge:0.1`, `Ridge:1`, `Ridge:10` |
| Lasso | `Lasso:0.01`, `Lasso:0.1` |
| Régression Ridge à noyau | `KRR:rbf:0.01`, `KRR:rbf:0.1`, `KRR:rbf:1` |
| Régression à vecteurs de support | `SVR:rbf:1`, `SVR:rbf:10`, `SVR:rbf:100` |
| Régression par processus gaussien | `GPR:RBF`, `GPR:Matern32` |
| Forêt aléatoire | `RF:200:4`, `RF:200:none` |
| Extra Trees | `ET:200:4`, `ET:200:none` |

Le [registre des modèles](../spt/__spt__/model/pool.py) définit les hyperparamètres effectifs et les protocoles pris en charge. Les objectifs d'entraînement propres aux modèles sont distincts du critère commun de Selection : les réseaux PyTorch utilisent une fonction de coût de régression configurable, tandis que les méthodes à noyaux et les ensembles d'arbres utilisent leurs procédures d'ajustement natives. La règle de sélection actuelle minimise le score fini de chaque candidat par variable cible ; en cas d'égalité, l'ordre de déclaration prévaut. La mesure par défaut est `mse` ; `rmse` et `r2_loss` sont également disponibles. Les scores sont calculés dans l'espace des valeurs cibles normalisées.

## Configuration des tâches et extensions externes

La configuration est construite selon l'ordre suivant, chaque niveau pouvant remplacer les valeurs définies au niveau précédent :

```text
Configuration domaine / champ / niveau → Configuration du mode → JSON de la tâche
```

Les listes et dictionnaires sont remplacés intégralement. Les configurations de domaine sont stockées dans `spt.tasks/__domain__/`. La tâche peut désigner un fichier JSON existant par son chemin absolu ou relatif ; à défaut, sptBench recherche son nom (avec ou sans `.json`) dans `spt.tasks/`.

| Paramètre | Signification |
|---|---|
| `:protocol` | `temporal` (par défaut) ou `static` |
| `:mode` | `basic` |
| `:pool`, `:root` | Chemins des données d'entrée et du répertoire racine des résultats |
| `_INDEX` | Colonne des clés entières |
| `FEATURES_ALL` | Colonnes numériques disponibles, y compris les cibles |
| `FEATURES` | Sous-ensembles nommés de variables d'entrée |
| `TARGETS` | Variables numériques à prédire, exclues des entrées statiques |
| `CLUSTERS`, `WINDOWS`, `STEPS` | Groupes de séries associées, longueurs d'historique et décalages |
| `MODELS` | Liste ordonnée des configurations enregistrées |
| `__xtrain_split_train`, `__xtrain_split_selection`, `__xtrain_split_validation` | Effectifs prévus en enregistrements ; pour K-fold, effectifs de Train et Validation facultatifs s'ils correspondent aux tailles des plis |
| `__xtrain_split_train_groups`, `__xtrain_split_selection_groups`, `__xtrain_split_validation_groups` | Effectifs en groupes pour `group` ; seul l'effectif de Selection en groupes pour `group_kfold` |
| `__xtrain_split_folds` | Nombre de plis externes (5 par défaut) |
| `__xtrain_split_rounds`, `__xtrain_split_seed` | Nombre de répétitions du partitionnement et graine de base (1 et 24 par défaut) |
| `__xtrain_split_advance`, `__xtrain_split_expanding` | Avancement du partitionnement glissant en enregistrements et option Train croissant |
| `__xtrain_random_round`, `__xtrain_random_seed` | Essais des modèles et graine de base (24 par défaut ; `null` autorise des essais sans graine fixée) |
| `__xtrain_refit` | Réentraînement statique facultatif (`false` par défaut, exige une graine de modèle fixée) |
| `__xtrain_pseudo_label` | Entraînement temporel facultatif sur pseudo-étiquettes avant la prévision finale |
| `__xtrain_normalizer` | `standard` (ou `default`), `minmax`, `log1p`, `disable` |
| `__xtrain_loss_function` | Fonction de coût PyTorch : `mse` ou `huber` |
| `__xfunc_global_measure` | Critère commun de Selection à minimiser |
| `__xtrain_save_candidates` | Enregistrement des scores et prédictions de Selection de tous les candidats exécutés (`false` par défaut) |
| `:threads` | Parallélisme d'exécution ; voir ci-dessous |

Pour `kfold`, spécifier l'effectif de Selection en enregistrements ; pour `group_kfold`, spécifier son effectif en groupes. Les tailles de Train et Validation sont déduites du pli externe, sauf lorsque des effectifs compatibles en enregistrements sont explicitement fournis. Les partitionnements ordonnés utilisent une seule répétition. Les graines de partitionnement et de modèle sont indépendantes ; l'indice de la répétition ou de l'essai est ajouté à sa graine de base respective.

Les fonctions du domaine assurent le chargement, l'alignement temporel et le traitement des résultats. Le mécanisme xfunc recherche d'abord dans le package `__xfunc__/` du répertoire de travail courant, puis dans `spt/__xfunc__/`. La résolution se fait fonction par fonction : un projet peut remplacer une fonction et continuer à utiliser les autres fonctions intégrées. Les mesures globales sont exposées à la racine du package ; les fonctions du domaine sont exposées dans `__xfunc__/regression/<domain>/`. Les fonctions locales peuvent utiliser des imports relatifs au package. Le domaine choisi doit toujours disposer d'une configuration de domaine existante. Les chemins relatifs `:pool` et `:root` sont résolus depuis le dépôt sptBench ; les chemins absolus sont donc pratiques pour les projets externes.

## Installation et exécution

Depuis la racine du dépôt, créer un environnement Python et installer les dépendances indiquées dans [requirements.txt](../requirements.txt). L'environnement de référence est Linux x86-64 avec CPython 3.13.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python spt-train.py TASK INDEX SYMBOL  # temporel, ou statique avec borne
python spt-train.py TASK SYMBOL        # statique, tous les enregistrements admissibles
```

`SYMBOL` identifie la série ou l'objet étudié. `INDEX` est la clé de la borne. Pour un CSV statique, une borne explicite conserve les enregistrements dont la clé est inférieure ou égale à cette valeur. Une tâche uniquement scikit-learn s'exécute sur CPU sans CUDA. Pour exécuter sur CPU une tâche comportant des modèles PyTorch, faire précéder la commande de `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. Par défaut, PyTorch requiert sinon un GPU compatible CUDA.

### Exécution parallèle des candidats

Pour une tâche statique comportant des candidats scikit-learn, une valeur explicite de `:threads` supérieure à 1 active le parallélisme par processus sur les jeux de variables, les configurations de modèles et les essais. Les modèles classiques sont ajustés dans des processus CPU limités chacun à un thread de calcul natif. Pour les tâches mixtes, une place est réservée au processus principal qui exécute PyTorch. Le pool de processus est réutilisé entre les plis ; le nombre de résultats en attente est borné et ceux-ci sont consommés dans l'ordre de déclaration. Les tâches temporelles et celles utilisant uniquement PyTorch conservent leur mécanisme d'exécution. `:threads = 1` correspond à l'exécution séquentielle des candidats. Les graines fixées préservent l'ordre des candidats et l'affectation des graines aux essais ; pour comparer les résultats numériques, conserver également les mêmes réglages des threads natifs, le même environnement logiciel et le même matériel.

## Exemples d'application

### Régression sur données tabulaires statiques

Placer un fichier CSV numérique `sample.csv` dans `work/data/static/pool/`, contenant une clé entière unique `Key`, les colonnes numériques `x1`, `x2`, `y` et éventuellement un identifiant `Group`. Enregistrer la tâche suivante sous `static-example.json` dans le répertoire de travail courant. Avec 100 enregistrements complets, chaque pli externe comporte 60 enregistrements de Train, 20 de Selection et 20 de Validation.

```json
{
  ":domain": "static",
  ":field": "csv",
  ":level": "sample",
  ":mode": "basic",
  ":protocol": "static",
  ":pool": "work/data/static/pool",
  ":root": "work/targets/static-example",
  ":threads": 8,
  "_INDEX": "Key",
  "FEATURES_ALL": ["x1", "x2", "y"],
  "FEATURES": {"X1": ["x1"], "X12": ["x1", "x2"]},
  "TARGETS": ["y"],
  "MODELS": ["Linear", "Ridge:1", "KRR:rbf:0.1", "RF:200:4"],
  "__xtrain_normalizer": "standard",
  "__xfunc_global_measure": "mse",
  "__xtrain_split_type": "kfold",
  "__xtrain_split_folds": 5,
  "__xtrain_split_selection": 20,
  "__xtrain_random_seed": 24,
  "__xtrain_random_round": 3,
  "__xtrain_refit": true,
  "__xtrain_save_candidates": true
}
```

```bash
python spt-train.py static-example.json sample
```

La configuration du domaine statique fournit `WINDOWS = [1]`, `STEPS = [0]` et `CLUSTERS = [0]`. Cette tâche compare deux représentations et quatre configurations de modèles sur cinq plis externes. Pour étudier la généralisation à de nouveaux groupes, utiliser `group_kfold` et une colonne `Group`, en remplaçant `__xtrain_split_selection` par un effectif approprié `__xtrain_split_selection_groups`. Le modèle retenu et sa normalisation sont sauvegardés pour chaque cible et chaque pli.

### Prévision de la tension d'une batterie (UofM)

Le [UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488) (Mohtat, Siegel, Stefanopoulou et Lee, 2021 ; CC BY 4.0 ; [DOI](https://doi.org/10.7302/7tw1-kc35)) illustre l'apprentissage temporel sur des mesures physiques. Télécharger `data.zip` ; si l'archive complète `5d86p0488.zip` est utilisée, extraire d'abord le fichier `data.zip` qu'elle contient. Depuis la racine du dépôt :

```bash
mkdir -p work/data/battery/UofM
unzip /path/to/data.zip data/01/cycling_wExpansion.csv -d work/data/battery/UofM
python spt-train.py uofm-voltage 1000 01
```

La [tâche](../spt.tasks/uofm-voltage.json) prévoit la tension suivante à partir de l'historique du courant et de la tension, avec 350 positions de Train, 100 de Selection et 40 de Validation, et une fenêtre de dix enregistrements. Les enregistrements sont indexés à partir de zéro, dans leur ordre d'origine. Pour la borne 1000, la prévision finale porte sur l'enregistrement 1001 lorsque les observations nécessaires sont disponibles. Les résultats se trouvent dans `work/targets/uofm-voltage/01/1000/`.

### Prévision de séries financières OHLC

La [tâche OHLC](../spt.tasks/ohlc.json) compare des représentations historiques de prix et de volumes à partir d'un CSV local et d'un calendrier de cotation :

```text
work/data/stock/ohlc/pool/
├── __date__.txt
└── _day_csv/
    └── sample.csv
```

Le calendrier contient une clé `YYYYMMDD` par ligne ; les colonnes du CSV sont `Date,Open,Close,High,Low,Volume`. Placer les observations correspondantes avant de lancer :

```bash
python spt-train.py ohlc 20250530 sample
```

Pour activer l'évaluation indépendante, copier la tâche vers `ohlc-eval.json`, redéfinir les trois effectifs et le répertoire racine des résultats, puis exécuter `python spt-train.py ohlc-eval.json 20250530 sample`. L'ajustement propre au domaine OHLC utilise les scores de Selection, et non les erreurs de Validation, pour satisfaire les contraintes d'ordre entre les prix.

## Résultats et reproductibilité

Par défaut, chaque expérience est organisée sous son répertoire racine par symbole et borne (`all` pour une tâche statique sans borne). Les exécutions répétées utilisent des répertoires `run-*` distincts ; `current-run.txt` indique la dernière exécution achevée avec succès. Les partitionnements multiples disposent de répertoires `round-XXXX/fold-XXXX` distincts et d'un `summary.csv` au niveau de l'exécution.

| Sortie | Contenu |
|---|---|
| `datasets*/` | Tenseurs d'entrée et cibles, appartenance aux partitions, clés effectives, ordre des variables, paramètres de normalisation et origines temporelles de prévision |
| `models*/selection*.csv`, `models*/validation*.csv` | Prédictions statiques et bilans des erreurs par variable cible |
| `models*/*_m_*.csv`, `models*/*_eval_*.csv` | Prévisions temporelles de Selection et d'évaluation indépendante, avec les bilans d'erreurs propres au domaine |
| `models*/*.pt`, `models*/*.joblib`, `models*/*.json` | Poids PyTorch ou estimateurs scikit-learn ajustés des modèles retenus, et métadonnées associées |
| `results*/*_p_*.csv` | Prévision temporelle finale et son origine |
| `models*/candidate_scores.csv` | Scores facultatifs de chaque candidat exécuté et de chaque cible, identité du modèle, essai, graine et temps d'ajustement |
| `models*/candidate_predictions.csv` | Valeurs observées et prédictions de Selection par échantillon, avec clés et, le cas échéant, origines temporelles |

Les enregistrements des candidats conservent les valeurs normalisées et les scores effectivement utilisés pour Selection, avant le post-traitement propre au domaine. Les deux tables de candidats se joignent sur `candidate_id` et `target` ; l'appartenance aux groupes figure dans les métadonnées du partitionnement. Seuls les essais réellement exécutés sont enregistrés et seuls les modèles retenus sont sauvegardés. L'enregistrement des candidats est facultatif, car la taille de la table des prédictions augmente avec l'espace des candidats et l'effectif de Selection.

Les tables finales de prédictions sont exprimées dans les unités d'origine des cibles. Les bilans statiques utilisent la moyenne tronquée des erreurs absolues (TMAE), distincte du critère configurable de Selection. Pour les modèles temporels, la sauvegarde finale correspond à l'état obtenu après les phases d'apprentissage incrémental et, le cas échéant, sur pseudo-étiquettes. La fonction commune `load_model_checkpoint(path_prefix)` restaure le modèle et ses métadonnées ; l'interface de prédiction du backend reçoit le tenseur d'entrée normalisé. Charger les estimateurs sauvegardés provenant de sources de confiance dans un environnement logiciel compatible.

Pour reproduire une expérience, conserver la tâche et les configurations héritées, les données, les fonctions du domaine, les graines de partitionnement et de modèle, les versions logicielles, le matériel et les paramètres d'exécution. Les enregistrements complets des candidats permettent également d'analyser le processus de sélection sans répéter les ajustements initiaux.

## Perspectives de recherche

sptBench constitue une base expérimentale pour étudier les représentations des données, la sélection des modèles et les mécanismes d'apprentissage supervisé dans différents domaines. Les représentations temporelles adaptatives, la stabilité de la sélection des modèles, l'apprentissage multi-vues et la collaboration entre objectifs d'apprentissage sont des axes de recherche ; l'implémentation publique actuelle fournit les mécanismes de régression numérique et l'infrastructure expérimentale comparative décrits ci-dessus.

## Citation et licence

Pour utiliser sptBench dans des travaux scientifiques, citer le [dépôt](https://github.com/dominiquehli/sptBench) et indiquer la version ou le commit utilisé. Citer séparément les jeux de données d'origine. Le code source est distribué sous [licence BSD à deux clauses](../LICENSE).
