# sptBench — Swarm Prediction Tensors

[English](README.md) · Français · [中文](README.zh-CN.md)

**Un cadre de recherche modulaire et déclaratif pour la prévision temporelle et l'étude comparative des méthodes d'apprentissage supervisé.**

sptBench a été conçu pour séparer la définition d'une expérience d'apprentissage de sa mise en œuvre. Le chercheur décrit la représentation des données, les modèles candidats et le protocole d'évaluation au moyen de fichiers de configuration JSON. Le cadre fournit les mécanismes communs de construction des jeux de données, d'entraînement, de sélection des modèles et d'évaluation. Il permet ainsi d'étudier différentes représentations et méthodes d'apprentissage sans réécrire l'infrastructure expérimentale pour chaque application.

L'implémentation actuelle prend en charge la régression numérique (y compris à plusieurs cibles) et la classification binaire ou multiclasse à une seule cible, sur des séries temporelles et des données tabulaires statiques. Elle réunit les réseaux de neurones PyTorch, les estimateurs scikit-learn et XGBoost (facultatif) dans un même processus de sélection des modèles. sptBench s'adresse notamment aux travaux dans lesquels le choix de la représentation, de la méthode d'apprentissage et du protocole d'évaluation constitue lui-même une question scientifique.

## Principales fonctionnalités

- **Expérimentation déclarative :** l'espace des candidats est défini par des sous-ensembles nommés de variables, des fenêtres historiques, des groupes de séries associées, des configurations de modèles et des essais aléatoires.
- **Architecture modulaire :** les fonctions propres au domaine (xfunc) paramétrables sont séparées des mécanismes de construction des données, d'apprentissage et d'évaluation. Chaque projet de recherche peut fournir ses propres fonctions et fichiers de tâches.
- **Deux objectifs et deux protocoles d'apprentissage :** régression et classification, chacune avec prévision temporelle incrémentale ou apprentissage statique à paramètres figés lors de la prédiction, avec réentraînement facultatif.
- **Évaluation flexible :** partitionnement chronologique, glissant, aléatoire, par groupes, K-fold et Group K-fold, avec séparation entre sélection et évaluation indépendante.
- **Sélection de modèles hétérogènes :** 44 configurations propres aux objectifs d'apprentissage, dont réseaux de neurones, modèles linéaires, méthodes à noyaux, processus gaussiens, plus proches voisins, classifieurs probabilistes et méthodes à base d'arbres.
- **Exécution efficace :** un seul entraînement par configuration déterministe et partitionnement ; exécution parallèle des candidats statiques sur CPU et sélection dans l'ordre de déclaration.
- **Reproductibilité :** graines configurables, clés entières, métadonnées des partitions et de la normalisation, sauvegarde des modèles et enregistrement facultatif des scores et prédictions de tous les candidats.

## Architecture et espace des candidats

```mermaid
flowchart TD
    A[Données et fonctions du domaine] --> C[Construction et partitionnement des données]
    B[JSON : objectif et protocole] --> C
    C --> D[Espace des candidats]
    D --> E[Protocole temporel]
    D --> F[Protocole statique]
    E --> G[PyTorch]
    F --> H[PyTorch, scikit-learn, XGBoost facultatif]
    G --> I[Sélection par variable cible]
    H --> I
    I --> J[Évaluation indépendante]
    I --> K[Enregistrement facultatif des candidats]
    J --> L[Prédictions et sauvegarde des modèles]
```

Pour chaque décalage de prévision et chaque partitionnement, l'espace expérimental résulte de la combinaison des groupes de séries associées, des longueurs de fenêtres, des jeux de variables, des configurations de modèles et des essais aléatoires. Le cadre entraîne les candidats et retient un modèle pour chaque cible selon le score de Selection configuré. En régression, des représentations, des familles de modèles ou des initialisations différentes peuvent être retenues pour différentes cibles.

L'interface commune utilise des tenseurs d'entrée numériques de dimensions `(N, W, F)`, où `N` désigne le nombre d'échantillons, `W` la longueur de fenêtre et `F` le nombre de variables d'entrée. En régression, les tenseurs cibles et les prédictions ont pour dimensions `(N, D)`, où `D` désigne le nombre de cibles. Le backend scikit-learn de régression aplatit chaque fenêtre et ajuste un estimateur indépendant par cible ; les réseaux de neurones conservent leur structure native à sorties multiples. En classification, une cible entière par échantillon est encodée dans un tenseur `int64` de dimensions `(N, 1)` ; les prédictions sont des matrices de probabilités de dimensions `(N, K)` pour `K` classes déclarées. Les classifieurs PyTorch utilisent K logits et l'entropie croisée, avec softmax lors de la prédiction ; les classifieurs classiques utilisent leur interface native de probabilités.

Pour l'apprentissage statique, `WINDOWS = [1]`, `STEPS = [0]` et `CLUSTERS = [0]`. L'espace des candidats se réduit alors aux jeux de variables, aux modèles et aux essais aléatoires. Un seul essai est nécessaire pour les modèles déterministes.

### Objectifs d'apprentissage

`:objective` est indépendant de `:protocol` et `:mode`. L'objectif par défaut est `regression` ; `classification` prend en charge une seule cible entière, binaire ou multiclasse. Déclarer explicitement l'ensemble et l'ordre des classes dans `CLASSES`, par exemple `[-1, 0, 1]`. Les classes sont encodées par des indices entiers consécutifs, sans normalisation ni imputation de la cible ni conversion des classes originales en nombres flottants. La colonne `probability_i` correspond à `CLASSES[i]` ; la prédiction retient la classe de probabilité maximale, avec priorité à l'ordre déclaré en cas d'égalité. Chaque partition Train initiale effective doit contenir toutes les classes déclarées ; Selection et Validation peuvent n'en contenir qu'une partie. La cible de classification est exclue des jeux de variables d'entrée, y compris en apprentissage temporel. Les fonctions de domaine peuvent construire des variables historiques distinctes, disponibles causalement. Les cibles mixtes régression-classification et les cibles multiples de classification constituent des extensions futures.

## Protocoles d'apprentissage

Les trois partitions sont nommées **Train**, **Selection** et **Validation**. Validation désigne la partition d'évaluation indépendante ; la sélection des modèles repose uniquement sur les scores de Selection. Le protocole d'apprentissage détermine l'utilisation de chaque partition.

| Phase | Temporel (`temporal`) | Statique (`static`) |
|---|---|---|
| Train | Entraînement supervisé initial de chaque candidat | Ajustement de chaque candidat |
| Selection | Prévoir, observer et mettre à jour chaque candidat ; sélectionner par cible | Prédire à paramètres figés ; sélectionner par cible |
| Réentraînement facultatif | — | Réajuster les configurations retenues et la normalisation sur Train + Selection |
| Validation | Prévoir, observer et mettre à jour uniquement les modèles retenus | Évaluer les modèles retenus à paramètres figés |
| Phase finale | Prévision finale ; entraînement préalable facultatif sur pseudo-étiquettes en régression uniquement | Sauvegarder les modèles retenus ou réentraînés |

L'évaluation temporelle est séquentielle (prequential evaluation) : chaque prévision précède l'observation et la mise à jour correspondantes. L'identité du modèle retenu reste fixe, tandis que ses paramètres peuvent évoluer. Le protocole statique évalue au contraire des modèles dont les paramètres sont figés. Lorsque le réentraînement statique (Refit) est activé, les configurations retenues sont réentraînées depuis leur initialisation, avec les graines sélectionnées et une normalisation estimée sur Train + Selection.

L'apprentissage temporel utilise des clés entières ordonnées, par exemple `YYYYMMDD` pour les observations financières journalières ou un indice d'enregistrement pour les mesures de batteries. `WINDOWS` définit la longueur de l'historique et `STEPS` le décalage en positions sur l'axe des enregistrements. Une prévision à un enregistrement d'avance ne correspond pas nécessairement à une durée physique constante. La disponibilité des observations cibles et des informations de normalisation est contrôlée par rapport à chaque origine de prévision. Le partitionnement temporel glissant utilise `STEPS = [1]`.

En classification temporelle, l'apprentissage sur pseudo-étiquettes est désactivé ; l'activer explicitement constitue une erreur. Les étiquettes sont disponibles à leurs propres clés temporelles ; une étiquette manquante exclut uniquement l'échantillon supervisé correspondant. En prévision chronologique sans Validation, le protocole existant s'arrête à la dernière cible observée ; lorsque des étiquettes finales manquent, utiliser l'origine de prévision enregistrée.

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

La normalisation est estimée indépendamment pour chaque partitionnement : sur les enregistrements de Train dans le cas statique et sur les observations disponibles à la première origine de prévision prévue de Selection dans le cas temporel. En classification, seules les entrées numériques sont normalisées. Validation est exclue de la sélection des modèles et du réentraînement statique. Un effectif de Validation nul désactive l'évaluation indépendante dans les protocoles de partitionnement sans K-fold.

## Bibliothèque de modèles

Le registre contient 22 configurations de régression et 22 configurations de classification, soit 44 couples objectif × modèle. Les quatre configurations PyTorch prennent en charge les deux protocoles pour les deux objectifs ; les estimateurs classiques sont réservés au protocole statique. Les candidats de régression par défaut restent `GRU:32:1` et `TCN:64-64:2:1-2` ; la classification exige une liste `MODELS` explicite. Les noms de modèles sont résolus selon l'objectif choisi.

### Régression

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

### Classification

| Famille | Configurations enregistrées |
|---|---|
| GRU | `GRU:32:1` |
| Réseau convolutif temporel | `TCN:64-64:2:1-2` |
| Perceptron multicouche | `MLP:32-16`, `MLP:64-32` |
| Régression logistique | `Logistic:0.1`, `Logistic:1`, `Logistic:10` |
| Forêt aléatoire | `RF:200:4`, `RF:200:none` |
| Extra Trees | `ET:200:4`, `ET:200:none` |
| Classification à vecteurs de support | `SVC:rbf:1`, `SVC:rbf:10`, `SVC:rbf:100` |
| Classification par processus gaussien | `GPC:RBF`, `GPC:Matern32` |
| Plus proches voisins | `KNN:3`, `KNN:5` |
| Bayes naïf gaussien | `GNB` |
| Arbre de décision | `DT:4`, `DT:none` |
| XGBoost (facultatif) | `XGB:500:6` |

Parmi les 22 configurations de régression, 14 sont déterministes et 8 stochastiques ; parmi les 22 configurations de classification, 8 sont déterministes et 14 stochastiques. Les quatre configurations de réseaux de neurones sont stochastiques pour les deux objectifs.

Chaque famille de `nn/`, `regressor/` ou `classifier/` définit ses fabriques, paramètres, protocoles et traitements spécifiques des graines, métadonnées et dépendances. Le [registre](../spt/__spt__/model/pool.py) réunit ces configurations. Le backend générique ajuste, applique, copie et restaure les modèles sélectionnés dans l’ordre de `MODELS`. Les modèles déterministes sont ajustés une fois par configuration et partitionnement ; les modèles stochastiques suivent les essais déclarés. Les fonctions de coût d'entraînement sont distinctes des critères de Selection. PyTorch utilise `mse` ou `huber` en régression et `cross_entropy` en classification ; les estimateurs classiques utilisent leurs procédures natives. La sélection minimise le score fini, avec priorité à l'ordre de déclaration en cas d'égalité. Les mesures de régression (`mse` par défaut, également `rmse`, `r2_loss`, etc.) utilisent les cibles normalisées. Les mesures de classification (`log_loss` par défaut, également `accuracy_loss`, `balanced_accuracy_loss`, `f1_macro_loss`) reçoivent des indices de classes encodés de dimensions `(N,)` et des matrices de probabilités complètes de dimensions `(N, K)`. Les mesures locales peuvent utiliser la même interface propre à l'objectif.

## Configuration des tâches et extensions externes

La configuration est construite selon l'ordre suivant, chaque niveau pouvant remplacer les valeurs définies au niveau précédent :

```text
Configuration domaine / champ / niveau → Configuration du mode → JSON de la tâche
```

Les listes et dictionnaires sont remplacés intégralement. Les configurations de domaine sont stockées dans `spt.tasks/__domain__/`. La tâche peut désigner un fichier JSON existant par son chemin absolu ou relatif ; à défaut, sptBench recherche son nom (avec ou sans `.json`) dans `spt.tasks/`.

| Paramètre | Signification |
|---|---|
| `:objective` | `regression` (par défaut) ou `classification` |
| `:protocol` | `temporal` (par défaut) ou `static` |
| `:mode` | `basic` |
| `:pool`, `:root` | Chemins des données d'entrée et du répertoire racine des résultats |
| `_INDEX` | Colonne des clés entières |
| `FEATURES_ALL` | Variables numériques disponibles et colonnes cibles |
| `FEATURES` | Sous-ensembles nommés de variables d'entrée |
| `TARGETS` | Cibles numériques de régression ou une cible entière de classification ; exclues des entrées statiques et des entrées de classification |
| `CLASSES` | Liste ordonnée d'au moins deux classes entières distinctes en classification |
| `CLUSTERS`, `WINDOWS`, `STEPS` | Groupes de séries associées, longueurs d'historique et décalages |
| `MODELS` | Liste ordonnée des modèles enregistrés pour l'objectif et le protocole ; explicite en classification |
| `__xtrain_split_train`, `__xtrain_split_selection`, `__xtrain_split_validation` | Effectifs prévus en enregistrements ; pour K-fold, effectifs de Train et Validation facultatifs s'ils correspondent aux tailles des plis |
| `__xtrain_split_train_groups`, `__xtrain_split_selection_groups`, `__xtrain_split_validation_groups` | Effectifs en groupes pour `group` ; seul l'effectif de Selection en groupes pour `group_kfold` |
| `__xtrain_split_folds` | Nombre de plis externes (5 par défaut) |
| `__xtrain_split_rounds`, `__xtrain_split_seed` | Nombre de répétitions du partitionnement et graine de base (1 et 24 par défaut) |
| `__xtrain_split_advance`, `__xtrain_split_expanding` | Avancement du partitionnement glissant en enregistrements et option Train croissant |
| `__xtrain_random_round`, `__xtrain_random_seed` | Essais des modèles et graine de base (24 par défaut ; `null` autorise des essais sans graine fixée) |
| `__xtrain_refit` | Réentraînement statique facultatif (`false` par défaut, exige une graine de modèle fixée) |
| `__xtrain_pseudo_label` | Apprentissage facultatif sur pseudo-étiquettes avant la prévision finale en régression temporelle ; désactivé en classification |
| `__xtrain_normalizer` | `standard` (ou `default`), `minmax`, `log1p`, `disable` |
| `__xtrain_loss_function` | Fonction de coût PyTorch : `mse` ou `huber` en régression, `cross_entropy` en classification |
| `__xfunc_global_measure` | Critère commun de Selection à minimiser ; interface propre à l'objectif |
| `__xtrain_save_candidates` | Enregistrement des scores et prédictions de Selection de tous les candidats exécutés (`false` par défaut) |
| `:threads` | Parallélisme d'exécution ; voir ci-dessous |

Pour `kfold`, spécifier l'effectif de Selection en enregistrements ; pour `group_kfold`, spécifier son effectif en groupes. Les tailles de Train et Validation sont déduites du pli externe, sauf lorsque des effectifs compatibles en enregistrements sont explicitement fournis. Les partitionnements ordonnés utilisent une seule répétition. Les graines de partitionnement et de modèle sont indépendantes ; l'indice de la répétition ou de l'essai est ajouté à sa graine de base respective.

Lors de la réutilisation d'une configuration de domaine pour un autre objectif, vérifier la fonction de coût, la mesure et le réglage des pseudo-étiquettes hérités. Une tâche de classification sur batteries remplace par exemple les réglages de régression hérités par `cross_entropy`, `log_loss` et `false`, respectivement.

Les fonctions du domaine assurent le chargement, l'alignement temporel et le traitement des résultats. Le mécanisme xfunc recherche d'abord dans le package `__xfunc__/` du répertoire de travail courant, puis dans `spt/__xfunc__/`. La résolution se fait fonction par fonction : un projet peut remplacer une fonction et continuer à utiliser les autres fonctions intégrées. Les mesures globales sont exposées à la racine du package ; les fonctions du domaine sont exposées dans `__xfunc__/train/<domain>/`. Les fonctions locales peuvent utiliser des imports relatifs au package. Le domaine choisi doit toujours disposer d'une configuration de domaine existante. Les chemins relatifs `:pool` et `:root` sont résolus depuis le dépôt sptBench ; les chemins absolus sont donc pratiques pour les projets externes.

L’entrée commune est `spt.train.train()`. Les xfunc de domaine, locales ou intégrées, ont des implémentations indépendantes. Elles peuvent utiliser la configuration publique, les entrées-sorties et le [module Dataset indépendant du domaine](../spt/__xfunc__/train/dataset.py) pour la normalisation, l’alignement et les fenêtres. Les fonctions configurables, notamment l’ajustement et le tracé, passent par le résolveur. Chaque domaine interprète ses données. La classification temporelle transmet les `class_labels` encodés séparément et utilise la sortie de classification générique.

### Paramétrage des fonctions xfunc

Les déclarations de fonctions xfunc, intégrées ou locales, acceptent des paramètres nommés facultatifs :

```text
function_name:key=value:key=value
```

Par exemple, la configuration suivante utilise un critère robuste de Selection qui écarte les deux plus grands résidus en valeur absolue avant de calculer la MSE :

```json
{
  "__xfunc_global_measure": "mse_robust:k=2"
}
```

Un autre critère de Selection possible est `tmae:trim=0.1`. Les valeurs des paramètres peuvent être des chaînes de caractères, des entiers, des nombres à virgule flottante, des booléens (`true`, `false`) ou `null`. Pour une chaîne contenant `:` ou `=`, utiliser des guillemets doubles (en les échappant dans la chaîne JSON englobante). Les paramètres sont liés par leur nom à la fonction résolue ; les déclarations sans paramètres conservent leur sémantique initiale. La priorité donnée aux fonctions locales reste inchangée et les paramètres invalides sont signalés, sans repli sur la fonction intégrée. La déclaration complète du critère, paramètres compris, est conservée dans les métadonnées des modèles sauvegardés et les scores des candidats.

Pour les graphiques financiers, la fonction de représentation des erreurs associée est recherchée en ajoutant `_recovery` au nom de base de la fonction de tracé ; les paramètres de cette dernière ne lui sont pas transmis automatiquement.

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

`SYMBOL` identifie la série ou l'objet étudié. La CLI transmet `INDEX` tel quel au chargeur dans `spt.task.cfg.SPT_INDEX`. Les actions utilisent des dates compactes ou avec tirets, les batteries une position ou une clé, et un chargeur local peut interpréter `event-001928`. Après chargement, les clés entières du Dataset servent au tri et à l’alignement. La couche de chemins encode les identifiants impropres aux noms de répertoires. Une tâche Static sans index utilise `all`. Pour un CSV statique, une borne explicite conserve les enregistrements dont la clé est inférieure ou égale à cette valeur. Une tâche uniquement scikit-learn s'exécute sur CPU sans CUDA. Pour exécuter sur CPU une tâche comportant des modèles PyTorch, faire précéder la commande de `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. Par défaut, PyTorch requiert sinon un GPU compatible CUDA.

XGBoost est une dépendance facultative, utilisée uniquement par le classifieur statique `XGB:500:6`. Si cette configuration est nécessaire, l'installer avec `python -m pip install xgboost`. Les autres modèles et tous les exemples fournis utilisent les dépendances de base.

### Exécution parallèle des candidats

Pour une tâche statique comportant des candidats scikit-learn, une valeur explicite de `:threads` supérieure à 1 active le parallélisme par processus sur les jeux de variables, les configurations de modèles et les essais. Les modèles classiques sont ajustés dans des processus CPU limités chacun à un thread de calcul natif. Pour les tâches mixtes, une place est réservée au processus principal qui exécute PyTorch. Le pool de processus est réutilisé entre les plis ; le nombre de résultats en attente est borné et ceux-ci sont consommés dans l'ordre de déclaration. Les tâches temporelles et celles utilisant uniquement PyTorch conservent leur mécanisme d'exécution. `:threads = 1` correspond à l'exécution séquentielle des candidats. Les graines fixées préservent l'ordre des candidats et l'affectation des graines aux essais ; pour comparer les résultats numériques, conserver également les mêmes réglages des threads natifs, le même environnement logiciel et le même matériel.

## Exemples d'application

Le dépôt contient des jeux de données d'application dans [`examples/`](../examples/) et leurs configurations de tâches dans [`spt.tasks/`](../spt.tasks/). Après avoir installé les dépendances et activé l'environnement Python, exécuter au choix l'une des commandes suivantes depuis la racine du dépôt :

```bash
./examples/run-cpu.sh
```

```bash
./examples/run-gpu.sh
```

Le [script CPU](../examples/run-cpu.sh) force l'exécution des six expériences sur CPU, même sur une machine équipée d'un GPU. Le [script GPU](../examples/run-gpu.sh) utilise CUDA pour les quatre expériences de prévision temporelle ; les expériences statiques sur les supercondensateurs et Iris utilisent scikit-learn sur CPU avec deux processus de calcul dans les deux scripts. L'exécution sur GPU nécessite un GPU compatible CUDA et un environnement PyTorch compatible.

| Expérience | Objectif | Protocole | Tâche d'apprentissage |
|---|---|---|---|
| Prévision OHLC | Régression | Temporel | Prévoir les prix d'ouverture, maximum, minimum et clôture |
| OHLC avec évaluation indépendante | Régression | Temporel | Évaluer les modèles retenus sur des observations ultérieures |
| Prévision de tension UofM | Régression | Temporel | Prévoir la tension suivante à partir de l'historique du courant et de la tension |
| Régression sur les supercondensateurs | Régression | Statique | Comparer les représentations et modèles pour prédire la capacité spécifique |
| Classification des espèces Iris | Classification | Statique | Prédire l'une des trois espèces à partir des mesures florales |
| Classification de direction OHLC | Classification | Temporel | Prédire la direction du prochain prix de clôture |

Les commandes suivantes reproduisent les tâches individuelles des deux scripts. Les exécuter depuis la racine du dépôt, après activation de l'environnement Python. Pour une tâche PyTorch sur CPU uniquement, préfixer la commande `python` correspondante par `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. Les deux scripts fournis configurent déjà l'environnement d'exécution.

| Configuration | Commande (après `python spt-train.py`) | Train / Selection / Validation | Ajustements initiaux des candidats par partitionnement |
|---|---|---|---:|
| [`ohlc.json`](../spt.tasks/ohlc.json) | `ohlc 20250530 sample` | 29 / 6 / 0 enregistrements | 4 |
| [`ohlc-eval.json`](../spt.tasks/ohlc-eval.json) | `ohlc-eval 20250530 sample` | 29 / 6 / 20 enregistrements | 4 |
| [`uofm-voltage.json`](../spt.tasks/uofm-voltage.json) | `uofm-voltage 1000 01` | 350 / 100 / 40 enregistrements | 6 |
| [`supercapacitor.json`](../spt.tasks/supercapacitor.json) | `supercapacitor sample` | 41–42 / 14 / 13–14 électrodes, 5 plis | 8 |
| [`iris.json`](../spt.tasks/iris.json) | `iris sample` | 100 / 20 / 30 enregistrements, 5 plis | 8 |
| [`ohlc-direction.json`](../spt.tasks/ohlc-direction.json) | Voir la commande depuis l'espace de travail local ci-dessous | 60 / 10 / 20 enregistrements | 4 |

Ces effectifs sont les tailles prévues des partitions et les nombres d'ajustements initiaux des candidats, hors mises à jour incrémentales temporelles et réentraînements statiques. Tous les résultats sont écrits sous `work/targets/<task>/`.

### Régression statique sur les supercondensateurs

L'exemple des supercondensateurs utilise 435 enregistrements expérimentaux provenant de 69 électrodes, avec les descripteurs des matériaux et la densité de courant comme variables d'entrée, et la capacité spécifique comme cible de régression. Un identifiant d'électrode dans `Group` représente l'objet expérimental. L'évaluation par groupes maintient les mesures d'une même électrode dans une même partition au sein d'un pli et évalue la généralisation à d'autres électrodes.

Cet exemple illustre le protocole statique, la comparaison des jeux de variables, la sélection de modèles scikit-learn hétérogènes et l'évaluation indépendante. Consulter sa configuration JSON pour connaître les jeux de variables, les configurations de modèles et les paramètres de partitionnement par groupes avant d'étendre l'expérience. Le domaine statique fournit `WINDOWS = [1]`, `STEPS = [0]` et `CLUSTERS = [0]`.

Pour une nouvelle application de régression statique, utiliser la même configuration de domaine et déclarer les colonnes numériques disponibles dans `FEATURES_ALL`, les jeux de variables d'entrée dans `FEATURES` et les cibles numériques dans `TARGETS`. Conserver l'identifiant entier des enregistrements et la colonne facultative `Group` séparément des entrées et cibles numériques.

### Prévision de la tension d'une batterie (UofM)

Le [UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488) (Mohtat, Siegel, Stefanopoulou et Lee, 2021 ; CC BY 4.0 ; [DOI](https://doi.org/10.7302/7tw1-kc35)) illustre l'apprentissage temporel sur des mesures physiques. Le dépôt contient les 5 000 premiers enregistrements de la cellule 01 ; les [informations de provenance et de licence](../examples/uofm/README.md) accompagnent cet extrait.

La [tâche de prévision de la tension](../spt.tasks/uofm-voltage.json) prévoit la prochaine observation de tension à partir de l'historique du courant et de la tension. Les enregistrements sont indexés à partir de zéro, dans leur ordre d'origine. L'exemple utilise des prévisions chronologiques et des mises à jour incrémentales, avec un intervalle d'évaluation indépendante. L'extrait fourni suffit pour exécuter l'exemple, sans téléchargement supplémentaire du jeu de données.

### Prévision de séries financières OHLC

La [tâche OHLC](../spt.tasks/ohlc.json) compare des représentations historiques de prix et de volumes à partir d'une série quotidienne anonymisée (745 enregistrements du 2024-01-02 au 2026-11-30) et de son calendrier de cotation fournis dans le dépôt. Les dates du calendrier peuvent être écrites sous la forme `YYYYMMDD` ou `YYYY-MM-DD` ; les colonnes du CSV sont `Date,Open,Close,High,Low,Volume`.

Les deux expériences OHLC illustrent la prévision temporelle ordinaire et la prévision avec un intervalle d'évaluation indépendante. Elles réutilisent les mêmes données et fonctions du domaine. L'ajustement propre au domaine OHLC utilise les scores de Selection, et non les erreurs de Validation, pour satisfaire les contraintes d'ordre entre les prix.

Lorsque `TARGETS` contient `Open`, `High`, `Low` et `Close`, la fonction intégrée de sortie des séries financières génère également des comparaisons en chandeliers japonais pour Selection et, si elle existe, Validation. Chaque figure présente les valeurs OHLC observées en haut et les valeurs prédites en bas, avec des axes communs de dates et de prix. Elle utilise les mêmes observations pour lesquelles toutes les valeurs sont finies des deux côtés, ainsi que les prédictions ajustées enregistrées dans le CSV correspondant. La direction du chandelier est définie par la position de Close par rapport à Open, avec une couleur neutre en cas d'égalité.

Par défaut, les chandeliers haussiers sont rouges et les chandeliers baissiers sont verts. Pour utiliser le vert à la hausse et le rouge à la baisse, ajouter le paramètre suivant à la configuration de la tâche :

```json
{
  "__xfunc_domain_output": "output_day_predictions:color=green"
}
```

### Classification statique des espèces Iris

La [tâche Iris](../spt.tasks/iris.json) utilise les 150 enregistrements fournis par scikit-learn, avec quatre mesures et trois espèces. Les [informations de provenance et de citation](../examples/iris/README.md) accompagnent les données. La tâche compare les variables des pétales seules et de la fleur entière avec la régression logistique, KNN, Bayes naïf gaussien et un arbre de décision. Les cinq plis externes comportent chacun 100 enregistrements de Train, 20 de Selection et 30 de Validation, avec réentraînement statique et enregistrement complet des candidats. L'expérience illustre les probabilités multiclasses et la sélection de modèles entre jeux de variables.

### Classification temporelle de direction OHLC

La [tâche de direction](../spt.tasks/ohlc-direction.json) réutilise les données OHLC et le calendrier fournis. Sa [fonction xfunc locale](../examples/ohlc-direction/__xfunc__/train/stock/__init__.py) définit `Direction[t]` à 1 si `Close[t] > Close[t-1]`, et à 0 sinon ; l'étiquette est manquante si l'un des deux prix manque. L'étiquette est disponible à l'enregistrement t ; `STEPS = [1]` prévoit donc la direction de l'enregistrement suivant à partir des seules variables historiques. Deux jeux de variables (prix seuls ou prix et volume), les candidats GRU et MLP et des partitions chronologiques de 60/10/20 enregistrements illustrent la classification binaire temporelle. Pour exécuter cette tâche séparément, utiliser son répertoire de travail local :

```bash
(cd examples/ohlc-direction && python ../../spt-train.py ohlc-direction 20250530 sample)
```

Pour une exécution uniquement sur CPU, définir `CUDA_VISIBLE_DEVICES="" SPT_GPU=false` comme pour les autres tâches PyTorch. L'expérience enregistre les classes prédites, les deux probabilités et les origines de prévision.

## Résultats et reproductibilité

Par défaut, chaque expérience est organisée sous son répertoire racine par symbole et borne (`all` pour une tâche statique sans borne). Les exécutions répétées utilisent des répertoires `run-*` distincts ; `current-run.txt` indique la dernière exécution achevée avec succès. Les partitionnements multiples disposent de répertoires `round-XXXX/fold-XXXX` distincts et d'un `summary.csv` au niveau de l'exécution.

| Sortie | Contenu |
|---|---|
| `datasets*/` | Tenseurs d'entrée et cibles, partitions, clés effectives, ordre des variables, normalisation, encodage des classes et origines temporelles selon le cas |
| `models*/selection*.csv`, `models*/validation*.csv` | Prédictions et bilans des métriques de classification statique et temporelle ; prédictions et bilans d'erreurs de régression statique |
| `models*/*_m_*.csv`, `models*/*_eval_*.csv` | Prédictions de Selection et d'évaluation indépendante en régression temporelle, avec bilans d'erreurs du domaine |
| `models*/*_ohlc_selection_*.png`, `models*/*_ohlc_validation_*.png` | Comparaisons OHLC en chandeliers japonais, valeurs observées et prédites sur des axes communs |
| `models*/*.pt`, `models*/*.joblib`, `models*/*.json` | Poids PyTorch ou estimateurs classiques retenus, et métadonnées associées |
| `results*/*_p_*.csv`, `results*/forecast_s*.csv` | Prévision temporelle finale de régression ou de classification et son origine |
| `models*/candidate_scores.csv` | Scores facultatifs de chaque candidat exécuté et de chaque cible, identité du modèle, essai, graine et temps d'ajustement |
| `models*/candidate_predictions.csv` | Valeurs observées et prédictions de Selection par échantillon, probabilités de toutes les classes en classification, clés et origines temporelles selon le cas |

Les enregistrements des candidats conservent les valeurs et scores effectivement utilisés pour Selection, avant le post-traitement du domaine. En régression, ils contiennent les valeurs cibles normalisées ; en classification, les classes originales, les prédictions décodées et les probabilités complètes dans l'ordre déclaré. Les deux tables se joignent sur `candidate_id` et `target` au sein de chaque exécution ou pli ; l'appartenance aux groupes et l'encodage des classes figurent dans les métadonnées. Seuls les essais réellement exécutés sont enregistrés et seuls les modèles retenus sont sauvegardés. L'enregistrement des candidats est facultatif, car la taille de la table des prédictions augmente avec l'espace des candidats et l'effectif de Selection.

Les tables finales de régression sont exprimées dans les unités d'origine des cibles. Les bilans de régression statique utilisent la moyenne tronquée des erreurs absolues (TMAE). En classification, les métriques sont l'Accuracy, la Balanced Accuracy (rappel moyen des classes observées), le Macro F1 (toutes les classes déclarées, score nul si indéfini) et la Log Loss (toutes les classes déclarées), distinctes du critère configurable de Selection. La classification statique produit `selection.csv` et, si applicable, `validation.csv` ; la classification temporelle utilise `selection_s{step}.csv`, `validation_s{step}.csv` et `forecast_s{step}.csv`. Les bilans des phases utilisent le suffixe `_error.csv`. La sauvegarde temporelle finale correspond à l'état obtenu après les phases incrémentales et, en régression le cas échéant, l'apprentissage sur pseudo-étiquettes. La fonction `load_model_checkpoint(path_prefix)` restaure le modèle et ses métadonnées ; le backend reçoit des tenseurs d'entrée normalisés et renvoie des valeurs de régression ou des probabilités complètes. L'ordre et l'encodage des classes figurent dans les métadonnées. Charger les estimateurs provenant de sources de confiance dans un environnement compatible.

Par exemple, la première exécution de la classification de direction OHLC écrit `work/targets/ohlc-direction/sample/20250530/models_basic/validation_s1.csv` et `work/targets/ohlc-direction/sample/20250530/results_basic/forecast_s1.csv`. Le CSV d'une phase de classification contient la clé d'enregistrement, `origin` le cas échéant, `actual`, `prediction` et les colonnes `probability_i` dans l'ordre déclaré. Le CSV de prévision contient `origin`, `step`, `prediction` et les colonnes de probabilités. Les noms historiques des fichiers de régression temporelle restent propres au domaine pour préserver la compatibilité.

Pour reproduire une expérience, conserver la tâche et les configurations héritées, les données, les fonctions du domaine, les graines de partitionnement et de modèle, les versions logicielles, le matériel et les paramètres d'exécution. Les enregistrements complets des candidats permettent également d'analyser le processus de sélection sans répéter les ajustements initiaux.

## Expérimentation agentique

L'interface déclarative est également adaptée aux agents de programmation tels que Codex. Un agent peut traduire une question de recherche en tâches JSON, les exécuter en ligne de commande et analyser les résultats structurés, sans réimplémenter la chaîne d'apprentissage commune. Les expériences pilotées directement par un chercheur ou assistées par un agent utilisent la même interface ; aucune API agentique spécifique ni interface graphique n'est nécessaire.

Le [guide des agents de recherche](AGENTS.md) décrit la démarche recommandée, les limites des configurations et extensions, ainsi que le protocole expérimental. Demander à l'agent de lire ce guide et le présent README au début d'une session de recherche.

Une démarche type consiste à :

1. Donner à l'agent accès au dépôt et aux données de recherche. Lui demander de lire le guide, les configurations de tâches pertinentes, les configurations de domaine, le registre des modèles et les interfaces xfunc.
2. Définir la question scientifique, l'objectif d'apprentissage, le protocole de partitionnement et le budget de calcul. L'agent prépare les tâches JSON en déclarant les jeux de variables, les modèles candidats, les essais aléatoires et le parallélisme, avec des extensions xfunc locales uniquement si nécessaire.
3. Exécuter les exemples fournis avec `./examples/run-cpu.sh` ou `./examples/run-gpu.sh` pour se familiariser avec la démarche. Pour les nouvelles expériences, exécuter `spt-train.py` depuis l'espace de travail du projet. Activer `__xtrain_save_candidates` lorsque l'analyse nécessite les scores ou les prédictions de tous les candidats plutôt que des seuls modèles retenus.
4. Analyser les résultats, les métadonnées du partitionnement et les enregistrements des candidats. Faire évoluer le protocole expérimental sur les données de développement et réserver la partition indépendante Validation à l'évaluation du protocole finalisé.

Par exemple, on peut donner à un agent de programmation l'instruction suivante :

> Lis `docs/AGENTS.md`, `docs/README.md` et les fichiers sources pertinents. À partir de l'exemple fourni sur les supercondensateurs, examine le jeu de données et sa configuration. Conçois une expérience comparative avec plusieurs jeux de variables et modèles de régression enregistrés, en utilisant des partitionnements par groupes pour maintenir ensemble les mesures d'une même électrode. Utilise des graines de partitionnement et de modèle fixées, active l'enregistrement des candidats et règle `:threads` en fonction du CPU et de la mémoire disponibles. Exécute l'expérience, indique les nombres de candidats effectivement exécutés et les modèles retenus, puis analyse les scores de Selection par jeu de variables et famille de modèles. Évalue le protocole finalisé sur les données indépendantes de Validation. Conserve la tâche, les chemins des résultats et l'analyse dans un espace de travail de recherche distinct. Utilise le moteur d'apprentissage existant sans modifier son code source.

Cette démarche sépare la conception des expériences de leur exécution. L'agrandissement de l'espace des candidats se traduit généralement par une modification de la spécification plutôt que par l'écriture de code d'entraînement supplémentaire ; le moteur commun assure l'ordonnancement des candidats, la sélection des modèles et la sauvegarde des résultats. L'agent peut produire des scripts d'analyse, des tableaux et des figures à partir des résultats enregistrés. Le chercheur reste responsable de la question scientifique, du protocole d'évaluation et de l'interprétation des résultats.

## Perspectives de recherche

sptBench constitue une base expérimentale pour étudier les représentations des données, la sélection des modèles et les mécanismes d'apprentissage supervisé dans différents domaines. L'implémentation publique actuelle couvre la régression et la classification à une seule cible selon les protocoles temporel et statique décrits ci-dessus. Les représentations temporelles adaptatives, la stabilité de la sélection des modèles, l'apprentissage multi-vues et la collaboration entre objectifs d'apprentissage sont des axes de recherche.

## Citation et licence

Pour utiliser sptBench dans des travaux scientifiques, citer le [dépôt](https://github.com/dominiquehli/sptBench) et indiquer la version ou le commit utilisé. Citer séparément les jeux de données d'origine. Le code source est distribué sous [licence BSD à deux clauses](https://github.com/dominiquehli/sptBench/blob/3aa4ad24d21d8a79feab5e16e90496e7bf06780a/LICENSE).
