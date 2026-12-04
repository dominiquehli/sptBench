# sptBench — Swarm Prediction Tensors

[English](README.md) · Français · [中文](README.zh-CN.md)

**Un cadre expérimental modulaire et déclaratif pour la prévision de séries temporelles et l’étude comparative des
méthodes d’apprentissage.**

sptBench a été conçu pour faciliter l’expérimentation de différentes méthodes d’apprentissage sur des séries temporelles
sans avoir à réécrire, pour chaque expérience, les traitements de préparation des données, d’entraînement et
d’évaluation. Des configurations de tâches au format JSON permettent de faire varier les variables d’entrée, la longueur
de l’historique, les groupes de séries associées, l’architecture des modèles et leur initialisation aléatoire dans un
même cadre expérimental.

L’implémentation actuelle est consacrée à la régression numérique, à l’apprentissage incrémental et à la sélection des
modèles par variable cible. Les exemples portant sur des données financières et des données de batteries illustrent la
réutilisation des mêmes mécanismes d’apprentissage dans différents domaines d’application. sptBench constitue également
une base de travail pour la recherche sur les représentations temporelles et l’apprentissage collaboratif.

## Principales fonctionnalités

- **Expérimentation déclarative :** l’espace expérimental est défini par les configurations du domaine, les
  sous-ensembles de variables et les paramètres propres à chaque tâche.
- **Architecture modulaire :** la préparation des données et le traitement des résultats propres à chaque domaine sont
  séparés des modèles et des procédures d’apprentissage réutilisables.
- **Souplesse des entrées et des sorties :** entrées multivariées, régression à une ou plusieurs sorties, différentes
  longueurs d’historique et différents groupes de séries associées.
- **Comparaison systématique des modèles :** modèles candidats GRU et TCN, essais avec différentes initialisations
  aléatoires et sélection du meilleur candidat pour chaque variable cible.
- **Apprentissage incrémental :** entraînement initial suivi de prévisions, d’observations et de mises à jour
  successives des modèles.
- **Évaluation séquentielle indépendante :** évaluation sur un intervalle distinct de celui utilisé pour la sélection,
  avec poursuite de l’apprentissage incrémental.
- **Reproductibilité :** graines aléatoires configurables, indices temporels entiers, métadonnées des échantillons,
  sauvegarde des poids et conservation de la précision numérique des résultats.

## Architecture et déroulement de l’apprentissage

```mermaid
flowchart TD
    A[Données du domaine] --> C[Construction des jeux de données]
    B[Configuration JSON de la tâche] --> C
    C --> D[Espace des modèles candidats]
    D --> E[Entraînement initial - Cold]
    E --> F[Entraînement incrémental des candidats - Warm]
    F --> G[Sélection par variable cible]
    G --> H{Évaluation indépendante activée ?}
    H -- Oui --> I[Évaluation incrémentale des modèles retenus]
    H -- Non --> J[Entraînement facultatif sur pseudo-étiquettes]
    I --> J
    J --> K[Prévision finale]
    G --> L[Résultats de sélection]
    I --> M[Résultats d’évaluation]
K --> N[Prévisions et sauvegarde des modèles]
```

Pour chaque horizon de prévision, l’espace des candidats résulte de la combinaison des groupes de séries associées, des
longueurs de fenêtres, des jeux de variables, des configurations de modèles enregistrées et des essais d’initialisation.
Chaque candidat est entraîné indépendamment et peut comporter plusieurs sorties de régression. La sélection est ensuite
effectuée pour chaque variable cible à partir de la mesure d’erreur configurée. Des modèles différents peuvent donc être
retenus pour des variables cibles différentes.

Les entrées du mécanisme commun d’apprentissage sont des tenseurs de dimensions `(batch, window, features)` à longueur
de fenêtre fixe ; les sorties de régression ont pour dimensions `(batch, targets)`. GRU et TCN sont actuellement
inscrits dans le registre des modèles, auquel d’autres architectures peuvent être ajoutées.

### Indices temporels

Le cœur du système utilise des indices temporels entiers ordonnés. Leur interprétation dépend du domaine : dates au
format `YYYYMMDD` pour les données financières journalières, indices d’enregistrements pour l’exemple sur les batteries.
Cette convention dissocie l’alignement et l’ordre des échantillons de l’interprétation calendaire ou physique du temps.

`WINDOWS` définit la longueur de l’historique utilisé en entrée et `STEPS` le décalage de prévision sur l’axe temporel
considéré. Prévoir l’enregistrement suivant ne revient donc pas nécessairement à prévoir à un horizon de durée physique
constante.

## Configuration des tâches

Les fichiers de tâches se trouvent dans `spt.tasks/`. La configuration est construite selon l’ordre suivant, chaque
niveau pouvant remplacer les valeurs définies au niveau précédent :

```text
Configuration domaine / champ / niveau → Configuration du mode → JSON de la tâche
```

La valeur d’une clé est remplacée intégralement, y compris lorsqu’il s’agit d’une liste ou d’un dictionnaire.
`FEATURES_ALL` définit explicitement l’espace des variables disponibles, tandis que `FEATURES` en définit les
sous-ensembles utilisés en entrée dans les expériences. Le choix des variables cibles est indépendant du sous-ensemble
utilisé en entrée ; dans l’implémentation actuelle de la régression, les variables cibles doivent figurer dans
`FEATURES_ALL`.

| Paramètre               | Signification                                                                                                                  |
|-------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `FEATURES_ALL`          | Ensemble des variables disponibles pour la tâche                                                                               |
| `FEATURES`              | Sous-ensembles nommés de variables d’entrée                                                                                    |
| `TARGETS`               | Variables numériques à prévoir                                                                                                 |
| `CLUSTERS`              | Groupes candidats de séries associées ; `0` utilise uniquement la série cible                                                  |
| `WINDOWS`               | Longueurs des fenêtres historiques à comparer                                                                                  |
| `STEPS`                 | Décalages de prévision                                                                                                         |
| `__xtrain_random_round` | Nombre d’essais d’initialisation par configuration candidate                                                                   |
| `__xtrain_random_seed`  | Graine aléatoire de base (`24` par défaut pour les tâches boursières) ; graine de l’essai = graine de base + indice de l’essai |
| `__xtrain_samples`      | Nombre maximal de positions temporelles historiques utilisées pour construire les échantillons                                 |
| `__xtrain_tail`         | Nombre d’échantillons étiquetés réservés à l’entraînement Warm et à la sélection                                               |
| `__xtrain_evaluation`   | Nombre d’échantillons étiquetés réservés à l’évaluation indépendante (`0` la désactive)                                        |
| `__xtrain_pseudo_label` | Activation ou désactivation de l’entraînement final facultatif sur pseudo-étiquettes                                           |

La normalisation (`__xtrain_normalizer`) et la fonction de coût (`__xtrain_loss_function`) sont également configurables.
Les options disponibles sont `standard` ou `default` (centrage-réduction), `minmax`, `log1p` et `disable` pour la
normalisation, ainsi que `mse` et `huber` pour le coût de régression.

## Protocole d’évaluation

sptBench distingue la sélection des modèles de l’évaluation des modèles retenus. Lorsque l’évaluation indépendante est
activée, les échantillons étiquetés sont répartis chronologiquement en trois intervalles successifs :

| Phase      | Modèles concernés          | Objectif                                                                                                            |
|------------|----------------------------|---------------------------------------------------------------------------------------------------------------------|
| Cold       | Tous les candidats         | Entraînement supervisé initial                                                                                      |
| Warm       | Tous les candidats         | Prévoir, observer et mettre à jour les poids ; estimer les erreurs pour sélectionner les modèles par variable cible |
| Evaluation | Modèles retenus uniquement | Prévoir, observer et mettre à jour les poids ; mesurer les performances sur les observations suivantes              |

Le modèle retenu pour chaque cible reste le même pendant l’évaluation, mais ses paramètres continuent à évoluer. Les
phases Warm et Evaluation s’appuient sur le même mécanisme d’apprentissage incrémental. Il s’agit d’une **évaluation
séquentielle (prequential evaluation)**, et non d’une évaluation à paramètres figés.

Lorsque l’évaluation indépendante est activée, la sélection des séries associées, lorsqu’elle intervient, et
l’estimation des paramètres de normalisation utilisent les informations disponibles à l’instant de la première prévision
de la phase Warm. Seules les valeurs effectivement observées des cibles servent d’étiquettes d’apprentissage supervisé ;
le traitement des valeurs manquantes en entrée en est dissocié. L’évaluation indépendante exige actuellement
`STEPS = [1]`.

Par exemple, pour 40 positions temporelles complètes et exploitables, une fenêtre de cinq observations et un pas de
prévision, les paramètres suivants donnent 21 échantillons pour Cold, 6 pour Warm et 8 pour Evaluation :

```json
{
  "__xtrain_samples": 40,
  "__xtrain_tail": 6,
  "__xtrain_evaluation": 8,
  "WINDOWS": [
    5
  ],
  "STEPS": [
    1
  ]
}
```

Ces paramètres peuvent être redéfinis dans une tâche existante. Si `__xtrain_evaluation` est absent ou vaut zéro, le
processus de prévision se déroule sans intervalle d’évaluation indépendant. La dernière phase supervisée est suivie de
l’entraînement facultatif sur pseudo-étiquettes, puis de la prévision finale.

## Installation et utilisation

Exécuter les commandes suivantes à la racine du dépôt. L’environnement de référence est Linux x86-64 avec CPython
3.13.18. Les versions des dépendances sont indiquées dans `requirements.txt`.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

Par défaut, le programme requiert un GPU compatible CUDA. Pour une exécution sur GPU, installer un pilote NVIDIA
compatible et vérifier que PyTorch a accès à CUDA.

La syntaxe générale de la commande est :

```text
python spt-train.py TASK INDEX SYMBOL
```

`TASK` désigne un fichier JSON de `spt.tasks/` sans son extension, `INDEX` la borne temporelle de l’expérience et
`SYMBOL` l’identifiant de la série ou de l’objet étudié.

Pour une exécution sur CPU, faire précéder la commande de `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. Le premier paramètre
masque les GPU et le second désactive le contrôle de CUDA au démarrage.

## Exemples d’application

### Prévision de la tension d’une batterie (UofM)

Cet exemple utilise le *UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset* (Mohtat, Siegel, Stefanopoulou et
Lee, 2021 ; CC BY 4.0). Télécharger `data.zip` depuis
le [dépôt Deep Blue Data de l’Université du Michigan](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488)
([DOI du jeu de données](https://doi.org/10.7302/7tw1-kc35)). Si l’archive complète `5d86p0488.zip` a été téléchargée,
en extraire d’abord le fichier `data.zip`.

Depuis la racine du dépôt, extraire le CSV original de la cellule `01`, en remplaçant le chemin de l’archive par son
emplacement local :

```bash
mkdir -p work/data/battery/UofM
unzip /path/to/data.zip data/01/cycling_wExpansion.csv -d work/data/battery/UofM
python spt-train.py uofm-voltage 1000 01
```

La tâche `spt.tasks/uofm-voltage.json` prévoit la valeur suivante de `Voltage [V]` à partir de l’historique de
`Current [mA]` et de `Voltage [V]`. Les enregistrements sont indexés à partir de zéro, dans leur ordre d’origine. Pour
la borne 1000, la fenêtre d’entrée comprend les enregistrements 991 à 1000 et la prévision porte sur
l’enregistrement 1001. Dans le fichier source, `Time [s]` exprime le temps écoulé en secondes ; les intervalles entre
enregistrements successifs peuvent être de durées différentes.

Cet exemple réserve 40 enregistrements étiquetés à l’évaluation indépendante. Les résultats se trouvent dans
`work/targets/uofm-voltage/01/1000/`.

### Prévision de séries financières OHLC

La tâche `spt.tasks/ohlc.json` utilise des données financières locales au format CSV. L’organisation attendue des
données de l’exemple est la suivante :

```text
work/data/stock/ohlc/pool/
├── __date__.txt
└── _day_csv/
    └── sample.csv
```

Le calendrier contient une date par ligne, au format `YYYYMMDD`. Le fichier CSV comprend les colonnes
`Date,Open,Close,High,Low,Volume`, avec les dates dans le même format entier. Placer les données correspondantes aux
emplacements indiqués, puis lancer :

```bash
python spt-train.py ohlc 20250530 sample
```

Pour activer l’évaluation indépendante, copier `spt.tasks/ohlc.json` vers `spt.tasks/ohlc-eval.json`, redéfinir les
paramètres des trois phases présentés précédemment et ajouter `":root": "work/targets/ohlc-eval"` dans la copie.
Exécuter ensuite :

```bash
python spt-train.py ohlc-eval 20250530 sample
```

Un post-traitement facultatif propre au domaine financier permet de satisfaire les contraintes d’ordre entre les prix
OHLC. Lorsque l’évaluation indépendante est activée, cet ajustement s’appuie sur les scores obtenus lors de la sélection
Warm, et non sur les erreurs calculées sur l’intervalle d’évaluation.

## Résultats et reproductibilité

| Sortie dans le répertoire de l’expérience    | Contenu                                                                                                                                                                                 |
|----------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `datasets/`                                  | Tenseurs d’entrée et de sortie, métadonnées comprenant l’ordre des variables, les indices temporels, les instants de prévision et la borne d’estimation des paramètres de normalisation |
| `models*/*_m_*.csv`, `models*/*_error_*.csv` | Prévisions de la phase Warm et bilan des erreurs par variable cible                                                                                                                     |
| `models*/*_eval_*.csv`                       | Prévisions de l’évaluation indépendante, valeurs observées et bilan des erreurs par variable cible                                                                                      |
| `models*/*.pt`, `models*/*.json`             | Poids finaux des modèles retenus et métadonnées, dont l’indice et la graine de l’essai                                                                                                  |
| `results*/*_p_*.csv`                         | Prévision finale et son origine temporelle ; les exécutions successives peuvent ajouter des lignes                                                                                      |

L’exemple OHLC présente la moyenne tronquée des erreurs absolues (TMAE) dans ses bilans. Cette mesure de restitution des
résultats est distincte du critère configurable utilisé pour la sélection des modèles. Les résultats d’évaluation
correspondent aux prévisions effectuées successivement avant la mise à jour des poids associée à chaque observation. Les
poids sauvegardés à la fin de l’expérience correspondent, eux, à l’état du modèle après l’ensemble des phases
d’entraînement applicables.

Pour reproduire une expérience, conserver la configuration effective, les données, le calendrier le cas échéant, les
versions logicielles, les informations sur le matériel et les graines aléatoires. Comparer les exécutions à graine fixée
dans un même environnement logiciel et matériel. Utiliser des répertoires de sortie distincts pour les différentes
expériences.

## Perspectives de recherche

L’implémentation publique actuelle constitue un cadre de prévision numérique et d’expérimentation comparative. Les
travaux envisagés s’articulent autour de trois axes :

- **Représentations temporelles adaptatives :** étudier les informations préservées par différentes organisations
  temporelles des données et leur influence sur l’apprentissage.
- **Apprentissage collaboratif multi-vues :** étudier les échanges de connaissances complémentaires entre modèles
  exploitant différentes représentations.
- **Collaboration entre objectifs d’apprentissage :** étudier les interactions entre la régression numérique, la
  classification des directions de variation et la prévision d’événements.

Ces axes de recherche sont distincts des mécanismes de régression et de sélection de modèles actuellement implémentés.
L’objectif est d’étudier les méthodes d’apprentissage au moyen d’expériences contrôlées, en utilisant les séries
financières, les données de batteries et d’autres séries temporelles comme domaines d’expérimentation, plutôt que de
développer des méthodes d’apprentissage indépendantes pour chaque application.

## Citation

Pour référencer sptBench dans des travaux scientifiques, indiquer le dépôt ainsi que la version ou le commit utilisé
pour les expériences. Citer séparément les jeux de données d’origine.
