#!/usr/bin/env python
# coding: utf-8

# # Diagnostic du cancer du sein (WDBC) par réseau de neurones et méthode de Taguchi
# ## Reproduction critique et tentative d'amélioration de Rahman *et al.* (2021) selon la méthodologie CRISP-DM
# 
# | | |
# |---|---|
# | **Auteure** | Siwar Raouafi |
# | **Article de référence** | Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M. & Usman, O. L. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer*. PeerJ Computer Science, 7:e344. https://doi.org/10.7717/peerj-cs.344 |
# | **Jeu de données** | Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository : https://doi.org/10.24432/C5DW2B |
# | **Méthodologie** | CRISP-DM (Chapman *et al.*, 2000) : une section par phase (1 à 6) |
# | **Exécution** | `jupyter nbconvert --to notebook --execute --inplace WDBC_CRISP_DM.ipynb` (voir le README) |
# 
# > **Résumé des résultats (chiffres réels, sans sélection sur le test)**
# > - **IANN de l'article reproduit** dans les mêmes conditions : 96,68 % (CV 10 × 10) et 96,43 ± 1,33 % (30 partitions 399/170). Il n'atteint ≥ 98,8 % que sur **6,7 %** des partitions.
# > - **Notre modèle** (vote doux : T-MLP optimisé par Taguchi en bagging, SVM calibré, régression logistique). **Performance attendue, en évaluation imbriquée** (toute la sélection refaite sur les 399 cas d'entraînement de chaque partition) : **97,51 ± 1,10 %** (IC95 corrigé 95,99–99,03 ; sensibilité 94,87 % ; spécificité 99,07 % ; AUC 0,995). Les scores non imbriqués, 98,19 % en CV 10 × 10 et 97,86 % sur les partitions de l'article, sont **optimistes** : leurs hyperparamètres ont été choisis sur les 569 cas.
# > - **Comparaison équitable** (comparaison principale, fixée avant l'exécution) : face à un IANN **réglé par la même procédure imbriquée** (96,94 %), l'ensemble gagne **+0,57 pt** (IC95 corrigé −1,01 à +2,15 ; p = 0,47). L'écart n'est **pas significatif** : notre modèle est au moins aussi bon que l'IANN, sans supériorité démontrée.
# > - **Seuil et rejet évalués sans fuite** : un seuil de Youden choisi en interne n'améliore pas l'exactitude (97,53 %, p = 0,96), donc le seuil 0,5 est conservé. Avec une option de rejet calibrée en interne (couverture cible 95 %), le modèle atteint **98,96 %** d'exactitude sur les 94,6 % de cas qu'il traite.
# > - **Explicabilité (XAI), évaluée puis exploitée (§ 5.6)** : valeurs de Shapley de 11 **groupes cliniques** de variables corrélées, calculées pour l'ensemble imbriqué de chacune des 30 partitions (5 100 explications de cas de test). Elles sont **fidèles** (test de suppression : meilleures que le hasard sur 30 partitions sur 30, *p* = 2e-9), **stables** (*W* de Kendall = 0,94), **dépendent de l'apprentissage** (étiquettes mélangées : contributions divisées par 2,3) et **plausibles** (6 groupes sur 6 dans le sens attendu) ; en revanche, aucun arbre de 8 règles ne résume fidèlement l'ensemble (94,3 % < 95 %). La taille et la concavité des noyaux dominent. Les cas renvoyés au médecin sont ceux où les groupes se **contredisent** (conflit médian 0,36 contre 0,04), et chaque diagnostic est livré avec ses arguments, un contrefactuel et des cas similaires. Une régression logistique L1, lisible, ferait presque aussi bien (−0,35 pt, non significatif). Angle mort : 4 cancers d'aspect bénin sont manqués **sans être signalés**.
# > - **Critique de l'article** : les 198 valeurs saisies sont identiques à celles du PDF. 92 d'entre elles sont **incompatibles avec une évaluation unique sur les effectifs décrits**, mais compatibles avec des moyennes non déclarées : le protocole est insuffisamment documenté, ce qui n'est ni une preuve d'erreur ni une preuve de fraude. Plusieurs constats ne dépendent d'aucune hypothèse : erreur de la Fig. 8 (1,50 % et non 1,40 %), deux définitions du F-score, écart-type de la Table 3 (0,26 pt) inhabituellement faible.

# ## 0. Configuration
# 
# Tous les aléas sont contrôlés par des **graines déclarées a priori** : aucune graine ni aucune partition n'a été choisie d'après un résultat de test. La variable d'environnement `WDBC_RAPIDE=1` exécute une version allégée du notebook, utile seulement pour vérifier le code (ses chiffres ne sont pas représentatifs).

# In[1]:


import os, re, sys, time, json, hashlib, platform, warnings, itertools, urllib.request
from collections import Counter
from importlib.metadata import version as _version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
import scipy.linalg
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import sklearn, joblib, imblearn, statsmodels
from joblib import Parallel, delayed
from IPython.display import display
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     StratifiedShuffleSplit, GridSearchCV, cross_val_score, cross_val_predict,
                                     learning_curve)
from sklearn.preprocessing import MinMaxScaler, StandardScaler, PowerTransformer, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve,
                             confusion_matrix, log_loss)
from sklearn.exceptions import ConvergenceWarning
from imblearn.ensemble import RUSBoostClassifier
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

with warnings.catch_warnings():  # SHAP est facultatif : sans lui, seule l'analyse SHAP du § 5.6.1 est sautée
    warnings.simplefilter("ignore")
    try:
        import shap
    except ImportError:
        shap = None


def _silence():
    """Masque les avertissements non informatifs (fonction aussi appelée dans les processus parallèles)."""
    for categorie in (ConvergenceWarning, FutureWarning, DeprecationWarning, PendingDeprecationWarning):
        warnings.filterwarnings("ignore", category=categorie)
    warnings.filterwarnings("ignore", message=".*vert: bool.*")


_silence()
RAPIDE = os.environ.get("WDBC_RAPIDE", "0") == "1"
# Racine du projet : le dossier (courant ou parent) qui contient data/wdbc.data
ROOT = next((p for p in (Path.cwd(), Path.cwd().parent) if (p / "data" / "wdbc.data").exists()), Path.cwd())
DATA, FIG, RES, MOD = (ROOT / d for d in ("data", "figures", "results", "models"))
for dossier in (DATA, FIG, RES, MOD):
    dossier.mkdir(parents=True, exist_ok=True)
URL_UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
if not (DATA / "wdbc.data").exists():
    urllib.request.urlretrieve(URL_UCI, DATA / "wdbc.data")

# Graines fixées avant toute expérience
GRAINES = {"P1": list(range(1000, 1030)), "P2": list(range(2000, 2010)), "taguchi": list(range(100, 105)),
           "confirmation": list(range(200, 205)), "grilles": 300, "courbes": 400, "table2": 500}
N_P1, N_P2, N_TAG, K_TAG, R_TABLE2 = (4, 2, 2, 3, 3) if RAPIDE else (30, 10, 5, 10, 20)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
PAL = {"B": "#4C72B0", "M": "#C44E52"}


def montrer(fig, nom):
    """Enregistre la figure dans figures/ puis l'affiche dans le notebook."""
    fig.savefig(FIG / f"{nom}.png")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)


T0 = time.time()
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__, "joblib": joblib.__version__}
for _paquet in ("shap", "pypdf", "streamlit"):
    try:
        VERSIONS[_paquet] = _version(_paquet)
    except PackageNotFoundError:
        pass
print("Mode RAPIDE (test du code)" if RAPIDE else "Mode COMPLET", "| racine :", ROOT.name, "| cœurs :", os.cpu_count())
print(" | ".join(f"{k} {v}" for k, v in VERSIONS.items()))


# **Constat**
# - Exécution en mode COMPLET sur 8 cœurs (Python 3.12.16, scikit-learn 1.9.1) : les versions sont consignées pour la reproductibilité.
# - Les graines sont fixées (§ 0) : une réexécution redonne les mêmes chiffres.

# # 1. Compréhension du métier (*Business Understanding*)
# 
# ## 1.1 Contexte médical et problème
# 
# Le cancer du sein est le cancer le plus fréquent chez la femme. En 2022, on a compté environ **2,3 millions de nouveaux cas et 670 000 décès** dans le monde (Bray *et al.*, 2024 ; OMS, 2024). Le pronostic dépend directement de la précocité et de la fiabilité du diagnostic.
# 
# La **cytoponction à l'aiguille fine** (*fine needle aspiration*, FNA) est un examen peu invasif. On prélève quelques cellules de la masse mammaire, on les colore, puis on les photographie au microscope. Le jeu **WDBC** (Street *et al.*, 1993 ; Wolberg *et al.*, 1994) décrit 569 de ces images par **30 caractéristiques des noyaux cellulaires** (taille, forme, texture). Chaque image porte le diagnostic confirmé : **bénin (B)** ou **malin (M)**.
# 
# * **Problème de data mining** : classification supervisée binaire, qui consiste à prédire M ou B à partir des 30 caractéristiques.
# * **Enjeu métier** : les deux erreurs n'ont pas le même coût.
#   * Un **faux négatif** (cancer classé bénin) retarde le traitement : c'est l'erreur la plus grave.
#   * Un **faux positif** entraîne une biopsie inutile et de l'anxiété.
# * **Usage visé** : un outil d'**aide à la décision** pour le cytopathologiste. Il ne remplace pas le diagnostic médical.
# 
# ## 1.2 Article de référence : Rahman *et al.* (2021)
# 
# | Élément | Ce que décrit l'article |
# |---|---|
# | Modèle « IANN » | Perceptron à **une couche cachée** (MATLAB `patternnet`), sorties softmax, arrêt précoce après 6 échecs de validation |
# | Code publié (fichier supplémentaire S1) | Script MATLAB généré par l'application *Neural Pattern Recognition* : `patternnet(15, 'trainscg')`, `mapminmax`, découpage aléatoire 70/15/15, entropie croisée. Il entraîne **un seul réseau**, sans graine fixée |
# | Rôle de la méthode de Taguchi | Choisir **le nombre de neurones** cachés (10 à 20) et **la partition** des données (50/25/25, 60/20/20, 70/15/15, 80/10/10) |
# | Choix retenus | **15 neurones**, partition **70/15/15**. Les 569 cas sont répartis en 399 pour l'apprentissage et 170 pour le test. Les 399 sont eux-mêmes divisés en 279 (entraînement), 60 (validation) et 60 (test interne) |
# | Résultat annoncé | **98,8 %** d'exactitude en test (sensibilité 99,1 %, spécificité 98,4 %, Table 4) et 98,7 % en validation croisée à 10 plis (Table 7) |
# | Comparaisons | 20 classifieurs de *MATLAB Classification Learner* (Table 5) et 7 travaux publiés (Table 6, meilleur : Quy *et al.*, 2020, 98,24 %) |
# 
# **Contribution revendiquée** : choisir les hyperparamètres par la méthode de Taguchi rendrait le réseau « robuste » et plus exact que les méthodes existantes.

# ## 1.3 État de l'art
# 
# ### Résultats publiés sur WDBC, tels que l'article les rapporte
# 
# | Référence | Méthode | Protocole indiqué | Exactitude |
# |---|---|---|---|
# | Street *et al.* (1993) — fichier `wdbc.names` | MSM-Tree, 3 variables | CV 10 plis répétée | 97,5 % |
# | Örkcü & Bal (2011) | AG réel / BPNN / AG binaire | non précisé | 96,5 / 93,1 / 94,0 % |
# | Salama & Abdelhalim (2012) | SMO (SVM) | CV 10 plis | 97,70 % |
# | Malmir *et al.* (2013) | ICA-MLP / PSO | non précisé | 97,75 / 97,63 % |
# | Koyuncu & Ceylan (2013) | Rotation Forest + ANN | non précisé | 98,05 % |
# | Zheng, Yoon & Lam (2014) | K-means + SVM | non précisé | 97,38 % |
# | Xue, Zhang & Browne (2014) | PSO (sélection de variables) + KNN | « 70/30 avec CV 10 plis » | 92,98 % |
# | Nekkaa & Boughaci (2015) | Algorithme mémétique + SVM | non précisé | 97,85 % (texte) / 97,88 % (Table 6) |
# | Aalaei *et al.* (2016) | AG / PSO / ANN | 80/20 | 96,4 / 96,5 / 96,1 % |
# | Chaurasia & Pal (2017) | RBFNN (ensemble boosting) | CV 10 plis | 97,0 % |
# | Amrane *et al.* (2018) | KNN | 60/40 | 97,51 % |
# | Idri *et al.* (2020), cités « Ali *et al.* » dans l'article / Abdar *et al.* (2020) | GSVM / SV-NB-3-MetaClassifier | non précisé | 98,07 % (attribution différente entre le texte et la Table 6) |
# | Jijitha & Amudha (2020) | LR / KNN + AG | non précisé | 96,5 / 97,02 % |
# | Thiyagarajan *et al.* (2020) | ANN | non précisé | 96,2 % |
# | Quy *et al.* (2020) | APSO-NN (20 neurones) | 70/30 | 98,24 % |
# 
# Ces chiffres ne sont **pas directement comparables**. Les protocoles diffèrent (partition unique ou validation croisée), et la variance d'une partition unique dépasse souvent les écarts affichés (§ 5.2).
# 
# ### La méthode de Taguchi appliquée aux réseaux de neurones
# La méthode de Taguchi (Phadke, 1989 ; Wu & Wu, 2000) organise les essais selon un **tableau orthogonal**. Elle retient le réglage qui maximise un **rapport signal/bruit (S/N)**, donc à la fois performant et stable. Plusieurs travaux l'ont appliquée à la conception de perceptrons : Khaw *et al.* (1995), Peterson *et al.* (1995), Yang & Lee (1999), Packianather *et al.* (2000), Kim & Yum (2004), Tortum *et al.* (2007). Tous comportent trois étapes :
# 1. un plan orthogonal sur **plusieurs facteurs à la fois** ;
# 2. une analyse des effets par le S/N et l'ANOVA ;
# 3. un **essai de confirmation**.
# 
# ### Bonnes pratiques d'évaluation
# - Répéter la validation croisée plutôt que de s'appuyer sur une partition unique.
# - Utiliser une **évaluation imbriquée** dès que des hyperparamètres sont choisis (Varma & Simon, 2006 ; Cawley & Talbot, 2010).
# - Appliquer des tests adaptés aux rééchantillonnages : *t*-test corrigé (Nadeau & Bengio, 2003 ; Bouckaert & Frank, 2004), test de McNemar (Dietterich, 1998), correction de Holm pour les comparaisons multiples (Holm, 1979 ; Demšar, 2006).
# - Compléter l'exactitude par des métriques robustes au déséquilibre des classes, comme le MCC (Chicco & Jurman, 2020).

# ## 1.4 Lecture critique de l'article : points relevés avant l'implémentation
# 
# Une lecture attentive révèle des problèmes méthodologiques. Nous les **vérifions quantitativement** au § 5.7.
# 
# 1. **Le tableau « orthogonal » L21(2^20) (Table 1) n'est pas orthogonal.**
#    - Il s'agit d'une matrice identité 20 × 20, à laquelle s'ajoute une 21e ligne qui recopie la 19e.
#    - Aucun tableau orthogonal à 2 niveaux et de force 2 ne peut compter 21 lignes, puisque ce nombre doit être un multiple de 4.
#    - L'équation (1) de l'article impose elle-même *M* = 2^K > 20, soit **L32**.
# 2. **Les ingrédients de Taguchi sont absents.**
#    - Les 4 × 11 = 44 essais de la Table 2 forment un **plan complet** à deux facteurs, exploré un facteur à la fois.
#    - Il n'y a ni rapport S/N, ni ANOVA, ni essai de confirmation.
# 3. **La partition des données est traitée comme un paramètre à optimiser**, alors qu'elle relève du protocole d'évaluation (un facteur de *bruit* au sens de Taguchi).
# 4. **Le test a pu influencer les choix.**
#    - Les neurones ont été « sélectionnés aléatoirement et de façon répétée jusqu'à obtenir une excellente exactitude de validation ».
#    - L'article écrit aussi que « le réseau a été ajusté d'après l'erreur rapportée pendant le test », puis que le test est sans effet sur l'apprentissage. Les deux phrases se contredisent.
# 5. **La provenance du résultat principal (98,8 %) est ambiguë.**
#    - L'article le donne à la fois comme la moyenne de 30 simulations (Table 3) et comme le test de la Table 4, intitulée « après validation croisée à 10 plis ». Il ne dit pas si les 170 cas de test changent d'une simulation à l'autre.
#    - Les valeurs de la Table 4 correspondent à une seule partition de 170 cas (168 bien classés ; 1 cas = 0,59 point), pas à des matrices cumulées sur 10 plis (§ 5.7).
# 6. **Certaines valeurs des Tables 2, 3 et 7 sont incompatibles avec une évaluation unique sur les effectifs décrits** : par exemple 99,2 % avec 60, 85 ou 170 cas. Elles redeviennent possibles s'il s'agit de moyennes de plusieurs exécutions, ce que l'article ne précise pas. Le § 5.7 teste donc trois hypothèses.
# 7. **La description comporte des incohérences.**
#    - L'article annonce « 32 caractéristiques » et 18 208 valeurs, en comptant l'identifiant et le diagnostic comme variables.
#    - Il annonce « 31 neurones d'entrée » pour 30 variables.
#    - Le texte parle de descente de gradient et d'activation « sigmoïde ». Le code publié utilise pourtant le gradient conjugué (`trainscg`) et garde l'activation par défaut de `patternnet`, `tansig`.
#    - Il donne 1,40 % d'erreur pour une exactitude de 98,50 % (Fig. 8).
#    - La phrase résiduelle « *Please replace the highlighted sentence* » est restée dans le texte publié.
# 8. **Le code publié ne permet pas de retrouver les résultats.**
#    - Il ne contient ni Taguchi, ni séparation 399/170, ni validation croisée, ni comparaison des 20 classifieurs.
#    - Aucune graine n'est fixée : le découpage interne et les poids initiaux changent à chaque exécution.
#    - L'erreur y est calculée sur **toutes** les données fournies au réseau. C'est cohérent avec la Fig. 8 : sa matrice « d'entraînement » compte 399 cas, donc aussi les 60 cas de validation et les 60 cas de test interne.
# 
# ## 1.5 Objectifs métier (BO), objectifs de data science (DSO) et critères de succès
# 
# ### Objectifs métier (*Business Objectives*, BO)
# 
# | BO | Objectif métier | Critère de succès métier |
# |---|---|---|
# | BO1 | Aider le médecin à distinguer une tumeur **maligne** d'une tumeur **bénigne** à partir de mesures sur les noyaux cellulaires (cytoponction à l'aiguille fine). Le modèle est un outil d'aide à la décision, pas un remplaçant du médecin. | Classifieur fiable, dont la performance est estimée **sans biais** |
# | BO2 | **Limiter les tumeurs malignes non détectées** (faux négatifs) sans multiplier les biopsies inutiles (faux positifs). | Sensibilité au moins égale à celle de l'IANN de l'article, spécificité préservée |
# | BO3 | Établir si l'approche **ANN + Taguchi** de Rahman *et al.* (2021) améliore réellement la classification, afin de décider si elle mérite d'être adoptée. | Conclusion fondée sur des **tests statistiques** et un protocole sans fuite d'information |
# | BO4 | Rendre chaque décision **compréhensible et contestable** par le médecin, et signaler quand il faut se méfier du modèle. | Explications **vérifiées** (fidèles, stables, plausibles) et livrées avec chaque diagnostic |
# 
# ### Objectifs de data science (*Data Science Objectives*, DSO)
# 
# | DSO | Objectif de data science | BO lié | Critère de succès mesurable |
# |---|---|---|---|
# | DSO1 | Reproduire l'IANN de l'article (15 neurones, 70/15/15, arrêt précoce) | BO3 | Implémentation fidèle, évaluée sur 30 partitions 399/170 |
# | DSO2 | Appliquer **correctement** la méthode de Taguchi | BO3 | Tableau L9 orthogonal vérifié, S/N, ANOVA, essai de confirmation, plan complet de contrôle |
# | DSO3 | Proposer un modèle **supérieur à l'IANN dans des conditions identiques** | BO1, BO2 | Comparaison principale : ensemble et IANN **réglés par la même procédure imbriquée**, sur les mêmes partitions ; gain d'exactitude significatif (t corrigé, *p* < 0,05), sans perte de sensibilité |
# | DSO4 | Estimer la performance **sans biais d'optimisation** | BO1, BO3 | Évaluation imbriquée (sélection refaite dans chaque partition), seuil et option de rejet compris : c'est le chiffre cité |
# | DSO5 | Déployer un modèle réutilisable | BO1 | Modèle sérialisé, fonction de prédiction validée, fiche du modèle |
# | DSO6 | **Expliquer** le modèle et **évaluer** ces explications | BO1, BO4 | Critères fixés avant les calculs (§ 5.6) : fidélité (suppression guidée par l'explication locale plus rapide qu'un ordre aléatoire, Wilcoxon *p* < 0,05) ; stabilité (*W* de Kendall ≥ 0,7 et même duo de tête dans ≥ 80 % des partitions) ; sensibilité au modèle (étiquettes mélangées : contributions divisées par au moins 2) ; substitut de profondeur 3 fidèle à ≥ 95 % ; sens conforme à l'attente clinique pour tous les groupes à attente fixée ; prix de l'explicabilité mesuré |
# 
# ### Principe d'évaluation
# - Toutes les performances sont rapportées avec **moyenne, écart-type et intervalle de confiance**.
# - Aucun choix de modèle ou d'hyperparamètre n'est fait sur le jeu de test.
# - Les comparaisons avec l'article se font **dans des conditions identiques** : mêmes données, mêmes partitions et, pour la comparaison principale, même procédure de réglage des hyperparamètres.
# - Le chiffre de performance cité est celui de l'**évaluation imbriquée**. Les scores obtenus avec des hyperparamètres choisis sur les 569 cas sont signalés comme **optimistes**.

# In[2]:


# Figure : le cycle CRISP-DM et le contenu de chaque phase dans ce projet
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

PHASES = [("1. Compréhension du métier", "article, objectifs,\ncritères de succès"),
          ("2. Compréhension des données", "qualité, AUC univariées,\ncorrélations, ACP"),
          ("3. Préparation des données", "transformations,\nprotocoles P1 / P2"),
          ("4. Modélisation", "IANN, Taguchi L9, SVM,\nrégression logistique, ensemble"),
          ("5. Évaluation", "tests statistiques, XAI,\nanalyse critique de l'article"),
          ("6. Déploiement", "modèle enregistré, explications,\napplication de démonstration")]
LARG, HAUT = 3.5, 1.5
centres = [(4.6 * np.cos(a), 3.1 * np.sin(a)) for a in np.deg2rad(90 - 60 * np.arange(6))]
fig, ax = plt.subplots(figsize=(11, 7.4))
boites = []
for (titre, contenu), (cx, cy), coul in zip(PHASES, centres, sns.color_palette("Set2", 6)):
    boites.append(FancyBboxPatch((cx - LARG / 2, cy - HAUT / 2), LARG, HAUT, boxstyle="round,pad=0.05,rounding_size=0.2",
                                 fc=coul, ec="0.3", lw=1.2, zorder=3))
    ax.add_patch(boites[-1])
    ax.text(cx, cy + 0.42, titre, ha="center", va="center", fontsize=11, weight="bold", zorder=4)
    ax.text(cx, cy - 0.24, contenu, ha="center", va="center", fontsize=10, color="0.15", zorder=4)
for i in range(6):
    ax.add_patch(FancyArrowPatch(centres[i], centres[(i + 1) % 6], patchA=boites[i], patchB=boites[(i + 1) % 6],
                                 arrowstyle="-|>", mutation_scale=18, lw=2, color="0.35", shrinkA=3, shrinkB=3, zorder=2))
ax.add_patch(Circle((0, 0), 1.05, color="0.9", zorder=1))
ax.text(0, 0, "Données\nWDBC\n(569 x 30)", ha="center", va="center", fontsize=11, weight="bold", zorder=4)
ax.add_patch(FancyArrowPatch(centres[4], centres[0], patchA=boites[4], patchB=boites[0], arrowstyle="-|>",
                             mutation_scale=15, lw=1.5, ls="--", color="firebrick", shrinkA=3, shrinkB=3, zorder=2))
ax.text(-1.95, 0.42, "retour critique\nsur l'article", color="firebrick", fontsize=10, ha="center", va="center", zorder=4,
        bbox=dict(fc="white", ec="none", pad=1.5))
ax.set(xlim=(-6.0, 6.0), ylim=(-4.05, 4.05), aspect="equal")
ax.axis("off")
ax.set_title("Démarche CRISP-DM suivie dans ce projet", fontsize=13)
montrer(fig, "01_crisp_dm")


# **Constat**
# - Le cycle CRISP-DM comporte 6 phases et reste **itératif** : chaque phase de ce notebook correspond à une section numérotée (§ 1 à 6).
# - Cette figure sert de fil conducteur pour la suite.

# # 2. Compréhension des données (*Data Understanding*)
# 
# ## 2.1 Collecte et description
# 
# Le fichier `wdbc.data` (UCI) n'a pas d'en-tête. Chaque ligne contient l'identifiant, le diagnostic (M ou B), puis 30 variables réelles. Ces 30 variables décrivent **10 caractéristiques du noyau** mesurées sur l'image. Chacune est résumée par trois statistiques sur l'ensemble des noyaux :
# - la **moyenne** (`_mean`) ;
# - l'**erreur standard** (`_se`) ;
# - la **pire valeur** (`_worst`), c'est-à-dire la moyenne des trois plus grandes valeurs.
# 
# | Caractéristique | Signification |
# |---|---|
# | `radius` | rayon : moyenne des distances du centre aux points du contour |
# | `texture` | écart-type des niveaux de gris |
# | `perimeter`, `area` | périmètre et aire du noyau |
# | `smoothness` | variation locale des longueurs de rayon |
# | `compactness` | périmètre² / aire − 1 |
# | `concavity` | importance des portions concaves du contour |
# | `concave_points` | nombre de portions concaves du contour |
# | `symmetry` | symétrie du noyau |
# | `fractal_dimension` | dimension fractale du contour (« approximation de la côte » − 1) |

# In[3]:


BASES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
         "concave_points", "symmetry", "fractal_dimension"]
FEATURES = [f"{b}_{s}" for s in ("mean", "se", "worst") for b in BASES]
df = pd.read_csv(DATA / "wdbc.data", header=None, names=["id", "diagnostic"] + FEATURES)
X = df[FEATURES].to_numpy(dtype=float)
y = (df["diagnostic"] == "M").astype(int).to_numpy()  # 1 = malin (classe positive), 0 = bénin
N, P = X.shape
print(f"{N} cas x {df.shape[1]} colonnes, dont {P} variables explicatives ; df.size = {df.size} valeurs")
display(df.head())
display(df[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].head(10))


# **Constat**
# - Le jeu contient 569 cas et 32 colonnes : l'identifiant, le diagnostic et **30 variables explicatives**.
# - Le total de 18 208 valeurs correspond à 569 × 32 : l'article compte l'identifiant et le diagnostic comme des variables.

# > Le total de **18 208** que l'article présente comme un nombre de « caractéristiques » correspond en fait au nombre de **cellules du fichier** : 569 × 32 colonnes, identifiant et diagnostic compris. De même, 11 424 = 357 × 32 et 6 784 = 212 × 32. Le jeu ne compte que **30 variables explicatives**.
# 
# ## 2.2 Qualité des données

# In[4]:


qualite = pd.DataFrame({
    "valeurs manquantes": [int(df.isna().sum().sum())],
    "identifiants dupliqués": [int(df["id"].duplicated().sum())],
    "profils de variables dupliqués": [int(df[FEATURES].duplicated().sum())],
    "valeurs négatives": [int((df[FEATURES] < 0).sum().sum())],
}, index=["nombre"])
display(qualite)
zeros = (df[FEATURES] == 0).sum()
print("Variables contenant des zéros :", zeros[zeros > 0].to_dict())
print("Diagnostic des cas à concavité moyenne nulle :",
      df.loc[df["concavity_mean"] == 0, "diagnostic"].value_counts().to_dict())

effectifs = df["diagnostic"].value_counts().reindex(["B", "M"])
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar(["Bénin (B)", "Malin (M)"], effectifs.values, color=[PAL["B"], PAL["M"]])
for i, v in enumerate(effectifs.values):
    ax.text(i, v + 6, f"{v} ({v / N:.1%})", ha="center")
ax.set(ylabel="Nombre de cas", title="Répartition des classes", ylim=(0, 420))
montrer(fig, "02_classes")
print(f"Exactitude d'un classifieur trivial (toujours « bénin ») : {effectifs['B'] / N:.2%}")


# **Constat**
# - Aucune valeur manquante, aucun doublon, aucune valeur négative : les données sont propres.
# - 13 cas ont une concavité nulle (tous bénins) : ce sont des valeurs réelles, pas des erreurs.
# - Un classifieur qui répond toujours « bénin » atteint **62,74 %** : c'est le plancher de référence.

# ## 2.3 Pouvoir discriminant de chaque variable
# 
# Pour chaque variable, nous calculons :
# - l'**AUC univariée** : la probabilité qu'un cas malin tiré au hasard ait une valeur plus extrême qu'un cas bénin ;
# - le test de **Mann-Whitney** ;
# - l'**asymétrie** de la distribution.

# In[5]:


univ = []
for j, f in enumerate(FEATURES):
    auc = roc_auc_score(y, X[:, j])
    univ.append({"variable": f, "moyenne_B": X[y == 0, j].mean(), "moyenne_M": X[y == 1, j].mean(),
                 "AUC": max(auc, 1 - auc), "sens": "M plus grand" if auc >= 0.5 else "M plus petit",
                 "p_MannWhitney": stats.mannwhitneyu(X[y == 1, j], X[y == 0, j]).pvalue,
                 "asymetrie": stats.skew(X[:, j])})
univ = pd.DataFrame(univ).sort_values("AUC", ascending=False).reset_index(drop=True)
univ.to_csv(RES / "02_analyse_univariee.csv", index=False)
display(univ.head(10))
print(f"AUC > 0,90 : {(univ['AUC'] > 0.9).sum()} variables | non significatives (p > 0,05) : "
      f"{(univ['p_MannWhitney'] > 0.05).sum()} | |asymétrie| > 1 : {(univ['asymetrie'].abs() > 1).sum()}")
print("Variables non significatives :", ", ".join(univ.loc[univ["p_MannWhitney"] > 0.05, "variable"]))


# **Constat**
# - Les variables les plus discriminantes seules sont `perimeter_worst` (AUC 0,975), `radius_worst` (0,970), `area_worst` (0,970) et `concave_points_worst` (0,967), toutes plus grandes chez les malins (Mann-Whitney, *p* très faibles).
# - Le problème est « facile » : un gain éventuel se joue sur très peu de cas.

# In[6]:


fig, axes = plt.subplots(2, 5, figsize=(14, 6))
auc_par_var = univ.set_index("variable")["AUC"]
for ax, b in zip(axes.ravel(), BASES):
    for cl in ("B", "M"):
        sns.kdeplot(df.loc[df["diagnostic"] == cl, f"{b}_mean"], ax=ax, fill=True, alpha=0.4,
                    color=PAL[cl], label=cl, warn_singular=False)
    ax.set(title=f"{b}_mean (AUC {auc_par_var[f'{b}_mean']:.2f})", xlabel="", ylabel="")
axes[0, 0].legend(title="Classe")
fig.suptitle("Distributions des variables « _mean » selon le diagnostic", fontsize=13)
fig.tight_layout()
montrer(fig, "02_distributions")


# **Constat**
# - Les distributions par classe montrent que les malins ont des valeurs plus élevées, avec un **chevauchement partiel** des deux classes.
# - Ce chevauchement explique pourquoi quelques cas restent difficiles à classer.

# ## 2.4 Redondance entre variables et structure globale

# In[7]:


corr = df[FEATURES].corr()
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7, "label": "r de Pearson"})
ax.set_title("Corrélations entre les 30 variables")
montrer(fig, "02_correlations")
paires = pd.DataFrame([(a, b, corr.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
                       if abs(corr.loc[a, b]) > 0.95], columns=["variable_1", "variable_2", "r"])
print(f"{len(paires)} paires de variables avec |r| > 0,95 :")
display(paires.sort_values("r", ascending=False).reset_index(drop=True))


# **Constat**
# - **15 paires** de variables ont |r| > 0,95 (maximum : `radius_mean` / `perimeter_mean`, r = 0,998).
# - La redondance est forte : elle justifie des modèles **régularisés** et un prétraitement adapté, plutôt qu'une suppression arbitraire de variables.

# In[8]:


Xs_std = StandardScaler().fit_transform(X)
acp = PCA().fit(Xs_std)
var_cum = np.cumsum(acp.explained_variance_ratio_)
k95 = int(np.searchsorted(var_cum, 0.95) + 1)
Z = acp.transform(Xs_std)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
axes[0].bar(range(1, P + 1), acp.explained_variance_ratio_, color="0.65", label="par composante")
axes[0].step(range(1, P + 1), var_cum, where="mid", color="k", label="cumulée")
axes[0].axhline(0.95, ls="--", color="firebrick", lw=1)
axes[0].set(xlabel="Composante principale", ylabel="Part de variance expliquée",
            title=f"ACP : {k95} composantes pour 95 % de la variance")
axes[0].legend()
for cl, k in (("B", 0), ("M", 1)):
    axes[1].scatter(Z[y == k, 0], Z[y == k, 1], s=12, alpha=0.6, color=PAL[cl], label=cl)
axes[1].set(xlabel=f"CP1 ({acp.explained_variance_ratio_[0]:.1%})",
            ylabel=f"CP2 ({acp.explained_variance_ratio_[1]:.1%})", title="Projection sur les deux premières composantes")
axes[1].legend(title="Classe")
fig.tight_layout()
montrer(fig, "02_acp")


# **Constat**
# - **10 composantes** suffisent pour 95 % de la variance ; la première en explique 44,3 % et les deux premières 63,2 %.
# - La dimension utile des données est bien inférieure à 30 : les variables se recoupent beaucoup.

# ## 2.5 Deux vérifications utiles pour la suite
# 
# 1. **Séparabilité linéaire.** Le fichier `wdbc.names` affirme que les deux classes sont *linéairement séparables avec les 30 variables*. Si c'est le cas, un SVM linéaire à marge quasi dure doit classer parfaitement les 569 cas d'apprentissage. Cela montre que l'exactitude **en apprentissage** ne dit rien de la généralisation.
# 2. **Identifiant.** L'identifiant n'a aucune signification médicale. Nous vérifions s'il contient malgré tout une information parasite, liée par exemple à l'ordre de collecte. L'article mentionne « 31 neurones d'entrée » pour 30 variables : l'identifiant a peut-être été utilisé comme entrée.

# In[9]:


sep = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1e6)).fit(X, y)
print(f"SVM linéaire (C = 1e6), exactitude sur ses propres données d'apprentissage : {accuracy_score(y, sep.predict(X)):.2%}")
auc_id = roc_auc_score(y, df["id"])
acc_id = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), df[["id"]], y,
                         cv=StratifiedKFold(10, shuffle=True, random_state=0)).mean()
print(f"Identifiant seul : AUC = {max(auc_id, 1 - auc_id):.3f} ; arbre de profondeur 3 en CV 10 plis = {acc_id:.1%} "
      f"(classe majoritaire : {np.mean(y == 0):.1%})")


# **Constat**
# - Un SVM linéaire sépare **100 %** des 569 cas d'apprentissage : les classes sont linéairement séparables, comme l'annonce `wdbc.names`. Cela confirme que l'exactitude **en apprentissage** ne mesure pas la généralisation.
# - L'identifiant seul donne une AUC de 0,548 et un arbre à 67,1 % (contre 62,7 % pour la classe majoritaire) : il porte un signal parasite et est **exclu**.

# **Interprétation**
# - 569 cas (357 B / 212 M), sans valeur manquante ni doublon. Le classifieur trivial atteint **62,74 %** : c'est le plancher de référence.
# - Le signal est très fort : 11 variables ont seules une AUC > 0,90 et un SVM linéaire sépare 100 % de ses données d'entraînement. Le plafond se joue donc sur **quelques cas atypiques**, ce qui rend les écarts de quelques dixièmes de point fragiles.
# - Redondance (15 paires |r| > 0,95) et asymétrie (22 variables |asymétrie| > 1 ; moyenne 1,736, ramenée à 0,076 par Yeo-Johnson) : le **prétraitement** est un facteur à optimiser.
# - 30,1 % des cas ont au moins une valeur atypique (66,7 % malins) : ce sont des cas informatifs, **conservés**. Les 13 cas à concavité nulle (tous bénins) sont des valeurs réelles.
# - L'**identifiant est exclu** : il porte un signal parasite (arbre à 67,1 % > 62,74 %).

# # 3. Préparation des données (*Data Preparation*)
# 
# ## 3.1 Valeurs atypiques

# In[10]:


q1, q3 = np.percentile(X, [25, 75], axis=0)
iqr = q3 - q1
atypique = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
cas_atyp = atypique.any(axis=1)
print(f"{cas_atyp.sum()} cas ({cas_atyp.mean():.1%}) présentent au moins une valeur atypique (règle 1,5 x IQR). "
      f"Parmi eux, {y[cas_atyp].mean():.1%} sont malins, contre {y.mean():.1%} dans l'ensemble du jeu.")
display(pd.Series(atypique.sum(axis=0), index=FEATURES).sort_values(ascending=False).head(8)
        .to_frame("valeurs atypiques").T)


# **Décision : conserver toutes les valeurs atypiques.**
# - Ce sont des mesures réelles, sans erreur de saisie apparente (§ 2.2).
# - Elles concernent surtout des tumeurs malignes : ce sont des noyaux grands et irréguliers.
# - Les supprimer ferait disparaître justement les cas les plus informatifs pour la classe d'intérêt, et fausserait l'évaluation.
# 
# Nous limitons plutôt leur influence par des **transformations** (§ 3.2) et par des modèles **régularisés**.
# 
# ## 3.2 Asymétrie et transformations
# 
# Beaucoup de variables sont très asymétriques à droite, en particulier les variables d'aire et les erreurs standard. Nous comparons trois options :
# - la variable brute ;
# - `log1p`, applicable car toutes les valeurs sont ≥ 0 ;
# - la transformation de **Yeo-Johnson** (Yeo & Johnson, 2000), qui estime pour chaque variable la puissance la plus proche d'une loi normale.

# In[11]:


yj_visu = PowerTransformer(method="yeo-johnson")  # ajusté sur tout le jeu UNIQUEMENT pour cette illustration
asym = pd.DataFrame({"brute": stats.skew(X), "log1p": stats.skew(np.log1p(X)),
                     "Yeo-Johnson": stats.skew(yj_visu.fit_transform(X))}, index=FEATURES)
display(asym.abs().agg(["mean", "median", "max"]).rename(index={"mean": "|asymétrie| moyenne",
                                                             "median": "|asymétrie| médiane", "max": "|asymétrie| max"}))
j = FEATURES.index("area_se")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (nom, v) in zip(axes, [("brute", X[:, j]), ("log1p", np.log1p(X[:, j])),
                                ("Yeo-Johnson", yj_visu.transform(X)[:, j])]):
    for cl, k in (("B", 0), ("M", 1)):
        ax.hist(v[y == k], bins=40, alpha=0.6, color=PAL[cl], label=cl)
    ax.set(title=f"area_se, {nom} (asymétrie {stats.skew(v):.2f})")
axes[0].legend(title="Classe")
fig.tight_layout()
montrer(fig, "03_transformations")


# **Constat**
# - L'asymétrie absolue moyenne passe de 1,736 (brute) à 1,108 (`log1p`) puis à **0,076** (Yeo-Johnson) : Yeo-Johnson est de loin la plus efficace.
# - Cette transformation n'est ajustée sur tout le jeu que pour la figure. Dans les modèles, elle est placée dans un `Pipeline`, donc apprise sur le train seulement, et devient un facteur du plan de Taguchi.

# ## 3.3 Mise à l'échelle, sélection de variables et prévention des fuites
# 
# - **Mise à l'échelle.** Elle est indispensable pour les réseaux de neurones, les SVM et les KNN : les variables vont de 0,001 (`fractal_dimension_se`) à plus de 4 000 (`area_worst`). Nous comparons trois prétraitements, que la méthode de Taguchi traite comme un facteur :
#   - `MinMaxScaler(-1, 1)`, qui équivaut au `mapminmax` de MATLAB utilisé par l'article ;
#   - la standardisation ;
#   - Yeo-Johnson suivi d'une standardisation.
# - **Sélection de variables.** Nous gardons **les 30 variables**, comme l'article. Les fortes corrélations (§ 2.4) sont absorbées par la régularisation (`alpha` du MLP, `C` du SVM et de la régression logistique). L'identifiant est exclu (§ 2.5).
# - **Règle anti-fuite.** Chaque transformation est intégrée dans un `Pipeline` scikit-learn. Elle est donc **ajustée uniquement sur la partie d'entraînement** de chaque partition, puis appliquée telle quelle aux données de test.
# 
# ## 3.4 Protocoles d'évaluation
# 
# | Protocole | Construction (graines fixées a priori) | Rôle |
# |---|---|---|
# | **P1 « conditions de l'article »** | 30 partitions stratifiées 399 / 170 (graines 1000 à 1029) | Reproduire le cadre de l'article et observer la **dispersion** de l'exactitude sur 170 cas |
# | **P2 « principal »** | Validation croisée stratifiée à 10 plis, répétée 10 fois (graines 2000 à 2009), soit 100 évaluations | Comparer les modèles et faire les tests statistiques |
# | **Imbriqué** | Dans chaque partition P1, la sélection complète (Taguchi + grilles) est **refaite sur les 399 cas d'entraînement seulement** | Estimer sans biais la performance de la **procédure** entière |

# In[12]:


idx = np.arange(N)
SPLITS_P1 = [train_test_split(idx, test_size=170, stratify=y, random_state=s) for s in GRAINES["P1"][:N_P1]]
SPLITS_P2 = [(r, f, tr, te) for r, s in enumerate(GRAINES["P2"][:N_P2])
             for f, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=s).split(X, y))]
assert all(len(te) == 170 and len(np.intersect1d(tr, te)) == 0 for tr, te in SPLITS_P1)
assert all(np.array_equal(np.sort(np.concatenate([te for r_, _, _, te in SPLITS_P2 if r_ == r])), idx) for r in range(N_P2))
print(f"P1 : {len(SPLITS_P1)} partitions 399/170, avec {int(y[SPLITS_P1[0][1]].sum())} malins sur 170 en test")
print(f"P2 : {len(SPLITS_P2)} évaluations ({N_P2} répétitions x 10 plis, 56 ou 57 cas par pli)")


# **Constat**
# - **P1** reproduit les conditions de l'article : 30 partitions 399/170, avec 63 malins sur 170 cas de test.
# - **P2** (10 répétitions × 10 plis, 56 ou 57 cas par pli) donne 100 évaluations et une estimation plus stable.

# ## 3.5 Liste de contrôle des fuites d'information
# 
# | Source de fuite potentielle | Article | Ce notebook |
# |---|---|---|
# | Normalisation et transformations | Non précisé | Ajustées dans un `Pipeline`, sur l'entraînement seulement |
# | Choix des hyperparamètres | Selon la validation, et « ajusté d'après l'erreur rapportée pendant le test » | § 4.4–4.6 : CV sur les 569 cas (scores P1/P2 **optimistes**) ; § 5.3 : sélection refaite dans chaque partition d'entraînement (**chiffre de référence**) |
# | Réglage du modèle de comparaison | IANN réglé par les auteurs (neurones et partition) | IANN de l'article (configuration publiée) **et** IANN réglé par la même procédure imbriquée que nos modèles (§ 5.4) |
# | Seuil de décision | 0,5 implicite | 0,5 fixé a priori ; seuil de Youden choisi sur des probabilités internes à l'entraînement (§ 5.5) |
# | Seuil de rejet | Sans objet | tau fixé sur des probabilités internes, pour une couverture cible déclarée à l'avance (§ 5.5) |
# | Choix de la partition des données | La partition est « optimisée » comme un hyperparamètre | Partitions fixées a priori par des graines déclarées, jamais sélectionnées |
# | Nombre de résultats rapportés | 30 simulations et 10 plis, sans préciser si les cas de test changent (§ 5.7) | Distribution complète : 30 partitions P1 et 100 plis P2 |
# | Identifiant du patient | Peut-être utilisé (« 31 neurones d'entrée ») | Exclu |
# 
# > **Transparence.** Pour suivre la démarche de l'article, les sections 4.4 à 4.6 choisissent les hyperparamètres (plan de Taguchi, grilles SVM et régression logistique) par validation croisée sur **les 569 cas**. Les scores P1 et P2 de ces modèles réglés (par exemple 98,19 % en CV 10 × 10) sont donc **optimistes** : les cas de test ont participé à la sélection. Le **chiffre de référence** est celui de l'évaluation imbriquée (§ 5.3 : 97,51 %), où aucune donnée de test ne participe à la sélection ; c'est lui que citent la fiche du modèle et le fichier JSON (§ 6). Les modèles sans hyperparamètre réglé, comme l'IANN dans sa configuration publiée, ne sont pas concernés.

# # 4. Modélisation (*Modeling*)
# 
# | § | Étape | Objectif |
# |---|---|---|
# | 4.1 | Réimplémentation de l'IANN | DSO1 : reproduire le modèle de l'article |
# | 4.2 | Reproduction de la Table 2 (partition × neurones) | Vérifier les choix « 70/15/15 » et « 15 neurones » |
# | 4.3 | Contrôle d'orthogonalité | Vérifier la Table 1 de l'article face à un vrai tableau L9 |
# | 4.4 | Plan de Taguchi L9(3^4) correct | DSO2 : S/N, ANOVA, prédiction, confirmation |
# | 4.5 | Plan factoriel complet 3^4 | Vérifier ce que le L9 a trouvé |
# | 4.6 | Grilles de recherche SVM et régression logistique | Régler les modèles candidats de l'ensemble |
# | 4.7 | Équivalents des 20 modèles de la Table 5 | Comparer, dans nos conditions, avec MATLAB *Classification Learner* |
# | 4.8 | Modèles proposés | DSO3 : construire un modèle supérieur à l'IANN |
# 
# ## 4.1 Réimplémentation de l'IANN
# 
# `patternnet` (MATLAB) fonctionne ainsi. Le code publié par les auteurs fixe `mapminmax`, 15 neurones, `trainscg` et le découpage 70/15/15 ; il garde les valeurs par défaut pour le reste :
# - les entrées sont normalisées dans [−1, 1] (`mapminmax`) ;
# - le réseau a une couche cachée ;
# - la sortie est un softmax ;
# - les données sont réparties en entraînement, validation et test interne ;
# - l'**arrêt précoce** intervient après 6 hausses consécutives de l'erreur de validation (`max_fail = 6`). L'article mentionne une meilleure époque à 20 et un arrêt à 26.
# 
# Notre classe `IANNClassifier` reproduit ce fonctionnement avec scikit-learn. Elle renvoie les poids de la **meilleure époque**. Deux écarts sont inévitables :
# - l'optimiseur : *Adam* en plein lot (Kingma & Ba, 2015) remplace le gradient conjugué mis à l'échelle (`trainscg`), qui n'existe pas dans scikit-learn ;
# - l'initialisation des poids.
# 
# L'article parle d'une activation « sigmoïde », alors que le code publié garde l'activation par défaut de `patternnet`, `tansig`. Nous évaluons donc les deux variantes : *logistic* suit le texte de l'article, *tansig* suit son code.

# In[13]:


def _entropie(y_vrai, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y_vrai * np.log(p) + (1 - y_vrai) * np.log(1 - p)))


class IANNClassifier(ClassifierMixin, BaseEstimator):
    """Réseau à une couche cachée façon `patternnet` : mise à l'échelle ajustée sur l'entraînement
    (MinMax[-1, 1] par défaut, ou standardisation avec `echelle="standard"`),
    arrêt précoce sur un jeu de validation interne, restauration des poids de la meilleure époque."""

    def __init__(self, hidden=15, activation="logistic", val_size=0.15, test_interne=0.0, patience=6,
                 max_epochs=1000, learning_rate=0.01, echelle="minmax", random_state=None):
        self.hidden = hidden
        self.activation = activation
        self.val_size = val_size
        self.test_interne = test_interne
        self.patience = patience
        self.max_epochs = max_epochs
        self.learning_rate = learning_rate
        self.echelle = echelle
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        idx = np.arange(len(y))
        idx_ti = idx[:0]
        if self.test_interne > 0:  # test interne de patternnet : mis de côté, jamais utilisé pour apprendre
            idx, idx_ti = train_test_split(idx, test_size=self.test_interne, stratify=y, random_state=self.random_state)
        i_tr, i_va = train_test_split(idx, test_size=self.val_size, stratify=y[idx], random_state=self.random_state)
        self.scaler_ = (StandardScaler() if self.echelle == "standard" else MinMaxScaler((-1, 1))).fit(X[i_tr])
        A, V = self.scaler_.transform(X[i_tr]), self.scaler_.transform(X[i_va])
        ya, yv = y[i_tr], y[i_va]
        self.mlp_ = MLPClassifier((self.hidden,), activation=self.activation, solver="adam",
                                  learning_rate_init=self.learning_rate, batch_size=len(A),
                                  random_state=self.random_state)
        meilleur, perte_min, echecs, hist = None, np.inf, 0, []
        for epoque in range(1, self.max_epochs + 1):
            self.mlp_.partial_fit(A, ya, classes=self.classes_)
            p_tr, p_va = self.mlp_.predict_proba(A)[:, 1], self.mlp_.predict_proba(V)[:, 1]
            hist.append((epoque, _entropie(ya, p_tr), _entropie(yv, p_va)))
            if hist[-1][2] < perte_min - 1e-6:
                perte_min, echecs = hist[-1][2], 0
                meilleur = ([c.copy() for c in self.mlp_.coefs_], [b.copy() for b in self.mlp_.intercepts_], epoque)
            else:
                echecs += 1
                if echecs >= self.patience:
                    break
        self.mlp_.coefs_, self.mlp_.intercepts_, self.best_epoch_ = meilleur
        self.n_epochs_ = epoque
        self.history_ = pd.DataFrame(hist, columns=["epoque", "perte_train", "perte_val"])
        self.acc_train_ = accuracy_score(ya, self.mlp_.predict(A))
        self.acc_val_ = accuracy_score(yv, self.mlp_.predict(V))
        self.n_train_, self.n_val_, self.n_test_interne_ = len(i_tr), len(i_va), len(idx_ti)
        self.acc_test_interne_ = (accuracy_score(y[idx_ti], self.mlp_.predict(self.scaler_.transform(X[idx_ti])))
                                  if len(idx_ti) else np.nan)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "mlp_")
        return self.mlp_.predict_proba(self.scaler_.transform(check_array(X)))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# Partition 70/15/15 de l'article : 399 = 279 entraînement + 60 validation + 60 test interne
IANN_FIDELE = dict(hidden=15, activation="logistic", val_size=0.15 / 0.85, test_interne=0.15)
# Variante sans test interne inutilisé : 399 = 339 entraînement + 60 validation
IANN_339 = dict(hidden=15, activation="logistic", val_size=0.15)


# In[14]:


tr0, te0 = SPLITS_P1[0]
demo = IANNClassifier(**IANN_FIDELE, random_state=0).fit(X[tr0], y[tr0])
pred0 = demo.predict(X[te0])
print(f"Répartition des 399 cas : {demo.n_train_} entraînement / {demo.n_val_} validation / {demo.n_test_interne_} test interne")
print(f"Meilleure époque {demo.best_epoch_}, arrêt à l'époque {demo.n_epochs_}")
print(f"Exactitude : entraînement {demo.acc_train_:.2%} | validation {demo.acc_val_:.2%} | "
      f"test interne {demo.acc_test_interne_:.2%} | test externe (170 cas) {accuracy_score(y[te0], pred0):.2%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
h = demo.history_
axes[0].plot(h["epoque"], h["perte_train"], label="entraînement")
axes[0].plot(h["epoque"], h["perte_val"], label="validation")
axes[0].axvline(demo.best_epoch_, color="k", ls="--", lw=1, label=f"meilleure époque ({demo.best_epoch_})")
axes[0].set(xlabel="Époque", ylabel="Entropie croisée", title="IANN reproduit : arrêt précoce (patience 6)")
axes[0].legend()
mc = confusion_matrix(y[te0], pred0)
sns.heatmap(mc, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
            xticklabels=["B", "M"], yticklabels=["B", "M"])
axes[1].set(xlabel="Prédit", ylabel="Réel", title="Matrice de confusion (170 cas de test, partition P1 n° 1)")
fig.tight_layout()
montrer(fig, "04_iann_demo")


# **Constat**
# - L'IANN fidèle utilise 279 cas d'entraînement, 60 de validation et 60 de test interne. Il s'arrête à l'époque 357 (meilleure époque : 351).
# - Sur les 170 cas de test externe, il obtient **96,47 %** : c'est une seule exécution, la variabilité entre partitions est étudiée aux § 5.2 et 5.3.

# ## 4.2 Reproduction de la Table 2 de l'article (partition × nombre de neurones)
# 
# L'article fait varier deux paramètres :
# - la **partition** des 569 cas : 50/25/25, 60/20/20, 70/15/15 et 80/10/10 ;
# - le **nombre de neurones** : de 10 à 20.
# 
# Il n'en rapporte qu'**une valeur par case**, et cette valeur est toujours maximale (ou à égalité) pour 15 neurones. Nous refaisons ces 44 essais **avec `R_TABLE2` répétitions** : graines 500 + *r*, partition identique pour tous les nombres de neurones d'une même répétition. Nous mesurons ainsi la variabilité réelle de chaque case.

# In[15]:


PARTITIONS = {"50/25/25": (.50, .25), "60/20/20": (.60, .20), "70/15/15": (.70, .15), "80/10/10": (.80, .10)}
NEURONES = list(range(10, 21))
TABLE2_ARTICLE = {  # (exactitude d'entraînement, exactitude de validation) pour 10 à 20 neurones
    "50/25/25": ([89.7, 89.9, 90.8, 91.5, 92.7, 93.5, 93.0, 92.8, 92.1, 91.2, 90.9],
                 [89.4, 90.8, 92.2, 92.5, 92.8, 93.9, 93.4, 91.9, 92.3, 91.7, 91.3]),
    "60/20/20": ([92.3, 93.8, 95.4, 95.8, 96.1, 96.6, 95.2, 93.7, 91.9, 90.1, 90.7],
                 [93.0, 94.2, 95.3, 95.6, 96.2, 96.2, 94.7, 92.8, 91.2, 90.8, 91.1]),
    "70/15/15": ([93.6, 94.5, 95.7, 97.2, 98.0, 98.5, 98.3, 97.8, 97.1, 96.8, 96.2],
                 [93.1, 94.3, 94.9, 96.8, 97.5, 98.3, 98.2, 97.6, 97.1, 96.3, 96.3]),
    "80/10/10": ([92.9, 93.0, 93.2, 93.9, 94.2, 94.7, 93.9, 93.1, 92.2, 92.8, 93.4],
                 [92.4, 92.5, 93.6, 93.8, 93.4, 93.8, 92.4, 92.7, 92.9, 93.2, 93.1]),
}


def essai_table2(partition, rep, h):
    _silence()
    f_tr, f_va = PARTITIONS[partition]
    f_te = 1 - f_tr - f_va
    m = IANNClassifier(hidden=h, activation="logistic", val_size=f_va / (1 - f_te), test_interne=f_te,
                       random_state=GRAINES["table2"] + rep).fit(X, y)
    return {"partition": partition, "rep": rep, "neurones": h, "train": 100 * m.acc_train_,
            "val": 100 * m.acc_val_, "test": 100 * m.acc_test_interne_}


t = time.time()
res_T2 = pd.DataFrame(Parallel(n_jobs=-1)(delayed(essai_table2)(p, r, h) for p in PARTITIONS
                                           for r in range(R_TABLE2) for h in NEURONES))
res_T2.to_csv(RES / "04_table2_reproduction.csv", index=False)
moy_T2 = res_T2.groupby(["partition", "neurones"])[["train", "val", "test"]].agg(["mean", "std"])
print(f"{len(res_T2)} réseaux entraînés en {time.time() - t:.0f} s")
display(moy_T2.xs("mean", axis=1, level=1)["val"].unstack().round(1))


# **Constat**
# - 880 réseaux ont été entraînés. Dans 42 cases sur 44, l'exactitude de validation moyenne est comprise entre 96,4 et 97,1 % et ne dépend presque pas du nombre de neurones.
# - Les deux autres cases (partition 80/10/10, 15 et 20 neurones) tombent à 94,8 %. Ce n'est pas un effet du nombre de neurones : dans une répétition sur 20, le réseau **n'a pas appris** et est resté bloqué sur la classe majoritaire (63,2 %). Sans ces 2 réseaux sur 880, les deux cases remontent à 96,5 %.
# - Le nombre de neurones (**15**) retenu par l'article n'a donc rien de particulier.

# In[16]:


# Réseaux qui n'ont pas appris : ils prédisent presque toujours la classe majoritaire
echecs = res_T2[res_T2["train"] < 70]
print(f"Réseaux bloqués sur la classe majoritaire : {len(echecs)} sur {len(res_T2)}")
display(echecs.round(2))

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
axes = axes.ravel()
for ax, p in zip(axes, PARTITIONS):
    m_ = moy_T2.loc[p]
    for col, coul, lab in (("train", "tab:blue", "entraînement"), ("val", "tab:orange", "validation")):
        ax.errorbar(NEURONES, m_[(col, "mean")], yerr=m_[(col, "std")], color=coul, marker="o", ms=4,
                    capsize=2, label=f"{lab} (nous)")
    ax.plot(NEURONES, TABLE2_ARTICLE[p][0], ":", color="tab:blue", marker="x", label="entraînement (article)")
    ax.plot(NEURONES, TABLE2_ARTICLE[p][1], ":", color="tab:orange", marker="x", label="validation (article)")
    for n in echecs.loc[echecs["partition"] == p, "neurones"]:
        ax.text(n - 0.25, 87.4, f"1 réseau sur {R_TABLE2}\nn'a pas appris", ha="right", va="bottom", fontsize=9)
    ax.set(title=f"Partition {p}", xlabel="Neurones cachés", xticks=NEURONES[::2], ylim=(87, 100.5))
for ax in axes[::2]:
    ax.set_ylabel("Exactitude (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle(f"Table 2 : moyenne ± écart-type sur {R_TABLE2} répétitions (traits pleins)\n"
             "et valeurs uniques de l'article (pointillés)")
fig.tight_layout(rect=(0, 0.04, 1, 1))
montrer(fig, "04_table2")

# Pour chaque répétition : quels nombres de neurones atteignent la meilleure validation (égalités comprises) ?
piv = res_T2.pivot_table(index=["partition", "rep"], columns="neurones", values="val")
gagne = piv.ge(piv.max(axis=1) - 1e-9, axis=0)
print("Nombre moyen de valeurs de neurones à égalité pour la meilleure validation :",
      gagne.sum(axis=1).groupby(level="partition").mean().round(1).to_dict())
print("% des répétitions où chaque nombre de neurones « gagne » (égalités comprises) :")
display((100 * gagne.groupby(level="partition").mean()).round(0))

for lab, d_ in (("tous les réseaux", res_T2), ("sans les réseaux bloqués", res_T2.drop(echecs.index))):
    a_ = anova_lm(smf.ols("val ~ C(partition) * C(neurones) + C(partition):C(rep)", data=d_).fit(), typ=1)
    a_["eta2_%"] = 100 * a_["sum_sq"] / a_["sum_sq"].sum()
    case_, test_ = d_.groupby(["partition", "neurones"])["val"].mean(), d_.groupby("neurones")["test"].mean()
    print(f"\nANOVA, {lab} : validation moyenne de {case_.min():.1f} à {case_.max():.1f} % selon la case, "
          f"test interne de {test_.min():.2f} à {test_.max():.2f} % selon le nombre de neurones")
    display(a_.round(4))


# **Interprétation**
# - Sur 880 réseaux (20 répétitions), l'exactitude de validation est **plate** selon le nombre de neurones. Sans les 2 réseaux bloqués, le nombre de neurones n'explique que **0,1 %** de la variance (p = 0,20), contre **91,6 %** pour le tirage aléatoire du découpage (partition × répétition). Avec eux, la conclusion est la même : 0,6 % (p = 0,43) contre 49,8 %.
# - En moyenne, **5,4 à 9 des 11 nombres de neurones sont à égalité** pour la meilleure validation, et chacun « gagne » dans 35 à 90 % des répétitions : **15 neurones n'a rien de particulier**. En test interne, les 11 valeurs tiennent dans 0,15 point (96,59 à 96,74 %, sans les réseaux bloqués).
# - Une seule répétition, comme dans l'article, ne permet donc pas de choisir l'architecture : la Table 2 reflète surtout le hasard du découpage.
# 
# ## 4.3 Le tableau « orthogonal » de l'article est-il orthogonal ?
# 
# Un tableau orthogonal de **force 2** doit vérifier une propriété précise : pour **toute paire de colonnes**, chaque combinaison de niveaux apparaît **le même nombre de fois**. C'est elle qui permet d'estimer l'effet de chaque facteur indépendamment des autres. Nous la testons sur trois tableaux :
# - la Table 1 de l'article (« L21(2^20) ») ;
# - le L32 qu'impose l'équation (1) de l'article ;
# - le L9(3^4) standard de Taguchi, que nous utilisons au § 4.4.

# In[17]:


def est_orthogonal(M):
    """Vrai si, pour chaque paire de colonnes, toutes les combinaisons de niveaux sont également représentées."""
    M = np.asarray(M)
    for i, j in itertools.combinations(range(M.shape[1]), 2):
        ct = pd.crosstab(M[:, i], M[:, j]).to_numpy()
        if ct.min() == 0 or ct.min() != ct.max():
            return False
    return True


TABLE1 = np.vstack([np.eye(20, dtype=int), np.eye(20, dtype=int)[18]])  # Table 1 de l'article : identité + ligne 19 répétée
L32 = (scipy.linalg.hadamard(32)[:, 1:21] > 0).astype(int)  # L32(2^31) de Sylvester, 20 premières colonnes
L9 = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2], [1, 0, 1, 2], [1, 1, 2, 0],
               [1, 2, 0, 1], [2, 0, 2, 1], [2, 1, 0, 2], [2, 2, 1, 0]])
display(pd.DataFrame([
    {"tableau": "Table 1 de l'article, « L21(2^20) »", "essais": TABLE1.shape[0], "facteurs": TABLE1.shape[1],
     "orthogonal": est_orthogonal(TABLE1)},
    {"tableau": "L32(2^31), 20 colonnes : celui qu'impose l'équation (1)", "essais": 32, "facteurs": 20,
     "orthogonal": est_orthogonal(L32)},
    {"tableau": "L9(3^4) standard (utilisé ici)", "essais": 9, "facteurs": 4, "orthogonal": est_orthogonal(L9)},
]))
print("Exemple, colonnes 1 et 2 de la Table 1 :\n", pd.crosstab(TABLE1[:, 0], TABLE1[:, 1]))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
sns.heatmap(TABLE1, cmap="Greys", cbar=False, linewidths=0.4, linecolor="0.8", ax=axes[0],
            xticklabels=range(1, 21), yticklabels=range(1, 22))
axes[0].set(title="Table 1 de l'article (« L21(2^20) »)", xlabel="Colonne (facteur)", ylabel="Essai")
sns.heatmap(L9, annot=L9 + 1, cmap="Blues", cbar=False, linewidths=0.4, ax=axes[1],
            xticklabels=["A", "B", "C", "D"], yticklabels=range(1, 10))
axes[1].set(title="L9(3^4) de Taguchi", xlabel="Facteur", ylabel="Essai")
fig.tight_layout()
montrer(fig, "04_orthogonalite")


# **Pourquoi un L21(2^20) ne peut pas exister.**
# - Dans un tableau à 2 niveaux et de force 2, chacune des 4 combinaisons (1,1), (1,2), (2,1) et (2,2) doit apparaître *N*/4 fois pour chaque paire de colonnes.
# - Le nombre d'essais *N* doit donc être un **multiple de 4**. Pour 20 facteurs, le minimum est **24** (plan de Plackett & Burman, 1946).
# - L'équation (1) de l'article, *M* = 2^K > *N*, donne **L32**.
# 
# La Table 1 publiée est en fait un plan « **un facteur à la fois** » : la matrice identité, plus une ligne dupliquée. C'est précisément l'approche que les tableaux orthogonaux sont censés remplacer.

# ## 4.4 Méthode de Taguchi appliquée correctement : plan L9(3^4)
# 
# **Facteurs de contrôle (3 niveaux chacun)**, appliqués à un MLP à une couche cachée entraîné avec L-BFGS (Liu & Nocedal, 1989) :
# 
# | Facteur | Niveau 1 | Niveau 2 | Niveau 3 | Justification |
# |---|---|---|---|---|
# | A : prétraitement | MinMax[−1, 1] (comme l'article) | Standardisation | Yeo-Johnson + standardisation | Asymétrie des variables (§ 3.2) |
# | B : neurones cachés | 5 | 15 (comme l'article) | 30 | Capacité du réseau |
# | C : régularisation L2 `alpha` | 0,01 | 0,3 | 3,0 | Remplace l'arrêt précoce, sans sacrifier de données à la validation |
# | D : activation | logistique (comme l'article) | tanh | ReLU | Forme de la non-linéarité |
# 
# **Facteur de bruit** : la partition des données. La réponse de chaque essai est mesurée sur `N_TAG` validations croisées à `K_TAG` plis, avec des graines 100 à 104. C'est la place que Taguchi assigne aux sources de variabilité incontrôlées. L'article, lui, traitait la partition comme un facteur à optimiser.
# 
# **Rapport signal/bruit « le plus grand est le meilleur »** : S/N = −10·log10( (1/n) Σ 1/y_i² ), avec y_i l'exactitude (%) du réplicat *i*. Ce rapport récompense à la fois une moyenne élevée et une faible dispersion.

# In[18]:


FACTEURS = ["pretraitement", "neurones", "alpha", "activation"]
NIVEAUX = {"pretraitement": ["MinMax[-1,1]", "Standard", "Yeo-Johnson"], "neurones": [5, 15, 30],
           "alpha": [0.01, 0.3, 3.0], "activation": ["logistic", "tanh", "relu"]}


def pretraitement(i):
    return [MinMaxScaler((-1, 1)), StandardScaler(), PowerTransformer(method="yeo-johnson")][i]


def mlp_taguchi(niv, rs=0):
    a, b, c, d = niv
    return make_pipeline(pretraitement(a), MLPClassifier((NIVEAUX["neurones"][b],), activation=NIVEAUX["activation"][d],
                                                         alpha=NIVEAUX["alpha"][c], solver="lbfgs", max_iter=2000,
                                                         random_state=rs))


def libelle(niv):
    return " / ".join(str(NIVEAUX[f][n]) for f, n in zip(FACTEURS, niv))


def sn_grand(v):
    return -10 * np.log10(np.mean(1.0 / np.asarray(v, dtype=float) ** 2))


def _eval_config_graine(niv, graine, k, Xs, ys):
    _silence()
    cv = StratifiedKFold(k, shuffle=True, random_state=graine)
    accs = [accuracy_score(ys[te], mlp_taguchi(niv).fit(Xs[tr], ys[tr]).predict(Xs[te])) for tr, te in cv.split(Xs, ys)]
    return (*niv, graine, 100 * np.mean(accs))


def evaluer_configs(configs, graines, k=K_TAG, Xs=None, ys=None, n_jobs=-1):
    Xs = X if Xs is None else Xs
    ys = y if ys is None else ys
    lignes = Parallel(n_jobs=n_jobs)(delayed(_eval_config_graine)(tuple(int(v) for v in niv), g, k, Xs, ys)
                                     for niv in configs for g in graines)
    return pd.DataFrame(lignes, columns=FACTEURS + ["graine", "acc"])


def resumer(res):
    tab = res.groupby(FACTEURS)["acc"].agg(["mean", "std", sn_grand]).reset_index()
    return tab.rename(columns={"mean": "acc_moy", "std": "acc_et", "sn_grand": "SN"})


def anova_taguchi(tab, reponse="SN"):
    """ANOVA de Taguchi sur un L9 saturé : le facteur de plus petite somme des carrés est regroupé dans l'erreur."""
    moy = tab[reponse].mean()
    ss = {f: sum(3 * (tab.loc[tab[f] == n, reponse].mean() - moy) ** 2 for n in range(3)) for f in FACTEURS}
    regroupe = min(ss, key=ss.get)
    ve = ss[regroupe] / 2
    lignes = [{"facteur": f, "SS": ss[f], "ddl": 2, "contribution_%": 100 * ss[f] / sum(ss.values()),
               "F": np.nan if f == regroupe else (ss[f] / 2) / ve,
               "p": np.nan if f == regroupe else stats.f.sf((ss[f] / 2) / ve, 2, 2),
               "statut": "regroupé (erreur)" if f == regroupe else "testé"} for f in FACTEURS]
    return pd.DataFrame(lignes), regroupe, ve


def selection_taguchi(Xs, ys, graines, k, graines_conf, n_jobs=-1):
    """L9 -> S/N -> ANOVA -> optimum additif prédit -> confirmation entre l'optimum et le meilleur essai."""
    res = evaluer_configs(L9, graines, k, Xs, ys, n_jobs)
    tab = resumer(res)
    anova, regroupe, ve = anova_taguchi(tab)
    effets = {f: tab.groupby(f)["SN"].mean() for f in FACTEURS}
    moy = tab["SN"].mean()
    optimum = tuple(int(effets[f].idxmax()) for f in FACTEURS)
    sn_pred = moy + sum(effets[f].max() - moy for f in FACTEURS if f != regroupe)
    meilleur = tuple(int(v) for v in tab.loc[tab["SN"].idxmax(), FACTEURS])
    conf = resumer(evaluer_configs(list(dict.fromkeys([optimum, meilleur])), graines_conf, k, Xs, ys, n_jobs))
    choix = tuple(int(v) for v in conf.loc[conf["SN"].idxmax(), FACTEURS])
    return dict(res=res, tab=tab, anova=anova, regroupe=regroupe, ve=ve, effets=effets, optimum=optimum,
                sn_pred=sn_pred, meilleur_l9=meilleur, confirmation=conf, choix=choix)


# In[19]:


t = time.time()
TAG = selection_taguchi(X, y, GRAINES["taguchi"][:N_TAG], K_TAG, GRAINES["confirmation"][:N_TAG])
tab_L9 = TAG["tab"].assign(configuration=lambda d: [libelle(r) for r in d[FACTEURS].to_numpy()])
tab_L9.to_csv(RES / "04_taguchi_L9.csv", index=False)
print(f"L9 : 9 essais x {N_TAG} réplicats x {K_TAG} plis en {time.time() - t:.0f} s")
display(tab_L9[["configuration", "acc_moy", "acc_et", "SN"]].round(3))

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
axes = axes.ravel()
for ax, f in zip(axes, FACTEURS):
    e = TAG["effets"][f]
    ax.plot(range(3), e.values, "o-", color="tab:purple")
    ax.axhline(tab_L9["SN"].mean(), color="0.5", ls=":", lw=1)
    ax.set(title=f, xticks=range(3), xticklabels=[str(v) for v in NIVEAUX[f]])
for ax in axes[::2]:
    ax.set_ylabel("S/N moyen (dB)")
fig.suptitle("Effets principaux sur le rapport S/N (plan L9)")
fig.tight_layout()
montrer(fig, "04_taguchi_effets")

print("ANOVA de Taguchi sur le S/N (le facteur le plus faible est regroupé dans l'erreur, F(2, 2)) :")
display(TAG["anova"].round(4))
ols_L9 = smf.ols("acc ~ C(pretraitement) + C(neurones) + C(alpha) + C(activation) + C(graine)", data=TAG["res"]).fit()
print(f"ANOVA des {len(TAG['res'])} exactitudes (réplicats), avec la graine comme bloc :")
display(anova_lm(ols_L9, typ=2).round(4))


# **Constat**
# - Les 9 essais du L9 vont de 96,91 % à 98,10 % : le réglage des hyperparamètres compte pour environ **1,2 point**.
# - Meilleur essai : Yeo-Johnson / 30 neurones / alpha 0,3 / logistic, avec 98,10 % (S/N 39,833).
# - L'ANOVA sur le S/N n'a que 2 degrés de liberté d'erreur : aucun facteur n'est significatif, ce qui traduit un **manque de puissance** plus qu'une absence d'effet.

# In[20]:


n_eff = 9 / (1 + 2 * 3)  # 3 facteurs retenus x 2 ddl dans la prédiction
ic_conf = np.sqrt(stats.f.ppf(0.95, 1, 2) * TAG["ve"] * (1 / n_eff + 1))
conf = TAG["confirmation"].assign(configuration=lambda d: [libelle(r) for r in d[FACTEURS].to_numpy()])
print(f"Optimum additif prédit : {libelle(TAG['optimum'])} -> S/N prédit {TAG['sn_pred']:.3f} dB "
      f"(IC 95 % de confirmation ± {ic_conf:.3f} dB)")
print(f"Meilleur essai du L9   : {libelle(TAG['meilleur_l9'])}")
print("Essai de confirmation (nouvelles graines 200 à 204) :")
display(conf[["configuration", "acc_moy", "acc_et", "SN"]].round(3))
sn_opt_obs = conf.loc[(conf[FACTEURS] == TAG["optimum"]).all(axis=1), "SN"].iloc[0]
print(f"S/N observé pour l'optimum : {sn_opt_obs:.3f} dB, "
      f"{'dans' if abs(sn_opt_obs - TAG['sn_pred']) <= ic_conf else 'HORS de'} l'intervalle de confirmation")
CONFIG_TAGUCHI = TAG["choix"]
print("Configuration retenue (meilleur S/N en confirmation) :", libelle(CONFIG_TAGUCHI), CONFIG_TAGUCHI)


# **Interprétation**
# - Meilleur essai : **Yeo-Johnson / 30 neurones / alpha 0,3 / logistic**, 98,10 % (S/N 39,833).
# - Avec 2 degrés de liberté d'erreur, l'ANOVA sur le S/N ne détecte aucun facteur (p de 0,195 à 0,421) : **manque de puissance**, pas absence d'effet. Sur les 45 réplicats, tous les facteurs sont significatifs (neurones et alpha p < 0,001, activation p = 0,005, prétraitement p = 0,019) et la graine ne l'est pas (p = 0,70) : le classement est stable.
# - L'optimum additif prédit (YJ / 30 / 3,0 / logistic, S/N 39,844 ± 0,141) est confirmé dans l'intervalle (39,790), mais reste sous le meilleur essai sur les mêmes plis (97,61 % contre 97,86 %). Nous retenons donc le **meilleur essai**.
# 
# ## 4.5 Vérification par le plan factoriel complet 3^4 (81 configurations)
# 
# Le L9 n'explore que 9 configurations sur 81, en supposant que les effets sont **additifs**. Nous évaluons les 81 configurations dans les mêmes conditions (mêmes réplicats). Cela permet de vérifier où se classent les choix du L9 et si l'hypothèse d'additivité tient.

# In[21]:


t = time.time()
TOUTES = list(itertools.product(range(3), repeat=4))
tab_81 = resumer(evaluer_configs(TOUTES, GRAINES["taguchi"][:N_TAG])).sort_values("SN", ascending=False)
tab_81 = tab_81.reset_index(drop=True).assign(rang=lambda d: np.arange(1, len(d) + 1),
                                              configuration=lambda d: [libelle(r) for r in d[FACTEURS].to_numpy()])
tab_81.to_csv(RES / "04_factoriel_complet.csv", index=False)
print(f"81 configurations x {N_TAG} réplicats x {K_TAG} plis en {time.time() - t:.0f} s")


def rang(niv):
    return int(tab_81.loc[(tab_81[FACTEURS] == niv).all(axis=1), "rang"].iloc[0])


reperes = {"Retenue par Taguchi (L9 + confirmation)": CONFIG_TAGUCHI, "Optimum additif prédit": TAG["optimum"],
           "Meilleur essai du L9": TAG["meilleur_l9"], "Proche de l'article (MinMax / 15 / 0,01 / logistic)": (0, 1, 0, 0)}
display(pd.DataFrame([{"repère": k, "configuration": libelle(v), "rang / 81": rang(v),
                       "acc_moy": tab_81.loc[rang(v) - 1, "acc_moy"], "SN": tab_81.loc[rang(v) - 1, "SN"]}
                      for k, v in reperes.items()]).round(3))
display(tab_81[["rang", "configuration", "acc_moy", "acc_et", "SN"]].head(10).round(3))

m_add = smf.ols("SN ~ C(pretraitement) + C(neurones) + C(alpha) + C(activation)", data=tab_81).fit()
m_int = smf.ols("SN ~ (C(pretraitement) + C(neurones) + C(alpha) + C(activation)) ** 2", data=tab_81).fit()
print(f"R² du modèle additif : {m_add.rsquared:.3f} ; avec les interactions d'ordre 2 : {m_int.rsquared:.3f}")
display(anova_lm(m_int, typ=2).round(4))

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))
for ax, (f1, f2) in zip(axes, [("alpha", "pretraitement"), ("alpha", "activation"), ("neurones", "alpha")]):
    g = tab_81.groupby([f1, f2])["SN"].mean().unstack()
    for n2 in g.columns:
        ax.plot(range(3), g[n2].values, "o-", label=f"{f2} = {NIVEAUX[f2][n2]}")
    ax.set(xticks=range(3), xticklabels=[str(v) for v in NIVEAUX[f1]], xlabel=f1, ylabel="S/N moyen (dB)",
           title=f"Interaction {f1} x {f2}")
    ax.legend(fontsize=8)
fig.tight_layout()
montrer(fig, "04_interactions")


# **Interprétation**
# - Avec 9 essais seulement (11 % du plan), Taguchi trouve la configuration classée **3e sur 81** (98,10 %), à 0,18 pt de la meilleure (YJ / 15 / 0,3 / tanh, 98,28 %) : **la méthode est efficace** pour localiser une bonne zone.
# - En revanche, l'**optimum additif n'est que 39e** : le modèle additif n'explique que R² = 0,647, contre 0,877 avec les interactions (prétraitement × alpha, alpha × activation, neurones × alpha). La prédiction de Taguchi échoue quand les facteurs interagissent.
# - La configuration proche de l'article (MinMax / 15 / 0,01 / logistic) n'est que **62e** (97,19 %).

# ## 4.6 Réglage des modèles candidats de l'ensemble (grilles de recherche)
# 
# Les hyperparamètres sont choisis par validation croisée stratifiée 10 plis × 3 (graine 300) :
# - un **SVM à noyau gaussien** sur données standardisées ;
# - une **régression logistique** sur log1p(*x*) standardisé, la transformation logarithmique corrigeant l'asymétrie (§ 3.2).

# In[22]:


cv_grille = RepeatedStratifiedKFold(n_splits=5 if RAPIDE else 10, n_repeats=1 if RAPIDE else 3,
                                    random_state=GRAINES["grilles"])
GRILLE_SVM = {"svc__C": [0.1, 0.3, 1, 3, 10, 30, 100], "svc__gamma": ["scale", 0.001, 0.003, 0.01, 0.03, 0.1]}
GRILLE_LR = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]}


def lr_log(C=1.0):
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


gs_svm = GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRILLE_SVM, cv=cv_grille, n_jobs=-1).fit(X, y)
gs_lr = GridSearchCV(lr_log(), GRILLE_LR, cv=cv_grille, n_jobs=-1).fit(X, y)
C_SVM, GAMMA_SVM = gs_svm.best_params_["svc__C"], gs_svm.best_params_["svc__gamma"]
C_LR = gs_lr.best_params_["logisticregression__C"]
print(f"SVM RBF : C = {C_SVM}, gamma = {GAMMA_SVM} -> {100 * gs_svm.best_score_:.2f} % en CV")
print(f"Régression logistique (log1p) : C = {C_LR} -> {100 * gs_lr.best_score_:.2f} % en CV")

cvr = pd.DataFrame(gs_svm.cv_results_)
cvr["gamma"] = cvr["param_svc__gamma"].astype(str)
cvr["C_svm"] = cvr["param_svc__C"].astype(float)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
sns.heatmap(100 * cvr.pivot_table(index="C_svm", columns="gamma", values="mean_test_score"), annot=True, fmt=".2f",
            cmap="viridis", ax=axes[0], cbar_kws={"label": "exactitude CV (%)"})
axes[0].set(title="SVM RBF : exactitude moyenne en CV", xlabel="gamma", ylabel="C")
cvl = pd.DataFrame(gs_lr.cv_results_)
axes[1].errorbar(cvl["param_logisticregression__C"].astype(float), 100 * cvl["mean_test_score"],
                 yerr=100 * cvl["std_test_score"], marker="o", capsize=3)
axes[1].set(xscale="log", xlabel="C", ylabel="Exactitude CV (%)", title="Régression logistique (log1p)")
fig.tight_layout()
montrer(fig, "04_grilles")


# **Constat**
# - SVM RBF (C = 3, gamma = `scale`) : 98,07 % en CV. Régression logistique (`log1p`, C = 0,3) : **98,24 %** en CV.
# - Des modèles simples et régularisés égalent le réseau de neurones : c'est un signe de **plafond** sur ce jeu.

# ## 4.7 Équivalents scikit-learn des 20 classifieurs de la Table 5
# 
# Nous reproduisons les préréglages de MATLAB *Classification Learner* :
# - **arbres** : au plus 100, 20 ou 4 divisions ;
# - **SVM gaussiens** : échelle du noyau √P/4, √P ou 4√P ;
# - **KNN** : 1, 10 ou 100 voisins, avec les variantes cosinus, cubique et pondérée ;
# - **ensembles** : 30 apprenants.
# 
# Les SVM et les KNN reçoivent des données standardisées, comme dans MATLAB. Tous ces modèles sont évalués **dans les mêmes conditions** que nos modèles (§ 5).

# In[23]:


def std(m):
    return make_pipeline(StandardScaler(), m)


TABLE5 = {
    "Fine Tree": DecisionTreeClassifier(max_leaf_nodes=101, random_state=0),
    "Medium Tree": DecisionTreeClassifier(max_leaf_nodes=21, random_state=0),
    "Coarse Tree": DecisionTreeClassifier(max_leaf_nodes=5, random_state=0),
    "Linear SVM": std(SVC(kernel="linear", C=1)),
    "Quadratic SVM": std(SVC(kernel="poly", degree=2, coef0=1, gamma="scale")),
    "Cubic SVM": std(SVC(kernel="poly", degree=3, coef0=1, gamma="scale")),
    "Fine Gaussian SVM": std(SVC(gamma=16 / P)),
    "Medium Gaussian SVM": std(SVC(gamma=1 / P)),
    "Coarse Gaussian SVM": std(SVC(gamma=1 / (16 * P))),
    "Fine KNN": std(KNeighborsClassifier(n_neighbors=1)),
    "Medium KNN": std(KNeighborsClassifier(n_neighbors=10)),
    "Coarse KNN": std(KNeighborsClassifier(n_neighbors=100)),
    "Cosine KNN": std(KNeighborsClassifier(n_neighbors=10, metric="cosine")),
    "Cubic KNN": std(KNeighborsClassifier(n_neighbors=10, p=3)),
    "Weighted KNN": std(KNeighborsClassifier(n_neighbors=10, weights="distance")),
    "Boosted Tree": AdaBoostClassifier(DecisionTreeClassifier(max_leaf_nodes=21), n_estimators=30,
                                       learning_rate=0.1, random_state=0),
    "Bagged Tree": BaggingClassifier(DecisionTreeClassifier(), n_estimators=30, random_state=0),
    "Subspace Discriminant": BaggingClassifier(LinearDiscriminantAnalysis(), n_estimators=30, max_features=0.5,
                                               bootstrap=False, random_state=0),
    "Subspace KNN": std(BaggingClassifier(KNeighborsClassifier(n_neighbors=1), n_estimators=30, max_features=0.5,
                                          bootstrap=False, random_state=0)),
    "RUSBoosted Tree": RUSBoostClassifier(DecisionTreeClassifier(max_leaf_nodes=21), n_estimators=30,
                                          learning_rate=0.1, random_state=0),
}
TABLE5_ARTICLE = {"Fine Tree": 97.2, "Medium Tree": 96.9, "Coarse Tree": 97.5, "Linear SVM": 98.0,
                  "Quadratic SVM": 97.7, "Cubic SVM": 97.0, "Fine Gaussian SVM": 80.7, "Medium Gaussian SVM": 97.9,
                  "Coarse Gaussian SVM": 98.1, "Fine KNN": 79.8, "Medium KNN": 97.8, "Coarse KNN": 96.3,
                  "Cosine KNN": 97.1, "Cubic KNN": 97.6, "Weighted KNN": 97.8, "Boosted Tree": 62.7,
                  "Bagged Tree": 97.3, "Subspace Discriminant": 95.8, "Subspace KNN": 85.4, "RUSBoosted Tree": 62.7,
                  "IANN (article, logistic)": 98.8}
print(len(TABLE5), "modèles de la Table 5 ; 62,7 % (Boosted et RUSBoosted Tree dans l'article) = part de la classe "
      f"majoritaire ({100 * np.mean(y == 0):.1f} %)")


# **Constat**
# - Les 20 classifieurs de la Table 5 de l'article sont reproduits avec leurs équivalents scikit-learn.
# - Les 62,7 % publiés pour Boosted Tree et RUSBoosted Tree correspondent exactement à la part de la classe majoritaire (62,7 %) : ces modèles étaient dégénérés dans l'article.

# ## 4.8 Modèles proposés
# 
# | Modèle | Construction | Raison du choix |
# |---|---|---|
# | **IANN (article, logistic)** | `IANNClassifier` en 279 / 60 / 60, activation logistique | Reproduction fidèle au **texte** de l'article (DSO1) |
# | IANN (tansig) | Idem avec tanh, la fonction par défaut de `patternnet` | Reproduction fidèle au **code** publié : lève l'ambiguïté « sigmoïde » du texte |
# | IANN 339/60 | Pas de test interne inutilisé : 339 cas d'entraînement et 60 de validation | Mesure le coût des 60 cas « gaspillés » |
# | **T-MLP (Taguchi)** | MLP à la configuration retenue au § 4.4 | Apport d'un Taguchi correct (DSO2) |
# | T-MLP x5 | Moyenne de 5 T-MLP ne différant que par leur initialisation | Réduit la variance due à l'initialisation |
# | SVM RBF (réglé) | § 4.6 | Classifieur à marge, adapté à des données presque linéairement séparables |
# | Régression logistique (réglée) | log1p + standardisation, § 4.6 | Modèle linéaire, simple et interprétable |
# | **Ensemble (vote doux)** | Moyenne des probabilités : T-MLP x5, SVM calibré (Platt, 1999) et régression logistique | Combine des modèles aux erreurs peu corrélées (DSO3) |

# In[24]:


def t_mlp(niv=None, rs=0):
    return mlp_taguchi(CONFIG_TAGUCHI if niv is None else niv, rs)


def t_mlp_bag(niv=None, rs=0):
    return BaggingClassifier(t_mlp(niv), n_estimators=5, bootstrap=False, random_state=rs)


def svm_cal(C=None, gamma=None):
    svm = make_pipeline(StandardScaler(), SVC(C=C_SVM if C is None else C, gamma=GAMMA_SVM if gamma is None else gamma))
    return CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)


def ensemble(niv=None, C=None, gamma=None, C_lr=None):
    return VotingClassifier([("mlp", t_mlp_bag(niv)), ("svm", svm_cal(C, gamma)),
                             ("lr", lr_log(C_LR if C_lr is None else C_lr))], voting="soft")


NOS_MODELES = {
    "IANN (article, logistic)": IANNClassifier(**IANN_FIDELE, random_state=0),
    "IANN (tansig)": IANNClassifier(**{**IANN_FIDELE, "activation": "tanh"}, random_state=0),
    "IANN 339/60": IANNClassifier(**IANN_339, random_state=0),
    "T-MLP (Taguchi)": t_mlp(),
    "T-MLP x5": t_mlp_bag(),
    "SVM RBF (réglé)": make_pipeline(StandardScaler(), SVC(C=C_SVM, gamma=GAMMA_SVM)),
    "Régression logistique (réglée)": lr_log(C_LR),
    "Ensemble (vote doux)": ensemble(),
}
print("Configuration du T-MLP :", libelle(CONFIG_TAGUCHI))


# **Constat**
# - Configuration du T-MLP : **Yeo-Johnson / 30 neurones / alpha 0,3 / logistic**, issue du plan de Taguchi (meilleur essai du L9 confirmé sur de nouvelles graines).

# # 5. Évaluation (*Evaluation*)
# 
# ## 5.1 Métriques et protocole P2 : validation croisée 10 plis × 10
# 
# La **classe positive est « malin »** (M = 1). Nous suivons les métriques suivantes :
# - l'exactitude ;
# - la **sensibilité** (taux de cancers détectés, à maximiser en priorité) et la spécificité ;
# - la précision et le F1 ;
# - le **MCC** (Chicco & Jurman, 2020) ;
# - l'AUC ;
# - les nombres de faux négatifs (FN) et de faux positifs (FP).
# 
# Les intervalles de confiance utilisent la **correction de Nadeau & Bengio (2003)** : la variance est multipliée par (1/*n* + *n*_test/*n*_train), parce que les plis partagent leurs données d'entraînement.

# In[25]:


def metriques(y_vrai, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y_vrai, pred, labels=[0, 1]).ravel()
    return {"exactitude": 100 * (tp + tn) / len(y_vrai), "sensibilite": 100 * tp / (tp + fn),
            "specificite": 100 * tn / (tn + fp), "precision": 100 * tp / (tp + fp) if tp + fp else np.nan,
            "F1": 100 * f1_score(y_vrai, pred, zero_division=0), "MCC": matthews_corrcoef(y_vrai, pred),
            "FN": int(fn), "FP": int(fp), "AUC": roc_auc_score(y_vrai, score) if score is not None else np.nan}


def score_continu(modele, Xt):
    return modele.predict_proba(Xt)[:, 1] if hasattr(modele, "predict_proba") else modele.decision_function(Xt)


def _ajuster_evaluer(nom, modele, tr, te, cle):
    _silence()
    m = clone(modele).fit(X[tr], y[tr])
    pred, sc = m.predict(X[te]), score_continu(m, X[te])
    return {"modele": nom, **cle, **metriques(y[te], pred, sc)}, (nom, cle, te, pred, sc)


def ic_corrige(v, ratio, niveau=0.95):
    v = np.asarray(v, dtype=float)
    et = np.sqrt((1 / len(v) + ratio) * v.var(ddof=1))
    t_ = stats.t.ppf(0.5 + niveau / 2, len(v) - 1)
    return v.mean() - t_ * et, v.mean() + t_ * et


RATIO_P2, RATIO_P1 = 1 / 9, 170 / 399
COLS = ["exactitude", "sensibilite", "specificite", "F1", "MCC", "AUC"]


def tableau_resume(res, ratio):
    g = res.groupby("modele")
    tab = g[COLS].mean()
    tab["IC95_bas"] = g["exactitude"].agg(lambda v: ic_corrige(v, ratio)[0])
    tab["IC95_haut"] = g["exactitude"].agg(lambda v: ic_corrige(v, ratio)[1])
    tab["FN_moy"], tab["FP_moy"] = g["FN"].mean(), g["FP"].mean()
    tab["article"] = [TABLE5_ARTICLE.get(m, np.nan) for m in tab.index]
    return tab.sort_values("exactitude", ascending=False)


MODELES_P2 = {**TABLE5, **NOS_MODELES}
t = time.time()
sorties = Parallel(n_jobs=-1)(delayed(_ajuster_evaluer)(nom, m, tr, te, {"rep": r, "pli": f})
                              for nom, m in MODELES_P2.items() for r, f, tr, te in SPLITS_P2)
res_P2 = pd.DataFrame([s[0] for s in sorties])
OOF_PRED, OOF_SCORE = {}, {}
for nom, cle, te, pred, sc in (s[1] for s in sorties):
    OOF_PRED.setdefault((nom, cle["rep"]), np.full(N, -1))[te] = pred
    OOF_SCORE.setdefault((nom, cle["rep"]), np.full(N, np.nan))[te] = sc
res_P2.to_csv(RES / "05_resultats_P2.csv", index=False)
resume_P2 = tableau_resume(res_P2, RATIO_P2)
resume_P2.to_csv(RES / "05_resume_P2.csv")
print(f"{len(sorties)} ajustements ({len(MODELES_P2)} modèles x {len(SPLITS_P2)} plis) en {time.time() - t:.0f} s")
display(resume_P2.round(3))


# **Constat**
# - Classement en CV 10 × 10 : ensemble **98,19 %**, Cubic SVM 98,14 %, T-MLP ×5 98,03 %, T-MLP 98,01 %, régression logistique 98,00 %.
# - Ces scores sont **optimistes** pour les modèles dont les hyperparamètres ont été choisis sur les 569 cas (T-MLP, SVM RBF réglé, régression logistique réglée, ensemble). La performance attendue est estimée sans biais au § 5.3.
# - L'IANN de l'article reproduit obtient 96,68 %, soit environ 1,5 point de moins.
# - Les cinq meilleurs modèles se tiennent en 0,2 point : ils sont équivalents dans la marge d'erreur.

# In[26]:


fig, ax = plt.subplots(figsize=(10, 9))
r_ = resume_P2.iloc[::-1]
nos = [m in NOS_MODELES for m in r_.index]
ax.errorbar(r_["exactitude"], range(len(r_)), xerr=[r_["exactitude"] - r_["IC95_bas"], r_["IC95_haut"] - r_["exactitude"]],
            fmt="none", ecolor="0.6", capsize=2)
ax.scatter(r_["exactitude"], range(len(r_)), c=["tab:red" if n else "tab:blue" for n in nos], zorder=3,
           label="nos modèles (rouge) / Table 5 (bleu)")
ax.scatter(r_["article"], range(len(r_)), marker="x", color="k", zorder=3, label="valeur publiée dans l'article")
ax.set(yticks=range(len(r_)), yticklabels=r_.index, xlabel="Exactitude (%)", xlim=(88, 100.5),
       title="Protocole P2 (CV 10 x 10) : moyenne et IC 95 % corrigé")
ax.axvline(98.8, color="k", ls=":", lw=1)
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
montrer(fig, "05_comparaison_P2")
print("Valeurs publiées hors de l'axe (< 88 %) :", {m: v for m, v in TABLE5_ARTICLE.items() if v < 88})


# **Interprétation**
# - L'ensemble est **premier en P2 : 98,19 %** (IC95 corrigé 96,96–99,41), sensibilité 96,45 %, spécificité 99,22 %, MCC 0,962, AUC 0,996, soit 0,75 faux négatif et 0,28 faux positif par pli de 57 cas. Ce score est **optimiste**, car les hyperparamètres ont été choisis sur les 569 cas. La performance attendue, estimée en évaluation imbriquée, est de 97,51 % (§ 5.3).
# - Les modèles bien régularisés se tiennent en 0,4 pt (Cubic SVM 98,14 %, T-MLP 98,01 %, régression logistique 98,00 %) : c'est le **plafond** de ce jeu dans ce protocole, réglages optimistes compris.
# - L'IANN de l'article reproduit obtient **96,68 %** (sensibilité 93,81 %), loin des 98,8 % annoncés ; ses variantes (339/60 : 96,85 %, tansig : 96,40 %) ne changent pas la conclusion.
# - Les 62,7 % publiés pour Boosted et RUSBoosted Tree correspondent à la classe majoritaire (modèle dégénéré) : ces modèles obtiennent ici 92,4 % et 95,7 %.
# 
# ## 5.2 Protocole P1 : les conditions exactes de l'article (399 / 170) sur 30 partitions

# In[27]:


t = time.time()
sorties_P1 = Parallel(n_jobs=-1)(delayed(_ajuster_evaluer)(nom, m, tr, te, {"partition": i})
                                 for nom, m in NOS_MODELES.items() for i, (tr, te) in enumerate(SPLITS_P1))
res_P1 = pd.DataFrame([s[0] for s in sorties_P1])
res_P1["corrects_sur_170"] = np.round(res_P1["exactitude"] * 170 / 100).astype(int)
res_P1.to_csv(RES / "05_resultats_P1.csv", index=False)
g1 = res_P1.groupby("modele")
resume_P1 = pd.DataFrame({"exactitude_moy": g1["exactitude"].mean(), "ecart_type": g1["exactitude"].std(),
                          "min": g1["exactitude"].min(), "max": g1["exactitude"].max(),
                          "part_>=168/170_%": g1["corrects_sur_170"].agg(lambda v: 100 * np.mean(v >= 168)),
                          "sensibilite": g1["sensibilite"].mean(), "specificite": g1["specificite"].mean()})
resume_P1 = resume_P1.sort_values("exactitude_moy", ascending=False)
print(f"{len(res_P1)} ajustements en {time.time() - t:.0f} s")
display(resume_P1.round(2))

ordre = resume_P1.index.tolist()
fig, ax = plt.subplots(figsize=(10, 4.8))
sns.boxplot(data=res_P1, x="modele", y="exactitude", order=ordre, color="0.85", ax=ax, showfliers=False)
sns.stripplot(data=res_P1, x="modele", y="exactitude", order=ordre, color="tab:blue", size=4, alpha=0.6,
              jitter=0.2, ax=ax)
ax.axhline(98.8, color="firebrick", ls="--", label="98,8 % annoncé par l'article (168/170)")
ax.set(xlabel="", ylabel="Exactitude sur 170 cas (%)", title=f"Protocole P1 : {N_P1} partitions 399/170 (graines déclarées)")
ax.tick_params(axis="x", rotation=25)
ax.legend()
fig.tight_layout()
montrer(fig, "05_P1_distribution")


# **Interprétation**
# - Dans les conditions exactes de l'article, l'IANN obtient **96,43 ± 1,33 %** et n'atteint ≥ 98,8 % (168/170) que sur **6,7 %** des partitions. L'article présente 98,8 % comme la moyenne de 30 simulations (Table 3) : notre reproduction ne retrouve pas cette moyenne et ne l'atteint que sur quelques partitions favorables.
# - L'ensemble obtient **97,86 ± 1,10 %** et atteint ce niveau 4 fois plus souvent (26,7 %). Ce score reste **optimiste** : ses hyperparamètres ont été choisis sur les 569 cas, donc aussi sur ces cas de test. La version sans biais suit (§ 5.3).
# - Un écart-type de 1,1 à 1,3 pt montre qu'**une seule partition de 170 cas ne permet pas** de départager des modèles à quelques dixièmes de point.

# ## 5.3 Évaluation imbriquée : la procédure complète, sans aucun biais d'optimisation
# 
# Dans chacune des `N_P1` partitions P1, **toute la sélection est refaite sur les 399 cas d'entraînement seulement** :
# 1. plan L9 (2 réplicats × CV 5 plis), suivi d'un essai de confirmation ;
# 2. grilles SVM et régression logistique (CV 5 plis) ; le SVM et la régression logistique ainsi réglés sont aussi évalués seuls ;
# 3. construction de l'ensemble.
# 
# Les 170 cas de test ne servent **qu'une fois**, à la fin. Le score obtenu estime la performance de la *méthode*, choix des hyperparamètres compris (Varma & Simon, 2006 ; Cawley & Talbot, 2010).
# 
# C'est le **chiffre de référence** du projet : la fiche du modèle et le fichier JSON (§ 6) le citent comme performance attendue.

# In[28]:


def _selection_imbriquee(i, tr, te):
    """Refait TOUTE la sélection (Taguchi, grilles SVM et régression logistique) sur les 399 cas d'entraînement
    de la partition i, puis évalue une seule fois sur ses 170 cas de test."""
    _silence()
    Xtr, ytr = X[tr], y[tr]
    k_int, g_int = (3, GRAINES["taguchi"][:1]) if RAPIDE else (5, GRAINES["taguchi"][:2])
    sel = selection_taguchi(Xtr, ytr, g_int, k_int, GRAINES["confirmation"][:1], n_jobs=1)
    cv_int = StratifiedKFold(k_int, shuffle=True, random_state=GRAINES["grilles"])
    gs_s = GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRILLE_SVM, cv=cv_int).fit(Xtr, ytr)
    gs_l = GridSearchCV(lr_log(), GRILLE_LR, cv=cv_int).fit(Xtr, ytr)
    c_s, g_s, c_l = gs_s.best_params_["svc__C"], gs_s.best_params_["svc__gamma"], gs_l.best_params_["logisticregression__C"]
    hp = {"choix": sel["choix"], "C": c_s, "gamma": g_s, "C_lr": c_l}
    lignes, p_ens = [], None
    for nom, m in (("T-MLP imbriqué", t_mlp(sel["choix"]).fit(Xtr, ytr)), ("SVM imbriqué", gs_s.best_estimator_),
                   ("Régression logistique imbriquée", gs_l.best_estimator_),
                   ("Ensemble imbriqué", ensemble(sel["choix"], c_s, g_s, c_l).fit(Xtr, ytr))):
        sc = score_continu(m, X[te])
        lignes.append({"modele": nom, "partition": i, **metriques(y[te], m.predict(X[te]), sc),
                       "config_mlp": libelle(sel["choix"]), "C_svm": c_s, "gamma_svm": str(g_s), "C_lr": c_l})
        if nom == "Ensemble imbriqué":
            p_ens = sc
    return lignes, hp, p_ens


t = time.time()
sorties_imb = Parallel(n_jobs=-1)(delayed(_selection_imbriquee)(i, tr, te) for i, (tr, te) in enumerate(SPLITS_P1))
res_imb = pd.DataFrame([l for s in sorties_imb for l in s[0]])
HP_IMB = [s[1] for s in sorties_imb]  # hyperparamètres choisis sur chaque partition d'entraînement (réutilisés aux § 5.5 et 5.6)
P_TEST_IMB = [s[2] for s in sorties_imb]  # P(malin) de l'ensemble imbriqué sur chaque partition de test
res_imb.to_csv(RES / "05_resultats_imbriques.csv", index=False)
print(f"Évaluation imbriquée sur {N_P1} partitions en {time.time() - t:.0f} s")
ref = res_P1[res_P1["modele"].isin(["IANN (article, logistic)", "T-MLP (Taguchi)", "SVM RBF (réglé)",
                                    "Régression logistique (réglée)", "Ensemble (vote doux)"])]
comp_imb = pd.concat([ref, res_imb]).groupby("modele")[["exactitude", "sensibilite", "specificite", "MCC"]].agg(["mean", "std"])
display(comp_imb.round(3))
print("Configurations MLP choisies par la sélection imbriquée :")
display(res_imb[res_imb["modele"] == "Ensemble imbriqué"]["config_mlp"].value_counts().to_frame("partitions"))
print("Hyperparamètres SVM / régression logistique choisis :",
      res_imb[res_imb["modele"] == "Ensemble imbriqué"][["C_svm", "gamma_svm", "C_lr"]].astype(str)
      .agg(" | ".join, axis=1).value_counts().head(5).to_dict())


# **Interprétation**
# - En refaisant toute la sélection des hyperparamètres à l'intérieur de chaque partition d'entraînement, l'ensemble obtient **97,51 ± 1,10 %** (sensibilité 94,87 %, spécificité 99,07 %), la régression logistique 97,41 %, le T-MLP 97,25 % et le SVM 97,04 %. C'est l'estimation **la plus honnête** de la performance sur de nouveaux cas.
# - Sur les mêmes partitions, l'ensemble réglé sur les 569 cas obtenait 97,86 % : le **biais d'optimisation** vaut 0,35 pt (0,34 pt pour la régression logistique, 0,37 pt pour le SVM). Il est faible mais réel. Le score P2 (98,19 %) cumule ce biais et une taille d'apprentissage plus grande (512 cas contre 399).
# - Les configurations choisies varient beaucoup (11 distinctes sur 30 partitions ; la plus fréquente, Standard / 15 / 3,0 / logistic, 7 fois) : plusieurs configurations se valent, et le réglage fin compte peu face à la variance du découpage.
# 
# ## 5.4 Tests statistiques de supériorité
# 
# Pour chaque comparaison, trois tests sont appliqués :
# - le **t-test apparié corrigé** de Nadeau & Bengio, sur les 100 plis de P2 (ou les 30 partitions de P1 pour l'évaluation imbriquée). C'est le test principal ;
# - le **test de Wilcoxon** apparié, non paramétrique ;
# - le **test exact de McNemar** (Dietterich, 1998), sur les prédictions hors pli de la première répétition.
# 
# La **correction de Holm** (1979) contrôle le risque d'erreur global sur l'ensemble des comparaisons ; elle est appliquée au t-test corrigé.
# 
# > **Statut de ces tests.** Le tableau ci-dessous compare des modèles **réglés sur les 569 cas** (P2, optimistes) à un IANN **non réglé** : il est conservé à titre **secondaire**. La **comparaison principale** de l'objectif DSO3, équitable et sans biais, est présentée après l'ablation : ensemble imbriqué contre IANN réglé par la même procédure imbriquée.
# 
# > **Réserve.** Les 100 plis de P2 ne sont pas indépendants (mêmes données réutilisées). Le Wilcoxon sur ces plis est donc **anti-conservateur** : il n'est donné qu'à titre indicatif. McNemar, recommandé par Dietterich (1998), compare les prédictions sur des cas distincts.

# In[29]:


def ttest_corrige(a, b, ratio):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    et = np.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
    t_ = d.mean() / et if et > 0 else 0.0
    return d.mean(), 2 * stats.t.sf(abs(t_), len(d) - 1)


def wilcoxon_p(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return 1.0 if np.all(d == 0) else stats.wilcoxon(d).pvalue


def mcnemar_p(pred_a, pred_b, y_vrai):
    b_ = int(np.sum((pred_a == y_vrai) & (pred_b != y_vrai)))
    c_ = int(np.sum((pred_a != y_vrai) & (pred_b == y_vrai)))
    return b_, c_, (stats.binomtest(min(b_, c_), b_ + c_, 0.5).pvalue if b_ + c_ else 1.0)


def acc_par_pli(res, nom, cle):
    return res[res["modele"] == nom].sort_values(cle)["exactitude"].to_numpy()


ENS, IANN_A = "Ensemble (vote doux)", "IANN (article, logistic)"
PAIRES = [(ENS, IANN_A), (ENS, "IANN (tansig)"), (ENS, "T-MLP (Taguchi)"), (ENS, "SVM RBF (réglé)"),
          (ENS, "Régression logistique (réglée)"), ("T-MLP (Taguchi)", IANN_A)]
tests = []
for a, b in PAIRES:
    va, vb = acc_par_pli(res_P2, a, ["rep", "pli"]), acc_par_pli(res_P2, b, ["rep", "pli"])
    diff, p_t = ttest_corrige(va, vb, RATIO_P2)
    b_, c_, p_mc = mcnemar_p(OOF_PRED[(a, 0)], OOF_PRED[(b, 0)], y)
    tests.append({"comparaison": f"{a} vs {b}", "protocole": "P2", "gain_moyen_pts": diff, "p_t_corrige": p_t,
                  "p_wilcoxon": wilcoxon_p(va, vb), "McNemar_b/c": f"{b_}/{c_}", "p_mcnemar": p_mc})
va = res_imb[res_imb["modele"] == "Ensemble imbriqué"].sort_values("partition")["exactitude"].to_numpy()
vb = acc_par_pli(res_P1, IANN_A, "partition")
diff, p_t = ttest_corrige(va, vb, RATIO_P1)
tests.append({"comparaison": f"Ensemble imbriqué vs {IANN_A}", "protocole": "P1 (imbriqué)", "gain_moyen_pts": diff,
              "p_t_corrige": p_t, "p_wilcoxon": wilcoxon_p(va, vb), "McNemar_b/c": "-", "p_mcnemar": np.nan})
tests = pd.DataFrame(tests)
tests["p_Holm"] = multipletests(tests["p_t_corrige"], method="holm")[1]
tests["significatif_5%"] = tests["p_Holm"] < 0.05
tests.to_csv(RES / "05_tests_statistiques.csv", index=False)
aff = tests.copy()
for c in [c for c in aff.columns if c.startswith("p_")]:
    aff[c] = aff[c].map(lambda v: "-" if pd.isna(v) else f"{v:.2g}")
display(aff)


# **Interprétation (comparaisons secondaires, optimistes)**
# - Ces tests opposent des modèles **réglés sur les 569 cas** à un IANN **non réglé** : ils sont doublement favorables à nos modèles. La comparaison principale, équitable, suit l'ablation.
# - **Face à l'IANN de l'article** : gain de **+1,51 pt**, constant sur tous les indicateurs. t corrigé p = 0,018, mais **p de Holm = 0,107** : non significatif à 5 % après correction pour 7 comparaisons. McNemar (12 cas corrigés, 0 dégradé, p = 0,0005) va dans le même sens, à titre secondaire ; le Wilcoxon est indicatif (anti-conservateur).
# - **Face à l'IANN tansig** : +1,79 pt, p de Holm = 0,036, dans une comparaison qui reste optimiste.
# - Face au T-MLP, au SVM et à la régression logistique : +0,18 à +0,37 pt, p de Holm = 1. L'ensemble apporte surtout de la **robustesse**.
# - Évaluation imbriquée contre l'IANN de l'article (P1) : +1,08 pt, p de Holm = 0,67.
# - Nous ne changeons pas de test a posteriori pour obtenir p < 0,05.

# ### Contrôle d'ablation : l'IANN avec standardisation
# 
# Notre IANN reproduit utilise la mise à l'échelle **MinMax[−1, 1]** de `patternnet`, alors que nos autres modèles utilisent une **standardisation**. Une part du gain de l'ensemble pourrait donc venir du prétraitement. Pour le vérifier, on entraîne **le même IANN** (15 neurones, arrêt précoce), en changeant **uniquement** la mise à l'échelle, sur les mêmes partitions P1 et les mêmes plis P2. Les quatre comparaisons de cette ablation forment une famille corrigée par Holm. L'ablation ne modifie qu'un facteur ; la comparaison équitable qui suit règle tous les hyperparamètres de l'IANN.

# In[30]:


# Ablation : même IANN (couche cachée de 15 neurones, arrêt précoce), seule la mise à l'échelle change
IANN_STD = "IANN (standardisé)"
MODELE_STD = IANNClassifier(**IANN_FIDELE, echelle="standard", random_state=0)


def _ajuster_iann_std(tr, te):
    _silence()
    m = clone(MODELE_STD).fit(X[tr], y[tr])
    return metriques(y[te], m.predict(X[te]), m.predict_proba(X[te])[:, 1])


t = time.time()
res_std_P1 = pd.DataFrame(Parallel(n_jobs=-1)(delayed(_ajuster_iann_std)(tr, te) for tr, te in SPLITS_P1))
res_std_P1["partition"] = np.arange(len(res_std_P1))
res_std_P2 = pd.DataFrame(Parallel(n_jobs=-1)(delayed(_ajuster_iann_std)(tr, te) for r, f, tr, te in SPLITS_P2))
res_std_P2["rep"], res_std_P2["pli"] = [r for r, f, _, _ in SPLITS_P2], [f for r, f, _, _ in SPLITS_P2]
print(f"{len(res_std_P1) + len(res_std_P2)} ajustements en {time.time() - t:.0f} s\n")

# Comparaison : mêmes partitions, mêmes plis
lignes = []
for nom, p1, p2 in [(IANN_A + " : MinMax[-1,1]", res_P1[res_P1["modele"] == IANN_A], res_P2[res_P2["modele"] == IANN_A]),
                    (IANN_STD + " : standardisation", res_std_P1, res_std_P2),
                    (ENS, res_P1[res_P1["modele"] == ENS], res_P2[res_P2["modele"] == ENS])]:
    lignes.append({"modèle": nom,
                   "P1 exactitude %": f"{p1['exactitude'].mean():.2f} ± {p1['exactitude'].std():.2f}",
                   "P1 sensibilité %": round(p1["sensibilite"].mean(), 2),
                   "P2 exactitude %": round(p2["exactitude"].mean(), 2),
                   "P2 sensibilité %": round(p2["sensibilite"].mean(), 2)})
tab_ablation = pd.DataFrame(lignes)
print(tab_ablation.to_string(index=False))

# Tests appariés (t corrigé de Nadeau & Bengio), famille de 4 comparaisons corrigée par Holm
def _v(res, nom, cle):
    return res[res["modele"] == nom].sort_values(cle)["exactitude"].to_numpy()

a1, s1, e1 = _v(res_P1, IANN_A, "partition"), res_std_P1.sort_values("partition")["exactitude"].to_numpy(), _v(res_P1, ENS, "partition")
a2, s2, e2 = _v(res_P2, IANN_A, ["rep", "pli"]), res_std_P2.sort_values(["rep", "pli"])["exactitude"].to_numpy(), _v(res_P2, ENS, ["rep", "pli"])
comparaisons = [("IANN standardisé - IANN MinMax", "P1", s1, a1, RATIO_P1), ("IANN standardisé - IANN MinMax", "P2", s2, a2, RATIO_P2),
                ("Ensemble - IANN standardisé", "P1", e1, s1, RATIO_P1), ("Ensemble - IANN standardisé", "P2", e2, s2, RATIO_P2)]
tests_abl = []
for nom, prot, u, v_, ratio in comparaisons:
    gain, p = ttest_corrige(u, v_, ratio)
    tests_abl.append({"comparaison": nom, "protocole": prot, "gain_moyen_pts": round(gain, 2), "p_t_corrige": p})
tests_abl = pd.DataFrame(tests_abl)
tests_abl["p_Holm"] = multipletests(tests_abl["p_t_corrige"], method="holm")[1]
tests_abl["significatif_5%"] = tests_abl["p_Holm"] < 0.05
print()
print(tests_abl.assign(p_t_corrige=tests_abl["p_t_corrige"].map("{:.2g}".format), p_Holm=tests_abl["p_Holm"].map("{:.2g}".format)).to_string(index=False))
tab_ablation.to_csv(RES / "05_ablation_iann_standardise.csv", index=False)
tests_abl.to_csv(RES / "05_ablation_tests.csv", index=False)


# **Constat**
# - Avec la standardisation, l'IANN passe de 96,43 % à **96,78 %** (P1) et de 96,68 % à **97,42 %** (P2), et sa sensibilité de 93,81 % à 95,51 % (P2) : le prétraitement explique **une partie** (0,35 à 0,74 pt) de l'écart avec l'ensemble.
# - Il reste **1,08 pt (P1) et 0,77 pt (P2)** entre l'ensemble et l'IANN standardisé, mais ces écarts ne sont **pas significatifs** (p de Holm = 0,55), alors même que l'ensemble est ici réglé sur les 569 cas (écarts optimistes).
# - L'IANN n'apprend que sur **70 % des cas** (le test interne est mis de côté et la validation sert à l'arrêt précoce), alors que les autres modèles apprennent sur 100 % de la partition d'entraînement. Une part de l'écart tient donc au protocole de l'article lui-même.
# - Conclusion prudente : le gain de l'ensemble sur l'IANN est **cohérent mais non démontré statistiquement**. Il provient d'abord du prétraitement, de la régularisation et de la taille d'apprentissage, et très peu de l'architecture.
# - L'ablation ne corrige qu'un facteur. La comparaison suivante règle **tous** les hyperparamètres de l'IANN par la même procédure imbriquée que nos modèles.

# ### Comparaison équitable : l'IANN réglé par la même procédure imbriquée (comparaison principale de DSO3)
# 
# Les tests précédents opposent des modèles **réglés** (et réglés sur les 569 cas) à un IANN **non réglé**. Pour une comparaison équitable, l'IANN reçoit ici **le même traitement** que nos modèles, sur les mêmes 30 partitions 399/170 :
# - dans chaque partition, une grille de 24 configurations est évaluée par CV interne (5 plis × 2) sur les **399 cas d'entraînement seulement** : 10, 15 ou 20 neurones ; activation logistique ou tanh ; mise à l'échelle MinMax[−1, 1] ou standardisation ; découpage de l'article (279/60/60, avec test interne) ou sans test interne inutilisé (339/60) ;
# - la configuration retenue est réentraînée sur les 399 cas (avec son propre découpage interne pour l'arrêt précoce), puis testée une seule fois sur les 170 cas.
# 
# La grille couvre l'espace exploré par l'article (10 à 20 neurones) et les deux facteurs révélés par l'ablation : la mise à l'échelle et les données perdues par le test interne.
# 
# **Comparaison principale, fixée avant l'exécution** : ensemble imbriqué − IANN réglé imbriqué, t-test corrigé de Nadeau & Bengio, seuil de 5 %. Les autres comparaisons sont secondaires et corrigées par Holm. Le Wilcoxon est donné à titre indicatif : il ignore la dépendance entre partitions qui partagent des cas, et il est donc anti-conservateur.

# In[31]:


# Comparaison équitable : l'IANN est réglé par la même procédure imbriquée que ses concurrents
_base = {"hidden": [10, 15, 20], "activation": ["logistic", "tanh"], "echelle": ["minmax", "standard"]}
GRILLE_IANN = [{**_base, "test_interne": [0.15], "val_size": [0.15 / 0.85]},  # découpage de l'article (279/60/60)
               {**_base, "test_interne": [0.0], "val_size": [0.15]}]  # sans test interne inutilisé (339/60)
IANN_REGLE, ENS_IMB = "IANN réglé (imbriqué)", "Ensemble imbriqué"


def _iann_imbrique(i, tr, te):
    """Choisit la configuration de l'IANN par CV interne sur les 399 cas d'entraînement, puis teste sur les 170."""
    _silence()
    k_int, n_rep = (3, 1) if RAPIDE else (5, 2)
    cv_int = RepeatedStratifiedKFold(n_splits=k_int, n_repeats=n_rep, random_state=GRAINES["grilles"])
    gs = GridSearchCV(IANNClassifier(random_state=0), GRILLE_IANN, cv=cv_int).fit(X[tr], y[tr])
    m = gs.best_estimator_
    choix = {k: gs.best_params_[k] for k in ("hidden", "activation", "echelle", "test_interne")}
    return {"modele": IANN_REGLE, "partition": i, **metriques(y[te], m.predict(X[te]), m.predict_proba(X[te])[:, 1]), **choix}


t = time.time()
res_iann_imb = pd.DataFrame(Parallel(n_jobs=-1)(delayed(_iann_imbrique)(i, tr, te) for i, (tr, te) in enumerate(SPLITS_P1)))
print(f"IANN réglé de façon imbriquée sur {N_P1} partitions (24 configurations par partition) en {time.time() - t:.0f} s")
print("Configurations choisies (sur 30 partitions) :")
print(res_iann_imb[["hidden", "activation", "echelle", "test_interne"]].value_counts().head(6).to_string())

# Toutes les lignes ci-dessous sont évaluées sur les MÊMES 30 partitions 399/170
EQUITABLE = [IANN_A, IANN_REGLE, "T-MLP imbriqué", "SVM imbriqué", "Régression logistique imbriquée", ENS_IMB]
tous = pd.concat([res_P1[res_P1["modele"] == IANN_A], res_iann_imb, res_imb], ignore_index=True)
tab_equitable = (tous.groupby("modele")[["exactitude", "sensibilite", "specificite", "MCC", "AUC"]]
                 .agg(["mean", "std"]).reindex(EQUITABLE))
display(tab_equitable.round(3))


def _acc(nom, metrique="exactitude"):
    return tous[tous["modele"] == nom].sort_values("partition")[metrique].to_numpy()


# Comparaison PRINCIPALE, fixée avant l'exécution : ensemble imbriqué contre IANN réglé de la même façon
d = _acc(ENS_IMB) - _acc(IANN_REGLE)
gain, p_princ = ttest_corrige(_acc(ENS_IMB), _acc(IANN_REGLE), RATIO_P1)
ic_d = ic_corrige(d, RATIO_P1)
TEST_PRINCIPAL = {"comparaison": f"{ENS_IMB} - {IANN_REGLE}", "gain_moyen_pts": gain, "IC95": ic_d,
                  "p_t_corrige": p_princ, "p_wilcoxon": wilcoxon_p(_acc(ENS_IMB), _acc(IANN_REGLE)),
                  "gain_sensibilite_pts": float(np.mean(_acc(ENS_IMB, "sensibilite") - _acc(IANN_REGLE, "sensibilite"))),
                  "partitions_gagnees": int(np.sum(d > 0)), "egalites": int(np.sum(d == 0)), "perdues": int(np.sum(d < 0))}
print(f"\nComparaison principale : {ENS_IMB} - {IANN_REGLE} = {gain:+.2f} pt "
      f"(IC 95 % corrigé [{ic_d[0]:+.2f} ; {ic_d[1]:+.2f}]), p = {p_princ:.3g} (t corrigé), "
      f"p = {TEST_PRINCIPAL['p_wilcoxon']:.3g} (Wilcoxon) ; partitions gagnées / égales / perdues : "
      f"{TEST_PRINCIPAL['partitions_gagnees']} / {TEST_PRINCIPAL['egalites']} / {TEST_PRINCIPAL['perdues']}")

# Comparaisons secondaires (famille corrigée par Holm)
SECONDAIRES = [(IANN_REGLE, IANN_A), ("T-MLP imbriqué", IANN_REGLE), ("SVM imbriqué", IANN_REGLE),
               ("Régression logistique imbriquée", IANN_REGLE), (ENS_IMB, "SVM imbriqué")]
lignes = []
for a, b in SECONDAIRES:
    g_, p_ = ttest_corrige(_acc(a), _acc(b), RATIO_P1)
    lignes.append({"comparaison": f"{a} - {b}", "gain_moyen_pts": g_, "p_t_corrige": p_, "p_wilcoxon": wilcoxon_p(_acc(a), _acc(b))})
tests_equit = pd.DataFrame(lignes)
tests_equit["p_Holm"] = multipletests(tests_equit["p_t_corrige"], method="holm")[1]
tests_equit = pd.concat([pd.DataFrame([{**{k: TEST_PRINCIPAL[k] for k in ("comparaison", "gain_moyen_pts", "p_t_corrige", "p_wilcoxon")},
                                        "p_Holm": np.nan, "statut": "principale"}]),
                         tests_equit.assign(statut="secondaire")], ignore_index=True)
tests_equit.to_csv(RES / "05_comparaison_equitable.csv", index=False)
res_iann_imb.to_csv(RES / "05_iann_regle_imbrique.csv", index=False)
print(tests_equit.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.6))
for k, (a, b) in enumerate([(ENS_IMB, IANN_REGLE), (IANN_REGLE, IANN_A)]):
    dd = _acc(a) - _acc(b)
    lo, hi = ic_corrige(dd, RATIO_P1)
    ax.scatter(dd + np.random.default_rng(k).uniform(-0.08, 0.08, len(dd)), np.full(len(dd), k) + np.random.default_rng(k + 9).uniform(-0.15, 0.15, len(dd)),
               s=18, alpha=0.6, color=["#C44E52", "#4C72B0"][k])
    ax.errorbar(dd.mean(), k, xerr=[[dd.mean() - lo], [hi - dd.mean()]], fmt="D", color="k", capsize=5, ms=7)
ax.axvline(0, color="grey", lw=1, ls="--")
ax.set_yticks([0, 1], [f"{ENS_IMB}\n- {IANN_REGLE}", f"{IANN_REGLE}\n- IANN (article)"])
ax.set(xlabel="Écart d'exactitude par partition (points) ; losange : moyenne et IC 95 % corrigé",
       title="Comparaison équitable sur les 30 partitions 399/170")
montrer(fig, "05_comparaison_equitable")


# **Constat**
# - Réglé par la même procédure, l'IANN passe de 96,43 % à **96,94 ± 1,27 %** (sensibilité 94,76 %). Les configurations retenues utilisent presque toujours la **standardisation** (27 partitions sur 30) et le plus souvent **aucun test interne** (22 sur 30), ce qui confirme l'ablation.
# - Sur les mêmes 30 partitions, toutes les méthodes réglées en imbriqué se tiennent en 0,6 pt : ensemble 97,51 %, régression logistique 97,41 %, T-MLP 97,25 %, SVM 97,04 %, IANN réglé 96,94 %.
# - **Comparaison principale** : ensemble − IANN réglé = **+0,57 pt** (IC95 corrigé −1,01 à +2,15 ; p = 0,47). L'ensemble gagne 15 partitions, en perd 4, et 11 sont à égalité. Le Wilcoxon (p = 0,007) va dans le même sens, mais il est anti-conservateur ici.
# - Aucune comparaison secondaire n'est significative après Holm (p de Holm = 1).
# - **Décomposition de l'écart** : sur les partitions de l'article, l'écart apparent de 1,43 pt (ensemble réglé sur les 569 cas contre IANN non réglé) se répartit en 0,35 pt de biais d'optimisation, 0,51 pt d'absence de réglage de l'IANN (mise à l'échelle, données d'apprentissage) et 0,57 pt d'écart résiduel, non significatif.
# - **Conclusion pour DSO3** : dans des conditions vraiment équitables, notre ensemble est **au moins aussi bon** que l'IANN et légèrement meilleur en moyenne, mais sa **supériorité n'est pas démontrée**. L'essentiel du gain apparent venait du biais d'optimisation et de l'absence de réglage de l'IANN, et non de l'architecture de l'ensemble.

# ## 5.5 Analyse des erreurs et du comportement des modèles
# 
# ### Matrices de confusion moyennes et courbes ROC
# 
# Les prédictions hors pli de P2 sont utilisées : chaque cas est prédit une fois par répétition, par un modèle qui ne l'a pas vu.

# In[32]:


TROIS = [IANN_A, "T-MLP (Taguchi)", ENS]
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.ravel()
for ax, nom in zip(axes[:3], TROIS):
    cm = sum(confusion_matrix(y, OOF_PRED[(nom, r)], labels=[0, 1]) for r in range(N_P2)) / N_P2
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["B prédit", "M prédit"], yticklabels=["B réel", "M réel"])
    ax.set_title(f"{nom}\n{100 * np.trace(cm) / N:.2f} % (moyenne de {N_P2} répétitions)", fontsize=10)
for nom in TROIS + ["SVM RBF (réglé)", "Régression logistique (réglée)"]:
    fpr, tpr, _ = roc_curve(y, OOF_SCORE[(nom, 0)])
    axes[3].plot(fpr, tpr, label=f"{nom} (AUC = {roc_auc_score(y, OOF_SCORE[(nom, 0)]):.4f})")
axes[3].plot([0, 1], [0, 1], "k:", lw=1)
axes[3].set(xlim=(-0.01, 0.3), ylim=(0.7, 1.01), xlabel="1 - spécificité", ylabel="Sensibilité",
            title="ROC hors pli (répétition 1, zoom)")
axes[3].legend(fontsize=7, loc="lower right")
fig.tight_layout()
montrer(fig, "05_confusion_roc")


# **Constat**
# - Par pli de 57 cas, l'ensemble commet en moyenne **0,75 faux négatif et 0,28 faux positif**, contre 1,31 et 0,58 pour l'IANN.
# - L'AUC de l'ensemble (0,996) dépasse celle de l'IANN (0,992) : le modèle proposé fait moins d'erreurs des deux types.

# ### Courbes d'apprentissage
# 
# Elles indiquent si **davantage de données** améliorerait chaque modèle, ou si celui-ci a atteint sa limite.

# In[33]:


cv_courbes = StratifiedShuffleSplit(3 if RAPIDE else 10, test_size=0.3, random_state=GRAINES["courbes"])
tailles = np.linspace(0.15, 1.0, 4 if RAPIDE else 8)
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True)
courbes = {}
for ax, nom in zip(axes, TROIS):
    n_tr, s_tr, s_te = learning_curve(NOS_MODELES[nom], X, y, train_sizes=tailles, cv=cv_courbes, n_jobs=-1)
    courbes[nom] = (n_tr, 100 * s_te.mean(1))
    for s, lab, c in ((s_tr, "entraînement", "tab:blue"), (s_te, "test (30 %)", "tab:red")):
        ax.plot(n_tr, 100 * s.mean(1), marker="o", color=c, label=lab)
        ax.fill_between(n_tr, 100 * (s.mean(1) - s.std(1)), 100 * (s.mean(1) + s.std(1)), color=c, alpha=0.15)
    ax.set(title=nom, xlabel="Cas d'entraînement", ylim=(88, 100.5))
    ax.legend(loc="lower right")
axes[0].set_ylabel("Exactitude (%)")
fig.tight_layout()
montrer(fig, "05_courbes_apprentissage")
print(pd.DataFrame({nom: pd.Series(v[1], index=v[0]) for nom, v in courbes.items()}).round(2))


# **Constat**
# - Avec 59 cas d'entraînement, l'ensemble obtient 96,37 % (IANN : 93,04 %). Avec 398 cas, 97,84 % (IANN : 96,14 %).
# - Les creux de l'IANN à 108 et 204 cas viennent chacun d'un réseau sur 10 qui n'a pas appris (62,6 et 63,7 %, soit la classe majoritaire). Sans lui, l'IANN obtient 94,7 et 95,3 %, contre 96,8 et 97,4 % pour l'ensemble.
# - L'écart persiste quand les données augmentent : l'avantage vient de la **régularisation**, pas seulement du volume de données.

# ### Cas mal classés de façon systématique
# 
# Un cas est « systématiquement mal classé » s'il est mal prédit dans au moins 80 % des répétitions de P2.

# In[34]:


taux_err = {nom: np.mean([OOF_PRED[(nom, r)] != y for r in range(N_P2)], axis=0) for nom in TROIS}
sys_idx = np.where(taux_err[ENS] >= 0.8)[0]
proba_ens = np.mean([OOF_SCORE[(ENS, r)] for r in range(N_P2)], axis=0)
zs = pd.DataFrame(Xs_std, columns=FEATURES)
cas = pd.DataFrame({"indice": sys_idx, "id": df["id"].to_numpy()[sys_idx], "diagnostic": df["diagnostic"].to_numpy()[sys_idx],
                    "P(malin) moyenne": proba_ens[sys_idx].round(3),
                    **{f"err. {nom}": taux_err[nom][sys_idx] for nom in TROIS}})
cas = pd.concat([cas, zs.loc[sys_idx, ["radius_worst", "concave_points_worst", "texture_worst", "area_se"]]
                 .reset_index(drop=True).round(2).add_prefix("z ")], axis=1)
print(f"{len(sys_idx)} cas mal classés par l'ensemble dans >= 80 % des répétitions :")
display(cas)
print("Cas que l'ensemble corrige par rapport à l'IANN (erreur IANN >= 50 %, ensemble < 20 %) :",
      int(np.sum((taux_err[IANN_A] >= 0.5) & (taux_err[ENS] < 0.2))),
      "| cas inverses :", int(np.sum((taux_err[ENS] >= 0.5) & (taux_err[IANN_A] < 0.2))))

fig, ax = plt.subplots(figsize=(8, 5.6))
for cl, nom_cl in ((0, "B"), (1, "M")):
    ax.scatter(Z[y == cl, 0], Z[y == cl, 1], s=12, alpha=0.5, color=PAL[nom_cl], label=nom_cl)
ax.scatter(Z[sys_idx, 0], Z[sys_idx, 1], s=140, facecolors="none", edgecolors="k", lw=1.5,
           label="erreurs systématiques de l'ensemble")
# Étiquettes réparties au-dessus et au-dessous du nuage (dans l'ordre de CP1) pour qu'elles ne se recouvrent pas
ordre_cp1 = sys_idx[np.argsort(Z[sys_idx, 0])]
for lot, haut in ((ordre_cp1[::2], 7.5), (ordre_cp1[1::2], -7.0)):
    for i, xe in zip(lot, np.linspace(-4.0, 4.0, len(lot))):
        ax.annotate(str(i), (Z[i, 0], Z[i, 1]), xytext=(xe, haut), ha="center", va="center", fontsize=10, weight="bold",
                    color=PAL["M" if y[i] else "B"], bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="0.35", lw=0.8, shrinkB=6))
ax.set(xlabel="CP1", ylabel="CP2", title="Erreurs systématiques dans le plan de l'ACP (indice du cas)")
ax.legend()
montrer(fig, "05_erreurs_systematiques")


# **Constat**
# - **8 cas** sont mal classés par l'ensemble dans au moins 80 % des répétitions (6 malins, 2 bénins).
# - Les cas 40, 73 et 135 sont des cancers classés bénins avec une probabilité de malignité inférieure à 0,1 : ils fixent un **plafond** que le modèle ne peut pas dépasser.

# ### Choix du seuil de décision : arbitrage entre faux négatifs et faux positifs
# 
# En dépistage, un faux négatif (cancer manqué) coûte beaucoup plus cher qu'un faux positif. Abaisser le seuil de P(malin) améliore la sensibilité au prix de la spécificité. Nous procédons en deux temps :
# 1. une analyse **descriptive** sur les prédictions hors pli de P2 (ci-dessous). Elle montre l'arbitrage, mais elle ne permet **pas de choisir** un seuil : choisir et juger un seuil sur les mêmes prédictions serait optimiste ;
# 2. une évaluation **imbriquée** : le seuil est choisi sur les seules données d'entraînement de chaque partition P1, puis appliqué une fois au test.

# In[35]:


# Analyse DESCRIPTIVE (prédictions hors pli P2 d'un modèle réglé sur les 569 cas : optimiste).
# Aucun seuil n'est choisi ici : voir l'évaluation imbriquée plus bas.
seuils = []
for s in (0.5, 0.4, 0.3, 0.2, 0.1):
    m_ = [metriques(y, (OOF_SCORE[(ENS, r)] >= s).astype(int)) for r in range(N_P2)]
    seuils.append({"seuil": s, **{k: np.mean([d[k] for d in m_]) for k in ("exactitude", "sensibilite", "specificite", "FN", "FP")}})
seuils = pd.DataFrame(seuils)
seuils.to_csv(RES / "05_seuils.csv", index=False)
display(seuils.round(2))


# **Constat (descriptif)**
# - Seuil 0,5 : exactitude 98,19 %, sensibilité 96,46 %, 7,5 faux négatifs et 2,8 faux positifs.
# - Seuil 0,4 : exactitude 98,33 %, sensibilité 97,83 %, 4,6 faux négatifs et 4,9 faux positifs.
# - Plus le seuil baisse, plus on détecte de cancers mais plus on crée de faux positifs (32 à un seuil de 0,1, avec une exactitude de 93,76 %).
# - Ces chiffres décrivent l'arbitrage, mais ils ne justifient pas le choix de 0,4 : ce seuil serait choisi et jugé sur les **mêmes** prédictions. L'évaluation imbriquée ci-dessous tranche.

# #### Seuil choisi sans regarder le test (évaluation imbriquée)
# 
# Pour chaque partition P1 :
# 1. l'ensemble, avec les hyperparamètres de la sélection imbriquée (§ 5.3), produit des probabilités hors pli **internes** aux 399 cas d'entraînement (CV 5 plis) ;
# 2. le seuil qui maximise l'**indice de Youden** (1950), J = sensibilité + spécificité − 1, est choisi sur ces seules probabilités, dans la grille 0,20 à 0,60 ; en cas d'égalité, on garde le seuil le plus proche de 0,5 ;
# 3. ce seuil est appliqué **une seule fois** aux 170 cas de test, et comparé au seuil 0,5 fixé a priori.

# In[36]:


# Seuil choisi SANS regarder le test : pour chaque partition P1, l'ensemble (hyperparamètres de la sélection imbriquée)
# produit des probabilités hors pli INTERNES aux 399 cas d'entraînement ; le seuil maximise l'indice de Youden
# (sensibilité + spécificité - 1) sur ces seules probabilités, puis il est appliqué une fois aux 170 cas de test.
GRILLE_SEUILS = np.round(np.arange(0.20, 0.601, 0.05), 2)


def _proba_interne(i, tr):
    _silence()
    hp = HP_IMB[i]
    cv_int = StratifiedKFold(3 if RAPIDE else 5, shuffle=True, random_state=GRAINES["grilles"])
    return cross_val_predict(ensemble(hp["choix"], hp["C"], hp["gamma"], hp["C_lr"]), X[tr], y[tr], cv=cv_int,
                             method="predict_proba")[:, 1]


def seuil_youden(p, y_vrai):
    j = np.array([np.mean(p[y_vrai == 1] >= s) + np.mean(p[y_vrai == 0] < s) - 1 for s in GRILLE_SEUILS])
    candidats = GRILLE_SEUILS[np.isclose(j, j.max())]
    return float(candidats[np.argmin(np.abs(candidats - 0.5))])  # en cas d'égalité : le plus proche de 0,5


t = time.time()
P_INT_IMB = Parallel(n_jobs=-1)(delayed(_proba_interne)(i, tr) for i, (tr, te) in enumerate(SPLITS_P1))
lignes = []
for i, (tr, te) in enumerate(SPLITS_P1):
    s_i = seuil_youden(P_INT_IMB[i], y[tr])
    for regle, s in (("0,5 (fixé a priori)", 0.5), ("Youden (choisi en interne)", s_i)):
        lignes.append({"regle": regle, "partition": i, "seuil": s, **metriques(y[te], (P_TEST_IMB[i] >= s).astype(int))})
res_seuil = pd.DataFrame(lignes)
res_seuil.to_csv(RES / "05_seuil_imbrique.csv", index=False)
print(f"Probabilités internes de {N_P1} partitions en {time.time() - t:.0f} s")
print("Seuils choisis (nombre de partitions) :",
      res_seuil[res_seuil["regle"].str.startswith("Youden")]["seuil"].value_counts().sort_index().to_dict())
display(res_seuil.groupby("regle")[["seuil", "exactitude", "sensibilite", "specificite", "FN", "FP"]].agg(["mean", "std"]).round(3))
_a = res_seuil[res_seuil["regle"].str.startswith("Youden")].sort_values("partition")
_b = res_seuil[res_seuil["regle"].str.startswith("0,5")].sort_values("partition")
for k in ("exactitude", "sensibilite", "specificite"):
    g_, p_ = ttest_corrige(_a[k], _b[k], RATIO_P1)
    print(f"Youden - 0,5 : {k} {g_:+.2f} pt (p = {p_:.2g}, t corrigé)")


# **Constat**
# - Les seuils choisis en interne varient de 0,35 à 0,60 (0,35 : 7 partitions ; 0,40 : 8 ; 0,45 : 9 ; 0,50 : 5 ; 0,60 : 1) : il n'existe pas de seuil optimal stable.
# - Exactitude : **97,53 %** avec le seuil de Youden contre 97,51 % au seuil 0,5 (p = 0,96). Sensibilité : 95,87 % contre 94,87 % (+1,01 pt ; p = 0,26). Spécificité : 98,50 % contre 99,07 % (−0,56 pt ; p = 0,23). Faux négatifs : 2,6 contre 3,2 par partition de 170 cas.
# - **Conclusion** : un seuil choisi honnêtement déplace un peu l'arbitrage vers la sensibilité, sans gain significatif. Nous **conservons le seuil 0,5**. Un seuil adapté au coût clinique reste une décision métier, à valider sur des données externes.

# ### Classification avec rejet (option d'abstention)
# 
# En diagnostic, un modèle peut **s'abstenir** quand il est trop incertain et renvoyer le cas à un médecin (Chow, 1970). On rejette un cas si la confiance du modèle, max(p, 1 − p), est inférieure à un seuil **tau**. Nous montrons d'abord la courbe **descriptive** sur les prédictions hors pli de P2, pour des seuils tau fixés à l'avance, puis une évaluation **imbriquée** où tau est fixé sur les seules données d'entraînement de chaque partition. L'exactitude porte alors sur les **cas traités seulement** : elle n'est **pas comparable** au 98,8 % de l'article, qui porte sur 100 % des cas, et doit toujours être lue avec la **couverture**.

# In[37]:


# Analyse DESCRIPTIVE du rejet (prédictions hors pli P2 d'un modèle réglé sur les 569 cas : optimiste).
# Le modèle s'abstient quand sa confiance max(p, 1-p) est inférieure à tau ; les tau sont fixés a priori.
TAUS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
lignes = []
for tau in TAUS:
    par_rep = []
    for r in range(N_P2):
        p = OOF_SCORE[(ENS, r)]
        pred = (p >= 0.5).astype(int)
        traite = np.maximum(p, 1 - p) >= tau
        erreur = pred != y
        tp, fn = np.sum((pred == 1) & (y == 1) & traite), np.sum((pred == 0) & (y == 1) & traite)
        par_rep.append({"couverture": 100 * traite.mean(),
                        "exactitude": 100 * (pred[traite] == y[traite]).mean(),
                        "sensibilite": 100 * tp / (tp + fn), "FN": fn,
                        "rejetes": int((~traite).sum()),
                        "erreurs_ecartees_%": 100 * (erreur & ~traite).sum() / erreur.sum(),
                        "corrects_rejetes": int((~traite & ~erreur).sum())})
    m = pd.DataFrame(par_rep)
    lignes.append({"tau": tau, "couverture %": m["couverture"].mean(),
                   "exactitude traités %": m["exactitude"].mean(), "± std": m["exactitude"].std(),
                   "sensibilité traités %": m["sensibilite"].mean(), "FN moy.": m["FN"].mean(),
                   "cas rejetés": m["rejetes"].mean(), "dont corrects": m["corrects_rejetes"].mean(),
                   "erreurs écartées %": m["erreurs_ecartees_%"].mean()})
tab_rejet = pd.DataFrame(lignes)
print(tab_rejet.round(2).to_string(index=False))
tab_rejet.to_csv(RES / "05_rejet.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tab_rejet["couverture %"], tab_rejet["exactitude traités %"], "o-", color="#C44E52")
for _, l in tab_rejet.iterrows():
    ax.annotate(f"tau={l['tau']:.2f}", (l["couverture %"], l["exactitude traités %"]), textcoords="offset points",
                xytext=(5, 6), fontsize=8)
ax.axhline(98.8, color="grey", ls="--", lw=1)
ax.text(tab_rejet["couverture %"].min(), 98.85, "98,8 % annoncé par l'article (100 % des cas)", fontsize=8, color="grey")
ax.set(xlabel="Part des cas traités par le modèle (%)", ylabel="Exactitude sur les cas traités (%)",
       title="Compromis exactitude / couverture (descriptif : ensemble, CV 10 x 10)")
montrer(fig, "05_rejet")


# **Constat (descriptif)**
# - Sans rejet (tau = 0,50), l'exactitude est de 98,19 %. Avec tau = 0,70, le modèle traite **96,82 %** des cas avec **99,24 %** d'exactitude et 97,92 % de sensibilité : environ 18 cas sur 569 sont renvoyés au médecin, dont 6 erreurs évitées (58,5 % des erreurs) et 12 cas qui étaient corrects.
# - Plus tau est élevé, plus l'exactitude monte et plus la couverture baisse : 99,77 % sur 83,73 % des cas à tau = 0,95 (environ 93 cas renvoyés, dont 83 corrects).
# - Le **coût** de l'abstention est le nombre de cas corrects renvoyés au médecin. L'option de rejet est donc un choix métier (BO2), pas un gain gratuit.
# - Ces chiffres sont **optimistes** (modèle réglé sur les 569 cas) et ne sont **pas comparables** au 98,8 % de l'article, calculé sur 100 % des cas. L'évaluation imbriquée ci-dessous donne les chiffres à retenir.

# #### Rejet évalué sans fuite (évaluation imbriquée)
# 
# Les couvertures cibles (100, 98, 95 et 90 %) sont **déclarées à l'avance**. Pour chaque partition P1, tau est le quantile de la confiance max(p, 1 − p) calculé sur les probabilités **internes** aux 399 cas d'entraînement (les mêmes que pour le seuil de Youden). Il est ensuite appliqué tel quel aux 170 cas de test : la couverture obtenue sur le test peut donc s'écarter un peu de la cible.

# In[38]:


# Rejet évalué sans fuite : tau est fixé pour atteindre une couverture CIBLE (déclarée à l'avance) sur les
# probabilités internes de la partition d'entraînement, puis appliqué tel quel aux 170 cas de test.
COUVERTURES_CIBLES = [1.00, 0.98, 0.95, 0.90]
lignes = []
for i, (tr, te) in enumerate(SPLITS_P1):
    conf_int = np.maximum(P_INT_IMB[i], 1 - P_INT_IMB[i])
    p = P_TEST_IMB[i]
    conf, pred, yt = np.maximum(p, 1 - p), (p >= 0.5).astype(int), y[te]
    for c in COUVERTURES_CIBLES:
        tau = 0.5 if c == 1 else float(np.quantile(conf_int, 1 - c))
        traite = conf >= tau
        lignes.append({"couverture_cible %": 100 * c, "partition": i, "tau": tau, "couverture %": 100 * traite.mean(),
                       "exactitude traités %": 100 * np.mean(pred[traite] == yt[traite]),
                       "sensibilité traités %": 100 * np.mean(pred[traite & (yt == 1)] == 1),
                       "FN": int(np.sum(traite & (pred == 0) & (yt == 1))), "rejetés": int((~traite).sum()),
                       "erreurs écartées": int(np.sum(~traite & (pred != yt))), "erreurs": int(np.sum(pred != yt))})
res_rejet_imb = pd.DataFrame(lignes)
res_rejet_imb.to_csv(RES / "05_rejet_imbrique.csv", index=False)
tab_rejet_imb = res_rejet_imb.groupby("couverture_cible %").agg(
    tau=("tau", "mean"), couverture=("couverture %", "mean"), exactitude=("exactitude traités %", "mean"),
    exactitude_std=("exactitude traités %", "std"), sensibilite=("sensibilité traités %", "mean"), FN=("FN", "mean"),
    rejetes=("rejetés", "mean"), erreurs_ecartees=("erreurs écartées", "sum"), erreurs=("erreurs", "sum"),
    partitions_98_8=("exactitude traités %", lambda v: int(np.sum(v >= 98.8)))).sort_index(ascending=False)
tab_rejet_imb["erreurs écartées %"] = 100 * tab_rejet_imb.pop("erreurs_ecartees") / tab_rejet_imb.pop("erreurs")
print(tab_rejet_imb.round(2).to_string())

fig, ax = plt.subplots(figsize=(8, 4.4))
ax.errorbar(tab_rejet_imb["couverture"], tab_rejet_imb["exactitude"], yerr=tab_rejet_imb["exactitude_std"], fmt="o-",
            color="#C44E52", capsize=4, lw=1.5)
for cible, l in tab_rejet_imb.iterrows():
    au_dessus = l["exactitude"] > 98.8
    ax.annotate(f"{l['exactitude']:.2f} %\n(cible {cible:.0f} %)".replace(".", ","), (l["couverture"], l["exactitude"]),
                textcoords="offset points", xytext=(-7, 7) if au_dessus else (7, -26), ha="right" if au_dessus else "left", fontsize=10)
ax.axhline(98.8, color="grey", ls="--", lw=1)
ax.text(100.8, 98.85, "article : 98,8 %\nsur 100 % des cas", fontsize=10, color="0.35")
ax.set(xlim=(101, 88.5), xlabel="Part des cas traités par le modèle (%)", ylabel="Exactitude sur les cas traités (%)",
       title=f"Rejet : ensemble imbriqué, {len(SPLITS_P1)} partitions 399/170 (moyenne ± écart-type)")
montrer(fig, "05_rejet_imbrique")


# **Constat**
# 
# | Couverture cible | Couverture obtenue | Exactitude des cas traités | Erreurs écartées |
# |---|---|---|---|
# | 100 % | 100 % | 97,51 % | 0 % |
# | 98 % | 97,61 % | 98,43 % | 38,6 % |
# | 95 % | 94,65 % | **98,96 %** | 60,6 % |
# | 90 % | 90,33 % | 99,24 % | 72,4 % |
# 
# - À une couverture cible de 95 % (tau ≈ 0,73), le modèle traite 94,6 % des cas avec **98,96 %** d'exactitude (sensibilité 97,19 %, 1,6 faux négatif par partition) et renvoie environ 9 cas sur 170 au médecin. 15 partitions sur 30 dépassent alors 98,8 %, contre 5 sans rejet.
# - L'analyse descriptive est **optimiste** : elle donne 99,24 % sur 96,8 % des cas, alors que l'estimation sans fuite est de 98,43 % sur 97,6 % des cas.
# - Ces exactitudes portent sur **une partie des cas** : elles ne sont pas comparables au 98,8 % de l'article (100 % des cas). Elles mesurent ce que l'on gagne en acceptant de renvoyer une part déclarée des cas à un spécialiste.

# **Interprétation**
# - **Courbes d'apprentissage** : avec 59 cas d'entraînement, l'ensemble obtient déjà 96,37 % (IANN 93,04 %) ; avec 398 cas, 97,84 % contre 96,14 %. L'écart persiste : l'avantage vient de la **régularisation**, pas seulement du volume de données.
# - **Erreurs systématiques** : 8 cas (indices 40, 73, 135, 215, 255, 297 malins ; 526, 541 bénins). Les cas 40, 73, 135 et 297 sont des cancers classés bénins avec confiance (P(malin) < 0,1), ratés aussi par l'IANN : ils fixent le **plafond** de tout modèle. Le § 5.6.6 montre qu'ils échappent aussi à l'option de rejet, et pourquoi. L'ensemble corrige 6 erreurs de l'IANN sans en ajouter.
# - **Seuil** : choisi sans regarder le test (indice de Youden sur des probabilités internes), il n'apporte pas de gain significatif (97,53 % contre 97,51 % ; sensibilité +1,0 pt, p = 0,26). Nous conservons 0,5.
# - **Rejet** : en renvoyant au médecin une part déclarée des cas (cible 5 %), avec un seuil fixé sans regarder le test, l'exactitude des cas traités atteint 98,96 %.
# - **Explicabilité** : la section suivante (§ 5.6) explique ces décisions, vérifie la qualité des explications et les relie à l'option de rejet et aux erreurs systématiques.

# ## 5.6 Explicabilité (XAI) : expliquer, vérifier, exploiter
# 
# Un outil d'aide au diagnostic doit pouvoir **justifier** chaque décision et signaler quand il faut s'en méfier (BO4). Une démonstration SHAP sur une partition ne suffit pas : une explication peut être instable, infidèle au modèle ou rassurante à tort. L'explicabilité est donc traitée ici comme un **objectif évalué** (DSO6), avec des critères fixés avant les calculs (§ 1.5).
# 
# 1. **Sur quoi le modèle s'appuie-t-il ?** Mesures de référence (permutation, SHAP : § 5.6.1), puis valeurs de Shapley des **groupes cliniques** de variables corrélées (§ 5.6.2).
# 2. **Les explications sont-elles fiables ?** Stabilité sur les 30 partitions, contrôle par randomisation et fidélité par test de suppression (§ 5.6.3).
# 3. **Que coûterait un modèle lisible par construction ?** Prix de l'explicabilité (§ 5.6.4).
# 4. **Les explications sont-elles plausibles ?** Sens des effets comparé aux connaissances en cytopathologie (§ 5.6.5).
# 5. **À quoi servent-elles ?** Conflit d'indices, contrefactuels et cas similaires, reliés à l'option de rejet et aux erreurs systématiques (§ 5.6.6) ; ces éléments sont livrés avec chaque diagnostic (§ 6.3).
# 
# Les § 5.6.2 à 5.6.6 portent sur l'**ensemble imbriqué** de chaque partition (hyperparamètres choisis sur ses seuls 399 cas d'entraînement, § 5.3) et n'expliquent que ses 170 cas de **test** : aucune explication évaluée ne porte sur un cas vu à l'apprentissage.

# ### 5.6.1 Mesures de référence : permutation et SHAP
# 
# #### Importance par permutation individuelle
# 
# L'importance est mesurée par la dégradation de la log-vraisemblance quand une variable est permutée sur les cas de test de P1. La permutation est répétée 10 fois sur 5 partitions.
# 
# > **Mise en garde : variables corrélées.** Les 30 variables WDBC sont très redondantes (15 paires |r| > 0,95, § 2.4). Quand une variable est permutée seule, le modèle peut s'appuyer sur une variable jumelle restée intacte : l'importance individuelle **sous-estime** alors les variables redondantes. De plus, la permutation crée des combinaisons de valeurs irréalistes (Strobl *et al.*, 2008 ; Hooker, Mentch & Zhou, 2021). Nous complétons donc cette mesure par une permutation **groupée** et par les valeurs **SHAP**.

# In[39]:


def _importance(tr, te, rep):
    _silence()
    m = clone(NOS_MODELES[ENS]).fit(X[tr], y[tr])
    return permutation_importance(m, X[te], y[te], scoring="neg_log_loss", n_repeats=rep, random_state=0).importances_mean


n_imp, r_imp = (2, 3) if RAPIDE else (5, 10)
imp = np.mean(Parallel(n_jobs=-1)(delayed(_importance)(tr, te, r_imp) for tr, te in SPLITS_P1[:n_imp]), axis=0)
imp = pd.Series(imp, index=FEATURES).sort_values(ascending=False)
imp.to_csv(RES / "05_importance_permutation.csv")
fig, ax = plt.subplots(figsize=(8, 5))
imp.head(15).iloc[::-1].plot.barh(ax=ax, color="tab:purple")
ax.set(xlabel="Hausse de la log-perte quand la variable est permutée", title="Ensemble : 15 variables les plus importantes")
montrer(fig, "05_importance")
print("Rang de ces variables selon l'AUC univariée (§ 2) :",
      {f: int(univ.index[univ["variable"] == f][0]) + 1 for f in imp.head(5).index})


# #### Importance par groupes de variables corrélées
# 
# Les variables sont regroupées par classification hiérarchique (liaison moyenne) sur la distance 1 − |ρ de Spearman|, coupée à 0,3 : deux sous-groupes ne sont fusionnés que si leur corrélation absolue moyenne atteint 0,7. Chaque groupe est ensuite permuté **en bloc** (mêmes lignes pour toutes ses colonnes), ce qui empêche le modèle de compenser avec une variable jumelle. Le protocole est le même que ci-dessus : 5 partitions P1, 10 répétitions, hausse de la log-perte.

# In[40]:


# 1) Groupes de variables corrélées : classification hiérarchique (liaison moyenne) sur la distance 1 - |rho de Spearman|
rho = stats.spearmanr(X).statistic
dist = 1 - np.abs(rho)
np.fill_diagonal(dist, 0)
liens = hierarchy.linkage(squareform(dist, checks=False), method="average")
etiquettes = hierarchy.fcluster(liens, t=0.3, criterion="distance")  # |rho| moyen >= 0,7 à l'intérieur d'un groupe
GROUPES = {}
for g in np.unique(etiquettes):
    membres = sorted((FEATURES[j] for j in np.where(etiquettes == g)[0]), key=lambda f: -imp[f])
    GROUPES[membres[0] + (f" (+{len(membres) - 1})" if len(membres) > 1 else "")] = membres
print(f"{len(GROUPES)} groupes pour {len(FEATURES)} variables ; groupes de plus d'une variable :")
for nom, membres in GROUPES.items():
    if len(membres) > 1:
        print(f"  {nom} : {', '.join(membres)}")

fig, ax = plt.subplots(figsize=(8, 7))
hierarchy.dendrogram(liens, labels=FEATURES, orientation="left", color_threshold=0.3, ax=ax, leaf_font_size=8)
ax.axvline(0.3, color="grey", ls="--", lw=1)
ax.set(xlabel="Distance 1 - |rho de Spearman| (liaison moyenne)", title="Groupes de variables corrélées (coupe à 0,3)")
montrer(fig, "05_groupes_correles")


# 2) Importance par permutation GROUPÉE : toutes les colonnes d'un groupe sont permutées ensemble (mêmes lignes),
#    ce qui empêche le modèle de compenser avec une variable jumelle restée intacte.
def _importance_groupee(tr, te, rep, graine):
    _silence()
    m = clone(NOS_MODELES[ENS]).fit(X[tr], y[tr])
    rng = np.random.default_rng(graine)
    base = log_loss(y[te], m.predict_proba(X[te])[:, 1])
    sortie = {}
    for nom, membres in GROUPES.items():
        j = [FEATURES.index(f) for f in membres]
        hausses = []
        for _ in range(rep):
            Xp = X[te].copy()
            Xp[:, j] = Xp[rng.permutation(len(te))][:, j]
            hausses.append(log_loss(y[te], m.predict_proba(Xp)[:, 1]) - base)
        sortie[nom] = np.mean(hausses)
    return sortie


imp_groupe = pd.DataFrame(Parallel(n_jobs=-1)(delayed(_importance_groupee)(tr, te, r_imp, k)
                                              for k, (tr, te) in enumerate(SPLITS_P1[:n_imp]))).mean()
tab_groupes = pd.DataFrame({"variables": [len(GROUPES[g]) for g in imp_groupe.index],
                            "permutation groupée": imp_groupe,
                            "somme des individuelles": [imp[GROUPES[g]].sum() for g in imp_groupe.index],
                            "max individuelle": [imp[GROUPES[g]].max() for g in imp_groupe.index]})
tab_groupes = tab_groupes.sort_values("permutation groupée", ascending=False)
tab_groupes.to_csv(RES / "05_importance_groupee.csv")
print(tab_groupes.head(8).round(4).to_string())


# **Constat**
# - Les 30 variables forment **11 groupes**, dont 7 de plus d'une variable. Les deux principaux sont la **concavité/compacité** (9 variables) et la **taille** (rayon, périmètre, aire : 6 variables).
# - Permuté en bloc, le groupe **taille** fait monter la log-perte de **0,287**, alors que ses 6 variables permutées une à une totalisent 0,031 (0,010 au plus pour une seule). Pour la **concavité** : 0,140 contre 0,064.
# - L'importance individuelle **dilue** donc fortement les variables redondantes. Le classement précédent (texture_worst, smoothness_worst…) ne signifie pas que la taille est peu utile, mais seulement que chaque mesure de taille peut être remplacée par une autre.
# - Classement par groupe : taille, concavité, erreur-type de la taille (area_se), texture, puis lissage.

# #### Valeurs de Shapley (SHAP)
# 
# Les valeurs SHAP (Lundberg & Lee, 2017) répartissent, pour chaque cas, l'écart entre P(malin) et sa valeur de référence entre les 30 variables, avec une propriété d'**additivité** : la somme des contributions redonne la prédiction. Nous utilisons l'explainer par permutation, agnostique au modèle, sur la probabilité de l'ensemble :
# - le modèle est appris sur une partition P1 et expliqué sur ses 170 cas de test. La partition est fixée par une règle (celle qui contient le plus d'erreurs systématiques du § 5.5), afin de pouvoir expliquer l'une de ces erreurs ;
# - la distribution de référence est un échantillon de 100 cas d'entraînement ;
# - les contributions des variables d'un même groupe corrélé sont aussi **additionnées par groupe**.
# 
# > **Limite.** Le masker « indépendant » remplace une variable par des valeurs de référence sans tenir compte de ses corrélations : comme la permutation, il évalue le modèle hors de la distribution des données. Les sommes par groupe atténuent ce problème sans le supprimer.

# In[41]:


# 3) Valeurs de Shapley (SHAP, explainer par permutation, agnostique au modèle) pour P(malin) de l'ensemble,
#    appris sur une partition P1 et expliqué sur ses 170 cas de test. La partition est fixée par une règle :
#    celle dont le test contient le plus d'erreurs systématiques (§ 5.5), pour pouvoir expliquer l'une d'elles.
if shap is None:
    print("Le paquet shap n'est pas installé (pip install shap) : cette analyse est sautée.")
else:
    P_SHAP = int(np.argmax([np.isin(sys_idx, te).sum() for _, te in SPLITS_P1]))
    tr0, te0 = SPLITS_P1[P_SHAP]
    m0 = clone(NOS_MODELES[ENS]).fit(X[tr0], y[tr0])
    fond = X[tr0][np.random.default_rng(0).choice(len(tr0), 100, replace=False)]  # distribution de référence
    n_perm = 2 if RAPIDE else 10

    def _shap_lot(lignes_):
        _silence()
        expl = shap.PermutationExplainer(lambda A: m0.predict_proba(A)[:, 1], shap.maskers.Independent(fond, max_samples=100), seed=0)
        e = expl(X[lignes_], max_evals=n_perm * (2 * len(FEATURES) + 1), silent=True)
        return e.values, e.base_values

    t = time.time()
    lots = Parallel(n_jobs=-1)(delayed(_shap_lot)(l) for l in np.array_split(te0, 8))
    SV = shap.Explanation(values=np.vstack([l[0] for l in lots]), base_values=np.concatenate([l[1] for l in lots]),
                          data=X[te0], feature_names=FEATURES)
    p0 = m0.predict_proba(X[te0])[:, 1]
    ecart_additivite = np.max(np.abs(SV.values.sum(axis=1) + SV.base_values - p0))
    print(f"SHAP sur les {len(te0)} cas de test de la partition P1 n° {P_SHAP} en {time.time() - t:.0f} s ; "
          f"additivité vérifiée (écart max {ecart_additivite:.1e})")

    shap_var = pd.Series(np.abs(SV.values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    shap_grp = pd.Series({g: np.abs(SV.values[:, [FEATURES.index(f) for f in m]].sum(axis=1)).mean()
                          for g, m in GROUPES.items()}).sort_values(ascending=False)
    pd.DataFrame({"mean|SHAP|": shap_var}).to_csv(RES / "05_shap_variables.csv")
    shap_grp.to_frame("mean|SHAP| du groupe").to_csv(RES / "05_shap_groupes.csv")
    print("Rang de Spearman entre importance SHAP et importance par permutation (30 variables) :",
          f"{stats.spearmanr(shap_var, imp[shap_var.index]).statistic:.2f}")
    print("5 premières variables (SHAP) :", list(shap_var.index[:5]))
    print("5 premiers groupes (SHAP additionné par groupe) :", list(shap_grp.index[:5]))

    shap.plots.beeswarm(SV, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle(f"SHAP : effet de chaque variable sur P(malin) (partition P1 n° {P_SHAP}, 170 cas de test)", fontsize=10)
    montrer(fig, "05_shap_beeswarm")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    shap_var.head(12).iloc[::-1].plot.barh(ax=axes[0], color="tab:purple")
    axes[0].set(xlabel="Moyenne de |SHAP| (points de probabilité)", title="Par variable")
    shap_grp.head(8).iloc[::-1].plot.barh(ax=axes[1], color="tab:green")
    axes[1].set(xlabel="Moyenne de |somme des SHAP du groupe|", title="Par groupe de variables corrélées")
    montrer(fig, "05_shap_groupes")

    # Explication locale : l'erreur systématique (§ 5.5) la plus franche de cette partition de test
    cas_dur = [k for k in range(len(te0)) if te0[k] in set(sys_idx)]
    k = max(cas_dur, key=lambda k: abs(p0[k] - y[te0[k]])) if cas_dur else int(np.argmin(np.abs(p0 - 0.5)))
    print(f"Cas expliqué : indice {te0[k]} (diagnostic réel {df['diagnostic'].iloc[te0[k]]}, P(malin) = {p0[k]:.3f}, "
          f"{'erreur' if int(p0[k] >= 0.5) != y[te0[k]] else 'bien classé'}) ; "
          f"contributions principales : {pd.Series(SV.values[k], index=FEATURES).sort_values(key=abs, ascending=False).head(4).round(3).to_dict()}")
    shap.plots.waterfall(SV[k], max_display=10, show=False)
    fig = plt.gcf()
    fig.suptitle(f"SHAP : décomposition de P(malin) pour le cas {te0[k]}", fontsize=10)
    montrer(fig, "05_shap_cas")


# **Constat**
# - L'additivité est vérifiée (écart maximal de l'ordre de 1e-15).
# - Variables les plus influentes (moyenne de |SHAP|) : concavity_mean, concave_points_mean, area_worst, perimeter_worst et radius_worst. Par groupe : **taille**, **concavité**, area_se, texture et symétrie, soit la même tête de classement que la permutation groupée.
# - Les classements SHAP et par permutation individuelle sont proches (ρ de Spearman = 0,81), mais SHAP fait remonter les variables de taille et de concavité, que la permutation individuelle dilue.
# - **Erreur expliquée** : le cas 297 (malin) reçoit P(malin) = 0,004. Ses valeurs de concavity_mean, symmetry_worst, smoothness_worst et area_worst tirent toutes la prédiction vers « bénin » : ce cancer ressemble à une tumeur bénigne sur toutes les dimensions mesurées. Aucun réglage du modèle ne peut le récupérer sans information nouvelle, ce qui confirme le **plafond** du § 5.5.

# ### 5.6.2 Valeurs de Shapley de groupes cliniques
# 
# Les mesures du § 5.6.1 restent **descriptives** : calculées sur une partition (SHAP) ou cinq (permutation), elles ne disent pas si l'explication est stable, fidèle ou plausible. Elles expliquent aussi chaque variable séparément, alors que les 30 variables forment 11 groupes corrélés : le crédit est réparti arbitrairement entre des mesures jumelles (rayon, périmètre, aire), et le masker crée des combinaisons impossibles (un grand rayon avec une petite aire).
# 
# **Joueurs.** Nous expliquons donc le modèle au niveau des **11 groupes** du § 5.6.1, nommés d'après leur sens clinique : taille du noyau, concavité/compacité, texture, lissage du contour, symétrie, dimension fractale, et « variabilité » pour les groupes d'erreurs-types. Chaque groupe a une **variable repère** : sa variable la plus importante. L'approche est celle des valeurs de Shapley de groupes (Jullum, Redelmeier & Aas, 2021).
# 
# **Définition.** Pour un cas *x* et une coalition *S* de groupes, v(*S*) est la moyenne de P(malin) quand les groupes de *S* gardent leurs valeurs et que les autres prennent celles d'un cas de référence, en moyenne sur 50 cas d'entraînement tirés au hasard. Toutes les colonnes absentes viennent du **même** cas de référence (masquage interventionnel par groupe) : les corrélations à l'intérieur d'un groupe sont conservées, seules les combinaisons **entre** groupes peuvent être irréalistes. La contribution φ_g du groupe *g* est sa valeur de Shapley (Shapley, 1953), c'est-à-dire son apport marginal moyen sur tous les ordres d'arrivée des groupes. Elle s'exprime en **points de probabilité**, et Σ_g φ_g = P(malin) − prédiction moyenne (**efficience**).
# 
# **Estimation.** Le calcul exact demande 2^11 = 2 048 coalitions par cas. Nous échantillonnons 10 ordres par cas, en paires **antithétiques** (un ordre et son inverse), selon Castro, Gómez & Tejada (2009) et Štrumbelj & Kononenko (2014) ; l'efficience reste exacte quel que soit le nombre d'ordres. Le vote doux étant une moyenne de probabilités, la valeur de Shapley de l'ensemble est la moyenne de celles de ses trois membres (**linéarité**) : un même calcul explique l'ensemble et chacun de ses membres.
# 
# La cellule suivante valide l'estimateur contre le calcul exact sur 3 cas choisis par une règle : le plus malin, le plus bénin et le plus incertain d'une partition.

# In[42]:


# Moteur XAI : valeurs de Shapley de GROUPES. Les joueurs sont les groupes de variables corrélées du § 5.6.1.
# Masquage interventionnel par groupe : toutes les colonnes d'un groupe absent viennent de la MÊME ligne de référence,
# ce qui conserve les corrélations internes au groupe. Estimation par permutations antithétiques : l'efficience
# (somme des contributions = f(x) - E[f(référence)]) est exacte par construction, quel que soit le nombre de permutations.
import math
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegressionCV
from sklearn.tree import export_text

NOMS_G = list(GROUPES)
G = len(NOMS_G)
COL_G = np.zeros((G, len(FEATURES)), dtype=bool)
for g, nom in enumerate(NOMS_G):
    COL_G[g, [FEATURES.index(f) for f in GROUPES[nom]]] = True
REPR = {nom: GROUPES[nom][0] for nom in NOMS_G}  # variable repère : la plus importante du groupe (§ 5.6.1)
BASE_FR = {"radius": "Taille du noyau", "perimeter": "Taille du noyau", "area": "Taille du noyau",
           "texture": "Texture", "smoothness": "Lissage du contour", "compactness": "Concavité / compacité",
           "concavity": "Concavité / compacité", "concave_points": "Concavité / compacité", "symmetry": "Symétrie",
           "fractal_dimension": "Dimension fractale"}


def nom_clinique(nom):
    membres = GROUPES[nom]
    libelle_ = " + ".join(sorted({BASE_FR[f.rsplit("_", 1)[0]] for f in membres}))
    return libelle_ + (" (variabilité)" if all(f.endswith("_se") for f in membres) else "")


NOMS_CL = [nom_clinique(n) for n in NOMS_G]
assert len(set(NOMS_CL)) == G, "noms cliniques non uniques"
B_FOND, N_PERM = (20, 4) if RAPIDE else (50, 10)
T_CF = np.linspace(0.05, 1, 20)  # pas du déplacement contrefactuel


def ensemble_hp(hp):
    """Ensemble reconstruit avec les hyperparamètres choisis sur une partition d'entraînement (§ 5.3)."""
    return ensemble(hp["choix"], hp["C"], hp["gamma"], hp["C_lr"])


def valeurs_coalitions(f, Xc, masques, fond):
    """v(S) = moyenne sur le fond de f(x_S, fond_-S), pour chaque cas de Xc (n x p) et chaque coalition.
    masques : m x G (commun à tous les cas) ou n x m x G (propre à chaque cas) ; f renvoie un tableau (lignes, K)."""
    cols = (masques.astype(np.int8) @ COL_G.astype(np.int8)) > 0
    if cols.ndim == 2:
        cols = np.broadcast_to(cols, (len(Xc),) + cols.shape)
    A = np.where(cols[:, :, None, :], Xc[:, None, None, :], fond[None, None, :, :])
    return f(A.reshape(-1, Xc.shape[1])).reshape(cols.shape[0], cols.shape[1], len(fond), -1).mean(axis=2)


def shapley_groupes(f, Xc, fond, n_perm=N_PERM, graine=0, lot=10):
    """Valeurs de Shapley des G groupes (n x G x K) et valeur de base E[f(fond)] (K), K = nombre de sorties de f."""
    rng = np.random.default_rng(graine)
    perms = []
    for _ in range(max(1, n_perm // 2)):
        q = rng.permutation(G)
        perms += [q, q[::-1]]  # paire antithétique
    masques = np.zeros((len(perms), G - 1, G), dtype=bool)
    for a, q in enumerate(perms):
        for k in range(1, G):
            masques[a, k - 1, q[:k]] = True
    base = f(fond).mean(axis=0)
    phi = np.zeros((len(Xc), G, len(base)))
    for l in np.array_split(np.arange(len(Xc)), max(1, math.ceil(len(Xc) / lot))):
        v = valeurs_coalitions(f, Xc[l], masques.reshape(-1, G), fond).reshape(len(l), len(perms), G - 1, -1)
        bout = (len(l), len(perms), 1, len(base))
        chaine = np.concatenate([np.broadcast_to(base, bout), v, np.broadcast_to(f(Xc[l])[:, None, None, :], bout)], axis=2)
        gains = np.diff(chaine, axis=2)  # gain marginal du k-ième groupe ajouté, pour chaque permutation
        for a, q in enumerate(perms):
            phi[np.ix_(l, q)] += gains[:, a]
    return phi / len(perms), base


def shapley_exact(f, x, fond):
    """Valeurs de Shapley exactes (2^G coalitions) d'un cas : sert à valider l'estimateur par permutations."""
    tous = np.array(list(itertools.product([False, True], repeat=G)))
    v = valeurs_coalitions(f, x[None], tous, fond)[0]
    taille, puiss = tous.sum(axis=1), 2 ** np.arange(G - 1, -1, -1)
    poids = np.array([math.factorial(s) * math.factorial(G - s - 1) / math.factorial(G) for s in range(G)])
    phi = np.zeros((G, v.shape[1]))
    for g in range(G):
        sans = np.where(~tous[:, g])[0]
        phi[g] = (poids[taille[sans]][:, None] * (v[sans + puiss[g]] - v[sans])).sum(axis=0)
    return phi


# Validation sur la partition P1 n° 0 (ensemble imbriqué) : 3 cas fixés par une règle (le plus malin, le plus bénin,
# le plus incertain). On compare l'estimateur (N_PERM permutations) aux valeurs exactes.
_silence()
tr_v, te_v = SPLITS_P1[0]
m_v = ensemble_hp(HP_IMB[0]).fit(X[tr_v], y[tr_v])
f_v = lambda A: m_v.predict_proba(A)[:, 1][:, None]
fond_v = X[tr_v][np.random.default_rng(GRAINES["P1"][0]).choice(len(tr_v), B_FOND, replace=False)]
p_v = m_v.predict_proba(X[te_v])[:, 1]
cas_v = [int(np.argmax(p_v)), int(np.argmin(p_v)), int(np.argmin(np.abs(p_v - 0.5)))]
t = time.time()
exact_v = np.array([shapley_exact(f_v, X[te_v][k], fond_v)[:, 0] for k in cas_v])
t_exact = (time.time() - t) / len(cas_v)
estim_v, base_v = shapley_groupes(f_v, X[te_v][cas_v], fond_v)
estim_v = estim_v[..., 0]
memb_v, _ = shapley_groupes(lambda A: np.column_stack([e.predict_proba(A)[:, 1] for e in m_v.estimators_]),
                            X[te_v][cas_v], fond_v)
VALIDATION_XAI = {
    "efficience_ecart_max": float(np.max(np.abs(estim_v.sum(axis=1) + base_v[0] - p_v[cas_v]))),
    "erreur_max_pts": float(100 * np.max(np.abs(estim_v - exact_v))),
    "erreur_relative_%": float(100 * np.abs(estim_v - exact_v).sum() / np.abs(exact_v).sum()),
    "rho_estime_exact": float(np.mean([stats.spearmanr(a, b).statistic for a, b in zip(estim_v, exact_v)])),
    "linearite_ecart_max": float(np.max(np.abs(memb_v.mean(axis=2) - estim_v))),
    "secondes_exact_par_cas": t_exact,
}
print(f"{G} groupes : {', '.join(NOMS_CL)}")
print("Validation de l'estimateur sur 3 cas (P(malin) = " + ", ".join(f"{p_v[k]:.3f}" for k in cas_v) + ") :")
for cle, val in VALIDATION_XAI.items():
    print(f"  {cle} = {val:.3g}")


# **Constat**
# - **Efficience** : la somme des contributions redonne P(malin) − prédiction moyenne à 1e-16 près ; la **linéarité** (ensemble = moyenne des membres) est vérifiée à 1e-16 près.
# - **Précision** : avec 10 ordres, l'écart à la valeur exacte ne dépasse pas 2,2 points de probabilité (erreur cumulée : 7,8 % de la somme des |φ| exacts), et le classement des groupes est presque identique (ρ de Spearman = 0,99). C'est suffisant pour classer les groupes ; le § 6.3 utilise 20 ordres par diagnostic.

# ### 5.6.3 Évaluation des explications sur les 30 partitions
# 
# Les explications sont calculées pour l'**ensemble imbriqué** de chacune des 30 partitions P1 et pour ses 170 cas de test, soit 5 100 explications locales. La même boucle prépare, pour chaque cas, les éléments utilisés plus loin : test de suppression, contrefactuels, cas similaires, substitut et modèles transparents (§ 5.6.4 à 5.6.6).
# 
# **Contrôle par randomisation** (Adebayo *et al.*, 2018) : sur 5 partitions, le modèle est réentraîné avec des étiquettes **mélangées**. Une méthode d'explication fiable doit alors produire des contributions faibles et un autre classement ; si elle donnait les mêmes explications, elle décrirait les données plutôt que le modèle.

# In[43]:


# Analyse XAI de chaque partition P1 avec l'ENSEMBLE IMBRIQUÉ de cette partition (hyperparamètres de HP_IMB) :
# valeurs de Shapley de groupes, test de suppression, contrefactuels, cas similaires, substitut et modèles transparents.
VARIABLES_STREET = ["texture_mean", "area_worst", "smoothness_worst"]  # plan séparateur de Street et al. (1993), wdbc.names


def _xai_partition(i, tr, te, melange=False):
    _silence()
    rng = np.random.default_rng(GRAINES["P1"][i])
    ytr = np.random.default_rng(i).permutation(y[tr]) if melange else y[tr]  # contrôle : étiquettes mélangées
    m = ensemble_hp(HP_IMB[i]).fit(X[tr], ytr)
    f_membres = lambda A: np.column_stack([e.predict_proba(A)[:, 1] for e in m.estimators_])
    fe = lambda A: m.predict_proba(A)[:, 1][:, None]
    fond = X[tr][rng.choice(len(tr), B_FOND, replace=False)]
    p = m.predict_proba(X[te])[:, 1]
    phi_m, base_m = shapley_groupes(f_membres, X[te], fond, graine=i)
    phi = phi_m.mean(axis=2)  # vote doux = moyenne des 3 membres, donc Shapley de l'ensemble = moyenne (linéarité)
    s = {"partition": i, "te": te, "p": p, "phi": phi, "phi_membres": phi_m, "base": float(base_m.mean())}
    if melange:
        return s
    pred = (p >= 0.5).astype(int)
    vers = np.where(pred == 1, 1.0, -1.0)
    # 1) Fidélité : les groupes sont remplacés par la référence un à un, dans l'ordre testé ; on suit la confiance
    #    dans la classe prédite (k = 0 : modèle intact ; k = G : prédiction moyenne).
    ordres = {"Shapley local": np.argsort(-phi * vers[:, None], axis=1),
              "Importance globale": np.tile(np.argsort(-np.abs(phi).mean(axis=0)), (len(te), 1))}
    for r in range(3):
        ordres[f"Aléatoire {r}"] = np.array([rng.permutation(G) for _ in te])
    s["suppression"] = {}
    for nom, o in ordres.items():
        masques = np.ones((len(te), G - 1, G), dtype=bool)
        for k in range(1, G):
            masques[np.repeat(np.arange(len(te)), k), k - 1, o[:, :k].ravel()] = False
        v = valeurs_coalitions(fe, X[te], masques, fond)[..., 0]
        chaine = np.column_stack([p, v, np.full(len(te), s["base"])])
        s["suppression"][nom] = np.where(pred[:, None] == 1, chaine, 1 - chaine)
    # 2) Contrefactuels : chaque groupe SEUL (puis tout le profil) est rapproché du profil médian de la classe opposée
    #    (x + t (médiane - x)) ; t* = plus petit déplacement qui fait basculer la décision (infini sinon).
    med = np.array([np.median(X[tr][y[tr] == c], axis=0) for c in (0, 1)])
    depl = np.vstack([COL_G, np.ones((1, len(FEATURES)), dtype=bool)])
    A = X[te][:, None, None, :] + T_CF[None, None, :, None] * depl[None, :, None, :] * (med[1 - pred] - X[te])[:, None, None, :]
    bascule = (m.predict_proba(A.reshape(-1, len(FEATURES)))[:, 1].reshape(len(te), G + 1, len(T_CF)) >= 0.5) != pred[:, None, None]
    s["t_star"] = np.where(bascule.any(axis=2), T_CF[np.argmax(bascule, axis=2)], np.inf)
    # 3) Cas similaires : 5 plus proches voisins d'entraînement (log1p puis standardisation)
    norm = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit(X[tr])
    vois = NearestNeighbors(n_neighbors=5).fit(norm.transform(X[tr])).kneighbors(norm.transform(X[te]))[1]
    s["voisins_M"] = y[tr][vois].mean(axis=1)
    # 4) Substitut global : arbre de profondeur 3 appris à IMITER l'ensemble (entraînement + 5 copies perturbées)
    Xs = np.vstack([X[tr]] + [X[tr] * np.exp(0.1 * rng.standard_normal(X[tr].shape)) for _ in range(5)])
    sub = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(Xs, m.predict(Xs))
    # 5) Modèles transparents appris sur les VRAIES étiquettes (prix de l'explicabilité ; aucun réglage sur le test)
    j3 = [FEATURES.index(v_) for v_ in VARIABLES_STREET]
    lr3 = lr_log(1.0).fit(X[tr][:, j3], y[tr])
    arbre = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(X[tr], y[tr])
    l1 = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                       LogisticRegressionCV(Cs=np.logspace(-2, 1, 10), l1_ratios=(1.0,), solver="liblinear", random_state=0,
                                            scoring="neg_log_loss", max_iter=5000,
                                            cv=StratifiedKFold(5, shuffle=True, random_state=GRAINES["grilles"]))).fit(X[tr], y[tr])
    exact = lambda pr: 100 * np.mean(pr == y[te])
    s.update({"pred": pred, "fidelite_substitut": 100 * np.mean(sub.predict(X[te]) == pred),
              "racine_substitut": FEATURES[sub.tree_.feature[0]], "n_coef_l1": int(np.sum(l1[-1].coef_ != 0)),
              "exactitude": {"Ensemble imbriqué": exact(pred), "LR L1 parcimonieuse": exact(l1.predict(X[te])),
                             "LR 3 variables (Street et al.)": exact(lr3.predict(X[te][:, j3])),
                             "Arbre de profondeur 3": exact(arbre.predict(X[te])),
                             "Substitut (arbre imitant l'ensemble)": exact(sub.predict(X[te]))}})
    return s


n_rand = 2 if RAPIDE else 5
taches = [(i, tr, te, False) for i, (tr, te) in enumerate(SPLITS_P1)] + \
         [(i, tr, te, True) for i, (tr, te) in enumerate(SPLITS_P1[:n_rand])]
t = time.time()
sorties_xai = Parallel(n_jobs=-1)(delayed(_xai_partition)(*a) for a in taches)
XAI, XAI_RAND = sorties_xai[:len(SPLITS_P1)], sorties_xai[len(SPLITS_P1):]
DUREE_XAI = time.time() - t
ecart_p = max(np.max(np.abs(s["p"] - P_TEST_IMB[s["partition"]])) for s in XAI)
print(f"XAI sur {len(XAI)} partitions (+ {len(XAI_RAND)} à étiquettes mélangées) en {DUREE_XAI:.0f} s ; "
      f"écart max avec les P(malin) de l'évaluation imbriquée (§ 5.3) : {ecart_p:.1e}")
print(f"{len(XAI) * len(XAI[0]['te'])} explications locales, {B_FOND} cas de référence, {N_PERM} permutations par cas")


# **Constat**
# - Les P(malin) recalculées coïncident avec celles de l'évaluation imbriquée (écart maximal nul) : les explications portent bien sur les modèles évalués au § 5.3.
# - Les 5 100 explications et les 850 explications de contrôle sont obtenues en moins d'une minute grâce au calcul vectorisé.

# #### Stabilité et sensibilité au modèle
# 
# - **Stabilité globale** : l'importance d'un groupe est la moyenne de |φ| sur les 170 cas de test d'une partition. L'accord des 30 classements est mesuré par le *W* de Kendall (Kendall & Babington Smith, 1939 ; 1 = classements identiques) et par la part des partitions qui ont le même duo de tête.
# - **Stabilité locale** : un même cas figure dans le test d'environ 9 partitions ; il est donc expliqué par des modèles différents. Nous comparons ses explications (ρ de Spearman médian, même groupe principal).
# - **Accord entre membres** : le T-MLP, le SVM et la régression logistique s'appuient-ils sur les mêmes groupes ?
# - **Randomisation** : rapport entre les |φ| du modèle à étiquettes mélangées et ceux du modèle réel (critère : ≤ 0,5).

# In[44]:


# Importance globale (moyenne de |phi| sur les 170 cas de test) de chaque partition, puis stabilité et contrôles
imp_part = pd.DataFrame([np.abs(s["phi"]).mean(axis=0) for s in XAI], columns=NOMS_CL)
ordre_cl = list(imp_part.mean().sort_values(ascending=False).index)
rangs = imp_part.rank(axis=1, ascending=False)
m_r, n_r = rangs.shape
W_KENDALL = 12 * ((rangs.sum() - rangs.sum().mean()) ** 2).sum() / (m_r ** 2 * (n_r ** 3 - n_r))
rho_paires = np.mean([stats.spearmanr(imp_part.iloc[a], imp_part.iloc[b]).statistic
                      for a, b in itertools.combinations(range(m_r), 2)])
TOP2 = set(ordre_cl[:2])
part_top2 = 100 * np.mean([set(r.nlargest(2).index) == TOP2 for _, r in imp_part.iterrows()])
# Stabilité LOCALE : un même cas apparaît dans le test de plusieurs partitions (modèles différents)
par_cas = {}
for s in XAI:
    for k, c in enumerate(s["te"]):
        par_cas.setdefault(int(c), []).append(s["phi"][k])
rho_loc, top_loc = [], []
for c, L in par_cas.items():
    if len(L) >= 2:
        R = stats.rankdata(np.array(L), axis=1)
        rho_loc.append(np.corrcoef(R)[np.triu_indices(len(L), 1)].mean())
        tops = np.abs(np.array(L)).argmax(axis=1)
        top_loc.append(np.mean(tops == np.bincount(tops).argmax()))
# Accord entre les membres de l'ensemble (Shapley calculé séparément pour chaque membre)
MEMBRES = ["T-MLP x5", "SVM", "LR"]
imp_m = np.array([np.abs(s["phi_membres"]).mean(axis=0) for s in XAI])  # partitions x G x 3
rho_membres = {f"{MEMBRES[a]} / {MEMBRES[b]}": np.mean([stats.spearmanr(imp_m[i, :, a], imp_m[i, :, b]).statistic
                                                        for i in range(len(XAI))])
               for a, b in itertools.combinations(range(3), 2)}
# Contrôle par randomisation des étiquettes (Adebayo et al., 2018) : l'explication doit s'effondrer
reel = {s["partition"]: s for s in XAI}
ratio_rand = [np.abs(s["phi"]).sum(axis=1).mean() / np.abs(reel[s["partition"]]["phi"]).sum(axis=1).mean() for s in XAI_RAND]
rho_rand = [stats.spearmanr(np.abs(s["phi"]).mean(axis=0), np.abs(reel[s["partition"]]["phi"]).mean(axis=0)).statistic
            for s in XAI_RAND]
auc_rand = [roc_auc_score(y[s["te"]], s["p"]) for s in XAI_RAND]
STAB = {"W de Kendall (30 partitions)": W_KENDALL, "rho de Spearman moyen entre partitions": rho_paires,
        "partitions avec le même duo de tête (%)": part_top2,
        "stabilité locale : rho médian d'un même cas": float(np.median(rho_loc)),
        "stabilité locale : même groupe principal (%)": 100 * float(np.mean(top_loc)),
        **{f"rho membres {k}": v for k, v in rho_membres.items()},
        "étiquettes mélangées : |phi| total / modèle réel": float(np.mean(ratio_rand)),
        "étiquettes mélangées : rho avec le classement réel": float(np.mean(rho_rand)),
        "étiquettes mélangées : AUC du modèle": float(np.mean(auc_rand))}
imp_part.to_csv(RES / "05_xai_importance_partitions.csv", index=False)
tab_imp = pd.DataFrame({"mean|phi| (pts)": 100 * imp_part.mean(), "écart-type": 100 * imp_part.std(),
                        "rang moyen": rangs.mean(), "dans le top 3 (%)": 100 * (rangs <= 3).mean(),
                        "variables": [len(GROUPES[n]) for n in NOMS_G]}).loc[ordre_cl]
display(tab_imp.round(2))
for cle, val in STAB.items():
    print(f"{cle} : {val:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
sns.boxplot(data=100 * imp_part[ordre_cl], orient="h", ax=axes[0], color="tab:green", fliersize=2)
axes[0].set(xlabel="Moyenne de |phi| sur les 170 cas de test (points de probabilité)",
            title=f"Importance globale sur les 30 partitions (W de Kendall = {W_KENDALL:.2f})")
moy_rand = pd.DataFrame([np.abs(s["phi"]).mean(axis=0) for s in XAI_RAND], columns=NOMS_CL).mean()
moy_reel = imp_part.iloc[[s["partition"] for s in XAI_RAND]].mean()
pd.DataFrame({"modèle réel": 100 * moy_reel, "étiquettes mélangées": 100 * moy_rand}).loc[ordre_cl[::-1]].plot.barh(
    ax=axes[1], color=["tab:green", "tab:grey"])
axes[1].set(xlabel="Moyenne de |phi| (points de probabilité)",
            title=f"Contrôle par randomisation ({len(XAI_RAND)} partitions)")
montrer(fig, "05_xai_stabilite")


# **Constat**
# - **Hiérarchie** : la **taille du noyau** (15,8 points de probabilité en moyenne) et la **concavité/compacité** (12,2) dominent, devant la variabilité de la taille (7,2), la texture (5,9), le lissage du contour (2,9) et la symétrie (2,4). C'est la hiérarchie de la permutation groupée et de SHAP (§ 5.6.1), mesurée ici sur 30 partitions.
# - **Stabilité** : *W* de Kendall = 0,94 et ρ moyen entre partitions = 0,93 ; le duo de tête (taille, concavité) est le même dans 97 % des partitions. Localement, un même cas garde une explication proche d'un modèle à l'autre (ρ médian 0,90 ; même groupe principal dans 83 % des cas).
# - **Membres** : les trois membres s'appuient sur les mêmes groupes (ρ de 0,91 à 0,95) : l'explication n'est pas l'artefact d'un seul membre.
# - **Randomisation** : avec des étiquettes mélangées, les contributions s'effondrent (rapport 0,43, soit |φ| divisé par 2,3) et le classement perd presque tout lien avec le classement réel (ρ = 0,24), pour des modèles proches du hasard (AUC moyenne 0,59). Les explications dépendent donc bien de ce que le modèle a appris.

# #### Fidélité : test de suppression
# 
# Une explication est **fidèle** si les groupes qu'elle désigne comme décisifs le sont réellement pour le modèle (Samek *et al.*, 2017 ; Petsiuk, Das & Saenko, 2018). Pour chaque cas de test, les groupes sont remplacés par la référence un à un, dans l'ordre de leurs contributions en faveur de la classe prédite, et l'on suit la confiance du modèle dans cette classe. Trois ordres sont comparés : **Shapley local** (propre au cas), **importance globale** (même ordre pour tous les cas) et **aléatoire** (3 tirages). Plus l'aire sous la courbe de suppression est **faible**, plus l'ordre désigne vite ce qui compte. Critère (§ 1.5) : Shapley local < aléatoire, test de Wilcoxon apparié sur les 30 partitions, *p* < 0,05.

# In[45]:


# Fidélité : courbes de suppression (moyennes sur les cas) et comparaison des ordres, partition par partition
ORDRES = ["Shapley local", "Importance globale", "Aléatoire"]
def _courbes(s):
    c = dict(s["suppression"])
    c["Aléatoire"] = np.mean([c.pop(f"Aléatoire {r}") for r in range(3)], axis=0)
    return c
courbes = [_courbes(s) for s in XAI]
auc_supp = pd.DataFrame([{o: c[o].mean(axis=1).mean() for o in ORDRES} for c in courbes])  # 30 x 3
bascule2 = pd.DataFrame([{o: 100 * np.mean(c[o][:, 2] < 0.5) for o in ORDRES} for c in courbes])
chute1 = pd.DataFrame([{o: 100 * np.mean(c[o][:, 0] - c[o][:, 1]) for o in ORDRES} for c in courbes])
FIDELITE = {"AUC de suppression (moyenne)": auc_supp.mean().to_dict(),
            "chute de confiance après 1 groupe (pts)": chute1.mean().to_dict(),
            "décisions basculées après 2 groupes (%)": bascule2.mean().to_dict(),
            "p Wilcoxon local vs aléatoire": wilcoxon_p(auc_supp["Shapley local"], auc_supp["Aléatoire"]),
            "p Wilcoxon local vs global": wilcoxon_p(auc_supp["Shapley local"], auc_supp["Importance globale"]),
            "partitions où local < aléatoire": int(np.sum(auc_supp["Shapley local"] < auc_supp["Aléatoire"])),
            "partitions où local < global": int(np.sum(auc_supp["Shapley local"] < auc_supp["Importance globale"]))}
tab_fid = pd.DataFrame({"AUC de suppression": auc_supp.mean(), "écart-type": auc_supp.std(),
                        "chute après 1 groupe (pts)": chute1.mean(), "bascules après 2 groupes (%)": bascule2.mean()})
tab_fid.to_csv(RES / "05_xai_suppression.csv")
display(tab_fid.round(3))
print(f"Local < aléatoire sur {FIDELITE['partitions où local < aléatoire']}/30 partitions "
      f"(Wilcoxon p = {FIDELITE['p Wilcoxon local vs aléatoire']:.1e}) ; local < global sur "
      f"{FIDELITE['partitions où local < global']}/30 (p = {FIDELITE['p Wilcoxon local vs global']:.1e})")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for o, coul in zip(ORDRES, ["tab:green", "tab:purple", "tab:grey"]):
    moy = np.mean([c[o].mean(axis=0) for c in courbes], axis=0)
    ax.plot(range(G + 1), moy, "o-", color=coul, label=f"{o} (AUC = {auc_supp[o].mean():.3f})")
ax.axhline(0.5, color="black", ls=":", lw=1)
ax.set(xlabel="Nombre de groupes remplacés par la référence", ylabel="Confiance dans la classe prédite",
       title="Test de suppression : plus la courbe chute vite, plus l'explication est fidèle")
ax.legend()
montrer(fig, "05_xai_fidelite")


# **Constat**
# - Retirer le groupe désigné en premier par l'explication locale fait chuter la confiance de 15,5 points, contre 12,2 pour l'ordre global et 2,8 pour un ordre aléatoire. Après deux groupes retirés, 21 % des décisions basculent (12 % et 1,5 %).
# - AUC de suppression : 0,580 (local) contre 0,617 (global) et 0,746 (aléatoire). L'explication locale fait mieux que l'aléatoire **et** que l'importance globale sur les **30 partitions sur 30** (Wilcoxon *p* = 1,9e-9) : elle apporte une information propre à chaque cas, que le classement global ne donne pas.

# ### 5.6.4 Prix de l'explicabilité : un modèle lisible suffirait-il ?
# 
# Plutôt que d'expliquer une boîte noire après coup, on peut se demander si un modèle **lisible par construction** ferait aussi bien (Rudin, 2019). Sur les mêmes 30 partitions, sans aucun réglage sur le test, nous comparons à l'ensemble imbriqué :
# - une **régression logistique L1** (lasso ; *C* choisi par validation croisée interne sur les 399 cas), qui sélectionne elle-même ses variables ;
# - une **régression logistique à 3 variables** : texture_mean, area_worst et smoothness_worst, le plan séparateur de Street *et al.* (1993) décrit dans `wdbc.names` (97,5 % annoncés). *Réserve* : ces 3 variables ont été choisies par Street *et al.* **sur ces mêmes données**, donc son score est légèrement optimiste ;
# - un **arbre de décision** de profondeur 3 (8 feuilles au plus) ;
# - un **substitut** : un arbre de profondeur 3 appris à **imiter** l'ensemble (Craven & Shavlik, 1996), sur les cas d'entraînement et 5 copies perturbées (bruit multiplicatif de 10 %). Sa **fidélité**, l'accord avec l'ensemble sur les cas de test, dit si l'ensemble peut se résumer en quelques règles. Critère (§ 1.5) : ≥ 95 %.
# 
# Les écarts sont testés par le *t* corrigé de Nadeau & Bengio (2003).

# In[46]:


# Prix de l'explicabilité : modèles transparents (vraies étiquettes) et substitut (imite l'ensemble), mêmes 30 partitions
acc = pd.DataFrame([s["exactitude"] for s in XAI])
assert np.allclose(acc["Ensemble imbriqué"], res_imb[res_imb["modele"] == ENS_IMB].sort_values("partition")["exactitude"])
lignes = []
for nom in acc.columns:
    d = acc[nom] - acc["Ensemble imbriqué"]
    ic = ic_corrige(d, RATIO_P1) if nom != "Ensemble imbriqué" else (np.nan, np.nan)
    lignes.append({"modele": nom, "exactitude": acc[nom].mean(), "écart-type": acc[nom].std(),
                   "écart vs ensemble (pt)": d.mean(), "IC95 bas": ic[0], "IC95 haut": ic[1],
                   "p (t corrigé)": ttest_corrige(acc[nom], acc["Ensemble imbriqué"], RATIO_P1)[1] if nom != "Ensemble imbriqué" else np.nan})
PRIX = pd.DataFrame(lignes).set_index("modele")
PRIX["lisibilité"] = ["30 variables, 3 modèles combinés", f"{int(np.median([s['n_coef_l1'] for s in XAI]))} coefficients (médiane)",
                      "3 coefficients", "8 feuilles au plus", "8 feuilles au plus"]
PRIX.to_csv(RES / "05_xai_prix.csv")
display(PRIX.round(3))
fid_sub = np.array([s["fidelite_substitut"] for s in XAI])
racines = Counter(s["racine_substitut"] for s in XAI)
print(f"Substitut : fidélité à l'ensemble sur les cas de test = {fid_sub.mean():.2f} % (min {fid_sub.min():.2f} %) ; "
      f"variable de la racine : {dict(racines.most_common(3))}")
print(f"LR L1 : {np.median([s['n_coef_l1'] for s in XAI]):.0f} coefficients non nuls en médiane "
      f"(de {min(s['n_coef_l1'] for s in XAI)} à {max(s['n_coef_l1'] for s in XAI)})")

fig, ax = plt.subplots(figsize=(8, 3.8))
ordre_p = PRIX.sort_values("exactitude").index
ax.errorbar(PRIX.loc[ordre_p, "exactitude"], range(len(ordre_p)), xerr=PRIX.loc[ordre_p, "écart-type"], fmt="o",
            color="tab:blue", capsize=3)
ax.set_yticks(range(len(ordre_p)), ordre_p)
ax.axvline(98.8, color="grey", ls="--", lw=1, label="98,8 % annoncés par l'article (ANN de Taguchi)")
ax.legend(loc="lower right", fontsize=8)
ax.set(xlabel="Exactitude sur les 170 cas de test (%, moyenne ± écart-type, 30 partitions)",
       title="Prix de l'explicabilité : ensemble contre modèles lisibles")
montrer(fig, "05_xai_prix")


# **Constat**
# - La **LR L1** (14 coefficients non nuls en médiane, de 10 à 20) obtient 97,16 %, soit −0,35 pt face à l'ensemble (IC95 corrigé [−1,56 ; +0,85], *p* = 0,55). La LR à 3 variables de Street *et al.* obtient 97,06 % (−0,45 pt, *p* = 0,54), avec la réserve de sélection indiquée plus haut.
# - L'arbre de profondeur 3 perd 4,7 pts (92,84 %, *p* = 0,001) : des règles aussi courtes ne suffisent pas.
# - Le **substitut** n'imite l'ensemble qu'à 94,3 % (au plus bas 90,6 %) : le critère de 95 % **n'est pas atteint**. Sa racine est presque toujours une mesure de concavité (concave_points_mean dans 18 partitions, concave_points_worst dans 9).
# - **Conclusion** : le prix de l'explicabilité est faible et **non significatif** face à une régression logistique parcimonieuse. Si l'interprétabilité intrinsèque prime, la LR L1 est une alternative défendable. L'ensemble reste le modèle livré, mais ses explications doivent passer par les valeurs de Shapley plutôt que par un arbre résumé.

# ### 5.6.5 Plausibilité clinique
# 
# Une explication fidèle peut révéler un modèle qui s'appuie sur des artefacts. Nous comparons donc le **sens** de chaque effet aux connaissances en cytopathologie, **fixées avant le calcul** : les noyaux malins sont plus grands, plus concaves, plus irréguliers (texture, contour, symétrie) et plus hétérogènes en taille (pléomorphisme) (Street *et al.*, 1993). Pour chaque groupe, le sens observé est la corrélation de Spearman entre la valeur de sa variable repère et sa contribution φ, sur les 5 100 cas de test. Les groupes sans attente établie (dimension fractale, variabilité de la texture, du lissage, de la symétrie ou de la dimension fractale) sont rapportés sans être jugés.

# In[47]:


# Plausibilité clinique : sens de l'effet de chaque groupe (variable repère contre phi, cas de test des 30 partitions).
# Attente fixée a priori (pathologie) : noyaux plus grands, plus concaves, plus irréguliers (texture, lissage, symétrie)
# et plus hétérogènes en taille (pléomorphisme) => plus de malignité. Pas d'attente pour les autres groupes.
POSITIF = {"radius", "perimeter", "area", "texture", "smoothness", "compactness", "concavity", "concave_points", "symmetry"}
TAILLE = {"radius", "perimeter", "area"}


def sens_attendu(nom):
    bases = {f.rsplit("_", 1)[0] for f in GROUPES[nom]}
    tout_se = all(f.endswith("_se") for f in GROUPES[nom])
    return "+" if bases <= POSITIF and (not tout_se or bases <= TAILLE) else "aucune"


te_tous = np.concatenate([s["te"] for s in XAI])
phi_tous = np.vstack([s["phi"] for s in XAI])
lignes = []
for g, nom in enumerate(NOMS_G):
    v = X[te_tous, FEATURES.index(REPR[nom])]
    rho_g = stats.spearmanr(v, phi_tous[:, g]).statistic
    att = sens_attendu(nom)
    lignes.append({"groupe": NOMS_CL[g], "variable repère": REPR[nom], "sens attendu": att,
                   "sens dans les données": univ.loc[univ["variable"] == REPR[nom], "sens"].iloc[0],
                   "rho(valeur, phi)": rho_g, "cohérent": bool(rho_g > 0) if att == "+" else None})
PLAUS = pd.DataFrame(lignes).set_index("groupe").loc[ordre_cl]
PLAUS.to_csv(RES / "05_xai_plausibilite.csv")
display(PLAUS.round(3))
attendus = PLAUS[PLAUS["sens attendu"] == "+"]
n_coherents = int(attendus["cohérent"].astype(bool).sum())
print(f"Sens conforme à l'attente pour {n_coherents}/{len(attendus)} groupes à attente fixée")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
axes = axes.ravel()
for ax, nom_cl in zip(axes, ordre_cl[:4]):
    g = NOMS_CL.index(nom_cl)
    v = X[te_tous, FEATURES.index(REPR[NOMS_G[g]])]
    ax.scatter(v, 100 * phi_tous[:, g], s=4, alpha=0.3, c=np.where(y[te_tous] == 1, PAL["M"], PAL["B"]))
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xlabel=REPR[NOMS_G[g]], ylabel="phi (points de probabilité)" if ax in (axes[0], axes[2]) else "",
           title=f"{nom_cl}\nrho = {PLAUS.loc[nom_cl, 'rho(valeur, phi)']:.2f}")
    if v.max() / max(v.min(), 1e-9) > 20:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
fig.suptitle("Dépendance : contribution du groupe selon sa variable repère (rouge = malin, bleu = bénin)")
montrer(fig, "05_xai_dependance")


# **Constat**
# - Les **6 groupes à attente fixée** vont tous dans le sens attendu (ρ de 0,82 à 0,92) : plus un noyau est grand, concave, irrégulier ou hétérogène, plus sa contribution pousse vers « malin ».
# - Plusieurs groupes sans attente ont un effet **négatif** marqué (variabilité de la dimension fractale ρ = −0,91, de la symétrie −0,89, de la texture −0,70). Ces variables sont corrélées aux groupes dominants, et le modèle s'en sert vraisemblablement pour **corriger** leur effet (effet de suppression entre variables corrélées). Ce sont des propriétés du modèle, pas des mécanismes biologiques : elles ne doivent pas être interprétées cliniquement.

# ### 5.6.6 Exploitation : expliquer pour décider
# 
# Une explication n'est utile que si elle éclaire la décision. Nous relions donc les explications locales à l'option de rejet du § 5.5 (τ propre à chaque partition, couverture cible 95 %) :
# - **Indice de conflit** : part de l'évidence minoritaire, min(Σφ⁺, Σφ⁻) / Σ|φ|. Il vaut 0 quand tous les groupes poussent dans le même sens et 0,5 quand les indices s'annulent. Un cas peut être incertain parce que ses indices se **contredisent** (fort conflit) ou parce qu'ils sont tous **faibles** ; seul le premier cas désigne au médecin des éléments précis à réexaminer.
# - **Contrefactuel** (Wachter, Mittelstadt & Russell, 2017) : chaque groupe **seul** est rapproché, par pas de 5 %, du profil médian de la classe opposée (médianes de l'entraînement) ; *t** est le plus petit déplacement qui inverse la décision. Une décision qu'un seul groupe suffit à inverser est fragile.
# - **Cas similaires** : les 5 plus proches voisins d'entraînement (log1p puis standardisation) et leur diagnostic, l'explication la plus naturelle pour un médecin (« ce cas ressemble à… »).
# 
# Les erreurs systématiques du § 5.5 sont ensuite examinées sous cet angle : sont-elles signalées par l'option de rejet, et pourquoi ?

# In[48]:


# Explications locales et décision : conflit d'indices, option de rejet, contrefactuels, cas similaires
tau95 = res_rejet_imb[res_rejet_imb["couverture_cible %"] == 95.0].set_index("partition")["tau"]
lignes = []
for s in XAI:
    pos, neg = np.clip(s["phi"], 0, None).sum(axis=1), -np.clip(s["phi"], None, 0).sum(axis=1)
    conf = np.maximum(s["p"], 1 - s["p"])
    t_un = s["t_star"][:, :G]
    for k, c in enumerate(s["te"]):
        lignes.append({"partition": s["partition"], "cas": int(c), "p": s["p"][k], "confiance": conf[k],
                       "rejeté": conf[k] < tau95[s["partition"]], "erreur": s["pred"][k] != y[c],
                       "force": pos[k] + neg[k], "conflit": min(pos[k], neg[k]) / (pos[k] + neg[k]),
                       "t_min_un_groupe": t_un[k].min(),
                       "groupe_le_plus_sensible": NOMS_CL[int(np.argmin(t_un[k]))] if np.isfinite(t_un[k].min()) else "aucun",
                       "t_profil_entier": s["t_star"][k, G], "voisins_meme_classe": float(s["voisins_M"][k] if s["pred"][k] == 1 else 1 - s["voisins_M"][k])})
LOC = pd.DataFrame(lignes)
LOC["catégorie"] = np.select([LOC["rejeté"], LOC["erreur"]], ["rejeté (à revoir)", "erreur acceptée"], "correct accepté")
LOC.to_csv(RES / "05_xai_local.csv", index=False)
rej, acc_ = LOC[LOC["rejeté"]], LOC[~LOC["rejeté"]]
LOCAL = {"conflit médian : rejetés / acceptés": (rej["conflit"].median(), acc_["conflit"].median()),
         "p Mann-Whitney (conflit plus fort chez les rejetés)": stats.mannwhitneyu(rej["conflit"], acc_["conflit"], alternative="greater").pvalue,
         "force médiane (pts) : rejetés / acceptés": (100 * rej["force"].median(), 100 * acc_["force"].median()),
         "AUC détection d'erreur : 1 - confiance / conflit": (roc_auc_score(LOC["erreur"], -LOC["confiance"]), roc_auc_score(LOC["erreur"], LOC["conflit"])),
         "AUC parmi les acceptés : 1 - confiance / conflit": (roc_auc_score(acc_["erreur"], -acc_["confiance"]),
                                                               roc_auc_score(acc_["erreur"], acc_["conflit"])),
         "décision basculable par un seul groupe (%) : rejetés / acceptés": (100 * np.isfinite(rej["t_min_un_groupe"]).mean(), 100 * np.isfinite(acc_["t_min_un_groupe"]).mean()),
         "accord des 5 voisins avec la décision (%)": 100 * (LOC["voisins_meme_classe"] >= 0.6).mean()}
for cle, val in LOCAL.items():
    print(f"{cle} : " + (" / ".join(f"{v:.3g}" for v in val) if isinstance(val, tuple) else f"{val:.3g}"))
print("Groupe le plus souvent décisif pour les cas rejetés :", rej["groupe_le_plus_sensible"].value_counts().head(3).to_dict())

# Erreurs systématiques (§ 5.5) : les cancers manqués EN SILENCE, c'est-à-dire classés bénins sans être signalés
# « à revoir » (confiance >= tau), dans toutes les partitions où ils sont testés
lignes = []
for c in sys_idx:
    l = LOC[LOC["cas"] == c]
    if y[c] == 1 and len(l) and (l["catégorie"] == "erreur acceptée").all():
        phis = np.vstack([s["phi"][list(s["te"]).index(c)] for s in XAI if c in s["te"]])
        moy = pd.Series(phis.mean(axis=0), index=NOMS_CL).sort_values()
        lignes.append({"cas": int(c), "partitions": len(l), "P(malin) moyenne": l["p"].mean(), "P(malin) max": l["p"].max(),
                       "conflit": l["conflit"].mean(), "vers bénin (2 premiers)": ", ".join(f"{k} {100 * v:+.1f}" for k, v in moy.head(2).items()),
                       "bascule par un seul groupe (%)": 100 * np.isfinite(l["t_min_un_groupe"]).mean(),
                       "t profil entier": l["t_profil_entier"].replace(np.inf, np.nan).mean(),
                       "voisins malins (%)": 100 * (1 - l["voisins_meme_classe"]).mean()})
ERR_SYS = pd.DataFrame(lignes).set_index("cas")
ERR_SYS.to_csv(RES / "05_xai_erreurs_systematiques.csv")
display(ERR_SYS.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
cats = ["correct accepté", "rejeté (à revoir)", "erreur acceptée"]
sns.boxplot(data=LOC, x="catégorie", y="conflit", order=cats, hue="catégorie", hue_order=cats, legend=False,
            palette=["tab:green", "tab:orange", "tab:red"], ax=axes[0], fliersize=2)
axes[0].set(xlabel="", ylabel="Indice de conflit (part de l'évidence minoritaire)",
            title="Les cas renvoyés au médecin ont des indices contradictoires")
part_cf = LOC.groupby("catégorie")["t_min_un_groupe"].apply(lambda t: 100 * np.isfinite(t).mean()).reindex(cats)
part_cf.plot.bar(ax=axes[1], color=["tab:green", "tab:orange", "tab:red"], rot=0)
axes[1].set(xlabel="", ylabel="%", title="Décisions qu'un seul groupe suffit à faire basculer")
montrer(fig, "05_xai_local")


# **Constat**
# - **Les cas renvoyés au médecin ont des indices contradictoires** : conflit médian 0,36 contre 0,04 pour les cas acceptés (Mann-Whitney *p* = 2,5e-147), à force d'évidence égale (46,5 contre 46,3 points). Leur incertitude ne vient pas d'un manque d'information, mais d'un **désaccord entre groupes**, par exemple une grande taille avec une faible concavité.
# - **Le conflit détecte les erreurs presque aussi bien que la confiance** (AUC 0,918 contre 0,927). Parmi les cas acceptés, il fait un peu mieux (0,893 contre 0,867) : c'est un signal complémentaire possible, mais ce gain n'a pas été testé et reste une piste.
# - **Fragilité** : 100 % des décisions rejetées basculent si un seul groupe change (le plus souvent la taille ou la concavité), contre 29 % des décisions acceptées. Les 5 voisins d'entraînement partagent la décision du modèle dans 97 % des cas.
# - **Angle mort** : 4 cancers (cas 40, 73, 135 et 297) sont classés bénins **sans jamais être signalés** dans les 7 à 12 partitions où ils sont testés (P(malin) au plus 0,21). Pour 40, 73 et 135, un seul groupe suffit à inverser la décision et le conflit est modéré (0,16 à 0,24), mais leur confiance reste au-dessus de τ. Le cas 297 ressemble à une tumeur bénigne sur presque tous les groupes (conflit 0,09, aucun voisin malin). **L'option de rejet ne les rattrape pas** : le médecin doit savoir que le modèle peut manquer, en silence, un cancer d'aspect bénin.

# ### 5.6.7 Bilan de l'explicabilité (DSO6)

# In[49]:


# Bilan XAI : critères fixés a priori (§ 1.5, DSO6) et valeurs obtenues
fid_sub = np.array([s["fidelite_substitut"] for s in XAI])
lisible = PRIX.drop(index=["Ensemble imbriqué", "Substitut (arbre imitant l'ensemble)"])["exactitude"]
crit = [("Fidélité", "suppression : Shapley local < aléatoire, Wilcoxon p < 0,05",
         f"AUC {FIDELITE['AUC de suppression (moyenne)']['Shapley local']:.3f} contre {FIDELITE['AUC de suppression (moyenne)']['Aléatoire']:.3f}, "
         f"p = {FIDELITE['p Wilcoxon local vs aléatoire']:.1e}", FIDELITE["p Wilcoxon local vs aléatoire"] < 0.05),
        ("Stabilité globale", "W de Kendall >= 0,7 et même duo de tête dans >= 80 % des partitions",
         f"W = {W_KENDALL:.2f} ; duo de tête identique dans {part_top2:.0f} %", W_KENDALL >= 0.7 and part_top2 >= 80),
        ("Sensibilité au modèle", "étiquettes mélangées : |phi| total divisé par >= 2",
         f"rapport = {np.mean(ratio_rand):.2f} ; rho avec le classement réel = {np.mean(rho_rand):.2f}", np.mean(ratio_rand) <= 0.5),
        ("Substitut lisible", "arbre de profondeur 3 fidèle à >= 95 % sur les cas de test",
         f"{fid_sub.mean():.2f} % (min {fid_sub.min():.2f} %)", fid_sub.mean() >= 95),
        ("Plausibilité", "sens conforme à l'attente pour tous les groupes à attente fixée",
         f"{n_coherents}/{len(attendus)}", n_coherents == len(attendus)),
        ("Prix de l'explicabilité", "mesuré (pas de seuil) : meilleur modèle lisible contre ensemble",
         f"{lisible.idxmax()} : {PRIX.loc[lisible.idxmax(), 'écart vs ensemble (pt)']:+.2f} pt "
         f"(p = {PRIX.loc[lisible.idxmax(), 'p (t corrigé)']:.2g})", np.nan)]
CRIT_XAI = pd.DataFrame(crit, columns=["critère", "seuil fixé a priori", "valeur obtenue", "atteint"])
CRIT_XAI.to_csv(RES / "05_xai_criteres.csv", index=False)
display(CRIT_XAI)


# **Interprétation**
# - **Ce que le modèle utilise** : la taille et la concavité des noyaux, puis la variabilité de la taille et la texture, dans le sens attendu par la cytopathologie. Ce classement est stable (*W* = 0,94), fidèle (test de suppression) et dépend bien de l'apprentissage (contrôle par randomisation).
# - **Ce que l'explicabilité apporte à la décision** : les cas renvoyés au médecin sont ceux où les groupes se contredisent, et l'explication dit **lesquels** ; le contrefactuel indique ce qui ferait changer l'avis du modèle ; les cas similaires donnent des exemples comparables. Chaque diagnostic est livré avec ces éléments (§ 6.3).
# - **Ce qu'elle ne résout pas** : 4 cancers d'aspect bénin sont manqués en silence ; l'ensemble ne se résume pas en un arbre de 8 règles (fidélité 94,3 % < 95 %) ; une LR L1, lisible, ferait presque aussi bien (−0,35 pt, non significatif).
# - **Limites** : le masquage interventionnel crée des combinaisons peu réalistes **entre** groupes ; les valeurs de Shapley décrivent le **modèle**, pas des causes biologiques ; les critères ont été fixés par nous ; aucune évaluation par des cliniciens n'a été faite (Doshi-Velez & Kim, 2017).

# ## 5.7 Vérification arithmétique des résultats publiés
# 
# Une exactitude calculée sur *n* cas ne peut valoir que *k*/*n* × 100. Une valeur publiée arrondie à 0,1 n'est donc **atteignable** que s'il existe un entier *k* tel que |100*k*/*n* − *v*| ≤ 0,05.
# 
# Deux précautions encadrent ce test :
# 1. **Provenance** : les valeurs des Tables 2, 3 et 7 ont été saisies à la main. Le code ci-dessous les compare automatiquement aux valeurs extraites du PDF de l'article (PeerJ, licence CC BY 4.0, copie dans `docs/`), pour écarter une erreur de recopie.
# 2. **Hypothèses sur les dénominateurs** : le verdict dépend de l'effectif supposé. L'article ne dit pas toujours si un chiffre provient d'une évaluation unique ou d'une **moyenne** de plusieurs exécutions ; une moyenne de 10 exactitudes sur *n* cas est un multiple de 100/(10 *n*). Nous testons donc trois hypothèses :
#    - **H1** : évaluation unique, avec les effectifs décrits par l'article (± 3 cas pour la Table 2) ;
#    - **H2** : évaluation unique, avec n'importe quel effectif de 50 à 569 cas ;
#    - **H3** : moyenne de 10 évaluations, avec les effectifs décrits.
# 
# Une valeur incompatible sous H1 n'est donc **pas** une preuve d'erreur : elle signale que le protocole n'est pas décrit avec assez de précision pour être vérifié.

# In[50]:


# Valeurs publiées utilisées pour la vérification (Table 2 : cellule 4.x ; Table 3 et Table 7 ci-dessous).
T3 = pd.DataFrame({
    "entrainement": [97.7, 98.5, 98.9, 98.2, 97.7, 98.6, 98.8, 98.4, 98.7, 98.5, 98.2, 98.8, 98.3, 98.5, 98.3,
                     98.5, 98.6, 98.8, 98.9, 98.8, 98.2, 98.5, 98.9, 98.6, 98.5, 98.4, 98.9, 98.6, 98.2, 98.6],
    "validation": [96.5, 98.7, 97.9, 98.7, 97.2, 98.6, 98.5, 98.2, 98.7, 98.5, 98.2, 98.8, 98.0, 98.3, 98.5,
                   98.5, 98.5, 98.5, 98.7, 98.5, 98.2, 98.5, 98.8, 98.5, 98.5, 98.4, 98.5, 98.1, 98.3, 97.5],
    "test": [98.7, 98.8, 99.2, 98.5, 98.6, 98.8, 99.2, 98.4, 99.2, 98.8, 98.8, 99.2, 98.6, 98.8, 98.7,
             98.9, 99.2, 99.2, 98.8, 98.9, 98.5, 98.7, 98.8, 98.3, 98.8, 99.0, 99.1, 98.4, 98.9, 98.6]})
T7_TRAIN = [99.2, 98.6, 99.0, 98.6, 97.8, 98.2, 98.4, 98.0, 98.8, 98.3]
T7_TEST = [97.9, 100, 100, 98.2, 98.5, 98.2, 98.5, 98.6, 98.8, 98.2]

# Contrôle de provenance : les valeurs saisies sont comparées à celles extraites automatiquement du PDF de l'article
# (PeerJ, licence CC BY 4.0, copie dans docs/). Cela écarte une erreur de recopie comme cause des constats ci-dessous.
PDF_ARTICLE = ROOT / "docs" / "Rahman2021_peerj-cs-344.pdf"


def lire_tables_pdf(chemin):
    from pypdf import PdfReader
    pages = PdfReader(str(chemin)).pages
    t2, bloc = {}, []
    for ligne in (pages[7].extract_text() + "\n" + pages[8].extract_text()).splitlines():  # Table 2 (pages 8-9)
        ligne = ligne.strip()
        if re.fullmatch(r"(1\d|20) \d{2}\.\d \d{2}\.\d", ligne):  # neurones, entraînement, validation
            bloc.append(tuple(map(float, ligne.split())))
        elif re.fullmatch(r"\d{2} \d{2} \d{2}", ligne) and bloc:  # en-tête de partition, ex. « 70 15 15 »
            bloc.sort()
            t2["/".join(ligne.split())] = ([b[1] for b in bloc], [b[2] for b in bloc])
            bloc = []
    t3 = [list(map(float, l.split()[1:4])) for l in pages[14].extract_text().splitlines()  # Table 3 (page 15)
          if re.fullmatch(r"\d{1,2}( \d{2,3}\.\d){3} \d\.\d", l.strip())]
    t7 = [list(map(float, l.split()[1:])) for l in pages[22].extract_text().splitlines()  # Table 7 (page 23)
          if re.fullmatch(r"K-\d{1,2} \d{2,3}(\.\d)? \d{2,3}(\.\d)?", l.strip())]
    return t2, np.array(t3), np.array(t7)


try:
    t2_pdf, t3_pdf, t7_pdf = lire_tables_pdf(PDF_ARTICLE)
    empreinte = hashlib.sha256(PDF_ARTICLE.read_bytes()).hexdigest()
    n2 = sum(int(np.isclose(a, b)) for p in TABLE2_ARTICLE for k in (0, 1)
             for a, b in zip(TABLE2_ARTICLE[p][k], t2_pdf.get(p, ([], []))[k]))
    n3 = int(np.isclose(T3.to_numpy(), t3_pdf).sum()) if t3_pdf.shape == T3.shape else 0
    n7 = int(np.isclose(np.column_stack([T7_TRAIN, T7_TEST]), t7_pdf).sum()) if t7_pdf.shape == (10, 2) else 0
    PROVENANCE = {"pdf": PDF_ARTICLE.name, "sha256": empreinte, "table2": f"{n2}/88", "table3": f"{n3}/90", "table7": f"{n7}/20"}
    print(f"PDF de l'article : {PDF_ARTICLE.name} (SHA-256 {empreinte[:16]}…)")
    print(f"Valeurs saisies identiques aux valeurs extraites du PDF : Table 2 {n2}/88, Table 3 {n3}/90, Table 7 {n7}/20")
except (ImportError, FileNotFoundError) as e:
    PROVENANCE = None
    print("Contrôle de provenance sauté (pypdf ou PDF absent) :", e)


# Le tableau suivant compte, pour chaque source, les valeurs incompatibles sous chacune des trois hypothèses.

# In[51]:


# Une exactitude calculée sur n cas vaut k/n x 100 ; une valeur publiée arrondie à 0,1 n'est « atteignable »
# que s'il existe un entier k tel que |100 k / n - v| <= 0,05. Le verdict dépend donc des dénominateurs supposés :
# nous le calculons sous trois hypothèses explicites au lieu d'une seule.
def atteignable(v, ns):
    return any(abs(100 * round(v * n / 100) / n - v) <= 0.05 + 1e-9 for n in ns)


ENTREES_VERIF = []  # (source, colonne, valeurs publiées, effectifs décrits par l'article)
for p, (f_tr, f_va) in PARTITIONS.items():
    for col, frac, vals in (("entraînement", f_tr, TABLE2_ARTICLE[p][0]), ("validation", f_va, TABLE2_ARTICLE[p][1])):
        n0 = round(N * frac)
        ENTREES_VERIF.append((f"Table 2 {p}", col, vals, list(range(n0 - 3, n0 + 4))))  # tolérance d'arrondi +/- 3 cas
for col, ns in (("entrainement", [279, 339, 399]), ("validation", [60, 85, 86]), ("test", [60, 85, 86, 170, 171])):
    ENTREES_VERIF.append(("Table 3 (30 exécutions)", col, list(T3[col]), ns))
for col, vals, ns in (("entraînement", T7_TRAIN, [512, 513]), ("test", T7_TEST, [56, 57])):
    ENTREES_VERIF.append(("Table 7 (CV 10 plis)", col, vals, ns))

HYPOTHESES = {
    "H1 évaluation unique, effectifs décrits": lambda ns: ns,
    "H2 évaluation unique, effectif quelconque (50 à 569)": lambda ns: range(50, N + 1),
    "H3 moyenne de 10 évaluations, effectifs décrits": lambda ns: [10 * n for n in ns],
}
lignes = []
for source, col, vals, ns in ENTREES_VERIF:
    ligne = {"source": source, "colonne": col, "effectifs décrits": f"{min(ns)} à {max(ns)}", "valeurs": len(vals)}
    for h, f in HYPOTHESES.items():
        ligne[h.split()[0]] = sum(not atteignable(v, f(ns)) for v in vals)
    ligne["exemples H1"] = [v for v in vals if not atteignable(v, ns)][:4]
    lignes.append(ligne)
verif = pd.DataFrame(lignes)
verif.to_csv(RES / "05_verification_arithmetique.csv", index=False)
display(verif)

sens = pd.DataFrame({"hypothèse": list(HYPOTHESES),
                     "valeurs incompatibles": [verif[h.split()[0]].sum() for h in HYPOTHESES],
                     "sur": verif["valeurs"].sum()})
sens["%"] = (100 * sens["valeurs incompatibles"] / sens["sur"]).round(1)
sens.to_csv(RES / "05_verification_sensibilite.csv", index=False)
display(sens)
# Probabilité qu'une valeur quelconque (arrondie à 0,1 entre 96 et 100) soit atteignable sous chaque hypothèse :
# elle mesure le pouvoir de détection du test (faible si les dénominateurs sont grands).
grille_v = np.round(np.arange(96.0, 100.01, 0.1), 1)
for h, f in HYPOTHESES.items():
    exemples = [np.mean([atteignable(v, f(ns)) for v in grille_v]) for _, _, _, ns in ENTREES_VERIF]
    print(f"{h} : une valeur prise au hasard serait atteignable dans {100 * np.mean(exemples):.0f} % des cas")


# **Constat**
# - **Provenance** : les 198 valeurs saisies sont identiques à celles extraites du PDF (Table 2 : 88/88 ; Table 3 : 90/90 ; Table 7 : 20/20). Les constats ci-dessous ne viennent donc pas d'une erreur de recopie.
# - **H1** (évaluation unique, effectifs décrits) : **92 valeurs sur 198 (46,5 %)** sont incompatibles : Table 2 (35/88), Table 3 (4/30 en entraînement, 25/30 en validation, 21/30 en test), Table 7 (2/10 et 5/10).
# - **H2** (effectif quelconque) : aucune valeur incompatible. **H3** (moyennes de 10 évaluations) : 2 valeurs sur 198 (Table 7, test).
# - **Pouvoir du test** : sous H1, une valeur prise au hasard ne serait atteignable que dans 38 % des cas ; sous H2 et H3, elle le serait dans 98 % des cas. Ces deux hypothèses rendent le test presque incapable de détecter une anomalie : il n'est informatif que sous H1.

# In[52]:


# Constat indépendant de toute hypothèse : la Fig. 8 donne ses propres effectifs
print("Fig. 8 (entraînement, 399 cas) : 247 B + 146 M corrects = 393 ->",
      f"exactitude {100 * 393 / 399:.2f} %, erreur {100 * 6 / 399:.2f} % (l'article écrit 1,40 %)")
print("Dans la Fig. 8, la classe « positive » est bénigne (VP = 247 normaux) : la « sensibilité » publiée",
      f"(98,8 % = 247/250) est le rappel des bénins. Le taux de cancers détectés est {100 * 146 / 149:.1f} % (146/149).")
print(f"F-score d'entraînement publié 98,4 % = moyenne des F1 des deux classes ({(98.8 + 98.0) / 2:.1f}),",
      "alors que le F-score de test publié (98,8 %) est égal à l'exactitude : les deux lignes de la Table 4 ne suivent pas la même définition.")

# Table 4 (test) : compatibilité sous trois lectures possibles du protocole.
# Pour une moyenne de plis, on énumère exactement toutes les moyennes possibles de k_i / n_i
# (plis stratifiés de tailles différentes, au plus 5 erreurs par pli).
def atteignable_moyenne(v, tailles, e_max=5):
    valeurs = {0.0}
    for n, c in Counter(tailles).items():
        valeurs = {a + e / n for a in valeurs for e in range(c * e_max + 1)}
    return any(abs(100 * (1 - s / len(tailles)) - v) <= 0.05 + 1e-9 for s in valeurs)


plis = [np.bincount(y[te], minlength=2) for _, te in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y)]
hyp = {"une seule partition de test (107 B / 63 M)": lambda v, c: atteignable(v, [[170], [107], [63]][c]),
       "CV 10 plis, matrices cumulées (357 B / 212 M)": lambda v, c: atteignable(v, [[N], [357], [212]][c]),
       "CV 10 plis, moyenne des 10 plis": lambda v, c: atteignable_moyenne(
           v, [[int(p.sum()) for p in plis], [int(p[0]) for p in plis], [int(p[1]) for p in plis]][c])}
for h, f in hyp.items():
    print(f"Table 4 test, {h} : exactitude 98,8 -> {f(98.8, 0)} ; « sensibilité » 99,1 (B) -> {f(99.1, 1)} ;",
          f"« spécificité » 98,4 (M) -> {f(98.4, 2)}")

# Table 3 : dispersion publiée contre dispersion attendue
e_art = T3["test"].std()
e_bin = 100 * np.sqrt(0.988 * 0.012 / 170 * (N - 170) / (N - 1))
e_nous = res_P1.loc[res_P1["modele"] == IANN_A, "exactitude"].std()


def _iann_graine(s, tr, te):
    _silence()
    m = IANNClassifier(**IANN_FIDELE, random_state=s).fit(X[tr], y[tr])
    return 100 * np.mean(m.predict(X[te]) == y[te])


tr_f, te_f = SPLITS_P1[0]
e_fixe = np.std(Parallel(n_jobs=-1)(delayed(_iann_graine)(s, tr_f, te_f) for s in range(30)), ddof=1)
print(f"Table 3 : moyenne {T3['test'].mean():.2f} %, écart-type {e_art:.2f} pt.")
print(f"  - 30 partitions différentes : l'échantillonnage seul impose >= {e_bin:.2f} pt (hypergéométrique, p = 0,988) ; "
      f"notre IANN sur {N_P1} partitions : {e_nous:.2f} pt.")
print(f"  - partition externe FIXE, 30 graines (découpage interne + initialisation) : notre IANN varie de {e_fixe:.2f} pt.")


# **Interprétation**
# - **Constats indépendants de toute hypothèse** :
#   - Fig. 8 : 393 cas corrects sur 399 donnent une erreur de **1,50 %**, et non 1,40 %. La classe positive y est **bénigne** : la « sensibilité » de 98,8 % est le rappel des bénins ; le rappel des cancers est de 98,0 % (146/149).
#   - Table 4 : le F-score d'entraînement est la moyenne des F1 des deux classes, alors que celui du test est égal à l'exactitude. Les deux lignes n'utilisent **pas la même définition**.
# - **Table 4 (test)** : les trois valeurs sont atteignables avec une **partition unique** de 170 cas (168/170, 106/107, 62/63). Elles ne le sont pas avec des matrices cumulées sur une CV à 10 plis (357 B / 212 M), et la spécificité de 98,4 % ne l'est pas non plus comme moyenne des 10 plis. La matrice de la Table 4 correspond donc très probablement à **une seule partition de test**, malgré le titre « après validation croisée à 10 plis » ; l'article présente pourtant aussi 98,8 % comme la moyenne de 30 simulations (Table 3).
# - **Table 3** : l'écart-type publié des 30 exactitudes de test (0,26 pt) est **inhabituellement faible**, quelle que soit la lecture. Si les partitions varient, l'échantillonnage seul impose au moins 0,70 pt (notre IANN : 1,33 pt). Si la partition externe est fixe et que seules les graines varient, notre IANN varie encore de 0,70 pt. Or le code publié refait le découpage interne et l'initialisation à chaque exécution, sans graine fixée.
# - **Tables 2, 3 et 7** : 92 valeurs sur 198 sont incompatibles avec une évaluation unique sur les effectifs décrits (H1). Presque toutes deviennent compatibles s'il s'agit de moyennes non déclarées (H3).
# - **Conclusion nuancée** : ces constats **ne prouvent ni une erreur ni une fraude**. Ils montrent que le protocole est **insuffisamment documenté** pour que les résultats soient vérifiés, et que la provenance du chiffre principal (98,8 %) reste ambiguë : moyenne de 30 simulations dont on ne sait pas si les cas de test changent, et matrice de la Table 4 compatible avec une seule partition de 170 cas. Nos mesures (§ 5.2) montrent que l'IANN n'atteint cette valeur que sur une partition sur quinze : elle n'est **pas reproductible de façon robuste**.
# 
# ## 5.8 Positionnement par rapport à la littérature (Table 6 de l'article)
# 
# Les valeurs ci-dessous sont **reprises telles quelles** des publications : elles reposent sur des protocoles hétérogènes (partition unique, CV à 10 plis, sélection de variables…) et **ne sont pas directement comparables**. Seules nos propres mesures sont obtenues dans des conditions identiques. Parmi elles, les scores P2 des modèles réglés sur les 569 cas sont **optimistes** ; l'évaluation imbriquée donne la performance attendue.

# In[53]:


TABLE6 = {"Aalaei et al. 2016 (GA + ANN)": 96.50, "Salama & Abdelhalim 2012 (SMO)": 97.70,
          "Xue, Zhang & Browne 2014 (PSO)": 92.98, "Nekkaa & Boughaci 2015 (MA + SVM)": 97.88,
          "Quy et al. 2020 (APSO-NN)": 98.24, "Amrane et al. 2018 (KNN)": 97.51,
          "Abdar et al. 2020 (SV-NB-3-MetaClassifier)": 98.07, "Rahman et al. 2021 (IANN, publié)": 98.80}
# P2 : les modèles réglés sur les 569 cas sont optimistes ; l'évaluation imbriquée (P1) donne la performance attendue
nous = {f"Ce travail : {IANN_A} (P2)": resume_P2.loc[IANN_A, "exactitude"],
        **{f"Ce travail : {m} (P2, optimiste)": resume_P2.loc[m, "exactitude"] for m in ("T-MLP (Taguchi)", ENS)},
        "Ce travail : IANN réglé imbriqué (P1)": res_iann_imb["exactitude"].mean(),
        "Ce travail : Ensemble imbriqué (P1)": res_imb.loc[res_imb["modele"] == ENS_IMB, "exactitude"].mean()}
lit = pd.Series({**TABLE6, **nous}).sort_values()
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(lit.index, lit.values, color=["tab:red" if i.startswith("Ce travail") else "0.6" for i in lit.index])
for i, v in enumerate(lit.values):
    ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8)
ax.set(xlim=(92, 100), xlabel="Exactitude (%)", title="Exactitudes publiées (gris) et mesurées dans ce travail (rouge)")
fig.tight_layout()
montrer(fig, "05_litterature")


# **Constat**
# - Les valeurs de la littérature reposent sur des protocoles hétérogènes : elles ne sont **pas directement comparables** à nos mesures.
# - Notre ensemble en CV 10 × 10 (98,19 %, optimiste) est du même ordre que Quy *et al.* (98,24 %) et Abdar *et al.* (98,07 %). Sa performance attendue sans biais (97,51 %) est proche de celles d'Amrane *et al.* (97,51 %) et de Salama & Abdelhalim (97,70 %).
# - Seul le 98,80 % de l'article dépasse nettement ces valeurs, et c'est précisément le chiffre que nous ne parvenons pas à reproduire (§ 5.2 et § 5.7).

# ## 5.9 Bilan des objectifs

# In[54]:


p_ens = tests.loc[tests["comparaison"] == f"{ENS} vs {IANN_A}", "p_Holm"].iloc[0]
imb = res_imb[res_imb["modele"] == ENS_IMB]
ic_imb = ic_corrige(imb["exactitude"], RATIO_P1)
youden = res_seuil[res_seuil["regle"].str.startswith("Youden")]
r95 = tab_rejet_imb.loc[95.0]
synthese = pd.DataFrame([
    ("DSO1", "IANN reproduit : exactitude P2 / P1",
     f"{resume_P2.loc[IANN_A, 'exactitude']:.2f} % / {resume_P1.loc[IANN_A, 'exactitude_moy']:.2f} %"),
    ("DSO2", "Taguchi L9 : configuration retenue et rang dans le plan complet (81)",
     f"{libelle(CONFIG_TAGUCHI)} : rang {rang(CONFIG_TAGUCHI)}/81"),
    ("DSO3 principal", "Ensemble imbriqué - IANN réglé imbriqué (mêmes 30 partitions 399/170)",
     f"{TEST_PRINCIPAL['gain_moyen_pts']:+.2f} pt, IC 95 % [{TEST_PRINCIPAL['IC95'][0]:+.2f} ; "
     f"{TEST_PRINCIPAL['IC95'][1]:+.2f}], p = {TEST_PRINCIPAL['p_t_corrige']:.2g}"),
    ("DSO3 secondaire", "Ensemble - IANN de l'article (P2, réglages sur 569 cas : optimiste), p de Holm",
     f"{resume_P2.loc[ENS, 'exactitude'] - resume_P2.loc[IANN_A, 'exactitude']:+.2f} pt, p = {p_ens:.2g}"),
    ("DSO4", "Performance attendue (imbriquée) : exactitude [IC 95 %], sensibilité, spécificité",
     f"{imb['exactitude'].mean():.2f} % [{ic_imb[0]:.2f} ; {ic_imb[1]:.2f}], {imb['sensibilite'].mean():.2f} %, "
     f"{imb['specificite'].mean():.2f} %"),
    ("DSO4", "Seuil de Youden choisi en interne : exactitude / sensibilité sur le test",
     f"{youden['exactitude'].mean():.2f} % / {youden['sensibilite'].mean():.2f} %"),
    ("DSO4", "Rejet, couverture cible 95 % (tau fixé en interne) : couverture / exactitude des cas traités",
     f"{r95['couverture']:.1f} % / {r95['exactitude']:.2f} %"),
    ("DSO6", "XAI, fidélité : AUC de suppression, Shapley local / aléatoire (Wilcoxon)",
     f"{FIDELITE['AUC de suppression (moyenne)']['Shapley local']:.3f} / "
     f"{FIDELITE['AUC de suppression (moyenne)']['Aléatoire']:.3f}, p = {FIDELITE['p Wilcoxon local vs aléatoire']:.1e}"),
    ("DSO6", "XAI, stabilité : W de Kendall / même duo de tête", f"{W_KENDALL:.2f} / {part_top2:.0f} % des partitions"),
    ("DSO6", "XAI, contrôles : |phi| étiquettes mélangées / réel ; groupes plausibles ; fidélité du substitut",
     f"{np.mean(ratio_rand):.2f} ; {n_coherents}/{len(attendus)} ; {fid_sub.mean():.2f} %"),
    ("DSO6", "Prix de l'explicabilité : LR L1 - ensemble imbriqué (t corrigé)",
     f"{PRIX.loc['LR L1 parcimonieuse', 'écart vs ensemble (pt)']:+.2f} pt, "
     f"p = {PRIX.loc['LR L1 parcimonieuse', 'p (t corrigé)']:.2g}"),
], columns=["objectif", "indicateur", "valeur"])
synthese.to_csv(RES / "05_synthese_objectifs.csv", index=False)
display(synthese)


# **Bilan des objectifs**
# 
# | Objectif | Résultat | Statut |
# |---|---|---|
# | DSO1 Reproduire l'IANN | 96,68 % (P2) / 96,43 % (P1) ; ≥ 98,8 % sur 6,7 % des partitions seulement | Atteint (98,8 % non retrouvé) |
# | DSO2 Taguchi correct | L9 orthogonal, S/N, ANOVA, confirmation ; rang 3/81 | Atteint |
# | DSO3 Supériorité | Principale : ensemble imbriqué − IANN réglé imbriqué = +0,57 pt, IC95 [−1,01 ; +2,15], p = 0,47. Secondaire (P2, optimiste) : +1,51 pt, p de Holm = 0,11 | **Non atteint** : gain positif mais non significatif |
# | DSO4 Sans biais | Imbriquée : **97,51 %** [95,99 ; 99,03], sensibilité 94,87 %, spécificité 99,07 % ; seuil et rejet évalués en imbriqué | Atteint |
# | DSO5 Déploiement | Modèle sérialisé, rechargé et testé ; la fiche et le JSON citent le chiffre imbriqué | Atteint |
# | DSO6 Explicabilité | Shapley de groupes sur 30 partitions : fidèle (suppression locale < aléatoire sur 30/30, p = 1,9e-9), stable (W = 0,94), sensible au modèle (rapport 0,43), plausible (6/6) ; substitut fidèle à 94,3 % ; prix : LR L1 −0,35 pt (p = 0,55) | Atteint en partie : 4 critères sur 5 (substitut < 95 %) ; prix mesuré |
# 
# > **Seuil** : choisi en interne (Youden), il donne 97,53 % d'exactitude et 95,87 % de sensibilité, sans gain significatif sur le seuil 0,5, qui est conservé.
# >
# > **Rejet** : avec une couverture cible de 95 % fixée en interne, le modèle atteint 98,96 % d'exactitude sur 94,6 % des cas. Ce résultat n'est pas comparable à l'exactitude de l'article, calculée sur 100 % des cas.

# # 6. Déploiement (*Deployment*)
# 
# ## 6.1 Modèle final
# 
# Le modèle retenu, l'ensemble à vote doux, est réentraîné sur **les 569 cas**. Il est ensuite sérialisé avec `joblib`, accompagné d'un fichier de métadonnées JSON (configuration, performances estimées, versions).
# 
# Ses hyperparamètres sont ceux choisis sur les 569 cas (§ 4.4–4.6) : c'est légitime pour un modèle final, à condition d'annoncer la performance de la **procédure complète**. La performance à citer est donc celle de l'**évaluation imbriquée** (§ 5.3 : 97,51 %, IC95 corrigé 95,99–99,03). Le score P2 (98,19 %) figure dans le JSON avec un avertissement, mais il ne doit pas être cité comme performance attendue. Il ne faut pas non plus le remplacer par l'exactitude mesurée sur les données d'entraînement.

# In[55]:


modele_final = clone(NOS_MODELES[ENS]).fit(X, y)
chemin_modele = MOD / "wdbc_ensemble.joblib"
joblib.dump(modele_final, chemin_modele)
imb = res_imb[res_imb["modele"] == ENS_IMB]
ic_imb = ic_corrige(imb["exactitude"], RATIO_P1)
youden = res_seuil[res_seuil["regle"].str.startswith("Youden")]
TAU_REVUE = float(tab_rejet_imb.loc[95.0, "tau"])  # règle « à revoir » : option de rejet du § 5.5 (tau fixé en interne)
meta = {
    "modele": "VotingClassifier (vote doux) : T-MLP x5 + SVM RBF calibré + régression logistique log1p",
    "configuration_tmlp": libelle(CONFIG_TAGUCHI), "C_svm": float(C_SVM), "gamma_svm": str(GAMMA_SVM),
    "C_lr": float(C_LR), "variables": FEATURES, "classe_positive": "M (malin) = 1", "seuil_defaut": 0.5,
    # Chiffre à citer : la procédure complète (sélection + apprentissage) est évaluée sur des cas jamais vus
    "performance_attendue": {
        "protocole": (f"évaluation imbriquée sur {N_P1} partitions stratifiées 399/170 : plan de Taguchi, grilles SVM "
                      "et régression logistique refaits sur les 399 cas d'entraînement de chaque partition"),
        "exactitude": float(imb["exactitude"].mean()), "ecart_type": float(imb["exactitude"].std()),
        "IC95_corrige": [float(ic_imb[0]), float(ic_imb[1])],
        "sensibilite": float(imb["sensibilite"].mean()), "specificite": float(imb["specificite"].mean()),
        "MCC": float(imb["MCC"].mean()), "AUC": float(imb["AUC"].mean()),
    },
    "performance_optimiste_P2": {
        "avertissement": ("hyperparamètres (Taguchi, grilles SVM et régression logistique) choisis sur les 569 cas, "
                          "plis de test compris : estimation optimiste, à ne pas citer comme performance attendue"),
        "exactitude": float(resume_P2.loc[ENS, "exactitude"]),
        "IC95": [float(resume_P2.loc[ENS, "IC95_bas"]), float(resume_P2.loc[ENS, "IC95_haut"])],
        "sensibilite": float(resume_P2.loc[ENS, "sensibilite"]),
        "specificite": float(resume_P2.loc[ENS, "specificite"]),
    },
    "note_hyperparametres": ("Les hyperparamètres livrés sont ceux choisis sur les 569 cas : c'est légitime pour le "
                             "modèle final, mais sa performance attendue est celle de la procédure imbriquée."),
    "seuil_note": (f"Seuil 0,5 conservé. Un seuil de Youden choisi en interne donne {youden['exactitude'].mean():.2f} % "
                   f"d'exactitude et {youden['sensibilite'].mean():.2f} % de sensibilité en imbriqué (§ 5.5) ; "
                   "aucun seuil n'est choisi sur les données de test."),
    "regle_a_revoir": (f"« à revoir » si max(P, 1 - P) < {TAU_REVUE:.4f} : tau moyen des {len(SPLITS_P1)} partitions pour une "
                       "couverture cible de 95 %, fixé sur les données d'entraînement (§ 5.5) ; en imbriqué : "
                       f"{tab_rejet_imb.loc[95.0, 'couverture']:.1f} % des cas traités, exactitude "
                       f"{tab_rejet_imb.loc[95.0, 'exactitude']:.2f} %"),
    "entraine_sur": int(N), "versions": VERSIONS, "date": time.strftime("%Y-%m-%d %H:%M"),
}
(MOD / "wdbc_ensemble.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Modèle enregistré : {chemin_modele.relative_to(ROOT)} ({chemin_modele.stat().st_size / 1024:.0f} Ko)")
print(json.dumps(meta["performance_attendue"], indent=1, ensure_ascii=False))
print("Règle « à revoir » :", meta["regle_a_revoir"])


# **Constat**
# - Le modèle final est entraîné sur les 569 cas et enregistré dans `wdbc_ensemble.joblib` (147 Ko).
# - Le JSON indique comme **performance attendue** celle de l'évaluation imbriquée (97,51 %, IC95 corrigé 95,99–99,03). Il isole le score P2 (98,19 %) sous `performance_optimiste_P2`, avec un avertissement.
# - La règle « à revoir » déployée est l'**option de rejet évaluée sans fuite** au § 5.5 : max(P, 1 − P) < τ = 0,728 (τ moyen des 30 partitions, couverture cible 95 %).
# 

# ## 6.2 Fonction de prédiction avec contrôles d'entrée
# 
# La fonction refuse les entrées invalides : colonnes manquantes, valeurs manquantes ou valeurs négatives (impossibles pour ces mesures). Elle signale aussi **« à revoir »** les cas dont la confiance max(*p*, 1 − *p*) est inférieure à τ = `TAU_REVUE` (≈ 0,73). C'est l'option de rejet évaluée sans fuite au § 5.5 : τ est fixé sur les données d'entraînement de chaque partition (couverture cible 95 %), puis moyenné sur les 30 partitions. En évaluation imbriquée, cette règle renvoie environ 5 % des cas à un spécialiste et porte l'exactitude des cas traités à 98,96 %.

# In[56]:


def predict_diagnosis(donnees, modele=None, seuil=0.5, seuil_revue=None):
    """Prédit le diagnostic à partir des 30 variables WDBC. Renvoie P(malin), le diagnostic et un drapeau « à revoir »
    (confiance max(p, 1 - p) < seuil_revue ; par défaut TAU_REVUE, l'option de rejet évaluée au § 5.5)."""
    tau = TAU_REVUE if seuil_revue is None else seuil_revue
    if modele is None:
        modele = joblib.load(MOD / "wdbc_ensemble.joblib")
    if isinstance(donnees, dict):
        donnees = pd.DataFrame([donnees])
    if not isinstance(donnees, pd.DataFrame):
        raise TypeError("donnees doit être un DataFrame pandas ou un dictionnaire {variable: valeur}.")
    manquantes = [f for f in FEATURES if f not in donnees.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")
    Xn = donnees[FEATURES].to_numpy(dtype=float)
    if np.isnan(Xn).any():
        raise ValueError("Valeurs manquantes (NaN) détectées.")
    if (Xn < 0).any():
        raise ValueError("Valeurs négatives détectées : impossibles pour ces mesures morphologiques.")
    p = modele.predict_proba(Xn)[:, 1]
    return pd.DataFrame({"P(malin)": p.round(4), "diagnostic": np.where(p >= seuil, "M (malin)", "B (bénin)"),
                         "a_revoir": np.maximum(p, 1 - p) < tau}, index=donnees.index)


modele_recharge = joblib.load(chemin_modele)
exemples = df.loc[[0, 19] + [int(i) for i in sys_idx[:2]], FEATURES]
sortie = predict_diagnosis(exemples, modele_recharge).assign(diagnostic_reel=df.loc[exemples.index, "diagnostic"])
display(sortie)
assert np.allclose(modele_recharge.predict_proba(X), modele_final.predict_proba(X))
for essai, entree in (("colonne manquante", exemples.drop(columns="area_mean")),
                      ("valeur manquante", exemples.assign(area_mean=np.nan)),
                      ("valeur négative", exemples.assign(area_mean=-1.0)), ("mauvais type", X[:2])):
    try:
        predict_diagnosis(entree, modele_recharge)
    except (ValueError, TypeError) as e:
        print(f"Test « {essai} » : refus attendu -> {type(e).__name__} : {e}")


# **Constat**
# - Les contrôles d'entrée refusent une colonne manquante, une valeur manquante, une valeur négative et un mauvais type de données.
# - Les cas incertains sont signalés `a_revoir` (confiance < τ = 0,728) : le cas 40 (cancer, P(malin) = 0,275) est renvoyé à un spécialiste alors que le seuil 0,5 le classe bénin. Le cas 73 (cancer, P(malin) = 0,230, confiance 0,770) ne l'est **pas** : c'est l'un des cancers manqués en silence étudiés au § 5.6.6. L'effet de cette règle est mesuré en imbriqué : 98,96 % d'exactitude sur 94,6 % des cas traités.

# ## 6.3 Explication livrée avec chaque diagnostic
# 
# La fonction `expliquer_diagnostic` applique au modèle final la méthode évaluée au § 5.6 et renvoie, pour un cas :
# - P(malin), le diagnostic et la décision (« à revoir » selon la règle du § 6.2) ;
# - les **contributions des groupes cliniques** (valeurs de Shapley, 20 ordres, 50 cas de référence), avec la valeur et le percentile de la variable repère de chaque groupe ;
# - l'**indice de conflit**, qui signale des indices contradictoires (§ 5.6.6) ;
# - un **contrefactuel** : le plus petit changement d'un seul groupe qui inverserait la décision ;
# - les **5 cas les plus similaires** de la base d'apprentissage et leur diagnostic.
# 
# Elle est démontrée sur 4 cas choisis par une règle : le bénin le plus franc, le malin le plus franc, le cas le plus incertain et l'erreur systématique la plus nette. Ces cas font partie des données d'apprentissage du modèle final : la démonstration illustre le **format** de l'explication, pas sa qualité, évaluée au § 5.6 sur des cas de test. Le substitut de profondeur 3 du modèle final est aussi enregistré, comme résumé global approximatif.

# In[57]:


# Explication livrée avec chaque diagnostic, pour le modèle final (appris sur les 569 cas)
FOND_FINAL = X[np.random.default_rng(0).choice(N, B_FOND, replace=False)]
NORM_FINAL = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit(X)
KNN_FINAL = NearestNeighbors(n_neighbors=6).fit(NORM_FINAL.transform(X))
MED_CLASSE = np.array([np.median(X[y == c], axis=0) for c in (0, 1)])
_rng = np.random.default_rng(1)
_Xs = np.vstack([X] + [X * np.exp(0.1 * _rng.standard_normal(X.shape)) for _ in range(5)])
SUBSTITUT = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(_Xs, modele_final.predict(_Xs))
REGLES_SUBSTITUT = export_text(SUBSTITUT, feature_names=FEATURES, class_names=["B", "M"], decimals=3)


def expliquer_diagnostic(mesures, modele=None, n_perm=2 * N_PERM):
    """Diagnostic d'UN cas avec son explication : contributions des groupes cliniques (valeurs de Shapley, en points
    de probabilité), indice de conflit, contrefactuel (plus petit changement d'un seul groupe qui inverse la décision)
    et cas similaires de la base d'apprentissage. Les contrôles d'entrée sont ceux de predict_diagnosis."""
    modele = modele_final if modele is None else modele
    diag = predict_diagnosis(mesures, modele)
    if len(diag) != 1:
        raise ValueError("expliquer_diagnostic explique un seul cas à la fois.")
    x = (pd.DataFrame([mesures]) if isinstance(mesures, dict) else mesures)[FEATURES].to_numpy(dtype=float)[0]
    p = float(modele.predict_proba(x[None])[0, 1])
    pred = int(p >= 0.5)
    phi, base = shapley_groupes(lambda A: modele.predict_proba(A)[:, 1][:, None], x[None], FOND_FINAL, n_perm=n_perm)
    phi = phi[0, :, 0]
    contrib = pd.DataFrame({"groupe": NOMS_CL, "variable repère": [REPR[n] for n in NOMS_G],
                            "valeur": [x[FEATURES.index(REPR[n])] for n in NOMS_G],
                            "percentile": [100 * np.mean(X[:, FEATURES.index(REPR[n])] <= x[FEATURES.index(REPR[n])]) for n in NOMS_G],
                            "contribution (pts)": 100 * phi})
    contrib["sens"] = np.where(contrib["contribution (pts)"] > 0, "vers malin", "vers bénin")
    contrib = contrib.sort_values("contribution (pts)", key=np.abs, ascending=False).reset_index(drop=True)
    pos, neg = phi[phi > 0].sum(), -phi[phi < 0].sum()
    # Contrefactuel : un seul groupe rapproché du profil médian de la classe opposée
    depl = np.vstack([COL_G, np.ones((1, len(FEATURES)), dtype=bool)])
    A = x[None, None, :] + T_CF[None, :, None] * depl[:, None, :] * (MED_CLASSE[1 - pred] - x)[None, None, :]
    bascule = (modele.predict_proba(A.reshape(-1, len(FEATURES)))[:, 1].reshape(G + 1, len(T_CF)) >= 0.5) != pred
    t_star = np.where(bascule.any(axis=1), T_CF[np.argmax(bascule, axis=1)], np.inf)
    autre = "malin" if pred == 0 else "bénin"
    if np.isfinite(t_star[:G].min()):
        g = int(np.argmin(t_star[:G]))
        j = FEATURES.index(REPR[NOMS_G[g]])
        nouv = x[j] + t_star[g] * (MED_CLASSE[1 - pred][j] - x[j])
        cf = (f"la décision deviendrait « {autre} » si le groupe {NOMS_CL[g]} se rapprochait de {100 * t_star[g]:.0f} % "
              f"du profil {autre} médian ({REPR[NOMS_G[g]]} : {x[j]:.4g} -> {nouv:.4g})")
    elif np.isfinite(t_star[G]):
        cf = (f"aucun groupe seul ne fait basculer la décision : il faut rapprocher TOUT le profil de "
              f"{100 * t_star[G]:.0f} % du profil {autre} médian")
    else:
        cf = f"même le profil {autre} médian complet ne fait pas basculer la décision"
    d, v = KNN_FINAL.kneighbors(NORM_FINAL.transform(x[None]))
    garde = [(int(j), float(e)) for j, e in zip(v[0], d[0]) if e > 1e-9][:5]  # le cas lui-même est exclu s'il est dans la base
    voisins = pd.DataFrame({"cas": [j for j, _ in garde], "diagnostic": [df["diagnostic"].iloc[j] for j, _ in garde],
                            "distance": [e for _, e in garde]})
    decision = "à revoir par un spécialiste" if bool(diag["a_revoir"].iloc[0]) else diag["diagnostic"].iloc[0]
    args = [f"{r['groupe']} ({r['variable repère']} = {r['valeur']:.4g}, {r['percentile']:.0f}e percentile) "
            f"{r['contribution (pts)']:+.1f} pts {r['sens']}" for _, r in contrib.head(3).iterrows()]
    texte = (f"P(malin) = {p:.3f} (prédiction moyenne {base[0]:.2f}) -> {diag['diagnostic'].iloc[0]} ; décision : {decision}.\n"
             "Principaux arguments : " + " ; ".join(args) +
             f".\nConflit d'indices : {min(pos, neg) / (pos + neg):.2f} ; contrefactuel : {cf}.\n"
             f"Cas similaires : {', '.join(f'{c} ({dg})' for c, dg in zip(voisins['cas'], voisins['diagnostic']))}.")
    return {"P(malin)": p, "decision": decision, "contributions": contrib, "conflit": float(min(pos, neg) / (pos + neg)),
            "contrefactuel": cf, "voisins": voisins, "texte": texte}


# Démonstration sur 4 cas choisis par une règle : bénin franc, malin franc, cas le plus incertain, erreur systématique
p_final = modele_final.predict_proba(X)[:, 1]
demo = {"bénin franc": int(np.argmin(np.where(y == 0, p_final, np.inf))),
        "malin franc": int(np.argmax(np.where(y == 1, p_final, -np.inf))),
        "le plus incertain": int(np.argmin(np.abs(p_final - 0.5))),
        "erreur systématique": int(min((c for c in sys_idx if y[c] == 1), key=lambda c: p_final[c]))}
explications = {}
for titre, c in demo.items():
    e = expliquer_diagnostic(df.loc[[c], FEATURES])
    explications[titre] = (c, e)
    print(f"--- {titre} : cas {c} (diagnostic réel {df['diagnostic'].iloc[c]})\n{e['texte']}\n")

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
axes = axes.ravel()
for ax, (titre, (c, e)) in zip(axes, explications.items()):
    t6 = e["contributions"].head(6).iloc[::-1]
    ax.barh(t6["groupe"], t6["contribution (pts)"], color=np.where(t6["contribution (pts)"] > 0, PAL["M"], PAL["B"]))
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Contribution à P(malin) (points)", title=f"{titre} : cas {c} (réel {df['diagnostic'].iloc[c]})\n"
                                                           f"P(malin) = {e['P(malin)']:.3f} : {e['decision'].replace(' par un spécialiste', '')}")
    ax.title.set_fontsize(10)
    ax.tick_params(axis="y", labelsize=8)
montrer(fig, "06_explications")

fid_final = 100 * np.mean(SUBSTITUT.predict(X) == modele_final.predict(X))
print(f"Substitut du modèle final (fidélité sur les 569 cas : {fid_final:.2f} %) :\n{REGLES_SUBSTITUT}")
meta["explicabilite"] = {
    "methode": (f"valeurs de Shapley de {G} groupes de variables corrélées, masquage interventionnel par groupe, "
                f"{B_FOND} cas de référence, {2 * N_PERM} permutations antithétiques par diagnostic"),
    "groupes": {NOMS_CL[g]: GROUPES[n] for g, n in enumerate(NOMS_G)},
    "importance_globale_pts": {k: round(float(100 * v), 3) for k, v in imp_part.mean().loc[ordre_cl].items()},
    "evaluation_30_partitions": {"W_Kendall": float(W_KENDALL), "duo_de_tete_identique_%": float(part_top2),
                                 "AUC_suppression": {k: float(v) for k, v in FIDELITE["AUC de suppression (moyenne)"].items()},
                                 "p_wilcoxon_local_vs_aleatoire": float(FIDELITE["p Wilcoxon local vs aléatoire"]),
                                 "randomisation_rapport_phi": float(np.mean(ratio_rand)),
                                 "fidelite_substitut_test_%": float(fid_sub.mean())},
    "prix_explicabilite_exactitude": {k: float(v) for k, v in PRIX["exactitude"].items()},
    "substitut_profondeur_3": {"fidelite_569_cas_%": float(fid_final), "regles": REGLES_SUBSTITUT},
    "limites": ["le masquage interventionnel crée des combinaisons de groupes peu réalistes (corrélations entre groupes)",
                "les explications décrivent le modèle, pas la biologie : ce ne sont pas des liens de causalité",
                "aucune évaluation des explications par des cliniciens (évaluation centrée sur l'humain non faite)"],
}
(MOD / "wdbc_ensemble.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("Fiche JSON complétée par la rubrique « explicabilite ».")


# **Constat**
# - Pour les cas francs (547 bénin, 280 malin), les groupes principaux poussent tous dans le même sens : le conflit est faible et la décision est robuste.
# - Le cas le plus incertain (255, malin, P(malin) = 0,563) est renvoyé à un spécialiste, et l'explication dit pourquoi : les groupes se contredisent, et rapprocher la concavité de 15 % du profil bénin médian suffirait à inverser la décision.
# - Le cas 297 (malin, P(malin) = 0,154) est classé bénin sans être signalé : ses groupes ressemblent à ceux d'une tumeur bénigne, et seul un changement important de la taille (75 % du chemin vers le profil malin médian) inverserait la décision. Comme au § 5.6.6, l'explication **ne remplace pas** la vigilance clinique sur ce type de cas.
# - La rubrique `explicabilite` du JSON décrit la méthode, les groupes, l'évaluation sur 30 partitions, le prix de l'explicabilité, les règles du substitut et les limites.

# ## 6.4 Fiche du modèle (*model card*)
# 
# | Rubrique | Contenu |
# |---|---|
# | Usage prévu | Outil pédagogique et de recherche ; **aide** à la lecture des mesures FNA, jamais un diagnostic autonome |
# | Hors périmètre | Usage clinique réel (**ce n'est pas un dispositif médical** certifié) ; autres populations ou autres protocoles d'imagerie |
# | Données | WDBC, 569 cas, un seul centre (Université du Wisconsin ; jeu déposé à l'UCI en 1995), mesures issues d'une segmentation semi-manuelle |
# | Performance attendue | **Évaluation imbriquée** (30 partitions 399/170, sélection refaite sur l'entraînement) : exactitude **97,51 %** (IC95 corrigé 95,99–99,03), sensibilité 94,87 %, spécificité 99,07 %, AUC 0,995. Le score P2 de 98,19 % est optimiste (hyperparamètres choisis sur les 569 cas). Détails : `models/wdbc_ensemble.json` |
# | Comparaison | Face à un IANN réglé par la même procédure : +0,57 pt, non significatif (p = 0,47) |
# | Explicabilité | Valeurs de Shapley de 11 groupes cliniques, **évaluées** sur 30 partitions (§ 5.6) : fidèles, stables (*W* = 0,94), sensibles au modèle, plausibles ; la taille et la concavité des noyaux dominent. Chaque diagnostic est livré avec ses arguments, son indice de conflit, un contrefactuel et des cas similaires (`expliquer_diagnostic`, § 6.3 ; rubrique `explicabilite` du JSON) |
# | Limites | Petit échantillon ; pas de validation externe ; probabilités calibrées seulement de façon approximative ; quelques cas atypiques restent systématiquement mal classés (§ 5.5), dont 4 cancers d'aspect bénin **jamais signalés** « à revoir » (§ 5.6.6). Les explications décrivent le modèle, pas des causes biologiques ; elles n'ont pas été évaluées par des cliniciens ; aucun arbre de 8 règles ne résume fidèlement le modèle (94,3 % < 95 %) |
# | Recommandation | Seuil 0,5 : un seuil choisi en interne n'apporte pas de gain significatif (§ 5.5). Faire réexaminer par un spécialiste les cas « à revoir » (confiance < τ = 0,728 : 98,96 % d'exactitude sur 94,6 % des cas traités en imbriqué), en lisant leur explication : un fort conflit d'indices dit quels groupes se contredisent. Si un modèle lisible par construction est exigé, une régression logistique L1 coûte −0,35 pt, sans écart significatif (§ 5.6.4) |

# ## 6.5 Modèle de l'application de démonstration
# 
# L'application `demo_app.py` (`streamlit run demo_app.py`) montre la solution sur des cas réels. Elle ne peut pas utiliser le modèle final du § 6.1, qui a déjà vu les 569 cas : le montrer sur l'un d'eux serait trompeur. Elle utilise donc l'**ensemble imbriqué d'une seule partition P1**, appris sur 399 cas, et le montre sur les **170 cas qu'il n'a jamais vus**.
# 
# - **Choix de la partition** : même règle qu'au § 5.6.1, celle dont le test contient le plus d'erreurs systématiques. Elle est volontairement **défavorable**, pour que les échecs du modèle soient visibles.
# - **Statut des chiffres** : ce n'est pas une nouvelle estimation de la performance. Le chiffre de référence reste celui du § 5.3.
# - **Calculs** : le module `src/explication.py` reprend les fonctions des § 5.6, 6.2 et 6.3 pour que l'application n'ait pas à exécuter le notebook. La cellule suivante vérifie qu'il redonne les mêmes probabilités et les mêmes contributions que l'évaluation du § 5.6.

# In[58]:


# Modèle de démonstration : ensemble imbriqué d'une partition P1, enregistré avec ses 170 cas jamais vus
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import explication

P_DEMO = int(np.argmax([np.isin(sys_idx, te).sum() for _, te in SPLITS_P1]))
tr_d, te_d = SPLITS_P1[P_DEMO]
graine_d = GRAINES["P1"][P_DEMO]
fond_d = X[tr_d][np.random.default_rng(graine_d).choice(len(tr_d), B_FOND, replace=False)]  # mêmes cas de référence qu'au § 5.6
chemin_demo = MOD / "wdbc_demo.joblib"
joblib.dump({
    "modele": ensemble_hp(HP_IMB[P_DEMO]).fit(X[tr_d], y[tr_d]), "variables": FEATURES,
    "groupes": [{"nom": NOMS_CL[g], "variables": GROUPES[n], "repere": REPR[n]} for g, n in enumerate(NOMS_G)],
    "fond": fond_d, "tau": float(tau95[P_DEMO]), "X_app": X[tr_d], "y_app": y[tr_d], "cas_app": tr_d,
    "X_test": X[te_d], "y_test": y[te_d], "cas_test": te_d, "partition": P_DEMO, "graine": graine_d,
    "reference": {**meta["performance_attendue"],
                  "rejet": {k: float(tab_rejet_imb.loc[95.0, k]) for k in ("couverture", "exactitude", "sensibilite", "erreurs écartées %")}},
}, chemin_demo)

d_demo = explication.charger(chemin_demo)
ref_demo = XAI[P_DEMO]
temoins = np.argsort(np.abs(ref_demo["p"] - 0.5))[:5]  # les 5 cas de test les plus incertains
ecart_p_demo = np.max(np.abs(explication.proba(d_demo, X[te_d]) - ref_demo["p"]))
ecart_phi_demo = max(np.max(np.abs(explication.shapley_groupes(d_demo, X[te_d][k], N_PERM, P_DEMO)[0] - ref_demo["phi"][k])) for k in temoins)
assert max(ecart_p_demo, ecart_phi_demo) < 1e-6, (ecart_p_demo, ecart_phi_demo)
print(f"{chemin_demo.relative_to(ROOT)} : partition P1 n° {P_DEMO} (graine {graine_d}), {len(tr_d)} cas d'apprentissage, "
      f"{len(te_d)} cas jamais vus, tau = {d_demo['tau']:.3f}")
print(f"Écart max avec le § 5.6 : {ecart_p_demo:.1e} sur P(malin) ({len(te_d)} cas), {ecart_phi_demo:.1e} sur les contributions "
      f"({len(temoins)} cas les plus incertains)")

tab_demo = explication.predire(d_demo, df.loc[te_d, FEATURES]).rename_axis("cas").reset_index()
tab_demo["diagnostic réel"] = np.where(y[te_d] == 1, "malin", "bénin")
tab_demo["erreur"] = tab_demo["diagnostic"] != tab_demo["diagnostic réel"]
tab_demo.to_csv(RES / "06_demonstration.csv", index=False)
traites = tab_demo[~tab_demo["a_revoir"]]
print(f"Sur ces {len(te_d)} cas : {int(tab_demo['erreur'].sum())} erreurs ({100 * (1 - tab_demo['erreur'].mean()):.2f} % d'exactitude) ; "
      f"{len(tab_demo) - len(traites)} cas « à revoir », dont {int(tab_demo.loc[tab_demo['a_revoir'], 'erreur'].sum())} erreurs ; "
      f"{int((traites['erreur'] & (traites['diagnostic réel'] == 'malin')).sum())} cancers manqués sans alerte")
display(tab_demo[tab_demo["erreur"] | tab_demo["a_revoir"]].sort_values("P(malin)").round(3))


# **Constat**
# - Le module de l'application redonne **les mêmes probabilités et les mêmes contributions** que l'évaluation du § 5.6.
# - Sur cette partition défavorable, le modèle se trompe 5 fois sur 170 (97,06 %). Il renvoie 8 cas « à revoir », dont 2 erreurs (cas 213 et 541), et manque **3 cancers sans alerte** (cas 40, 135 et 297) : l'application permet de montrer ce que l'option de rejet rattrape et ce qu'elle ne rattrape pas.
# - La liste complète des 170 décisions est enregistrée dans `results/06_demonstration.csv`.

# # 7. Conclusion
# 
# Ce projet a appliqué CRISP-DM à l'article de Rahman et al. (2021) avec un protocole rigoureux et des chiffres réels.
# 
# 1. **Reproduction** : l'IANN de l'article obtient 96,4 à 96,7 %. Les 98,8 % annoncés ne sont atteints que sur 6,7 % des partitions. Les valeurs publiées, vérifiées contre le PDF, sont souvent incompatibles avec une évaluation unique sur les effectifs décrits (92 sur 198) : le protocole est insuffisamment documenté (des moyennes non déclarées sont possibles), sans que cela prouve une erreur ou une fraude.
# 2. **Taguchi** : avec 9 essais, le L9 trouve une configuration classée 3e sur 81, mais sa prédiction additive échoue (rang 39) à cause des interactions.
# 3. **Modèle proposé** : la performance attendue de l'ensemble, en évaluation imbriquée, est de **97,51 %** (IC95 corrigé 95,99–99,03 ; AUC 0,995). Les scores obtenus avec des hyperparamètres choisis sur les 569 cas (98,19 % en CV 10 × 10, 97,86 % sur les partitions de l'article) sont optimistes. Face à un IANN **réglé par la même procédure imbriquée** (96,94 %), l'ensemble gagne +0,57 pt, sans significativité (p = 0,47) : il est au moins aussi bon, mais sa supériorité n'est pas démontrée. L'ablation et la comparaison équitable montrent que l'essentiel de l'écart apparent (1,43 pt sur les partitions de l'article) venait du biais d'optimisation (0,35 pt) et de l'absence de réglage de l'IANN (0,51 pt : mise à l'échelle, données d'apprentissage), et non de l'architecture de l'ensemble (0,57 pt, non significatif).
# 4. **Seuil et rejet** : un seuil choisi sans regarder le test (indice de Youden) n'apporte pas de gain significatif ; le seuil 0,5 est conservé. Une option de rejet fixée en interne donne 98,96 % d'exactitude sur 94,6 % des cas, le reste étant renvoyé à un spécialiste.
# 5. **Explicabilité (XAI)** : les valeurs de Shapley de 11 groupes cliniques, évaluées sur 30 partitions, montrent que le modèle repose d'abord sur la taille et la concavité des noyaux, dans le sens attendu par la cytopathologie. Ces explications sont fidèles (test de suppression, *p* = 2e-9), stables (*W* = 0,94) et s'effondrent quand les étiquettes sont mélangées. Elles sont exploitées : les cas renvoyés au médecin sont ceux où les groupes se contredisent, et chaque diagnostic est livré avec ses arguments, un contrefactuel et des cas similaires. Elles révèlent aussi un angle mort : 4 cancers d'aspect bénin sont manqués sans être signalés. Une régression logistique L1 ferait presque aussi bien (−0,35 pt, non significatif) ; aucun arbre de 8 règles ne résume fidèlement l'ensemble.
# 
# ## 7.1 Limites
# 
# - **Taille et provenance des données** : 569 cas issus d'un seul centre. Une erreur sur 170 cas vaut 0,59 point d'exactitude, si bien que des écarts de quelques dixièmes de point ne sont pas interprétables isolément. **Aucune validation externe** n'a été faite.
# - **Reproduction de l'IANN** : `scikit-learn` n'implémente pas l'algorithme d'apprentissage par défaut de `patternnet` (gradient conjugué `trainscg`, MATLAB R2017b). Notre `IANNClassifier` en reproduit les éléments documentés : couche cachée de 15 neurones, MinMax[−1, 1], découpage 70/15/15, arrêt précoce après 6 échecs de validation, restauration de la meilleure époque. Le code publié par les auteurs est cohérent avec ces réglages, mais garde l'activation `tansig` alors que le texte parle de sigmoïde : les deux variantes ont été testées et donnent la même conclusion.
# - **Réglages non imbriqués** : les sections 4.4 à 4.6 choisissent les hyperparamètres sur les 569 cas ; les scores P1 et P2 correspondants sont optimistes (de 0,35 pt en P1). Seule l'évaluation imbriquée est citée comme performance attendue.
# - **Option de rejet** : évaluée sans fuite, elle atteint 98,96 % sur 94,6 % des cas traités, au prix d'environ 9 cas sur 170 renvoyés au médecin, dont environ 6,5 étaient bien classés. Elle se lit toujours avec la couverture.
# - **Baseline IANN** : réglé par la même procédure imbriquée que nos modèles (§ 5.4), l'IANN rattrape environ la moitié de son retard (écart ramené de 1,08 à 0,57 pt). Sa grille (24 configurations) reste plus petite que l'espace exploré pour l'ensemble ; un réglage plus large pourrait encore réduire l'écart.
# - **Plan de Taguchi** : le L9 n'estime pas les interactions. Le plan complet (§ 4.5) montre qu'elles expliquent une part notable de la variance, ce qui limite la valeur prédictive du modèle additif.
# - **Plafond de performance** : en conditions honnêtes, plusieurs familles de modèles plafonnent au même niveau, et quelques cas atypiques (§ 5.5) restent mal classés par tous les modèles.
# - **Explicabilité** : le masquage interventionnel par groupe conserve les corrélations internes aux groupes, mais crée des combinaisons peu réalistes **entre** groupes. Les valeurs de Shapley décrivent le modèle, pas des causes biologiques. Les critères d'évaluation ont été fixés par nous, et les explications n'ont **pas été évaluées par des cliniciens** : leur utilité réelle pour la décision n'est pas démontrée. Les permutations (10 par cas) donnent des contributions approchées (écart à l'exact ≤ 2,2 points).
# - **Vérification de l'article** : le verdict arithmétique dépend des dénominateurs supposés (§ 5.7). Le code publié n'entraîne qu'un réseau, sans graine fixée ni test final sur 170 cas : il ne permet pas de distinguer une erreur de moyennes non déclarées.
# 
# ## 7.2 Perspectives
# 
# 1. **Validation externe** sur d'autres cohortes (par exemple BreakHis ou CBIS-DDSM après extraction de caractéristiques comparables).
# 2. **Seuil adapté au coût clinique** des faux négatifs, fixé avec des cliniciens et validé sur des données externes (sur WDBC, le seuil de Youden choisi en interne n'apporte pas de gain), avec une calibration isotone évaluée par score de Brier.
# 3. Plans de Taguchi **avec interactions** (L27) ou optimisation bayésienne, comparés au plan complet.
# 4. **Quantification de l'incertitude** (prédiction conforme) pour orienter automatiquement les cas douteux vers un spécialiste.
# 5. Comparaison avec des modèles de *gradient boosting* récents et une sélection de variables stable.
# 6. Valeurs de Shapley **conditionnelles** (Aas, Jullum & Løland, 2021), qui respectent aussi les corrélations entre groupes, et **évaluation des explications par des cliniciens** (Doshi-Velez & Kim, 2017) : mesurer si elles améliorent leurs décisions, en particulier sur les cas à fort conflit d'indices.
# 
# ## 7.3 Références
# 
# **Article de référence**
# - Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021). Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer. *PeerJ Computer Science*, *7*, e344. https://doi.org/10.7717/peerj-cs.344 (Accès libre, licence CC BY 4.0.)
# 
# **Jeu de données (dataset)**
# - Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (Jeu de données déposé à l'UCI en novembre 1995, licence CC BY 4.0.)
# - Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE 1905, Biomedical Image Processing and Biomedical Visualization*, 861–870. https://doi.org/10.1117/12.148698
# - Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from image-processed nuclear features of fine needle aspirates. *Cancer Letters*, *77*(2–3), 163–171. https://doi.org/10.1016/0304-3835(94)90099-X
# 
# **Contexte médical**
# - Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R. L., Soerjomataram, I., & Jemal, A. (2024). Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA: A Cancer Journal for Clinicians*, *74*(3), 229–263. https://doi.org/10.3322/caac.21834
# - Organisation mondiale de la santé (2024). *Cancer du sein : aide-mémoire*. OMS. https://www.who.int/news-room/fact-sheets/detail/breast-cancer
# 
# **Travaux connexes sur WDBC**
# - Örkcü, H. H., & Bal, H. (2011). Comparing performances of backpropagation and genetic algorithms in the data classification. *Expert Systems with Applications*, *38*(4), 3703–3709. https://doi.org/10.1016/j.eswa.2010.09.028
# - Salama, G., & Abdelhalim, M. Z. M. (2012). Breast cancer diagnosis on three different datasets using multi-classifiers. *International Journal of Computer and Information Technology*, *1*(1), 36–43.
# - Malmir, H., Farokhi, F., & Sabbaghi-Nadooshan, R. (2013). Optimization of data mining with evolutionary algorithms for cloud computing application. *ICCKE 2013*, 343–347. IEEE. https://doi.org/10.1109/ICCKE.2013.6682821
# - Koyuncu, H., & Ceylan, R. (2013). Artificial neural network based on rotation forest for biomedical pattern classification. *36th International Conference on Telecommunications and Signal Processing (TSP)*, 581–585. IEEE. https://doi.org/10.1109/TSP.2013.6614001
# - Zheng, B., Yoon, S. W., & Lam, S. S. (2014). Breast cancer diagnosis based on feature extraction using a hybrid of K-means and support vector machine algorithms. *Expert Systems with Applications*, *41*(4), 1476–1482. https://doi.org/10.1016/j.eswa.2013.08.044
# - Xue, B., Zhang, M., & Browne, W. N. (2014). Particle swarm optimisation for feature selection in classification: Novel initialisation and updating mechanisms. *Applied Soft Computing*, *18*, 261–276. https://doi.org/10.1016/j.asoc.2013.09.018
# - Nekkaa, M., & Boughaci, D. (2015). A memetic algorithm with support vector machine for feature selection and classification. *Memetic Computing*, *7*(1), 59–73. https://doi.org/10.1007/s12293-015-0153-2
# - Aalaei, S., Shahraki, H., Rowhanimanesh, A., & Eslami, S. (2016). Feature selection using genetic algorithm for breast cancer diagnosis: experiment on three different datasets. *Iranian Journal of Basic Medical Sciences*, *19*(5), 476–482. https://pmc.ncbi.nlm.nih.gov/articles/PMC4923467/
# - Chaurasia, V., & Pal, S. (2017). A novel approach for breast cancer detection using data mining techniques. *International Journal of Innovative Research in Computer and Communication Engineering*, *2*(1), 17.
# - Amrane, M., Oukid, S., Gagaoua, I., & Ensari, T. (2018). Breast cancer classification using machine learning. *2018 Electric Electronics, Computer Science, Biomedical Engineerings' Meeting (EBBT)*, 1–4. IEEE. https://doi.org/10.1109/EBBT.2018.8391453
# - Idri, A., El Ouassif, B., Hosni, M., & Abnane, I. (2020). Assessing the impact of parameters tuning in ensemble based breast cancer classification. *Health and Technology*, *10*(5), 1239–1255. https://doi.org/10.1007/s12553-020-00453-2 (Citée « Ali, Hosni & Abnane (2020) » dans l'article de référence.)
# - Abdar, M., Zomorodi-Moghadam, M., Zhou, X., Gururajan, R., Tao, X., Barua, P. D., & Gururajan, R. (2020). A new nested ensemble technique for automated diagnosis of breast cancer. *Pattern Recognition Letters*, *132*, 123–131. https://doi.org/10.1016/j.patrec.2018.11.004
# - Jijitha, S., & Amudha, T. (2020). Breast cancer prognosis using machine learning techniques and genetic algorithm: experiment on six different datasets. In *Evolutionary Computing and Mobile Sustainable Networks*, 703–711. Springer. https://doi.org/10.1007/978-981-15-5258-8_65
# - Thiyagarajan, S., Chakravarthy, T., & Arivoli, P. V. (2020). Diagnosing breast cancer with machine learning algorithms. *International Journal of Life Science and Pharma Research*, SP-07, 42.
# - Quy, H. D., Van Kien, C., Anh, H. P. H., & Son, N. N. (2020). Machine learning-based evolutionary neural network approach applied in breast cancer tumor classification. In *International Conference on Green Technology and Sustainable Development (GTSD 2020)*, 72–83. Springer. https://doi.org/10.1007/978-3-030-62324-1_7
# 
# **Méthode de Taguchi et réseaux de neurones**
# - Phadke, M. S. (1989). *Quality Engineering Using Robust Design*. Prentice Hall.
# - Wu, Y., & Wu, A. (2000). *Taguchi Methods for Robust Design*. ASME Press. https://doi.org/10.1115/1.801578
# - Taguchi, G., Chowdhury, S., & Wu, Y. (2005). *Taguchi's Quality Engineering Handbook*. Wiley. https://doi.org/10.1002/9780470258354
# - Plackett, R. L., & Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika*, *33*(4), 305–325. https://doi.org/10.1093/biomet/33.4.305
# - Khaw, J. F. C., Lim, B. S., & Lim, L. E. N. (1995). Optimal design of neural networks using the Taguchi method. *Neurocomputing*, *7*(3), 225–245. https://doi.org/10.1016/0925-2312(94)00013-I
# - Peterson, G. E., St. Clair, D. C., Aylward, S. R., & Bond, W. E. (1995). Using Taguchi's method of experimental design to control errors in layered perceptrons. *IEEE Transactions on Neural Networks*, *6*(4), 949–961. https://doi.org/10.1109/72.392257
# - Yang, S. M., & Lee, G. S. (1999). Neural network design by using Taguchi method. *Journal of Dynamic Systems, Measurement, and Control*, *121*(3), 560–563. https://doi.org/10.1115/1.2802515
# - Packianather, M. S., Drake, P. R., & Rowlands, H. (2000). Optimizing the parameters of multilayered feedforward neural networks through Taguchi design of experiments. *Quality and Reliability Engineering International*, *16*(6), 461–473. https://doi.org/10.1002/1099-1638(200011/12)16:6%3C461::AID-QRE341%3E3.0.CO;2-G
# - Kim, Y.-S., & Yum, B.-J. (2004). Robust design of multilayer feedforward neural networks: an experimental approach. *Engineering Applications of Artificial Intelligence*, *17*(3), 249–263. https://doi.org/10.1016/j.engappai.2003.12.005
# - Tortum, A., Yayla, N., Çelik, C., & Gökdağ, M. (2007). The investigation of model selection criteria in artificial neural networks by the Taguchi method. *Physica A: Statistical Mechanics and its Applications*, *386*(1), 446–468. https://doi.org/10.1016/j.physa.2007.07.064
# 
# **Processus, modèles et prétraitement**
# - Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
# - Yeo, I.-K., & Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, *87*(4), 954–959. https://doi.org/10.1093/biomet/87.4.954
# - Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980
# - Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, *45*(1–3), 503–528. https://doi.org/10.1007/BF01589116
# - Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, 61–74. MIT Press.
# - Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*, *16*(1), 41–46. https://doi.org/10.1109/TIT.1970.1054406
# - Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, *3*(1), 32–35. https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3
# 
# **Évaluation et tests statistiques**
# - Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, *7*, 91. https://doi.org/10.1186/1471-2105-7-91
# - Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, *11*, 2079–2107. https://jmlr.org/papers/v11/cawley10a.html
# - Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, *52*(3), 239–281. https://doi.org/10.1023/A:1024068626366
# - Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004), LNCS 3056*, 3–12. Springer. https://doi.org/10.1007/978-3-540-24775-3_3
# - Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, *10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197
# - Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, *7*, 1–30. https://jmlr.org/papers/v7/demsar06a.html
# - Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, *6*(2), 65–70. https://www.jstor.org/stable/4615733
# - Chicco, D., & Jurman, G. (2020). The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. *BMC Genomics*, *21*, 6. https://doi.org/10.1186/s12864-019-6413-7
# - Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, *1*(6), 80–83. https://doi.org/10.2307/3001968
# - Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics*, *18*(1), 50–60. https://doi.org/10.1214/aoms/1177730491
# - Kendall, M. G., & Babington Smith, B. (1939). The problem of m rankings. *The Annals of Mathematical Statistics*, *10*(3), 275–287. https://doi.org/10.1214/aoms/1177732186
# 
# **Explicabilité (XAI)**
# - Shapley, L. S. (1953). A value for n-person games. In *H. W. Kuhn & A. W. Tucker (Eds.), Contributions to the Theory of Games II*, 307–317. Princeton University Press. https://doi.org/10.1515/9781400881970-018
# - Castro, J., Gómez, D., & Tejada, J. (2009). Polynomial calculation of the Shapley value based on sampling. *Computers & Operations Research*, *36*(5), 1726–1730. https://doi.org/10.1016/j.cor.2008.04.004
# - Štrumbelj, E., & Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems*, *41*(3), 647–665. https://doi.org/10.1007/s10115-013-0679-x
# - Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774. https://arxiv.org/abs/1705.07874
# - Jullum, M., Redelmeier, A., & Aas, K. (2021). *groupShapley: Efficient prediction explanation with Shapley values for feature groups*. arXiv:2106.12228. https://arxiv.org/abs/2106.12228
# - Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. *Artificial Intelligence*, *298*, 103502. https://doi.org/10.1016/j.artint.2021.103502
# - Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A. (2008). Conditional variable importance for random forests. *BMC Bioinformatics*, *9*, 307. https://doi.org/10.1186/1471-2105-9-307
# - Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, *31*, 82. https://doi.org/10.1007/s11222-021-10057-z
# - Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems*, *31*. https://arxiv.org/abs/1810.03292
# - Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE Transactions on Neural Networks and Learning Systems*, *28*(11), 2660–2673. https://doi.org/10.1109/TNNLS.2016.2599820
# - Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *British Machine Vision Conference (BMVC)*. https://arxiv.org/abs/1806.07421
# - Craven, M. W., & Shavlik, J. W. (1996). Extracting tree-structured representations of trained networks. *Advances in Neural Information Processing Systems*, *8*, 24–30. https://papers.nips.cc/paper/1995/hash/45f31d16b1058d586fc3be7207b58053-Abstract.html
# - Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law & Technology*, *31*(2), 841–887. https://arxiv.org/abs/1711.00399
# - Doshi-Velez, F., & Kim, B. (2017). *Towards a rigorous science of interpretable machine learning*. arXiv:1702.08608. https://arxiv.org/abs/1702.08608
# - Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, *1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x
# 
# **Documentations techniques et logiciels**
# - Python Software Foundation (2026). *Python 3.12 documentation* (version 3.12.16). https://docs.python.org/3.12/
# - Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830. https://scikit-learn.org/stable/
# - Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, *18*(17), 1–5. https://imbalanced-learn.org/stable/
# - Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96. https://doi.org/10.25080/Majora-92bf1922-011
# - Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, *585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2
# - Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, *17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2
# - McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a
# - Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, *9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
# - Waskom, M. L. (2021). seaborn: statistical data visualization. *Journal of Open Source Software*, *6*(60), 3021. https://doi.org/10.21105/joss.03021
# - Joblib developers (2026). *Joblib: running Python functions as pipeline jobs* (version 1.6.0). https://joblib.readthedocs.io/en/stable/
# - SHAP contributors (2026). *SHAP documentation* (version 0.54.1). https://shap.readthedocs.io/en/latest/
# - pypdf contributors (2026). *pypdf documentation* (version 7.2.0). https://pypdf.readthedocs.io/en/stable/
# - Snowflake Inc. (2026). *Streamlit documentation* (version 1.68.0). https://docs.streamlit.io/
# - Kluyver, T., et al. (2016). Jupyter Notebooks – a publishing format for reproducible computational workflows. In *Positioning and Power in Academic Publishing*. IOS Press. https://doi.org/10.3233/978-1-61499-649-1-87
# 
# # Annexes
# 
# ## Annexe A : correspondance notebook ↔ rapport
# 
# | Section du rapport | Section du notebook |
# |---|---|
# | 1. Introduction | 1.1, 1.5 |
# | 2. État de l'art | 1.2–1.4, 5.7, 5.8 |
# | 3. Méthodologie : approche, algorithmes et choix | 4.1, 4.4, 4.8, 5.6.2 |
# | 3. Méthodologie : phases de CRISP-DM | 1 (métier), 2 (données), 3 (préparation), 4 (modélisation), 5 (évaluation), 6 (déploiement) |
# | 4. Conclusion | 7 |
# | 5. Références bibliographiques | 7.3 |
# 
# ## Annexe B : reproductibilité

# In[59]:


print(f"Durée totale d'exécution : {(time.time() - T0) / 60:.1f} min ({'RAPIDE' if RAPIDE else 'COMPLET'})")
print("Graines :", {k: (f"{v[0]}..{v[-1]}" if isinstance(v, list) else v) for k, v in GRAINES.items()})
print("Versions :", VERSIONS)
for dossier in (FIG, RES, MOD):
    fichiers = sorted(p.name for p in dossier.iterdir() if p.is_file())
    print(f"{dossier.name}/ ({len(fichiers)} fichiers) :", ", ".join(fichiers))


# **Constat**
# - L'exécution complète dure 10,1 minutes sur un ordinateur portable à 8 cœurs.
# - Les graines, les versions des bibliothèques, 32 figures et 32 tableaux de résultats sont enregistrés : le travail est **reproductible**.
