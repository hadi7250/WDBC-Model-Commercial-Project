# Diagnostic du cancer du sein (WDBC) : réseau de neurones et méthode de Taguchi, selon CRISP-DM

Projet de Machine Learning réalisé à **ESPRIT**.

Le projet part de l'article de Rahman *et al.* (2021), *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer* ([PeerJ Computer Science 7:e344](https://doi.org/10.7717/peerj-cs.344)). Il fait trois choses :

1. il **reproduit** le réseau de neurones de l'article et vérifie ses résultats avec une évaluation plus stricte ;
2. il **propose un système** qui prédit si une tumeur est maligne ou bénigne, à partir de 30 mesures calculées sur l'image d'une cytoponction (prélèvement à l'aiguille fine) ;
3. il **explique chaque réponse** et renvoie les cas douteux au médecin.

> **Prototype académique.** Ce système n'est pas un dispositif médical et ne doit pas servir à poser un diagnostic.

## 1. Contenu du dossier

| Livrable demandé | Où le trouver |
|---|---|
| Rapport final (PDF) | `1_Rapport/Rapport_final_WDBC_Raouafi.pdf` |
| Code source complet | `2_Code/WDBC_CRISP_DM.ipynb` (notebook déjà exécuté, avec tous ses résultats) |
| Présentation finale (PowerPoint) | `3_Presentation/Presentation_finale_WDBC_Raouafi.pptx` |
| Références des données et des ressources | `4_References/REFERENCES.md`, et `references.bib` au format BibTeX |
| README : installation et exécution | ce fichier |

Le code est organisé ainsi :

```
2_Code/
├── WDBC_CRISP_DM.ipynb    notebook principal : les 6 phases de CRISP-DM
├── demo_app.py            application de démonstration (Streamlit)
├── webapp.py              site web académique (Flask), sans compte ni stockage
├── templates/             pages HTML du site (vue d'ensemble, démonstration, validation)
├── tests/                 tests ciblés des routes Flask et de la validation des mesures
├── requirements.txt       bibliothèques Python, avec les versions testées
├── src/
│   ├── wdbc_crisp_dm.py   même code que le notebook, au format script Python
│   └── explication.py     calcul des explications affichées par l'application
├── data/                  jeu de données WDBC et sa description officielle
├── docs/                  article étudié et code MATLAB publié par ses auteurs
├── models/                modèles entraînés (.joblib) et fiche du modèle final (.json)
├── figures/               32 figures produites par le notebook
├── results/               32 tableaux de résultats (CSV) produits par le notebook
└── .streamlit/            réglages d'affichage de l'application (dossier caché)
```

Le dossier `3_Presentation/captures_demo/` contient des captures de l'application. Elles servent de secours si la démonstration en direct est impossible.

## 2. Installation

Il faut **Python 3.12**, une connexion Internet et environ 1 Go d'espace disque. Les bibliothèques demandées ne fonctionnent pas avec une version plus ancienne de Python.

**macOS ou Linux** (terminal ouvert dans le dossier du projet) :

```bash
cd 2_Code
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows** (PowerShell ouvert dans le dossier du projet) :

```powershell
cd 2_Code
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Le projet a été testé sous macOS avec Python 3.12.16.

## 3. Exécution

Toutes les commandes se lancent depuis le dossier `2_Code`, avec l'environnement activé.

### Application de démonstration

```bash
streamlit run demo_app.py
```

La page s'ouvre dans le navigateur, à l'adresse http://localhost:8501. Pour arrêter l'application : `Ctrl + C` dans le terminal. Le modèle est fourni déjà entraîné : il n'est pas nécessaire d'exécuter le notebook avant.

L'onglet **« Un cas »** propose quatre scénarios prêts à montrer :

| Scénario | Ce qu'il montre |
|---|---|
| Décision nette : malin | une réponse sûre, avec ses raisons et les cas connus les plus proches |
| Décision nette : bénin | la même chose pour une tumeur bénigne |
| Cas douteux, renvoyé au médecin | le modèle hésite et le signale |
| Angle mort : cancer manqué sans alerte | une erreur que le modèle ne voit pas |

L'onglet **« Un lot de cas »** traite un fichier CSV entier ; un exemple de 170 cas peut y être téléchargé. L'onglet **« Performance et limites »** rappelle ce que l'on peut attendre du modèle.

### Site web académique (Flask)

Le site web présente le projet, propose une démonstration interactive et la page de validation. Il réutilise le modèle et les explications de `src/explication.py` ; il n'enregistre aucune donnée saisie.

```bash
python webapp.py
```

Ouvrir ensuite http://127.0.0.1:5000 dans le navigateur. Pour arrêter le site : `Ctrl + C` dans le terminal.

#### Lanceur en un clic (VS Code)

Le fichier `2_Code/lancer_tout.py` fait tout à votre place : il vérifie Python 3.12, crée l'environnement local `.venv` si besoin, installe `requirements.txt` (ou le met à jour si le fichier a changé), démarre `webapp.py`, attend que le site réponde, puis ouvre http://127.0.0.1:5000 dans le navigateur.

Dans VS Code : ouvrir `2_Code/lancer_tout.py`, puis cliquer sur le bouton **Run Python File** (triangle en haut à droite). Le terminal reste ouvert et affiche l'état du site. `Ctrl + C` arrête seulement le site démarré par le lanceur.

- **Le site tourne déjà** sur le port 5000 : le lanceur ouvre le navigateur et laisse le site en marche ; `Ctrl + C` n'arrête pas ce site.
- **Le port 5000 est occupé** par un autre programme : le lanceur s'arrête avec un message. Choisir un autre port en définissant `WDBC_PORT`, par exemple `WDBC_PORT=5001` (macOS, Linux) ou `$env:WDBC_PORT="5001"` (PowerShell), puis relancer. Le lanceur affiche la bonne adresse.
- **Python 3.12 est introuvable** : le lanceur s'arrête et indique où installer Python 3.12. L'interpréteur choisi dans VS Code pour ouvrir `lancer_tout.py` peut être une autre version : le lanceur cherche lui-même Python 3.12.
- Le lanceur ne démarre ni Streamlit ni aucun autre service.

- `/` : vue d'ensemble du projet et du jeu de données ;
- `/demo` : quatre cas prêts à montrer, un cas de test parmi 170, les 30 mesures modifiables, et les explications par groupe ;
- `/validation` : performance de l'évaluation imbriquée et limites.

Sur la page **Démonstration** :

- Les 30 mesures sont rangées en 10 familles repliables (rayon, texture, périmètre…). Un clic sur une famille ouvre ses trois valeurs : moyenne, erreur type et « pire ». Le bouton **Tout ouvrir / Tout replier** agit sur les 10 familles. La validation des mesures ne change pas.
- Le bouton **Démarrer la visite guidée** lance un mode présentation facultatif en quatre étapes : décision nette bénigne, décision nette maligne, cas douteux « à revoir », puis angle mort (cancer manqué sans alerte). Chaque étape charge le scénario et indique ce que le public doit remarquer.
- En visite guidée, l'étiquette connue du jeu de test reste cachée. Le public peut choisir « Bénin » ou « Malin », puis cliquer sur **Révéler l'étiquette connue** pour voir l'étiquette et si son estimation était correcte.
- Hors visite guidée, l'étiquette connue s'affiche comme avant. Dès qu'une mesure est modifiée, l'étiquette connue est masquée et ne s'applique plus.

Pour lancer les tests ciblés du site :

```bash
python -m unittest discover -s tests -v
```

### Notebook

```bash
jupyter notebook WDBC_CRISP_DM.ipynb
```

Les résultats sont déjà affichés : il suffit de lire. Pour tout recalculer, choisir *Kernel > Restart Kernel and Run All Cells*, ou lancer :

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 WDBC_CRISP_DM.ipynb
```

- **Durée** : 10 à 12 minutes sur un ordinateur à 8 cœurs.
- **Reproductibilité** : les graines aléatoires sont fixées. Une seconde exécution complète, sur le même ordinateur, a redonné exactement les mêmes tableaux et les mêmes modèles. Sur un autre ordinateur, de très petits écarts restent possibles.
- **Attention** : ce calcul remplace les fichiers de `figures/`, `results/` et `models/`.

Le script `python src/wdbc_crisp_dm.py` fait exactement le même calcul, sans ouvrir de notebook.

### Vérification rapide du code

Un mode allégé (environ 2 minutes) vérifie que tout fonctionne. Il répète moins les calculs : ses chiffres ne doivent **pas** être cités. Comme il remplace aussi les résultats fournis, il faut le lancer **dans une copie du dossier `2_Code`**.

```bash
WDBC_RAPIDE=1 python src/wdbc_crisp_dm.py              # macOS, Linux
```

```powershell
$env:WDBC_RAPIDE="1"; python src/wdbc_crisp_dm.py      # Windows
```

## 4. Résultats principaux

Chaque modèle est évalué sur 30 partages au hasard des données : 399 cas pour apprendre, 170 cas pour tester. Les réglages sont choisis sur les 399 cas d'apprentissage seulement.

| Modèle | Exactitude (moyenne ± écart-type) | Sensibilité (cancers détectés) |
|---|---|---|
| **Système proposé** : vote de trois modèles | **97,51 % ± 1,10** (IC à 95 % : 95,99 à 99,03) | 94,87 % |
| Réseau de l'article, réglé avec la même méthode | 96,94 % ± 1,27 | 94,76 % |
| Réseau de l'article, avec les réglages publiés | 96,43 % ± 1,33 | 93,54 % |

- **Supériorité non démontrée.** L'écart entre le système proposé et le réseau réglé (+0,57 point) n'est pas statistiquement significatif (p = 0,47).
- **Le résultat de l'article n'est pas retrouvé en moyenne.** L'article annonce 98,8 %. Le réseau reproduit n'atteint cette valeur que pour 2 partages sur 30.
- **Le système sait se taire.** S'il peut renvoyer les cas douteux au médecin, il répond pour 94,65 % des cas, avec 98,96 % d'exactitude.
- **Taguchi fait gagner du temps.** 9 essais suffisent au lieu de 81, et la configuration trouvée est classée 3e sur 81.
- **Les explications sont évaluées.** Elles remplissent 4 des 5 critères de qualité fixés à l'avance.

L'analyse complète est dans le rapport et dans le notebook.

## 5. Données

- **Jeu de données** : Breast Cancer Wisconsin (Diagnostic), dit WDBC. Il contient 569 cas (357 bénins, 212 malins) et 30 mesures par cas.
- **Source** : UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B.
- **Licence** : CC BY 4.0.
- **Fichier fourni** : `2_Code/data/wdbc.data`, non modifié. S'il est absent, le notebook le télécharge depuis l'UCI.
- **Empreinte SHA-256** : `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`.

Les références complètes (article, travaux connexes, méthodes, logiciels) sont dans `4_References/REFERENCES.md`.

## 6. Réutiliser le modèle final

Le modèle final est entraîné sur les 569 cas. Depuis le dossier `2_Code` :

```python
import joblib
import pandas as pd

modele = joblib.load("models/wdbc_ensemble.joblib")
donnees = pd.read_csv("data/wdbc.data", header=None)
mesures = donnees.iloc[:, 2:].to_numpy()         # les 30 mesures, dans l'ordre de data/wdbc.names
p_malin = modele.predict_proba(mesures)[:, 1]    # probabilité que la tumeur soit maligne
```

Ce modèle a déjà vu ces 569 cas. L'exactitude calculée sur eux est donc trop flatteuse : la performance à attendre sur un nouveau cas est celle de la section 4.

La fiche `models/wdbc_ensemble.json` décrit le modèle : réglages, performance attendue, règle de renvoi au médecin et versions des bibliothèques.

## 7. Limites

- Les 569 cas viennent d'un seul hôpital et datent d'avant 1995. Le système n'a pas été testé sur les données d'un autre hôpital.
- Quatre cancers d'aspect bénin sont manqués sans alerte. Une réponse « bénin » n'exclut donc pas un cancer.
- Les explications décrivent le fonctionnement du modèle, pas les causes de la maladie. Aucun médecin ne les a évaluées.

## 8. En cas de problème

| Problème | Solution |
|---|---|
| La commande `python3.12` (ou `py -3.12`) est introuvable | Installer Python 3.12 depuis https://www.python.org/downloads/ |
| Windows refuse d'activer l'environnement | Lancer `Set-ExecutionPolicy -Scope Process Bypass`, puis réessayer |
| La commande `streamlit` ou `jupyter` est introuvable | Activer d'abord l'environnement (section 2) |
| Le port 8501 est déjà utilisé | `streamlit run demo_app.py --server.port 8502` |
| Le lanceur ne trouve pas Python 3.12 | Installer Python 3.12 depuis https://www.python.org/downloads/ (Windows : cocher « Add python.exe to PATH »), rouvrir VS Code, puis relancer `lancer_tout.py` |
| Le port 5000 est déjà utilisé par un autre programme | Définir `WDBC_PORT` (par exemple `5001`) avant de lancer `lancer_tout.py` |
