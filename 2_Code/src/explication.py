"""Prédiction et explication d'un diagnostic WDBC, utilisées par l'application de démonstration (demo_app.py).

Ce module reprend les calculs des § 5.6, 6.2 et 6.3 du notebook WDBC_CRISP_DM.ipynb. Le § 6.5 du notebook crée le
fichier models/wdbc_demo.joblib et vérifie que ce module donne les mêmes résultats que l'évaluation.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEUIL = 0.5
PAS_CONTREFACTUEL = np.linspace(0.05, 1, 20)


def charger(chemin):
    """Charge le fichier de démonstration et prépare les éléments déduits des cas d'apprentissage."""
    d = joblib.load(chemin)
    d["masque_groupes"] = np.array([[v in g["variables"] for v in d["variables"]] for g in d["groupes"]])
    d["medianes"] = np.array([np.median(d["X_app"][d["y_app"] == c], axis=0) for c in (0, 1)])
    d["normalisation"] = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit(d["X_app"])
    d["voisins"] = NearestNeighbors(n_neighbors=5).fit(d["normalisation"].transform(d["X_app"]))
    return d


def valider(d, mesures):
    """Contrôle les entrées et renvoie le tableau (cas x 30 variables) dans l'ordre attendu par le modèle."""
    if isinstance(mesures, dict):
        mesures = pd.DataFrame([mesures])
    if not isinstance(mesures, pd.DataFrame):
        raise TypeError("Les mesures doivent être un DataFrame pandas ou un dictionnaire {variable: valeur}.")
    manquantes = [v for v in d["variables"] if v not in mesures.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {', '.join(manquantes)}")
    if mesures.empty:
        raise ValueError("Le tableau ne contient aucun cas.")
    try:
        X = mesures[d["variables"]].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Certaines mesures ne sont pas des nombres.") from None
    if not np.isfinite(X).all():
        raise ValueError("Certaines mesures sont manquantes ou infinies.")
    if (X < 0).any():
        raise ValueError("Certaines mesures sont négatives, ce qui est impossible pour ces variables.")
    return X


def proba(d, X):
    """P(malin) de chaque ligne de X."""
    return d["modele"].predict_proba(X)[:, 1]


def predire(d, mesures):
    """P(malin), diagnostic proposé et drapeau « à revoir » (confiance max(p, 1 - p) < tau) pour un ou plusieurs cas."""
    p = proba(d, valider(d, mesures))
    index = mesures.index if isinstance(mesures, pd.DataFrame) else None
    return pd.DataFrame({"P(malin)": p, "diagnostic": np.where(p >= SEUIL, "malin", "bénin"),
                         "a_revoir": np.maximum(p, 1 - p) < d["tau"]}, index=index)


def shapley_groupes(d, x, n_perm=20, graine=0):
    """Contribution de chaque groupe de variables corrélées à P(malin) (valeurs de Shapley) et valeur de base.

    Un groupe absent prend les valeurs d'un cas de référence, toutes ses variables venant du même cas. Les
    permutations sont antithétiques : la somme des contributions vaut exactement P(malin) - valeur de base."""
    G, fond, cols = len(d["groupes"]), d["fond"], d["masque_groupes"]
    rng, perms = np.random.default_rng(graine), []
    for _ in range(max(1, n_perm // 2)):
        q = rng.permutation(G)
        perms += [q, q[::-1]]
    coalitions = np.zeros((len(perms), G - 1, G), dtype=bool)
    for a, q in enumerate(perms):
        for k in range(1, G):
            coalitions[a, k - 1, q[:k]] = True
    present = (coalitions.reshape(-1, G).astype(int) @ cols.astype(int)) > 0
    melanges = np.where(present[:, None, :], x[None, None, :], fond[None, :, :])
    v = proba(d, melanges.reshape(-1, len(x))).reshape(len(present), len(fond)).mean(axis=1).reshape(len(perms), G - 1)
    base = float(proba(d, fond).mean())
    chaine = np.column_stack([np.full(len(perms), base), v, np.full(len(perms), proba(d, x[None])[0])])
    phi = np.zeros(G)
    for q, gains in zip(perms, np.diff(chaine, axis=1)):
        phi[q] += gains
    return phi / len(perms), base


def deplacer(d, x, indice_groupe, t, classe):
    """Rapproche un groupe de variables (ou tout le profil si indice_groupe est None) du profil médian d'une classe."""
    colonnes = np.ones(len(x), dtype=bool) if indice_groupe is None else d["masque_groupes"][indice_groupe]
    return x + t * colonnes * (d["medianes"][classe] - x)


def contrefactuel(d, x):
    """Plus petit déplacement d'UN groupe vers le profil médian de la classe opposée qui inverse la décision."""
    pred = int(proba(d, x[None])[0] >= SEUIL)
    cible, G = 1 - pred, len(d["groupes"])
    essais = np.array([deplacer(d, x, g, t, cible) for g in [*range(G), None] for t in PAS_CONTREFACTUEL])
    bascule = (proba(d, essais).reshape(G + 1, -1) >= SEUIL) != pred
    t_min = np.where(bascule.any(axis=1), PAS_CONTREFACTUEL[np.argmax(bascule, axis=1)], np.inf)
    autre = "malin" if cible else "bénin"
    if np.isfinite(t_min[:G].min()):
        g = int(np.argmin(t_min[:G]))
        repere = d["groupes"][g]["repere"]
        j = d["variables"].index(repere)
        avant, apres = x[j], deplacer(d, x, g, t_min[g], cible)[j]
        texte = (f"La décision deviendrait « {autre} » si le groupe {d['groupes'][g]['nom']} se rapprochait de "
                 f"{100 * t_min[g]:.0f} % du profil {autre} médian ({repere} : {avant:.4g} → {apres:.4g}).")
        return {"texte": texte, "groupe": g, "t": float(t_min[g])}
    if np.isfinite(t_min[G]):
        return {"texte": (f"Aucun groupe seul n'inverse la décision : il faudrait rapprocher tout le profil de "
                          f"{100 * t_min[G]:.0f} % du profil {autre} médian."), "groupe": None, "t": float(t_min[G])}
    return {"texte": f"Même le profil {autre} médian complet n'inverse pas la décision.", "groupe": None, "t": np.inf}


def expliquer(d, mesures, n_perm=20, graine=0):
    """Diagnostic d'un seul cas et son explication : contributions, conflit d'indices, contrefactuel, cas similaires."""
    X = valider(d, mesures)
    if len(X) != 1:
        raise ValueError("expliquer traite un seul cas à la fois.")
    x = X[0]
    p = float(proba(d, X)[0])
    phi, base = shapley_groupes(d, x, n_perm, graine)
    reperes = [d["variables"].index(g["repere"]) for g in d["groupes"]]
    contributions = pd.DataFrame({
        "groupe": [g["nom"] for g in d["groupes"]], "variable repère": [g["repere"] for g in d["groupes"]],
        "valeur": x[reperes], "percentile": [100 * np.mean(d["X_app"][:, j] <= x[j]) for j in reperes],
        "contribution (pts)": 100 * phi}).sort_values("contribution (pts)", key=np.abs, ascending=False, ignore_index=True)
    pour, contre = phi[phi > 0].sum(), -phi[phi < 0].sum()
    distances, rangs = d["voisins"].kneighbors(d["normalisation"].transform(X))
    similaires = pd.DataFrame({"cas": d["cas_app"][rangs[0]], "diagnostic": np.where(d["y_app"][rangs[0]] == 1, "malin", "bénin"),
                               "distance": distances[0]})
    return {"p": p, "base": base, "diagnostic": "malin" if p >= SEUIL else "bénin", "a_revoir": max(p, 1 - p) < d["tau"],
            "contributions": contributions, "conflit": float(min(pour, contre) / (pour + contre)),
            "contrefactuel": contrefactuel(d, x), "similaires": similaires}
