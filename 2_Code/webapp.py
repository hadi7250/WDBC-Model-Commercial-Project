"""Site web académique (Flask) du projet WDBC.

Le site réutilise le modèle et les explications de src/explication.py :
  - vue d'ensemble : présentation du jeu de données et du modèle ;
  - démonstration : quatre cas prêts à montrer (ou un cas de test) et les 30 mesures modifiables ;
  - validation : performance imbriquée et limites.

Lancement, depuis ce dossier : streamlit reste disponible, et pour ce site :
    python webapp.py
puis ouvrir http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))
import explication as ex  # noqa: E402

CHEMIN_MODELE = RACINE / "models" / "wdbc_demo.joblib"
DOSSIER_FIGURES = RACINE / "figures"
AVERTISSEMENT = (
    "Prototype académique. Ce site n'est pas un dispositif médical, ne pose pas de diagnostic "
    "et ne doit pas guider une décision réelle. Le modèle lit 30 mesures déjà calculées ; "
    "il n'analyse pas d'image."
)

MESURES = {
    "radius": "Rayon", "texture": "Texture", "perimeter": "Périmètre", "area": "Aire",
    "smoothness": "Lissage", "compactness": "Compacité", "concavity": "Concavité",
    "concave_points": "Points concaves", "symmetry": "Symétrie",
    "fractal_dimension": "Dimension fractale",
}
STATISTIQUES = {"mean": "Moyenne", "se": "Erreur type", "worst": "Pire"}

if not CHEMIN_MODELE.exists():
    raise RuntimeError(f"Modèle de démonstration introuvable : {CHEMIN_MODELE}")

# Modèle chargé une seule fois au démarrage du serveur.
D = ex.charger(CHEMIN_MODELE)
VARIABLES = list(D["variables"])
LIBELLES = {
    f"{m}_{s}": f"{nom} ({stat.lower()})"
    for m, nom in MESURES.items() for s, stat in STATISTIQUES.items()
}
LIGNES_MESURES = [
    {
        "nom": nom,
        "champs": [
            {"id": f"{m}_{s}", "stat": STATISTIQUES[s], "libelle": LIBELLES[f"{m}_{s}"]}
            for s in STATISTIQUES
        ],
    }
    for m, nom in MESURES.items()
]
CAS_TEST = [int(c) for c in D["cas_test"]]
Y_TEST = D["y_test"]
X_TEST = D["X_test"]
X_APP = D["X_app"]
BORNES_APP = {
    v: (float(X_APP[:, j].min()), float(X_APP[:, j].max()))
    for j, v in enumerate(VARIABLES)
}
CHEMIN_META_FINAL = RACINE / "models" / "wdbc_ensemble.json"
META_FINAL = json.loads(CHEMIN_META_FINAL.read_text(encoding="utf-8")) if CHEMIN_META_FINAL.exists() else {}
MODELE_FINAL = {
    "fichier": "models/wdbc_ensemble.joblib",
    "entraine_sur": int(META_FINAL.get("entraine_sur", 569)),
}
MODELE_DEMO = {
    "fichier": "models/wdbc_demo.joblib",
    "entraine_sur": int(len(X_APP)),
    "cas_test": int(len(CAS_TEST)),
}


def _choisir(masque, score):
    indices = np.flatnonzero(masque)
    return int(indices[np.argmax(score[masque])])


# Mêmes quatre scénarios que l'application Streamlit (demo_app.py).
_resultats_test = ex.predire(D, pd.DataFrame(X_TEST, columns=VARIABLES))
_p = _resultats_test["P(malin)"].to_numpy()
_erreur = (_p >= ex.SEUIL) != Y_TEST
_revoir = _resultats_test["a_revoir"].to_numpy()
SCENARIOS = [
    {
        "cle": "net_malin", "libelle": "Décision nette : malin",
        "description": "Le modèle est confiant et la classe proposée est correcte.",
        "observation": "Le modèle propose « malin » avec une probabilité élevée. Faites remarquer les groupes qui poussent vers « malin » dans les contributions.",
        "etape": 2,
        "index": _choisir((Y_TEST == 1) & ~_erreur, _p),
    },
    {
        "cle": "net_benin", "libelle": "Décision nette : bénin",
        "description": "Le modèle est confiant et la classe proposée est correcte.",
        "observation": "Le modèle propose « bénin » avec une probabilité de malignité très basse. Montrez que la confiance dépasse le seuil de renvoi, puis faites deviner l'étiquette avant de la révéler.",
        "etape": 1,
        "index": _choisir((Y_TEST == 0) & ~_erreur, -_p),
    },
    {
        "cle": "douteux", "libelle": "Cas douteux, à revoir",
        "description": "Le modèle hésite : le drapeau « à revoir » est activé.",
        "observation": "La confiance est sous le seuil de renvoi : le drapeau « à revoir » s'affiche. Le modèle préfère renvoyer le cas à une relecture ; demandez au public de deviner l'étiquette réelle.",
        "etape": 3,
        "index": _choisir((Y_TEST == 1) & _erreur & _revoir, _p),
    },
    {
        "cle": "angle_mort", "libelle": "Angle mort : cancer manqué sans alerte",
        "description": "Le modèle se trompe sans activer le drapeau « à revoir ».",
        "observation": "Le modèle se trompe sans activer « à revoir », alors que l'étiquette connue montre un cancer. C'est l'angle mort que la règle de renvoi ne rattrape pas.",
        "etape": 4,
        "index": _choisir((Y_TEST == 1) & _erreur & ~_revoir, _p),
    },
]
SCENARIO_PAR_INDEX = {s["index"]: s for s in SCENARIOS}
REFERENCE = D["reference"]
REJET = REFERENCE["rejet"]

app = Flask(
    __name__,
    template_folder=str(RACINE / "templates"),
    static_folder=str(RACINE / "static"),
)
app.json.ensure_ascii = False


def fr(valeur, decimales=1):
    return f"{float(valeur):.{int(decimales)}f}".replace(".", ",")


app.jinja_env.filters["fr"] = fr


def _contexte_base(page):
    return {
        "page": page,
        "institution": "ESPRIT",
        "avertissement": AVERTISSEMENT,
        "seuil_decision": ex.SEUIL,
        "seuil_revoir": float(D["tau"]),
        "nb_variables": len(VARIABLES),
        "nb_groupes": len(D["groupes"]),
        "modele_final": MODELE_FINAL,
        "modele_demo": MODELE_DEMO,
        "taguchi": {"essais_l9": 9, "plan_complet": 81, "partitions_eval": 30},
    }


@app.get("/")
def accueil():
    return render_template("index.html", reference=REFERENCE, rejet=REJET, **_contexte_base("accueil"))


@app.get("/demo")
def demonstration():
    return render_template(
        "demo.html",
        lignes_mesures=LIGNES_MESURES,
        variables=VARIABLES,
        reference=REFERENCE,
        rejet=REJET,
        **_contexte_base("demo"),
    )


@app.get("/validation")
def validation():
    return render_template(
        "validation.html",
        reference=REFERENCE,
        rejet=REJET,
        **_contexte_base("validation"),
    )


@app.get("/figures/<path:nom>")
def figure(nom):
    if not nom.lower().endswith(".png"):
        abort(404)
    return send_from_directory(DOSSIER_FIGURES, nom)


@app.get("/api/info")
def api_info():
    return jsonify({
        "pret": True,
        "modele": "VotingClassifier (vote doux) : T-MLP x5, SVM RBF calibré, régression logistique",
        "fichier": "models/wdbc_demo.joblib",
        "modele_demo": MODELE_DEMO,
        "modele_final": MODELE_FINAL,
        "variables": VARIABLES,
        "nb_variables": len(VARIABLES),
        "nb_groupes": len(D["groupes"]),
        "groupes": [{"nom": g["nom"], "variables": g["variables"]} for g in D["groupes"]],
        "seuil_decision": ex.SEUIL,
        "seuil_revoir": float(D["tau"]),
        "cas_test": len(CAS_TEST),
        "avertissement": AVERTISSEMENT,
    })


@app.get("/api/scenarios")
def api_scenarios():
    return jsonify([
        {**s, "cas": CAS_TEST[s["index"]]}
        for s in SCENARIOS
    ])


@app.get("/api/cases")
def api_cases():
    return jsonify([
        {"index": i, "cas": CAS_TEST[i]}
        for i in range(len(CAS_TEST))
    ])


@app.get("/api/cases/<int:index>")
def api_case(index):
    if not 0 <= index < len(CAS_TEST):
        return jsonify({"ok": False, "erreurs": ["Cas de test inconnu."]}), 404
    mesures = {v: float(X_TEST[index, j]) for j, v in enumerate(VARIABLES)}
    return jsonify({
        "index": index,
        "cas": CAS_TEST[index],
        "mesures": mesures,
        "etiquette_connue": "malin" if int(Y_TEST[index]) == 1 else "bénin",
    })


def _valider_mesures(mesures):
    """Contrôle les 30 mesures et renvoie (valeurs, erreurs) en français."""
    erreurs = []
    if not isinstance(mesures, dict):
        return {}, ["Le corps doit contenir un objet « mesures » avec les 30 variables."]
    inconnues = [str(k) for k in mesures if k not in VARIABLES]
    if inconnues:
        erreurs.append("Mesure(s) inconnue(s) : " + ", ".join(inconnues))
    manquantes = [v for v in VARIABLES if v not in mesures]
    if manquantes:
        erreurs.append("Mesure(s) manquante(s) : " + ", ".join(LIBELLES[v] for v in manquantes))
    valeurs = {}
    for v in VARIABLES:
        if v not in mesures:
            continue
        brut = mesures[v]
        libelle = LIBELLES[v]
        if brut is None or isinstance(brut, bool):
            erreurs.append(f"Valeur invalide pour {libelle} : un nombre est attendu.")
            continue
        if isinstance(brut, str):
            if brut.strip() == "":
                erreurs.append(f"Valeur manquante pour {libelle}.")
                continue
            brut = brut.strip().replace(",", ".")
        try:
            valeur = float(brut)
        except (TypeError, ValueError):
            erreurs.append(f"Valeur non numérique pour {libelle}.")
            continue
        if not math.isfinite(valeur):
            erreurs.append(f"Valeur infinie ou non numérique pour {libelle}.")
            continue
        if valeur < 0:
            erreurs.append(f"Valeur négative pour {libelle} : une mesure ne peut pas être négative.")
            continue
        valeurs[v] = valeur
    return valeurs, erreurs


@app.post("/api/predict")
def api_predict():
    corps = request.get_json(silent=True)
    if not isinstance(corps, dict):
        return jsonify({"ok": False, "erreurs": ["Le corps de la requête doit être un objet JSON valide."]}), 400

    valeurs, erreurs = _valider_mesures(corps.get("mesures"))
    index_cas = corps.get("cas_test")
    if index_cas is not None:
        if isinstance(index_cas, bool) or not isinstance(index_cas, int) or not 0 <= index_cas < len(CAS_TEST):
            erreurs.append("Cas de test inconnu.")
    if erreurs:
        return jsonify({"ok": False, "erreurs": erreurs}), 400

    hors_plage = [
        {
            "variable": v,
            "libelle": LIBELLES[v],
            "valeur": float(valeurs[v]),
            "min": float(BORNES_APP[v][0]),
            "max": float(BORNES_APP[v][1]),
        }
        for v in VARIABLES
        if valeurs[v] < BORNES_APP[v][0] or valeurs[v] > BORNES_APP[v][1]
    ]

    try:
        r = ex.expliquer(D, valeurs)
    except (ValueError, TypeError) as exc:
        return jsonify({"ok": False, "erreurs": [str(exc)]}), 400

    modifie = None
    etiquette = None
    cas = None
    if index_cas is not None:
        vecteur = np.array([valeurs[v] for v in VARIABLES], dtype=float)
        modifie = not np.allclose(vecteur, X_TEST[index_cas])
        cas = CAS_TEST[index_cas]
        if not modifie:
            etiquette = "malin" if int(Y_TEST[index_cas]) == 1 else "bénin"

    contributions = [
        {
            "groupe": str(ligne["groupe"]),
            "variable_repere": str(ligne["variable repère"]),
            "valeur": float(ligne["valeur"]),
            "percentile": float(ligne["percentile"]),
            "points": float(ligne["contribution (pts)"]),
        }
        for _, ligne in r["contributions"].iterrows()
    ]
    similaires = [
        {
            "cas": int(ligne["cas"]),
            "classe": str(ligne["diagnostic"]),
            "distance": float(ligne["distance"]),
        }
        for _, ligne in r["similaires"].iterrows()
    ]
    t = r["contrefactuel"]["t"]
    return jsonify({
        "ok": True,
        "p_malin": float(r["p"]),
        "classe_proposee": str(r["diagnostic"]),
        "a_revoir": bool(r["a_revoir"]),
        "confiance": float(max(r["p"], 1 - r["p"])),
        "seuil_decision": ex.SEUIL,
        "seuil_revoir": float(D["tau"]),
        "base": float(r["base"]),
        "conflit": float(r["conflit"]),
        "hors_plage": hors_plage,
        "plage_entrainement_demo": int(len(X_APP)),
        "contributions": contributions,
        "contrefactuel": {
            "texte": str(r["contrefactuel"]["texte"]),
            "groupe": r["contrefactuel"]["groupe"],
            "t": float(t) if np.isfinite(t) else None,
        },
        "similaires": similaires,
        "cas": cas,
        "mesures_modifiees": modifie,
        "etiquette_connue": etiquette,
        "avertissement": AVERTISSEMENT,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("WDBC_PORT", 5000)), debug=False)
