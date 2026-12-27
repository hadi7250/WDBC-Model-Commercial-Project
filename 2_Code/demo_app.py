"""Application de démonstration : aide à la lecture d'une cytoponction mammaire (jeu WDBC).

Lancement, depuis ce dossier : streamlit run demo_app.py
"""
import csv
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))
import explication as ex  # noqa: E402

FICHIER = RACINE / "models" / "wdbc_demo.joblib"
ROUGE, BLEU = "#C44E52", "#4C72B0"
MESURES = {"radius": "rayon", "texture": "texture", "perimeter": "périmètre", "area": "aire", "smoothness": "lissage",
           "compactness": "compacité", "concavity": "concavité", "concave_points": "points concaves",
           "symmetry": "symétrie", "fractal_dimension": "dimension fractale"}
STATISTIQUES = {"mean": "moyenne", "se": "erreur type", "worst": "pire"}


def fr(x, decimales=1, signe=False):
    return f"{x:{'+' if signe else ''}.{decimales}f}".replace(".", ",").replace("-", "−")


def pluriel(n, mot):
    return f"{n} {mot}{'s' if n > 1 else ''}"


@st.cache_resource
def charger():
    d = ex.charger(FICHIER)
    resultats = ex.predire(d, pd.DataFrame(d["X_test"], columns=d["variables"]))
    p, y = resultats["P(malin)"].to_numpy(), d["y_test"]
    erreur, revoir = (p >= ex.SEUIL) != y, resultats["a_revoir"].to_numpy()

    def choisir(masque, score):
        return int(np.flatnonzero(masque)[np.argmax(score[masque])])

    d["resultats"], d["erreurs"] = resultats, erreur
    d["scenarios"] = {
        "Décision nette : malin": choisir((y == 1) & ~erreur, p),
        "Décision nette : bénin": choisir((y == 0) & ~erreur, -p),
        "Cas douteux, renvoyé au médecin": choisir((y == 1) & erreur & revoir, p),
        "Angle mort : cancer manqué sans alerte": choisir((y == 1) & erreur & ~revoir, p)}
    return d


def en_tableau(d, x):
    valeurs = dict(zip(d["variables"], x))
    return pd.DataFrame({nom: [valeurs[f"{m}_{s}"] for s in STATISTIQUES] for m, nom in MESURES.items()},
                        index=pd.Index(STATISTIQUES.values(), name="par image"))


def en_mesures(tableau):
    return {f"{m}_{s}": tableau.loc[nom_s, nom_m] for m, nom_m in MESURES.items() for s, nom_s in STATISTIQUES.items()}


def graphique(contributions, n=6):
    c = contributions[["groupe", "contribution (pts)"]].set_axis(["groupe", "points"], axis=1)
    reste = pd.DataFrame({"groupe": [f"{len(c) - n} autres groupes"], "points": [c["points"][n:].sum()]})
    c = pd.concat([c[:n], reste], ignore_index=True)
    c["sens"] = np.where(c["points"] >= 0, "pousse vers malin", "pousse vers bénin")
    c["texte"] = [fr(v, signe=True) for v in c["points"]]
    borne = max(10, 1.35 * c["points"].abs().max())
    base = alt.Chart(c).encode(
        y=alt.Y("groupe:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelFontSize=13)),
        x=alt.X("points:Q", title="Points de pourcentage", scale=alt.Scale(domain=[-borne, borne])))
    barres = base.mark_bar().encode(color=alt.Color(
        "sens:N", title=None, legend=alt.Legend(orient="top", labelFontSize=13),
        scale=alt.Scale(domain=["pousse vers malin", "pousse vers bénin"], range=[ROUGE, BLEU])))
    droite = base.transform_filter("datum.points >= 0").mark_text(align="left", dx=4, fontSize=13).encode(text="texte:N")
    gauche = base.transform_filter("datum.points < 0").mark_text(align="right", dx=-4, fontSize=13).encode(text="texte:N")
    return (barres + droite + gauche).properties(height=300)


def nouveau_cas():
    st.session_state["tableau"] = None
    st.session_state["version"] = st.session_state.get("version", 0) + 1


def choisir_cas(d):
    choix = st.radio("Cas à examiner", [*d["scenarios"], "Autre cas"], key="scenario", on_change=nouveau_cas, horizontal=True)
    if choix in d["scenarios"]:
        return d["scenarios"][choix]
    return st.selectbox("Numéro du cas de test", range(len(d["cas_test"])), key="numero", on_change=nouveau_cas, width=260,
                        format_func=lambda i: f"Cas {d['cas_test'][i]}")


def montrer_decision(d, r):
    confiance = f"{fr(100 * max(r['p'], 1 - r['p']))} %"
    seuil = f"{fr(100 * d['tau'])} %"
    if r["a_revoir"]:
        st.warning(f"**À revoir par le médecin.** Le modèle penche vers « {r['diagnostic']} », mais sa confiance ({confiance}) "
                   f"est sous le seuil de {seuil}.")
    else:
        st.info(f"**Diagnostic proposé : {r['diagnostic']}.** La confiance ({confiance}) dépasse le seuil de {seuil}. "
                "Le médecin garde la décision.")


def montrer_reel(d, r, i):
    if not st.toggle("Afficher le diagnostic réel", key=f"reel_{i}"):
        return
    reel = "malin" if d["y_test"][i] else "bénin"
    juste = reel == r["diagnostic"]
    if juste and r["a_revoir"]:
        st.success(f"Diagnostic réel : **{reel}**. Le modèle penchait du bon côté : le renvoi coûte ici une relecture.")
    elif juste:
        st.success(f"Diagnostic réel : **{reel}**. Le modèle a raison.")
    elif r["a_revoir"]:
        st.warning(f"Diagnostic réel : **{reel}**. Le modèle se trompe, mais le cas est renvoyé au médecin.")
    else:
        st.error(f"Diagnostic réel : **{reel}**. Le modèle se trompe **sans le signaler**.")


def onglet_cas(d):
    i = choisir_cas(d)
    resultat = st.container()
    origine = en_tableau(d, d["X_test"][i])
    depart = st.session_state.get("tableau")
    with st.expander("Voir ou modifier les 30 mesures"):
        tableau = st.data_editor(origine if depart is None else depart, key=f"mesures_{i}_{st.session_state.get('version', 0)}")
        st.caption("Chaque image contient de nombreux noyaux. Pour chaque mesure : moyenne, erreur type et « pire » "
                   "(moyenne des trois plus grandes valeurs).")
    modifie = not np.allclose(tableau.to_numpy(dtype=float), origine.to_numpy())

    with resultat:
        try:
            r = ex.expliquer(d, en_mesures(tableau))
        except ValueError as e:
            st.error(str(e))
            return
        gauche, droite = st.columns([1.5, 1], gap="large", vertical_alignment="top")
        with gauche:
            st.subheader(f"Cas {d['cas_test'][i]}" + (" (mesures modifiées)" if modifie else ""), anchor=False)
            montrer_decision(d, r)
            st.markdown("**Pourquoi ce résultat**")
            st.altair_chart(graphique(r["contributions"]), width="stretch")
            st.caption(f"Départ : {fr(100 * r['base'])} % (moyenne des cas de référence). Les contributions "
                       f"({fr(100 * (r['p'] - r['base']), signe=True)} points au total) mènent à {fr(100 * r['p'])} %.")
        with droite:
            if modifie:
                st.caption("Ce n'est plus le cas réel : son diagnostic n'est pas connu.")
                st.button("Revenir aux mesures d'origine", on_click=nouveau_cas)
            else:
                montrer_reel(d, r, i)
            a, b = st.columns(2)
            a.metric("Probabilité de malignité", f"{fr(100 * r['p'])} %")
            b.metric("Conflit d'indices", fr(r["conflit"], 2),
                     help="0 : tous les groupes de mesures vont dans le même sens. 0,5 : le pour et le contre s'équilibrent.")
            st.markdown("**Ce qui ferait changer la décision**")
            st.write(re.sub(r"(\d)\.(\d)", r"\1,\2", r["contrefactuel"]["texte"]))
            if np.isfinite(r["contrefactuel"]["t"]):
                x = np.array([en_mesures(tableau)[v] for v in d["variables"]], dtype=float)
                deplace = ex.deplacer(d, x, r["contrefactuel"]["groupe"], r["contrefactuel"]["t"], 1 - int(r["p"] >= ex.SEUIL))
                st.button("Appliquer ce changement", on_click=lambda: (
                    nouveau_cas(), st.session_state.update(tableau=en_tableau(d, deplace))))
            s = r["similaires"]
            malins = int((s["diagnostic"] == "malin").sum())
            st.markdown("**Cas d'apprentissage les plus proches**")
            st.write(f"{pluriel(malins, 'malin')} et {pluriel(len(s) - malins, 'bénin')} (cas {', '.join(map(str, s['cas']))}).")


def onglet_lot(d):
    st.write("Le modèle trie un lot : il propose un diagnostic quand il est assez sûr et renvoie les autres cas au médecin.")
    a, b = st.columns([1.6, 1], gap="large", vertical_alignment="bottom")
    fichier = a.file_uploader("Fichier CSV avec les 30 colonnes WDBC (décimales avec un point)", type="csv")
    exemple = pd.DataFrame(d["X_test"], columns=d["variables"]).assign(cas=d["cas_test"])[["cas", *d["variables"]]]
    b.download_button("Télécharger un exemple (170 cas de test)", exemple.to_csv(index=False), "exemple_170_cas.csv", "text/csv")
    test = b.toggle("Utiliser directement les 170 cas de test", value=fichier is None)
    if fichier is None and not test:
        return
    try:
        lot = exemple if test else pd.read_csv(fichier, sep=None, engine="python")
    except (ValueError, csv.Error):
        st.error("Fichier refusé. Ce n'est pas un tableau CSV lisible.")
        return
    try:
        resultats = ex.predire(d, lot)
    except ValueError as e:
        st.error(f"Fichier refusé. {e}")
        return
    resultats.insert(0, "cas", lot["cas"] if "cas" in lot else np.arange(len(lot)))
    resultats["décision"] = np.where(resultats["a_revoir"], "à revoir par le médecin", "diagnostic proposé")
    n, k = len(resultats), int(resultats["a_revoir"].sum())
    for colonne, nom, valeur in zip(st.columns(3), ("Cas lus", "Diagnostics proposés", "Cas à revoir"), (n, n - k, k)):
        colonne.metric(nom, valeur)
    if test:
        e, r = d["erreurs"], resultats["a_revoir"].to_numpy()
        st.info(f"Vérification sur ces 170 cas jamais vus : le modèle fait {e.sum()} erreurs. Le renvoi en écarte {(e & r).sum()}, "
                f"et {(e & ~r).sum()} restent sans alerte (cas {', '.join(map(str, d['cas_test'][e & ~r]))}).")
    vue = resultats.sort_values(["a_revoir", "P(malin)"], ascending=[False, False])[["cas", "décision", "diagnostic", "P(malin)"]]
    st.dataframe(vue.assign(**{"P(malin)": 100 * vue["P(malin)"]}), hide_index=True, height=320,
                 column_config={"P(malin)": st.column_config.ProgressColumn("P(malin), en %", format="%.1f", min_value=0, max_value=100)})
    st.download_button("Télécharger les résultats", vue.to_csv(index=False), "resultats.csv", "text/csv")


def onglet_performance(d):
    ref, rejet = d["reference"], d["reference"]["rejet"]
    ici = 100 * (1 - d["erreurs"].mean())
    st.markdown("**Performance attendue sur de nouveaux cas**")
    valeurs = {"Exactitude": f"{fr(ref['exactitude'], 2)} %", "Sensibilité (cancers détectés)": f"{fr(ref['sensibilite'], 2)} %",
               "Spécificité": f"{fr(ref['specificite'], 2)} %", "AUC": fr(ref["AUC"], 3)}
    for colonne, (nom, valeur) in zip(st.columns(4), valeurs.items()):
        colonne.metric(nom, valeur)
    st.caption(f"Mesure : {ref['protocole']}.")
    bas, haut = ref["IC95_corrige"]
    st.markdown(
        f"- Intervalle de confiance à 95 % de l'exactitude : {fr(bas, 2)} à {fr(haut, 2)} %.\n"
        f"- Avec renvoi des cas douteux : **{fr(rejet['exactitude'], 2)} %** d'exactitude sur les **{fr(rejet['couverture'])} %** de "
        f"cas traités. Le renvoi écarte {fr(rejet['erreurs écartées %'], 0)} % des erreurs.\n"
        f"- Sur les 170 cas de cette démonstration : {fr(ici, 2)} %. Cette partition a été choisie parce qu'elle contient beaucoup "
        "de cas difficiles ; elle ne mesure pas la performance attendue.")
    st.markdown(
        "**Limites à connaître**\n"
        "- **Angle mort** : certains cancers d'aspect bénin sont manqués sans alerte. Un résultat « bénin » n'exclut pas un cancer.\n"
        "- Données : 569 cas d'un seul centre (Wisconsin). Aucune validation externe ni clinique.\n"
        "- L'application lit des mesures déjà extraites. Elle n'analyse pas une image de microscope.\n"
        "- Prototype académique : ce n'est pas un dispositif médical.")


st.set_page_config(page_title="Aide à la lecture des cytoponctions", layout="wide")
st.html("<style>.stMainBlockContainer {padding-top: 1.5rem}</style>")
st.title("Aide à la lecture des cytoponctions mammaires", anchor=False)
st.caption("Prototype académique sur le jeu WDBC, à ne pas utiliser pour un diagnostic réel. "
           "Les cas présentés n'ont pas servi à l'apprentissage.")
if not FICHIER.exists():
    st.error("Le fichier models/wdbc_demo.joblib est absent. Exécutez le notebook WDBC_CRISP_DM.ipynb (§ 6.5) pour le créer.")
    st.stop()
donnees = charger()
un_cas, un_lot, performance = st.tabs(["Un cas", "Un lot de cas", "Performance et limites"])
with un_cas:
    onglet_cas(donnees)
with un_lot:
    onglet_lot(donnees)
with performance:
    onglet_performance(donnees)
