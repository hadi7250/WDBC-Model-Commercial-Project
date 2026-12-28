"""Génère les versions sombres des figures affichées par le site Flask WDBC.

Les figures du notebook (dossier figures/) ne sont jamais modifiées. Ce script écrit
trois variantes dans figures/site/, à partir des mêmes résultats :

  - 05_shap_groupes.png  : relu dans results/05_shap_variables.csv et 05_shap_groupes.csv ;
  - 05_rejet_imbrique.png : agrégé depuis results/05_rejet_imbrique.csv ;
  - 05_confusion_roc.png : matrices de confusion recalculées depuis results/05_resultats_P2.csv
    (colonnes FN et FP) ; courbe ROC de la répétition 0 recalculée avec les mêmes modèles,
    les mêmes graines (2000) et les mêmes plis que le notebook.

Lancement depuis 2_Code :
    python outils/generer_figures_site.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, PowerTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from matplotlib.colors import LinearSegmentedColormap

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

# Noms et ordre des variables, identiques au notebook (src/wdbc_crisp_dm.py).
BASES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
         "concave_points", "symmetry", "fractal_dimension"]
FEATURES = [f"{b}_{s}" for s in ("mean", "se", "worst") for b in BASES]
ENS, IANN_A = "Ensemble (vote doux)", "IANN (article, logistic)"

RES = RACINE / "results"
SORTIE = RACINE / "figures" / "site"

# --- Palette du site (Cloud Cream) ---------------------------------------------------
FOND, PANNEAU = "#F9F6EE", "#E9E1D4"
TEXTE, TEXTE2, TEXTE3 = "#5F5A52", "#5F5A52", "#5F5A52"
GRILLE, BORD, ACCENT = "#D7CCBB", "#AFA28F", "#AFA28F"
COULEURS_ROC = {
    IANN_A: "#AFA28F",
    "T-MLP (Taguchi)": "#5F5A52",
    ENS: "#5F5A52",
    "SVM RBF (réglé)": "#AFA28F",
    "Régression logistique (réglée)": "#5F5A52",
}
STYLES_ROC = {
    IANN_A: "solid",
    "T-MLP (Taguchi)": "dashed",
    ENS: "solid",
    "SVM RBF (réglé)": "dotted",
    "Régression logistique (réglée)": "dashdot",
}
CMAP = LinearSegmentedColormap.from_list("cloud_cream", ["#F9F6EE", "#E9E1D4", "#D7CCBB", "#AFA28F", "#5F5A52"])


def style_sombre():
    return {
        "figure.facecolor": FOND, "savefig.facecolor": FOND, "axes.facecolor": PANNEAU,
        "axes.edgecolor": BORD, "axes.labelcolor": TEXTE2, "text.color": TEXTE,
        "axes.titlecolor": TEXTE, "xtick.color": TEXTE2, "ytick.color": TEXTE2,
        "grid.color": GRILLE, "grid.linewidth": 0.7, "grid.alpha": 0.85,
        "axes.grid": True, "axes.axisbelow": True,
        "font.family": "DejaVu Sans", "font.size": 10,
        "legend.frameon": True, "legend.facecolor": PANNEAU, "legend.edgecolor": BORD,
        "legend.labelcolor": TEXTE2, "savefig.dpi": 150, "savefig.bbox": "tight",
    }


def enregistrer(fig, nom):
    fig.savefig(SORTIE / nom)
    plt.close(fig)
    print("écrit :", SORTIE / nom)


# --- Copie fidèle du classifieur et des modèles du notebook --------------------------
class IANNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=15, activation="logistic", val_size=0.15, test_interne=0.0, patience=6,
                 max_epochs=1000, learning_rate=0.01, echelle="minmax", random_state=None):
        self.hidden, self.activation, self.val_size, self.test_interne = hidden, activation, val_size, test_interne
        self.patience, self.max_epochs, self.learning_rate, self.echelle = patience, max_epochs, learning_rate, echelle
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        idx = np.arange(len(y))
        idx_ti = idx[:0]
        if self.test_interne > 0:
            idx, idx_ti = train_test_split(idx, test_size=self.test_interne, stratify=y, random_state=self.random_state)
        i_tr, i_va = train_test_split(idx, test_size=self.val_size, stratify=y[idx], random_state=self.random_state)
        self.scaler_ = (StandardScaler() if self.echelle == "standard" else MinMaxScaler((-1, 1))).fit(X[i_tr])
        A, V = self.scaler_.transform(X[i_tr]), self.scaler_.transform(X[i_va])
        ya, yv = y[i_tr], y[i_va]
        self.mlp_ = MLPClassifier((self.hidden,), activation=self.activation, solver="adam",
                                  learning_rate_init=self.learning_rate, batch_size=len(A),
                                  random_state=self.random_state)
        meilleur, perte_min, echecs = None, np.inf, 0
        for epoque in range(1, self.max_epochs + 1):
            self.mlp_.partial_fit(A, ya, classes=self.classes_)
            p_tr, p_va = self.mlp_.predict_proba(A)[:, 1], self.mlp_.predict_proba(V)[:, 1]
            p_tr, p_va = np.clip(p_tr, 1e-12, 1 - 1e-12), np.clip(p_va, 1e-12, 1 - 1e-12)
            perte_tr = float(-np.mean(ya * np.log(p_tr) + (1 - ya) * np.log(1 - p_tr)))
            perte_va = float(-np.mean(yv * np.log(p_va) + (1 - yv) * np.log(1 - p_va)))
            if perte_va < perte_min - 1e-6:
                perte_min, echecs = perte_va, 0
                meilleur = ([c.copy() for c in self.mlp_.coefs_], [b.copy() for b in self.mlp_.intercepts_], epoque)
            else:
                echecs += 1
                if echecs >= self.patience:
                    break
        self.mlp_.coefs_, self.mlp_.intercepts_, self.best_epoch_ = meilleur
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "mlp_")
        return self.mlp_.predict_proba(self.scaler_.transform(check_array(X)))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


NIVEAUX = {"neurones": [5, 15, 30], "alpha": [0.01, 0.3, 3.0], "activation": ["logistic", "tanh", "relu"]}
CONFIG_TAGUCHI = (2, 2, 1, 0)  # Yeo-Johnson / 30 / 0,3 / logistic (models/wdbc_ensemble.json)
C_SVM, GAMMA_SVM, C_LR = 3.0, "scale", 0.3


def pretraitement(i):
    return [MinMaxScaler((-1, 1)), StandardScaler(), PowerTransformer(method="yeo-johnson")][i]


def t_mlp(niv=None, rs=0):
    a, b, c, d = CONFIG_TAGUCHI if niv is None else niv
    return make_pipeline(pretraitement(a), MLPClassifier((NIVEAUX["neurones"][b],), activation=NIVEAUX["activation"][d],
                                                         alpha=NIVEAUX["alpha"][c], solver="lbfgs", max_iter=2000,
                                                         random_state=rs))


def t_mlp_bag(niv=None, rs=0):
    return BaggingClassifier(t_mlp(niv), n_estimators=5, bootstrap=False, random_state=rs)


def lr_log(C=1.0):
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def svm_cal():
    svm = make_pipeline(StandardScaler(), SVC(C=C_SVM, gamma=GAMMA_SVM))
    return CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)


def ensemble():
    return VotingClassifier([("mlp", t_mlp_bag()), ("svm", svm_cal()), ("lr", lr_log(C_LR))], voting="soft")


# --- Figures -------------------------------------------------------------------------
def figure_shap_groupes():
    var = pd.read_csv(RES / "05_shap_variables.csv", index_col=0).iloc[:, 0]
    grp = pd.read_csv(RES / "05_shap_groupes.csv", index_col=0).iloc[:, 0]
    with plt.rc_context(style_sombre()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        # Même teal pour les deux panneaux : la couleur ne code aucune classe de diagnostic.
        var.head(12).iloc[::-1].plot.barh(ax=axes[0], color=ACCENT)
        axes[0].set(xlabel="Moyenne de |SHAP| (points de probabilité)", title="Par variable")
        grp.head(8).iloc[::-1].plot.barh(ax=axes[1], color=ACCENT)
        axes[1].set(xlabel="Moyenne de |somme des SHAP du groupe|", title="Par groupe de variables corrélées")
        for ax in axes:
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRILLE, lw=0.7)
            ax.grid(axis="y", color=GRILLE, lw=0.5, alpha=0.45)
            ax.tick_params(colors=TEXTE2)
        enregistrer(fig, "05_shap_groupes.png")


def figure_rejet_imbrique():
    res = pd.read_csv(RES / "05_rejet_imbrique.csv")
    tab = res.groupby("couverture_cible %").agg(
        couverture=("couverture %", "mean"), exactitude=("exactitude traités %", "mean"),
        exactitude_std=("exactitude traités %", "std")).sort_index(ascending=False)
    n_part = res["partition"].nunique()
    with plt.rc_context(style_sombre()):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.errorbar(tab["couverture"], tab["exactitude"], yerr=tab["exactitude_std"], fmt="o-",
                    color=ACCENT, ecolor=TEXTE3, capsize=4, lw=1.8)
        for cible, l in tab.iterrows():
            au_dessus = l["exactitude"] > 98.8
            ax.annotate(f"{l['exactitude']:.2f} %\n(cible {cible:.0f} %)".replace(".", ","),
                        (l["couverture"], l["exactitude"]), textcoords="offset points",
                        xytext=(-7, 7) if au_dessus else (7, -26), ha="right" if au_dessus else "left",
                        fontsize=10, color=TEXTE)
        ax.axhline(98.8, color=TEXTE3, ls="--", lw=1)
        ax.text(100.8, 98.85, "article : 98,8 %\nsur 100 % des cas", fontsize=10, color=TEXTE3)
        ax.set(xlim=(101, 88.5), xlabel="Part des cas traités par le modèle (%)",
               ylabel="Exactitude sur les cas traités (%)",
               title=f"Rejet : ensemble imbriqué, {n_part} partitions 399/170 (moyenne ± écart-type)")
        ax.grid(True, color=GRILLE, lw=0.7)
        ax.tick_params(colors=TEXTE2)
        enregistrer(fig, "05_rejet_imbrique.png")


def _ajuster(nom, mod, X, y, tr, te):
    return nom, te, clone(mod).fit(X[tr], y[tr])


def figure_confusion_roc():
    data = pd.read_csv(RACINE / "data" / "wdbc.data", header=None, names=["id", "diagnostic"] + FEATURES)
    X = data[FEATURES].to_numpy(dtype=float)
    y = (data["diagnostic"] == "M").astype(int).to_numpy()
    N, n_neg, n_pos = len(y), int((y == 0).sum()), int((y == 1).sum())
    N_P2 = 10
    res = pd.read_csv(RES / "05_resultats_P2.csv")
    trois = [IANN_A, "T-MLP (Taguchi)", ENS]

    # Matrices de confusion : moyenne des 10 répétitions, reconstruite depuis FN et FP par pli.
    matrices = {}
    for nom in trois:
        sous = res[res["modele"] == nom]
        cms = []
        for r in range(N_P2):
            sr = sous[sous["rep"] == r]
            fp, fn = int(sr["FP"].sum()), int(sr["FN"].sum())
            cms.append(np.array([[n_neg - fp, fp], [fn, n_pos - fn]], dtype=float))
        matrices[nom] = sum(cms) / N_P2

    # Courbe ROC de la répétition 0 : mêmes plis (graine 2000) et mêmes modèles que le notebook.
    plis = list(StratifiedKFold(10, shuffle=True, random_state=2000).split(X, y))
    modeles = {
        IANN_A: IANNClassifier(hidden=15, activation="logistic", val_size=0.15 / 0.85, test_interne=0.15, random_state=0),
        "T-MLP (Taguchi)": t_mlp(),
        ENS: ensemble(),
        "SVM RBF (réglé)": make_pipeline(StandardScaler(), SVC(C=C_SVM, gamma=GAMMA_SVM)),
        "Régression logistique (réglée)": lr_log(C_LR),
    }
    sorties = Parallel(n_jobs=-1)(
        delayed(_ajuster)(nom, mod, X, y, tr, te) for nom, mod in modeles.items() for tr, te in plis)
    oof_scores = {nom: np.full(N, np.nan) for nom in modeles}
    for nom, te, m in sorties:
        sc = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X[te])
        oof_scores[nom][te] = sc

    with plt.rc_context(style_sombre()):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        axes = axes.ravel()
        for ax, nom in zip(axes[:3], trois):
            cm = matrices[nom]
            vmax = cm.max()
            ax.grid(False)
            ax.imshow(cm, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
            for i in range(2):
                for j in range(2):
                    v = cm[i, j]
                    couleur = FOND if v > 0.72 * vmax else TEXTE
                    ax.text(j, i, f"{v:.1f}".replace(".", ","), ha="center", va="center", color=couleur, fontsize=11)
            ax.set_xticks([0, 1], ["B prédit", "M prédit"])
            ax.set_yticks([0, 1], ["B réel", "M réel"])
            ax.set_title(f"{nom}\n{100 * np.trace(cm) / N:.2f} % (moyenne de {N_P2} répétitions)".replace(".", ","),
                         fontsize=10, color=TEXTE)
            for s in ax.spines.values():
                s.set_color(BORD)
            ax.tick_params(colors=TEXTE2, length=0)
            print(f"{nom}: exactitude moyenne {100 * np.trace(cm) / N:.2f} %")
        ax = axes[3]
        for nom, couleur in COULEURS_ROC.items():
            fpr, tpr, _ = roc_curve(y, oof_scores[nom])
            auc = roc_auc_score(y, oof_scores[nom])
            print(f"ROC {nom}: AUC = {auc:.4f}")
            ax.plot(fpr, tpr, label=f"{nom} (AUC = {auc:.4f})".replace(".", ","), color=couleur,
                    linestyle=STYLES_ROC[nom], lw=2.6 if nom == ENS else 2.0)
        ax.plot([0, 1], [0, 1], ":", color=TEXTE3, lw=1)
        ax.set(xlim=(-0.01, 0.3), ylim=(0.7, 1.01), xlabel="1 - spécificité", ylabel="Sensibilité",
               title="ROC hors pli (répétition 1, zoom)")
        ax.grid(True, color=GRILLE, lw=0.7)
        ax.tick_params(colors=TEXTE2)
        leg = ax.legend(fontsize=7.5, loc="lower right")
        leg.get_frame().set_alpha(0.92)
        fig.tight_layout()
        enregistrer(fig, "05_confusion_roc.png")


if __name__ == "__main__":
    SORTIE.mkdir(parents=True, exist_ok=True)
    figure_shap_groupes()
    figure_rejet_imbrique()
    figure_confusion_roc()
