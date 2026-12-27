"""Tests ciblés des routes Flask et de la validation des mesures du site WDBC."""
import sys
import unittest
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import webapp  # noqa: E402


class SiteWDBCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = webapp.app.test_client()
        cls.variables = list(webapp.VARIABLES)
        cls.mesures_cas0 = cls.client.get("/api/cases/0").get_json()["mesures"]
        cls.mesures_app0 = {
            v: float(webapp.X_APP[0, j]) for j, v in enumerate(cls.variables)
        }

    def post_mesures(self, mesures, **extra):
        corps = {"mesures": mesures, **extra}
        return self.client.post("/api/predict", json=corps)

    # --- Pages et API d'information -------------------------------------------------
    def test_pages_publiques(self):
        for chemin in ("/", "/demo", "/validation"):
            with self.subTest(chemin=chemin):
                rep = self.client.get(chemin)
                self.assertEqual(rep.status_code, 200)
                html = rep.get_data(as_text=True)
                self.assertIn("Démonstration académique", html)
                self.assertIn("ne pose pas de diagnostic", html)

    def test_api_info(self):
        rep = self.client.get("/api/info")
        self.assertEqual(rep.status_code, 200)
        info = rep.get_json()
        self.assertTrue(info["pret"])
        self.assertEqual(info["nb_variables"], 30)
        self.assertEqual(len(info["variables"]), 30)
        self.assertEqual(info["nb_groupes"], 11)
        self.assertEqual(info["cas_test"], 170)
        self.assertIn("avertissement", info)

    def test_api_scenarios(self):
        rep = self.client.get("/api/scenarios")
        self.assertEqual(rep.status_code, 200)
        scenarios = rep.get_json()
        self.assertEqual(len(scenarios), 4)
        self.assertEqual({s["cle"] for s in scenarios}, {"net_malin", "net_benin", "douteux", "angle_mort"})
        for s in scenarios:
            self.assertIn("libelle", s)
            self.assertIn("description", s)
            self.assertGreaterEqual(s["index"], 0)
            self.assertLess(s["index"], 170)
            self.assertEqual(s["cas"], webapp.CAS_TEST[s["index"]])

    def test_api_cases_et_erreurs(self):
        rep = self.client.get("/api/cases")
        self.assertEqual(rep.status_code, 200)
        cas = rep.get_json()
        self.assertEqual(len(cas), 170)
        self.assertEqual(cas[0]["cas"], 346)

        rep = self.client.get("/api/cases/0")
        self.assertEqual(rep.status_code, 200)
        donnees = rep.get_json()
        self.assertEqual(set(donnees["mesures"]), set(self.variables))
        self.assertIn(donnees["etiquette_connue"], {"malin", "bénin"})

        rep = self.client.get("/api/cases/170")
        self.assertEqual(rep.status_code, 404)
        self.assertFalse(rep.get_json()["ok"])

    def test_figure_route(self):
        rep = self.client.get("/figures/05_confusion_roc.png")
        self.assertEqual(rep.status_code, 200)
        self.assertEqual(rep.mimetype, "image/png")
        self.assertEqual(self.client.get("/figures/absente.png").status_code, 404)
        self.assertEqual(self.client.get("/figures/webapp.py").status_code, 404)

    def test_figures_sombres_du_site(self):
        attendus = {
            "/": ["05_shap_groupes.png"],
            "/validation": ["05_confusion_roc.png", "05_rejet_imbrique.png"],
        }
        for page, noms in attendus.items():
            html = self.client.get(page).get_data(as_text=True)
            self.assertNotIn("src=\"/figures/05_", html)
            for nom in noms:
                with self.subTest(page=page, figure=nom):
                    self.assertIn(f"/figures/site/{nom}", html)
                    rep = self.client.get(f"/figures/site/{nom}")
                    self.assertEqual(rep.status_code, 200)
                    self.assertEqual(rep.mimetype, "image/png")

    def test_attribution_esprit_sur_les_pages(self):
        self.assertEqual(webapp._contexte_base("accueil")["institution"], "ESPRIT")
        self.assertNotIn("auteur", webapp._contexte_base("accueil"))
        for chemin in ("/", "/demo", "/validation"):
            with self.subTest(chemin=chemin):
                html = self.client.get(chemin).get_data(as_text=True)
                self.assertIn("Projet de Machine Learning réalisé à", html)
                self.assertIn("ESPRIT", html)
                self.assertNotIn("Siwar", html)
                self.assertNotIn("Raouafi", html)
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Projet de Machine Learning réalisé à <strong>ESPRIT</strong>", html)
        self.assertIn("UCI Machine Learning Repository", html)
        self.assertIn("CC BY 4.0", html)
        self.assertIn("Rahman", html)

    def test_mentions_academiques_neutres(self):
        for chemin in ("/", "/demo", "/validation"):
            with self.subTest(chemin=chemin):
                html = self.client.get(chemin).get_data(as_text=True)
                self.assertNotIn('class="disclaimer"', html)
                self.assertNotIn("Rappel.", html)
                self.assertNotIn("notice-warn wide", html)
                self.assertIn('<p class="footer-disclosure">', html)
                self.assertIn("Démonstration académique", html)
        validation = self.client.get("/validation").get_data(as_text=True)
        self.assertIn('<p class="disclosure-note wide">', validation)
        self.assertIn("ne pose pas de diagnostic", validation)

    # --- Prédiction et explications -------------------------------------------------
    def test_prediction_cas_de_reference(self):
        rep = self.post_mesures(self.mesures_cas0, cas_test=0)
        self.assertEqual(rep.status_code, 200)
        r = rep.get_json()
        self.assertTrue(r["ok"])
        # Valeurs de results/06_demonstration.csv pour le cas 346.
        self.assertAlmostEqual(r["p_malin"], 0.0005303878314221999, places=9)
        self.assertEqual(r["classe_proposee"], "bénin")
        self.assertFalse(r["a_revoir"])
        self.assertEqual(r["etiquette_connue"], "bénin")
        self.assertFalse(r["mesures_modifiees"])
        self.assertEqual(len(r["contributions"]), 11)
        self.assertEqual(len(r["similaires"]), 5)
        self.assertTrue(r["contrefactuel"]["texte"])
        somme = sum(c["points"] for c in r["contributions"])
        self.assertAlmostEqual(somme, 100 * (r["p_malin"] - r["base"]), places=6)

    def test_prediction_cas_douteux_active_le_drapeau(self):
        scenarios = self.client.get("/api/scenarios").get_json()
        douteux = next(s for s in scenarios if s["cle"] == "douteux")
        mesures = self.client.get(f"/api/cases/{douteux['index']}").get_json()["mesures"]
        r = self.post_mesures(mesures, cas_test=douteux["index"]).get_json()
        self.assertTrue(r["ok"])
        self.assertTrue(r["a_revoir"])
        # Cas réellement malin, classé « bénin » mais signalé « à revoir ».
        self.assertEqual(r["classe_proposee"], "bénin")
        self.assertEqual(r["etiquette_connue"], "malin")

    def test_mesures_modifiees_sans_etiquette(self):
        mesures = dict(self.mesures_cas0)
        mesures["radius_mean"] = mesures["radius_mean"] + 1.0
        rep = self.post_mesures(mesures, cas_test=0)
        self.assertEqual(rep.status_code, 200)
        r = rep.get_json()
        self.assertTrue(r["mesures_modifiees"])
        self.assertIsNone(r["etiquette_connue"])
        self.assertGreater(r["p_malin"], 0.0)

    # --- Validation des entrées -----------------------------------------------------
    def test_corps_invalide(self):
        rep = self.client.post("/api/predict", json=["pas", "un", "objet"])
        self.assertEqual(rep.status_code, 400)
        self.assertFalse(rep.get_json()["ok"])
        rep = self.client.post("/api/predict", data="texte", content_type="text/plain")
        self.assertEqual(rep.status_code, 400)

    def test_mesures_manquantes(self):
        mesures = dict(self.mesures_cas0)
        del mesures["radius_mean"]
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        erreurs = " ".join(rep.get_json()["erreurs"])
        self.assertIn("manquante", erreurs)
        self.assertIn("Rayon", erreurs)

    def test_mesure_negative(self):
        mesures = dict(self.mesures_cas0)
        mesures["area_mean"] = -1
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("négative", " ".join(rep.get_json()["erreurs"]))

    def test_mesure_non_numerique(self):
        mesures = dict(self.mesures_cas0)
        mesures["texture_mean"] = "abc"
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("non numérique", " ".join(rep.get_json()["erreurs"]))

    def test_mesure_vide_ou_booleenne(self):
        mesures = dict(self.mesures_cas0)
        mesures["smoothness_mean"] = ""
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("manquante", " ".join(rep.get_json()["erreurs"]))

        mesures = dict(self.mesures_cas0)
        mesures["smoothness_mean"] = True
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("invalide", " ".join(rep.get_json()["erreurs"]))

    def test_mesure_inconnue_et_cas_invalide(self):
        mesures = dict(self.mesures_cas0)
        mesures["variable_inconnue"] = 1
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("inconnue", " ".join(rep.get_json()["erreurs"]))

        rep = self.post_mesures(self.mesures_cas0, cas_test=999)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("Cas de test inconnu", " ".join(rep.get_json()["erreurs"]))

    def test_virgule_decimale_acceptee(self):
        mesures = dict(self.mesures_cas0)
        mesures["radius_mean"] = str(mesures["radius_mean"]).replace(".", ",")
        rep = self.post_mesures(mesures, cas_test=0)
        self.assertEqual(rep.status_code, 200)
        self.assertAlmostEqual(rep.get_json()["p_malin"], 0.0005303878314221999, places=9)

    # --- Textes : comptage Taguchi et distinction des modèles ----------------------
    # --- Visite guidée, groupes de mesures et étiquettes -----------------------------
    def test_demo_groupes_mesures_repliables(self):
        html = self.client.get("/demo").get_data(as_text=True)
        self.assertEqual(html.count('class="measure-group"'), 10)
        self.assertEqual(html.count("data-variable="), 30)
        self.assertIn('id="btnGroupes"', html)
        self.assertIn('aria-controls="mesures"', html)
        self.assertIn("Tout ouvrir", html)
        for nom in webapp.MESURES.values():
            self.assertIn(nom, html)
        # Chaque champ des 30 mesures reste dans un groupe repliable.
        self.assertEqual(html.count("<details"), 10)
        self.assertEqual(html.count("</details>"), 10)

    def test_demo_mode_guide_structure(self):
        html = self.client.get("/demo").get_data(as_text=True)
        for ident in (
            "btnGuide", "guideCorps", "guideEtapes", "guideEtapeTitre",
            "guideEtapeTexte", "guideObservation", "btnGuidePrecedent", "btnGuideSuivant",
        ):
            self.assertIn(f'id="{ident}"', html)
        self.assertIn("Visite guidée des quatre scénarios", html)
        self.assertIn("Démarrer la visite guidée", html)
        self.assertIn("aria-pressed=\"false\"", html)
        self.assertIn("/static/demo.js", html)

    def test_scripts_et_styles_locaux(self):
        demo = self.client.get("/demo").get_data(as_text=True)
        self.assertIn("/static/style.css", demo)
        self.assertNotIn("https://cdn", demo)
        self.assertNotIn("http://cdn", demo)

        js = self.client.get("/static/demo.js")
        self.assertEqual(js.status_code, 200)
        script = js.get_data(as_text=True)
        self.assertIn("Révéler l’étiquette connue", script)
        self.assertIn("masquerEtiquettesResultat", script)
        self.assertIn("zone-etiquette", script)
        self.assertIn("mesures_modifiees", script)
        self.assertIn("aria-current", script)

        css = self.client.get("/static/style.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.mimetype)
        feuille = css.get_data(as_text=True)
        self.assertIn(":focus-visible", feuille)
        self.assertIn("prefers-reduced-motion", feuille)
        self.assertIn("@media (max-width:640px)", feuille)

    def test_pages_acces_clavier(self):
        for chemin in ("/", "/demo", "/validation"):
            with self.subTest(chemin=chemin):
                html = self.client.get(chemin).get_data(as_text=True)
                self.assertIn('class="skip-link" href="#contenu"', html)
                self.assertIn('id="contenu"', html)
                self.assertIn('aria-current="page"', html)

    def test_scenarios_guidis_et_observations(self):
        scenarios = self.client.get("/api/scenarios").get_json()
        tries = sorted(scenarios, key=lambda s: s["etape"])
        self.assertEqual([s["etape"] for s in tries], [1, 2, 3, 4])
        self.assertEqual([s["cle"] for s in tries], ["net_benin", "net_malin", "douteux", "angle_mort"])
        for s in scenarios:
            self.assertTrue(s["observation"].strip())

    def test_etiquette_connue_puis_masquee_apres_modification(self):
        scenarios = self.client.get("/api/scenarios").get_json()
        for s in scenarios:
            with self.subTest(scenario=s["cle"]):
                mesures = self.client.get(f"/api/cases/{s['index']}").get_json()["mesures"]
                avant = self.post_mesures(mesures, cas_test=s["index"]).get_json()
                self.assertTrue(avant["ok"])
                self.assertFalse(avant["mesures_modifiees"])
                self.assertIn(avant["etiquette_connue"], {"malin", "bénin"})

                modifiees = dict(mesures)
                modifiees["radius_mean"] = modifiees["radius_mean"] + 0.5
                apres = self.post_mesures(modifiees, cas_test=s["index"]).get_json()
                self.assertTrue(apres["ok"])
                self.assertTrue(apres["mesures_modifiees"])
                self.assertIsNone(apres["etiquette_connue"])

    def test_textes_taguchi_et_distinction_modeles(self):
        accueil = self.client.get("/").get_data(as_text=True)
        self.assertIn("9 configurations", accueil)
        self.assertIn("81", accueil)
        self.assertIn("plan factoriel complet", accueil)
        self.assertNotIn("30 configurations candidates", accueil)
        self.assertIn("models/wdbc_ensemble.joblib", accueil)
        self.assertIn("models/wdbc_demo.joblib", accueil)
        self.assertIn("399", accueil)
        self.assertIn("569", accueil)

        demo = self.client.get("/demo").get_data(as_text=True)
        self.assertIn("Deux modèles distincts", demo)
        self.assertIn("models/wdbc_ensemble.joblib", demo)
        self.assertIn("models/wdbc_demo.joblib", demo)
        self.assertIn("399", demo)
        self.assertIn("170", demo)
        self.assertIn("569", demo)

        validation = self.client.get("/validation").get_data(as_text=True)
        self.assertIn("9 configurations", validation)
        self.assertIn("81", validation)
        self.assertIn("30 partitions", validation)
        self.assertNotIn("30 configurations Taguchi", validation)
        self.assertIn("models/wdbc_ensemble.joblib", validation)
        self.assertIn("models/wdbc_demo.joblib", validation)

    # --- Avertissement de plage (non bloquant) -------------------------------------
    def test_pas_d_avertissement_dans_la_plage(self):
        rep = self.post_mesures(self.mesures_app0)
        self.assertEqual(rep.status_code, 200)
        r = rep.get_json()
        self.assertTrue(r["ok"])
        self.assertEqual(r["hors_plage"], [])
        self.assertEqual(r["plage_entrainement_demo"], len(webapp.X_APP))

    def test_avertissement_hors_plage_non_bloquant(self):
        mesures = dict(self.mesures_app0)
        minimum, maximum = webapp.BORNES_APP["radius_mean"]
        mesures["radius_mean"] = maximum + 1.0
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 200)
        r = rep.get_json()
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["hors_plage"]), 1)
        alerte = r["hors_plage"][0]
        self.assertEqual(alerte["variable"], "radius_mean")
        self.assertEqual(alerte["libelle"], "Rayon (moyenne)")
        self.assertAlmostEqual(alerte["valeur"], maximum + 1.0)
        self.assertAlmostEqual(alerte["min"], minimum)
        self.assertAlmostEqual(alerte["max"], maximum)

    def test_avertissement_hors_plage_sous_le_minimum(self):
        mesures = dict(self.mesures_app0)
        minimum, _ = webapp.BORNES_APP["smoothness_mean"]
        mesures["smoothness_mean"] = max(0.0, minimum / 2)
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 200)
        r = rep.get_json()
        self.assertTrue(r["ok"])
        self.assertEqual([c["variable"] for c in r["hors_plage"]], ["smoothness_mean"])

    def test_hors_plage_garde_les_erreurs_bloquantes(self):
        mesures = dict(self.mesures_app0)
        _, maximum = webapp.BORNES_APP["radius_mean"]
        mesures["radius_mean"] = maximum + 1.0
        mesures["area_mean"] = -1
        rep = self.post_mesures(mesures)
        self.assertEqual(rep.status_code, 400)
        self.assertIn("négative", " ".join(rep.get_json()["erreurs"]))


if __name__ == "__main__":
    unittest.main()
