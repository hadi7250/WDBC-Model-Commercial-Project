"""Tests cibles du lanceur lancer_tout.py, sans creer de vrai venv ni installer de paquets."""
import contextlib
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import lancer_tout  # noqa: E402


class FauxResultat:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FauxPopen:
    def __init__(self, poll_codes=None, pid=4242):
        self.pid = pid
        self._codes = list(poll_codes or [])
        self.returncode = None
        self.termine = False
        self.tue = False
        self.wait_codes = []

    def poll(self):
        if self._codes:
            self.returncode = self._codes.pop(0)
        return self.returncode

    def terminate(self):
        self.termine = True
        self.returncode = -15

    def kill(self):
        self.tue = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_codes.append(timeout)
        return self.returncode


class FauxSocket:
    def __init__(self, code=111):
        self.code = code

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def settimeout(self, timeout):
        pass

    def connect_ex(self, adresse):
        return self.code


class FauxReponse:
    def __init__(self, donnees=b'{"pret": true}', status=200):
        self.donnees = donnees
        self.status = status

    def read(self):
        return self.donnees

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def executer_main(argv_env=None, **mocks):
    """Execute lancer_tout.main avec stdout capture et mocks fournis."""
    sortie = io.StringIO()
    with mock.patch.dict(os.environ, argv_env or {}, clear=False):
        with contextlib.redirect_stdout(sortie):
            code = lancer_tout.main()
    return code, sortie.getvalue()


class VersionEtRecherchePythonTests(unittest.TestCase):
    def test_version_commande_lit_3_12(self):
        with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0, "3.12\n")):
            self.assertEqual(lancer_tout.version_commande(["python"]), (3, 12))

    def test_version_commande_refuse_erreur_ou_sortie_invalide(self):
        with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(1, "3.12\n")):
            self.assertIsNone(lancer_tout.version_commande(["python"]))
        with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0, "abc")):
            self.assertIsNone(lancer_tout.version_commande(["python"]))
        with mock.patch.object(lancer_tout.subprocess, "run", side_effect=OSError("absent")):
            self.assertIsNone(lancer_tout.version_commande(["python"]))

    def test_trouver_python_312_choisit_le_premier_compatible(self):
        versions = iter([(3, 14), (3, 12)])
        appels = []

        def faux_run(commande, **kwargs):
            appels.append(commande)
            version = next(versions)
            return FauxResultat(0, f"{version[0]}.{version[1]}\n")

        with mock.patch.object(lancer_tout, "commandes_python_312", return_value=[["py", "-3.12"], ["python3.12"]]):
            with mock.patch.object(lancer_tout.subprocess, "run", side_effect=faux_run):
                commande = lancer_tout.trouver_python_312()
        self.assertEqual(commande, ["python3.12"])
        self.assertEqual(appels[0][:2], ["py", "-3.12"])

    def test_trouver_python_312_absent_donne_les_instructions(self):
        with mock.patch.object(lancer_tout, "commandes_python_312", return_value=[["python"]]):
            with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0, "3.14\n")):
                with self.assertRaises(lancer_tout.ErreurLancement) as ctx:
                    lancer_tout.trouver_python_312()
        message = str(ctx.exception)
        self.assertIn("Python 3.12 est introuvable", message)
        self.assertIn("https://www.python.org/downloads/", message)


class EnvironnementEtDependancesTests(unittest.TestCase):
    def test_venv_existant_en_3_12_reutilise_sans_creation(self):
        with mock.patch.object(lancer_tout, "chemin_python_venv", return_value="/tmp/venv/bin/python"):
            with mock.patch.object(lancer_tout, "version_commande", return_value=(3, 12)):
                with mock.patch.object(lancer_tout.subprocess, "run") as run:
                    exe = lancer_tout.python_venv(["python3.12"], venv_dir=Path("/tmp/venv"))
        self.assertEqual(exe, "/tmp/venv/bin/python")
        run.assert_not_called()

    def test_venv_existant_avec_mauvaise_version_est_signale_sans_suppression(self):
        with mock.patch.object(lancer_tout, "chemin_python_venv", return_value="/tmp/venv/bin/python"):
            with mock.patch.object(lancer_tout, "version_commande", return_value=(3, 14)):
                with mock.patch.object(lancer_tout.subprocess, "run") as run:
                    with self.assertRaises(lancer_tout.ErreurLancement) as ctx:
                        lancer_tout.python_venv(["python3.12"], venv_dir=Path("/tmp/venv"))
        run.assert_not_called()
        self.assertIn("Python 3.14", str(ctx.exception))
        self.assertIn("ne supprime pas", str(ctx.exception))

    def test_venv_absent_est_cree_avec_python_3_12(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            with mock.patch.object(lancer_tout, "chemin_python_venv", side_effect=[None, "/tmp/.venv/bin/python"]):
                with mock.patch.object(lancer_tout, "version_commande", return_value=(3, 12)):
                    with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0)) as run:
                        exe = lancer_tout.python_venv(["py", "-3.12"], venv_dir=venv_dir)
        self.assertEqual(exe, "/tmp/.venv/bin/python")
        run.assert_called_once()
        commande = run.call_args.args[0]
        self.assertEqual(commande[:3], ["py", "-3.12", "-m"])
        self.assertEqual(commande[3], "venv")
        self.assertEqual(commande[4], str(venv_dir))

    def test_dossier_venv_incomplet_est_signale_sans_suppression(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            venv_dir.mkdir()
            with mock.patch.object(lancer_tout, "chemin_python_venv", return_value=None):
                with mock.patch.object(lancer_tout.subprocess, "run") as run:
                    with self.assertRaises(lancer_tout.ErreurLancement):
                        lancer_tout.python_venv(["py", "-3.12"], venv_dir=venv_dir)
            self.assertTrue(venv_dir.is_dir())
        run.assert_not_called()

    def test_noms_paquets_ignore_commentaires_et_lignes_vides(self):
        with tempfile.TemporaryDirectory() as dossier:
            req = Path(dossier) / "requirements.txt"
            req.write_text("# commentaire\n\nflask==3.1.3\nscikit-learn>=1.9 ; python_version >= '3.12'\n-r autre.txt\n", encoding="utf-8")
            self.assertEqual(lancer_tout.noms_paquets(req), ["flask", "scikit-learn"])

    def test_dependances_deja_installees_si_marqueur_et_paquets_presents(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            venv_dir.mkdir()
            req = Path(dossier) / "requirements.txt"
            req.write_text("flask==3.1.3\nnumpy==2.5.5\n", encoding="utf-8")
            empreinte = hashlib.sha256(req.read_bytes()).hexdigest()
            (venv_dir / ".requirements.sha256").write_text(empreinte + "\n", encoding="ascii")
            with mock.patch.object(lancer_tout, "dependances_installees", return_value=True):
                with mock.patch.object(lancer_tout.subprocess, "run") as run:
                    self.assertTrue(lancer_tout.installer_dependances("/venv/python", venv_dir, req))
        run.assert_not_called()

    def test_installation_si_requirements_a_change(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            venv_dir.mkdir()
            req = Path(dossier) / "requirements.txt"
            req.write_text("flask==3.1.3\n", encoding="utf-8")
            (venv_dir / ".requirements.sha256").write_text("ancienne_empreinte\n", encoding="ascii")
            attendu = hashlib.sha256(req.read_bytes()).hexdigest()
            with mock.patch.object(lancer_tout, "dependances_installees", return_value=True):
                with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0)) as run:
                    self.assertTrue(lancer_tout.installer_dependances("/venv/python", venv_dir, req))
            marqueur = (venv_dir / ".requirements.sha256").read_text(encoding="ascii").strip()
        self.assertEqual(marqueur, attendu)
        commande = run.call_args.args[0]
        self.assertEqual(commande[:4], ["/venv/python", "-m", "pip", "install"])
        self.assertIn("-r", commande)
        self.assertIn(str(req), commande)

    def test_installation_si_paquets_manquants_meme_si_marqueur_identique(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            venv_dir.mkdir()
            req = Path(dossier) / "requirements.txt"
            req.write_text("flask==3.1.3\n", encoding="utf-8")
            empreinte = hashlib.sha256(req.read_bytes()).hexdigest()
            (venv_dir / ".requirements.sha256").write_text(empreinte + "\n", encoding="ascii")
            with mock.patch.object(lancer_tout, "dependances_installees", return_value=False):
                with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0)) as run:
                    self.assertTrue(lancer_tout.installer_dependances("/venv/python", venv_dir, req))
        run.assert_called_once()

    def test_echec_installation_est_signale_et_marqueur_non_ecrit(self):
        with tempfile.TemporaryDirectory() as dossier:
            venv_dir = Path(dossier) / ".venv"
            venv_dir.mkdir()
            req = Path(dossier) / "requirements.txt"
            req.write_text("flask==3.1.3\n", encoding="utf-8")
            with mock.patch.object(lancer_tout, "dependances_installees", return_value=False):
                with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(1)):
                    sortie = io.StringIO()
                    with contextlib.redirect_stdout(sortie):
                        ok = lancer_tout.installer_dependances("/venv/python", venv_dir, req)
            self.assertFalse((venv_dir / ".requirements.sha256").exists())
        self.assertFalse(ok)
        self.assertIn("[ECHEC]", sortie.getvalue())

    def test_dependances_installees_renvoie_selon_code_retour(self):
        with tempfile.TemporaryDirectory() as dossier:
            req = Path(dossier) / "requirements.txt"
            req.write_text("flask==3.1.3\n", encoding="utf-8")
            with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(0)) as run:
                self.assertTrue(lancer_tout.dependances_installees("/venv/python", req))
            self.assertEqual(run.call_args.args[0][:2], ["/venv/python", "-c"])
            with mock.patch.object(lancer_tout.subprocess, "run", return_value=FauxResultat(1, "flask")):
                self.assertFalse(lancer_tout.dependances_installees("/venv/python", req))


class PortEtSiteTests(unittest.TestCase):
    def test_lire_port(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(lancer_tout.lire_port(), 5000)
        with mock.patch.dict(os.environ, {"WDBC_PORT": "5055"}):
            self.assertEqual(lancer_tout.lire_port(), 5055)
        for invalide in ("abc", "0", "70000"):
            with self.subTest(invalide=invalide):
                with mock.patch.dict(os.environ, {"WDBC_PORT": invalide}):
                    with self.assertRaises(lancer_tout.ErreurLancement):
                        lancer_tout.lire_port()

    def test_port_occupe(self):
        with mock.patch.object(lancer_tout, "socket", return_value=FauxSocket(0)):
            self.assertTrue(lancer_tout.port_occupe(5000))
        with mock.patch.object(lancer_tout, "socket", return_value=FauxSocket(111)):
            self.assertFalse(lancer_tout.port_occupe(5000))

    def test_site_pret(self):
        with mock.patch.object(lancer_tout, "urlopen", return_value=FauxReponse(b'{"pret": true}')):
            self.assertTrue(lancer_tout.site_pret("http://127.0.0.1:5000"))
        with mock.patch.object(lancer_tout, "urlopen", return_value=FauxReponse(b'{"pret": false}')):
            self.assertFalse(lancer_tout.site_pret("http://127.0.0.1:5000"))
        with mock.patch.object(lancer_tout, "urlopen", return_value=FauxReponse(b"{}", status=500)):
            self.assertFalse(lancer_tout.site_pret("http://127.0.0.1:5000"))
        with mock.patch.object(lancer_tout, "urlopen", side_effect=OSError("refus")):
            self.assertFalse(lancer_tout.site_pret("http://127.0.0.1:5000"))


class MainTests(unittest.TestCase):
    def test_site_deja_en_marche_ouvre_le_navigateur_et_ne_l_arrete_pas(self):
        with mock.patch.object(lancer_tout, "port_occupe", return_value=True):
            with mock.patch.object(lancer_tout, "site_pret", return_value=True):
                with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                    with mock.patch.object(lancer_tout, "trouver_python_312") as trouver:
                        with mock.patch.object(lancer_tout.subprocess, "Popen") as popen:
                            with mock.patch.object(lancer_tout.time, "sleep", side_effect=KeyboardInterrupt):
                                code, sortie = executer_main()
        self.assertEqual(code, 0)
        ouvrir.assert_called_once_with("http://127.0.0.1:5000")
        trouver.assert_not_called()
        popen.assert_not_called()
        self.assertIn("deja en marche", sortie)
        self.assertIn("n'arretera pas", sortie)

    def test_port_occupe_par_un_autre_programme(self):
        with mock.patch.object(lancer_tout, "port_occupe", return_value=True):
            with mock.patch.object(lancer_tout, "site_pret", return_value=False):
                with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                    with mock.patch.object(lancer_tout.subprocess, "Popen") as popen:
                        code, sortie = executer_main({"WDBC_PORT": "5000"})
        self.assertEqual(code, 1)
        ouvrir.assert_not_called()
        popen.assert_not_called()
        self.assertIn("port 5000 est occupe par un autre programme", sortie)
        self.assertIn("WDBC_PORT=5001", sortie)

    def test_python_3_12_introuvable_arrete_avec_instructions(self):
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", side_effect=lancer_tout.ErreurLancement("Python 3.12 est introuvable.")):
                with mock.patch.object(lancer_tout.subprocess, "Popen") as popen:
                    code, sortie = executer_main()
        self.assertEqual(code, 1)
        popen.assert_not_called()
        self.assertIn("Python 3.12 est introuvable", sortie)

    def test_echec_dependances_arrete_sans_demarrer_le_site(self):
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=False):
                        with mock.patch.object(lancer_tout.subprocess, "Popen") as popen:
                            code, sortie = executer_main()
        self.assertEqual(code, 1)
        popen.assert_not_called()

    def test_chemin_normal_demarre_ouvre_et_arrete_sur_ctrl_c(self):
        faux = FauxPopen()
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=True):
                        with mock.patch.object(lancer_tout.subprocess, "Popen", return_value=faux) as popen:
                            with mock.patch.object(lancer_tout, "site_pret", return_value=True):
                                with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                                    with mock.patch.object(lancer_tout.time, "sleep", side_effect=KeyboardInterrupt):
                                        code, sortie = executer_main()
        self.assertEqual(code, 0)
        commande = popen.call_args.args[0]
        self.assertEqual(commande, ["/venv/python", str(lancer_tout.WEBAPP)])
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["WDBC_PORT"], "5000")
        self.assertEqual(popen.call_args.kwargs["cwd"], lancer_tout.BASE)
        ouvrir.assert_called_once_with("http://127.0.0.1:5000")
        self.assertTrue(faux.termine)
        self.assertIn("Termine.", sortie)

    def test_port_alternatif_donne_la_bonne_adresse(self):
        faux = FauxPopen()
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=True):
                        with mock.patch.object(lancer_tout.subprocess, "Popen", return_value=faux) as popen:
                            with mock.patch.object(lancer_tout, "site_pret", return_value=True):
                                with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                                    with mock.patch.object(lancer_tout.time, "sleep", side_effect=KeyboardInterrupt):
                                        code, sortie = executer_main({"WDBC_PORT": "5055"})
        self.assertEqual(code, 0)
        self.assertEqual(popen.call_args.kwargs["env"]["WDBC_PORT"], "5055")
        ouvrir.assert_called_once_with("http://127.0.0.1:5055")
        self.assertIn("http://127.0.0.1:5055", sortie)

    def test_le_site_ne_repond_pas_avant_le_delai(self):
        faux = FauxPopen()
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=True):
                        with mock.patch.object(lancer_tout.subprocess, "Popen", return_value=faux):
                            with mock.patch.object(lancer_tout, "site_pret", return_value=False):
                                with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                                    with mock.patch.object(lancer_tout.time, "sleep"):
                                        with mock.patch.object(lancer_tout.time, "monotonic", side_effect=[0.0, 0.0, 999.0, 999.0]):
                                            code, sortie = executer_main()
        self.assertEqual(code, 1)
        ouvrir.assert_not_called()
        self.assertTrue(faux.termine)
        self.assertIn("ne repond pas apres", sortie)

    def test_le_site_s_arrete_avant_de_repondre(self):
        faux = FauxPopen(poll_codes=[3])
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=True):
                        with mock.patch.object(lancer_tout.subprocess, "Popen", return_value=faux):
                            with mock.patch.object(lancer_tout, "ouvrir_navigateur") as ouvrir:
                                code, sortie = executer_main()
        self.assertEqual(code, 1)
        ouvrir.assert_not_called()
        self.assertIn("code 3", sortie)

    def test_le_site_s_arrete_pendant_la_supervision(self):
        faux = FauxPopen(poll_codes=[None, 1])
        with mock.patch.object(lancer_tout, "port_occupe", return_value=False):
            with mock.patch.object(lancer_tout, "trouver_python_312", return_value=["py", "-3.12"]):
                with mock.patch.object(lancer_tout, "python_venv", return_value="/venv/python"):
                    with mock.patch.object(lancer_tout, "installer_dependances", return_value=True):
                        with mock.patch.object(lancer_tout.subprocess, "Popen", return_value=faux):
                            with mock.patch.object(lancer_tout, "site_pret", return_value=True):
                                with mock.patch.object(lancer_tout, "ouvrir_navigateur"):
                                    with mock.patch.object(lancer_tout.time, "sleep"):
                                        code, sortie = executer_main()
        self.assertEqual(code, 1)
        self.assertIn("Le site s'est arrete (code 1)", sortie)
        self.assertFalse(faux.termine)


if __name__ == "__main__":
    unittest.main()
