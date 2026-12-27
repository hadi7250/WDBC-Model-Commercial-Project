#!/usr/bin/env python3
"""Lance le site web WDBC d'un seul geste, depuis VS Code ou un terminal.

Le script :
  1. cherche un interpreteur Python 3.12 (version exigee par le projet et ses modeles) ;
  2. cree l'environnement local .venv si besoin, verifie sa version de Python et
     installe requirements.txt si des bibliotheques manquent ou si le fichier a change ;
  3. demarre webapp.py avec le Python de .venv ;
  4. attend que le site reponde, puis ouvre http://127.0.0.1:5000 dans le navigateur ;
  5. reste actif pour afficher l'etat du site. Ctrl+C arrete seulement le site
     demarre par ce script.

Dans VS Code : ouvrir ce fichier, puis cliquer sur « Run Python File ».
L'interpreteur choisi dans VS Code pour ce fichier peut etre different de 3.12 :
le script cherche lui-meme Python 3.12 pour creer .venv.

Port : 5000 par defaut. Pour un autre port, definir WDBC_PORT avant le lancement.
Usage :
    python lancer_tout.py
    Ctrl+C
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from socket import AF_INET, SOCK_STREAM, socket
from urllib.request import urlopen

BASE = Path(__file__).resolve().parent
VENV_DIR = BASE / ".venv"
REQUIREMENTS_FILE = BASE / "requirements.txt"
WEBAPP = BASE / "webapp.py"
PORT_DEFAUT = 5000
DELAI_ATTENTE = 60  # secondes maximum d'attente du site
PYTHON_ATTENDU = (3, 12)

CODE_VERSION = "import sys; print('%d.%d' % sys.version_info[:2])"
CODE_CONTROLE_DEPENDANCES = (
    "import importlib.metadata as m, sys\n"
    "manquants = []\n"
    "for nom in sys.argv[1:]:\n"
    "    try:\n"
    "        m.version(nom)\n"
    "    except m.PackageNotFoundError:\n"
    "        manquants.append(nom)\n"
    "print(','.join(manquants))\n"
    "sys.exit(1 if manquants else 0)\n"
)

# Messages immediats, meme si la sortie est redirigee vers un fichier.
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


class ErreurLancement(Exception):
    """Erreur de configuration ou de lancement, affichee clairement a l'utilisateur."""


def fmt_version(version):
    return f"{version[0]}.{version[1]}" if version else "inconnue"


def version_commande(commande):
    """Renvoie (majeur, mineur) de l'interpreteur, ou None s'il est inutilisable."""
    try:
        resultat = subprocess.run(
            [*commande, "-c", CODE_VERSION],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if resultat.returncode != 0:
        return None
    morceaux = (resultat.stdout or "").strip().split(".")
    if len(morceaux) != 2:
        return None
    try:
        return int(morceaux[0]), int(morceaux[1])
    except ValueError:
        return None


def commandes_python_312():
    """Candidats d'interpreteurs a essayer, dans l'ordre."""
    if sys.version_info[:2] == PYTHON_ATTENDU:
        yield [sys.executable]
    if os.name == "nt":
        yield ["py", "-3.12"]
        yield ["python3.12"]
        yield ["python"]
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            exe = Path(local_app_data) / "Programs" / "Python" / "Python312" / "python.exe"
            yield [str(exe)]
    else:
        yield ["python3.12"]
        yield ["python3"]
        yield ["python"]


def trouver_python_312():
    """Renvoie la commande d'un Python 3.12, ou leve ErreurLancement."""
    for commande in commandes_python_312():
        if version_commande(commande) == PYTHON_ATTENDU:
            return commande
    raise ErreurLancement(
        "Python 3.12 est introuvable. Le projet et ses modeles sauvegardes exigent Python 3.12.\n"
        "  Installez Python 3.12 depuis https://www.python.org/downloads/ (sur Windows, cochez "
        "« Add python.exe to PATH »).\n"
        "  Fermez puis rouvrez VS Code ou le terminal, et relancez lancer_tout.py."
    )


def chemin_python_venv(venv_dir=VENV_DIR):
    """Chemin de l'executable Python de l'environnement, ou None s'il est absent."""
    candidats = [
        venv_dir / "Scripts" / "python.exe",  # Windows
        venv_dir / "bin" / "python",          # macOS / Linux
    ]
    for chemin in candidats:
        if chemin.exists():
            return str(chemin)
    return None


def python_venv(base_cmd, venv_dir=VENV_DIR):
    """Cree ou verifie l'environnement local, et renvoie son executable Python."""
    exe = chemin_python_venv(venv_dir)
    if exe:
        version = version_commande([exe])
        if version != PYTHON_ATTENDU:
            raise ErreurLancement(
                f"L'environnement {venv_dir} utilise Python {fmt_version(version)}, "
                f"mais il faut Python {fmt_version(PYTHON_ATTENDU)}.\n"
                "  Le script ne supprime pas un environnement existant. Renommez ou supprimez "
                f"vous-meme le dossier {venv_dir}, puis relancez lancer_tout.py."
            )
        print(f"[configuration] Environnement Python {fmt_version(version)} deja present : {venv_dir}")
        return exe

    if venv_dir.exists():
        raise ErreurLancement(
            f"Le dossier {venv_dir} existe mais ne contient pas d'executable Python.\n"
            "  Le script ne supprime pas un environnement existant. Renommez ou supprimez "
            "vous-meme ce dossier incomplet, puis relancez lancer_tout.py."
        )

    print(f"[configuration] Creation de l'environnement Python {fmt_version(PYTHON_ATTENDU)} : {venv_dir}...")
    resultat = subprocess.run([*base_cmd, "-m", "venv", str(venv_dir)], cwd=BASE)
    if resultat.returncode != 0:
        raise ErreurLancement(
            "Impossible de creer l'environnement .venv. "
            "Verifiez que le module venv est installe (paquet Python standard), puis relancez lancer_tout.py."
        )
    exe = chemin_python_venv(venv_dir)
    if not exe:
        raise ErreurLancement(
            f"L'environnement {venv_dir} a ete cree, mais son executable Python est introuvable."
        )
    version = version_commande([exe])
    if version != PYTHON_ATTENDU:
        raise ErreurLancement(
            f"L'environnement {venv_dir} a ete cree avec Python {fmt_version(version)}, "
            f"mais il faut Python {fmt_version(PYTHON_ATTENDU)}."
        )
    print(f"[configuration] Environnement cree avec Python {fmt_version(version)}.")
    return exe


def noms_paquets(requirements_file=REQUIREMENTS_FILE):
    """Noms des paquets declares dans requirements.txt."""
    noms = []
    for brute in requirements_file.read_text(encoding="utf-8").splitlines():
        ligne = brute.split("#", 1)[0].strip()
        if not ligne or ligne.startswith("-"):
            continue
        nom = re.split(r"[<>=!~;\[\s]", ligne)[0].strip()
        if nom:
            noms.append(nom)
    return noms


def dependances_installees(exe, requirements_file=REQUIREMENTS_FILE):
    """Vrai si chaque paquet de requirements.txt est present dans l'environnement."""
    noms = noms_paquets(requirements_file)
    if not noms:
        return True
    try:
        resultat = subprocess.run(
            [exe, "-c", CODE_CONTROLE_DEPENDANCES, *noms],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=BASE,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return resultat.returncode == 0


def installer_dependances(exe, venv_dir=VENV_DIR, requirements_file=REQUIREMENTS_FILE):
    """Installe requirements.txt s'il a change ou si des paquets manquent."""
    if not requirements_file.is_file():
        raise ErreurLancement(f"Fichier de dependances introuvable : {requirements_file}")

    empreinte = hashlib.sha256(requirements_file.read_bytes()).hexdigest()
    marqueur = venv_dir / ".requirements.sha256"
    if (
        marqueur.exists()
        and marqueur.read_text(encoding="ascii").strip() == empreinte
        and dependances_installees(exe, requirements_file)
    ):
        print("[dependances]   Deja installees (requirements.txt inchange et paquets presents).")
        return True

    raison = "requirements.txt a change" if marqueur.exists() else "premiere installation"
    if marqueur.exists() and marqueur.read_text(encoding="ascii").strip() == empreinte:
        raison = "des paquets manquent"
    print(f"[dependances]   Installation depuis requirements.txt ({raison})...")
    try:
        resultat = subprocess.run(
            [
                exe,
                "-m",
                "pip",
                "install",
                "--timeout",
                "120",
                "--retries",
                "10",
                "-r",
                str(requirements_file),
            ],
            cwd=BASE,
        )
    except OSError as exc:
        print(f"[ECHEC] Installation des dependances impossible : {exc}")
        return False
    if resultat.returncode != 0:
        print(
            "[ECHEC] Installation des dependances impossible. "
            "Verifiez la connexion internet ou le pare-feu, puis relancez lancer_tout.py."
        )
        return False

    marqueur.write_text(empreinte + "\n", encoding="ascii")
    print("[dependances]   Installation terminee.")
    return True


def lire_port():
    """Port du site : WDBC_PORT si defini, sinon 5000."""
    brut = os.environ.get("WDBC_PORT", "").strip()
    if not brut:
        return PORT_DEFAUT
    try:
        port = int(brut)
    except ValueError:
        raise ErreurLancement(
            f"WDBC_PORT invalide : « {brut} ». Utilisez un nombre entier entre 1 et 65535."
        ) from None
    if not 1 <= port <= 65535:
        raise ErreurLancement(
            f"WDBC_PORT invalide : {port}. Utilisez un nombre entier entre 1 et 65535."
        )
    return port


def port_occupe(port):
    with socket(AF_INET, SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def site_pret(url):
    """Vrai si le site WDBC repond sur /api/info avec pret = true."""
    try:
        with urlopen(url + "/api/info", timeout=2) as reponse:
            if reponse.status != 200:
                return False
            donnees = json.loads(reponse.read().decode("utf-8"))
            return bool(donnees.get("pret"))
    except Exception:
        return False


def ouvrir_navigateur(url):
    print(f"Ouverture du navigateur : {url}")
    try:
        ouvert = webbrowser.open(url)
    except Exception:
        ouvert = False
    if not ouvert:
        print(f"[attention] Le navigateur ne s'est pas ouvert seul. Ouvrez {url} manuellement.")


def arreter(enfant):
    """Arrete uniquement le processus Flask demarre par ce script."""
    if enfant.poll() is not None:
        return
    try:
        enfant.terminate()
        enfant.wait(timeout=5)
    except subprocess.TimeoutExpired:
        enfant.kill()
        try:
            enfant.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    except OSError:
        pass


def attendre_demarrage(enfant, url, delai=DELAI_ATTENTE):
    """Attend que le site reponde. Renvoie (ok, message)."""
    fin = time.monotonic() + delai
    while time.monotonic() < fin:
        if enfant.poll() is not None:
            return False, (
                f"Le site s'est arrete avant de repondre (code {enfant.poll()}). "
                "Lisez les messages affiches plus haut."
            )
        if site_pret(url):
            return True, ""
        time.sleep(0.5)
    if enfant.poll() is not None:
        return False, (
            f"Le site s'est arrete avant de repondre (code {enfant.poll()}). "
            "Lisez les messages affiches plus haut."
        )
    if site_pret(url):
        return True, ""
    return False, (
        f"Le site ne repond pas apres {delai} secondes ({url}). "
        "Le demarrage est annule et le processus est arrete."
    )


def main():
    try:
        port = lire_port()
    except ErreurLancement as erreur:
        print(f"[ECHEC] {erreur}")
        return 1
    url = f"http://127.0.0.1:{port}"

    # Cas 1 : le port est deja utilise. On distingue notre site d'un autre programme.
    if port_occupe(port):
        if site_pret(url):
            print(f"[deja en marche] Le site WDBC repond deja sur {url}.")
            print("  Ce script n'a pas demarre ce site : Ctrl+C n'arretera pas ce site.")
            ouvrir_navigateur(url)
            print("Ctrl+C pour quitter ce script.\n")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nLe site deja en marche n'a pas ete arrete. Termine.")
            return 0
        autre = port + 1 if port < 65535 else 5001
        print(f"[ECHEC] Le port {port} est occupe par un autre programme, pas par le site WDBC.")
        print(f"  Utilisez un autre port, par exemple WDBC_PORT={autre}, puis relancez lancer_tout.py.")
        return 1

    # Etapes 1 et 2 : Python 3.12, environnement local, dependances.
    try:
        base_cmd = trouver_python_312()
        exe = python_venv(base_cmd)
        if not installer_dependances(exe):
            return 1
    except (ErreurLancement, OSError) as erreur:
        print(f"[ECHEC] {erreur}")
        return 1

    # Etape 3 : demarrage du site avec le Python de l'environnement local.
    env = {**os.environ, "PYTHONUTF8": "1", "WDBC_PORT": str(port)}
    try:
        enfant = subprocess.Popen([exe, str(WEBAPP)], cwd=BASE, env=env)
    except OSError as erreur:
        print(f"[ECHEC] Impossible de demarrer webapp.py : {erreur}")
        return 1
    print(f"[demarrage]      Site WDBC (port {port}, pid {enfant.pid})")

    # Etape 4 : attente de la reponse, puis ouverture du navigateur.
    ok, message = attendre_demarrage(enfant, url)
    if not ok:
        print(f"[ECHEC] {message}")
        arreter(enfant)
        return 1
    print(f"[ok]             Le site repond sur {url}")
    ouvrir_navigateur(url)
    print("Ctrl+C pour arreter le site demarre par ce script.\n")

    # Etape 5 : supervision jusqu'a Ctrl+C ou arret du site.
    try:
        while True:
            code = enfant.poll()
            if code is not None:
                print(f"[ECHEC] Le site s'est arrete (code {code}).")
                return 1
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nArret du site...")
    finally:
        arreter(enfant)
    print("Termine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
