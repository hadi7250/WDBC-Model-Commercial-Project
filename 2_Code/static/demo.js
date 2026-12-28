/* Démonstration interactive WDBC : scénarios, mesures, visite guidée. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const fmt = (x, d = 1) => Number(x).toLocaleString('fr-FR', {minimumFractionDigits: d, maximumFractionDigits: d});
  const fmtScore = (x, d = 2) => Number(x).toLocaleString('fr-FR', {minimumFractionDigits: d, maximumFractionDigits: d});
  const fmtPlage = x => Number(x).toLocaleString('fr-FR', {maximumFractionDigits: 3});
  const frTexte = t => String(t).replace(/(\d)\.(\d)/g, '$1,$2');

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  const entrees = Array.from(document.querySelectorAll('[data-variable]'));
  let scenarios = [];
  let casActif = null;
  let scenarioActif = null;
  let origine = null;
  let dernierResultat = null;
  let dernierNonModifie = null;

  // État de la visite guidée et de la révélation de l'étiquette connue.
  const etat = {
    guided: false,
    etape: 0,
    casInfo: null,        // {numero, libelle, etiquette}
    etiquetteVisible: false,
    guess: null,
    modifPrecedent: false,
  };

  function guideActif() { return etat.guided; }

  function valeursFormulaire() {
    const mesures = {};
    for (const e of entrees) mesures[e.dataset.variable] = e.value;
    return mesures;
  }

  function formatValeur(v) {
    return String(Number(Number(v).toPrecision(8)));
  }

  function remplirFormulaire(mesures) {
    for (const e of entrees) e.value = formatValeur(mesures[e.dataset.variable]);
  }

  function estModifie() {
    if (!origine) return false;
    return entrees.some(e => {
      const v = e.value.trim();
      if (v === '') return true;
      return Math.abs(Number(v) - Number(origine[e.dataset.variable])) > 1e-9 * Math.max(1, Math.abs(Number(origine[e.dataset.variable])));
    });
  }

  // Le libellé du contexte ne montre jamais l'étiquette connue si les mesures sont modifiées.
  function rendreContexteCas() {
    const zone = $('contexteCas');
    const info = etat.casInfo;
    if (!info) { zone.textContent = 'Aucun cas chargé'; return; }
    const morceaux = ['Cas de test n° ' + info.numero + (info.libelle ? ' — ' + info.libelle : '')];
    if (estModifie()) {
      morceaux.push('mesures modifiées · étiquette masquée');
    } else if (guideActif()) {
      morceaux.push(etat.etiquetteVisible ? 'étiquette connue : ' + info.etiquette : 'étiquette connue à révéler');
    } else {
      morceaux.push('étiquette connue : ' + info.etiquette);
    }
    zone.textContent = morceaux.join(' · ');
  }

  function majDrapeau() {
    const modif = estModifie();
    $('drapeauModif').classList.toggle('on', modif);
    $('aideMesures').textContent = modif ? 'Mesures modifiées · relancez l’analyse' : 'Modifiables · nombres positifs ou nuls';
    if (modif !== etat.modifPrecedent) {
      etat.modifPrecedent = modif;
      if (modif) {
        // Masquer immédiatement toute étiquette connue déjà affichée.
        etat.etiquetteVisible = false;
        etat.guess = null;
        rendreContexteCas();
        masquerEtiquettesResultat();
      } else {
        rendreContexteCas();
        const r = dernierNonModifie || dernierResultat;
        if (r && r.mesures_modifiees !== true) afficherResultat(r);
      }
    }
  }

  function afficherErreurSaisie(erreurs) {
    const box = $('erreurSaisie');
    if (!erreurs || !erreurs.length) { box.style.display = 'none'; box.replaceChildren(); return; }
    box.replaceChildren(el('strong', null, 'Vérifiez les mesures :'),
      (() => { const ul = el('ul'); erreurs.forEach(m => ul.append(el('li', null, m))); return ul; })());
    box.style.display = 'block';
  }

  function validerClient() {
    const erreurs = [];
    let premierInvalide = null;
    for (const e of entrees) {
      e.removeAttribute('aria-invalid');
      const brut = e.value.trim();
      const lib = e.dataset.libelle;
      let message = null;
      if (brut === '') message = 'Valeur manquante pour ' + lib + '.';
      else {
        const val = Number(brut);
        if (!Number.isFinite(val)) message = 'Valeur non numérique pour ' + lib + '.';
        else if (val < 0) message = 'Valeur négative pour ' + lib + ' : une mesure ne peut pas être négative.';
      }
      if (message) {
        erreurs.push(message);
        e.setAttribute('aria-invalid', 'true');
        if (!premierInvalide) premierInvalide = e;
      }
    }
    return {erreurs, premierInvalide};
  }

  function carteErreur(erreurs) {
    const box = el('div', 'errbox');
    box.append(el('strong', null, 'Analyse impossible :'));
    const ul = el('ul');
    (erreurs || ['Erreur inconnue.']).forEach(m => ul.append(el('li', null, m)));
    box.append(ul);
    return box;
  }

  function blocContributions(r) {
    const wrap = el('div');
    const head = el('div', 'subhead');
    head.append(el('h3', null, 'Explications par groupe de variables'));
    head.append(el('span', null, 'points de pourcentage'));
    wrap.append(head);
    const maxAbs = Math.max(0.1, ...r.contributions.map(c => Math.abs(c.points)));
    const liste = el('div', 'contribs');
    for (const c of r.contributions) {
      const pos = c.points >= 0;
      const row = el('div', 'contrib-row');
      row.title = c.groupe + ' — variable repère : ' + c.variable_repere + ' = ' + fmtScore(c.valeur, 3) +
        ' (percentile ' + fmt(c.percentile, 0) + ')';
      row.append(el('div', 'contrib-name', c.groupe));
      row.append(el('div', 'contrib-val ' + (pos ? 'pos' : 'neg'), (pos ? '+' : '−') + fmt(Math.abs(c.points), 1) + ' pts'));
      const track = el('div', 'contrib-track');
      const fill = el('div', 'contrib-fill ' + (pos ? 'pos' : 'neg'));
      fill.style.width = Math.max(1.5, 50 * Math.abs(c.points) / maxAbs) + '%';
      track.append(fill);
      row.append(track);
      liste.append(row);
    }
    wrap.append(liste);
    const somme = r.contributions.reduce((a, c) => a + c.points, 0);
    wrap.append(el('div', 'caption',
      'Point de départ : ' + fmt(100 * r.base, 1) + ' % (probabilité moyenne sur les cas de référence). ' +
      'Somme des contributions : ' + (somme >= 0 ? '+' : '−') + fmt(Math.abs(somme), 1) + ' points, ce qui mène à ' +
      fmt(100 * r.p_malin, 1) + ' %. Un groupe qui pousse vers « malin » est en rouge, vers « bénin » en vert. ' +
      'Survolez une ligne pour voir la variable repère.'));
    return wrap;
  }

  function blocDetails(r) {
    const det = el('details', 'extra');
    det.append(el('summary', null, 'Conflit d’indices, contrefactuel et cas similaires'));
    const body = el('div', 'extra-body');

    const mini = el('div', 'mini-grid');
    const b1 = el('div', 'mini-box');
    b1.append(el('div', 'val', fmtScore(r.conflit, 2)));
    b1.append(el('div', 'lbl', 'Conflit d’indices (0 = accord, 0,5 = équilibre)'));
    const b2 = el('div', 'mini-box');
    b2.append(el('div', 'val', fmt(100 * r.base, 1) + ' %'));
    b2.append(el('div', 'lbl', 'Probabilité de départ (cas de référence)'));
    mini.append(b1, b2);
    body.append(mini);

    const p1 = el('p');
    p1.append(el('strong', null, 'Ce qui ferait changer la classe. '));
    p1.append(document.createTextNode(frTexte(r.contrefactuel.texte)));
    body.append(p1);

    const p2 = el('p');
    p2.append(el('strong', null, 'Cas d’apprentissage les plus proches. '));
    const malins = r.similaires.filter(s => s.classe === 'malin').length;
    p2.append(document.createTextNode(malins + ' malin' + (malins > 1 ? 's' : '') + ' et ' +
      (r.similaires.length - malins) + ' bénin' + ((r.similaires.length - malins) > 1 ? 's' : '') + ' parmi les 5 cas proches.'));
    body.append(p2);
    const ul = el('ul');
    r.similaires.forEach(s => ul.append(el('li', null,
      'Cas ' + s.cas + ' — ' + s.classe + ' (distance ' + fmtScore(s.distance, 2) + ')')));
    body.append(ul);
    det.append(body);
    return det;
  }

  // Message d'évaluation entre l'étiquette connue et la réponse du modèle.
  function verdictEtiquette(r) {
    const juste = r.etiquette_connue === r.classe_proposee;
    if (juste && r.a_revoir) {
      return {cls: 'notice-warn', message: 'Étiquette connue du jeu de test : ' + r.etiquette_connue + '. La classe proposée est correcte, mais le cas est tout de même renvoyé.'};
    }
    if (juste) {
      return {cls: 'notice-ok', message: 'Étiquette connue du jeu de test : ' + r.etiquette_connue + '. La classe proposée est correcte.'};
    }
    if (r.a_revoir) {
      return {cls: 'notice-warn', message: 'Étiquette connue du jeu de test : ' + r.etiquette_connue + '. Le modèle se trompe, mais le drapeau « à revoir » est activé.'};
    }
    return {cls: 'notice-err', message: 'Étiquette connue du jeu de test : ' + r.etiquette_connue + '. Le modèle se trompe sans alerte : c’est un angle mort.'};
  }

  function majGuess(wrap) {
    wrap.querySelectorAll('.guess-btn').forEach(b => {
      b.setAttribute('aria-pressed', etat.guess === b.dataset.guess ? 'true' : 'false');
    });
  }

  // Construit la zone « deviner puis révéler » SANS écrire l'étiquette connue dans le DOM.
  function blocRevelation(r) {
    const wrap = el('div', 'guide-reveal zone-etiquette');
    const head = el('div', 'reveal-head');
    head.append(el('strong', null, 'Étiquette connue du jeu de test'));
    head.append(el('span', 'reveal-hint', 'Demandez au public de deviner avant de révéler.'));
    wrap.append(head);

    const row = el('div', 'guess-row');
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', 'Votre estimation avant la révélation');
    row.append(el('span', 'guess-label', 'Votre estimation :'));
    for (const g of ['bénin', 'malin']) {
      const b = el('button', 'guess-btn', g === 'bénin' ? 'Bénin' : 'Malin');
      b.type = 'button';
      b.dataset.guess = g;
      b.setAttribute('aria-pressed', etat.guess === g ? 'true' : 'false');
      b.addEventListener('click', () => {
        etat.guess = etat.guess === g ? null : g;
        majGuess(wrap);
      });
      row.append(b);
    }
    const btnReveler = el('button', 'btn-secondary', 'Révéler l’étiquette connue');
    btnReveler.type = 'button';
    btnReveler.id = 'btnReveler';
    btnReveler.addEventListener('click', () => revelerEtiquette(wrap, r));
    row.append(btnReveler);
    wrap.append(row);

    const res = el('div', 'reveal-result');
    res.id = 'revealResult';
    res.hidden = true;
    res.setAttribute('aria-live', 'polite');
    wrap.append(res);
    return wrap;
  }

  function revelerEtiquette(wrap, r) {
    if (r.mesures_modifiees === true || !r.etiquette_connue) return;
    etat.etiquetteVisible = true;
    const res = wrap.querySelector('#revealResult');
    res.replaceChildren();
    if (etat.guess) {
      const juste = etat.guess === r.etiquette_connue;
      res.append(el('p', 'reveal-guess ' + (juste ? 'ok' : 'ko'),
        'Votre estimation : ' + etat.guess + ' — ' + (juste ? 'correcte.' : 'incorrecte.')));
    }
    const verdict = verdictEtiquette(r);
    res.append(el('div', 'notice ' + verdict.cls, verdict.message));
    res.hidden = false;
    wrap.querySelectorAll('button').forEach(b => { b.disabled = true; });
    rendreContexteCas();
  }

  // Retire toute étiquette connue du résultat dès que les mesures sont modifiées.
  function masquerEtiquettesResultat() {
    const zone = $('resultat');
    if (!zone) return;
    zone.querySelectorAll('.zone-etiquette').forEach(n => n.remove());
    const contenu = zone.querySelector('.result-content');
    if (!contenu) return;
    contenu.append(el('div', 'notice notice-neutral zone-etiquette zone-masquee',
      'Mesures modifiées : ce n’est plus le cas du jeu de test. Son étiquette connue est masquée et ne s’applique plus.'));
  }

  function afficherResultat(r) {
    dernierResultat = r;
    if (r && r.mesures_modifiees !== true) dernierNonModifie = r;
    const zone = $('resultat');
    const bloc = el('div', 'result-content');
    const badges = el('div', 'badges');
    const classe = r.classe_proposee;
    badges.append(el('span', 'badge ' + (classe === 'malin' ? 'badge-malin' : 'badge-benin'), 'Classe proposée : ' + classe));
    if (r.a_revoir) badges.append(el('span', 'badge badge-warn', 'À revoir'));
    else badges.append(el('span', 'badge badge-ok', 'Sans renvoi'));
    bloc.append(badges);

    const pct = 100 * r.p_malin;
    bloc.append(el('div', 'big', fmt(pct, 1) + ' %'));
    bloc.append(el('div', 'sub-label', 'Probabilité de malignité, P(malin)'));
    const bar = el('div', 'bar');
    const fill = el('i', classe === 'malin' ? 'malin' : 'benin');
    fill.style.width = Math.max(0, Math.min(100, pct)) + '%';
    bar.append(fill);
    bar.append(el('b'));
    bloc.append(bar);
    const leg = el('div', 'bar-legend');
    leg.append(el('span', null, 'Seuil de décision : ' + fmt(100 * r.seuil_decision, 0) + ' %'));
    leg.append(el('span', null, 'Seuil de renvoi : ' + fmt(100 * r.seuil_revoir, 1) + ' %'));
    bloc.append(leg);

    const conf = 100 * r.confiance;
    if (r.a_revoir) {
      bloc.append(el('div', 'notice notice-warn',
        'À revoir : la confiance (' + fmt(conf, 1) + ' %) est sous le seuil de renvoi (' +
        fmt(100 * r.seuil_revoir, 1) + ' %). Le cas serait renvoyé à une relecture.'));
    } else {
      bloc.append(el('div', 'notice notice-info',
        'La confiance (' + fmt(conf, 1) + ' %) dépasse le seuil de renvoi (' +
        fmt(100 * r.seuil_revoir, 1) + ' %). La classe proposée est affichée sans renvoi.'));
    }

    if (Array.isArray(r.hors_plage) && r.hors_plage.length) {
      const wrap = el('div', 'notice notice-warn');
      wrap.append(el('strong', null, 'Valeur(s) hors de la plage observée à l’entraînement de la démonstration : '));
      const apercu = r.hors_plage.slice(0, 6).map(c =>
        c.libelle + ' = ' + fmtPlage(c.valeur) + ' (plage : ' + fmtPlage(c.min) + ' – ' + fmtPlage(c.max) + ')'
      ).join(' ; ');
      const reste = r.hors_plage.length - Math.min(6, r.hors_plage.length);
      wrap.append(document.createTextNode(apercu + (reste > 0 ? ' ; et ' + reste + ' autre' + (reste > 1 ? 's' : '') : '') + '. '));
      wrap.append(el('strong', null, 'La prédiction peut être moins fiable. '));
      wrap.append(document.createTextNode(
        'Cette comparaison avec les ' + r.plage_entrainement_demo + ' cas d’entraînement de la démonstration ne vérifie pas la validité clinique des valeurs.'));
      bloc.append(wrap);
    }

    // Zone d'étiquette connue : masquée si les mesures sont modifiées.
    if (r.mesures_modifiees === true) {
      bloc.append(el('div', 'notice notice-neutral zone-etiquette zone-masquee',
        'Mesures modifiées : ce n’est plus le cas du jeu de test. Son étiquette connue ne s’applique plus.'));
    } else if (r.etiquette_connue) {
      if (guideActif() && r.cas !== null) {
        bloc.append(blocRevelation(r));
      } else {
        const verdict = verdictEtiquette(r);
        bloc.append(el('div', 'notice ' + verdict.cls + ' zone-etiquette', verdict.message));
      }
    }

    bloc.append(blocContributions(r));
    bloc.append(blocDetails(r));
    bloc.append(el('div', 'result-disclaimer',
      'Démonstration académique : ce résultat n’est pas un diagnostic médical. Les explications décrivent le modèle, pas la maladie.'));

    zone.replaceChildren(bloc);
  }

  function ouvrirGroupeDe(champ) {
    const groupe = champ && champ.closest ? champ.closest('details.measure-group') : null;
    if (groupe) groupe.open = true;
  }

  async function analyser() {
    const {erreurs, premierInvalide} = validerClient();
    if (erreurs.length) {
      afficherErreurSaisie(erreurs);
      if (premierInvalide) {
        ouvrirGroupeDe(premierInvalide);
        premierInvalide.focus();
      }
      return;
    }
    afficherErreurSaisie([]);
    const btn = $('btnAnalyser');
    btn.disabled = true;
    btn.textContent = 'Analyse en cours…';
    if (!$('resultat').querySelector('.loading')) {
      $('resultat').replaceChildren(el('div', 'loading', 'Calcul de la probabilité et des explications…'));
    }
    try {
      const corps = {mesures: valeursFormulaire()};
      if (casActif !== null) corps.cas_test = casActif;
      const rep = await fetch('/api/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(corps)
      });
      const res = await rep.json().catch(() => ({}));
      if (!rep.ok || !res.ok) {
        $('resultat').replaceChildren(carteErreur(res.erreurs || ['Erreur lors de l’analyse (HTTP ' + rep.status + ').']));
      } else {
        afficherResultat(res);
      }
    } catch (e) {
      $('resultat').replaceChildren(carteErreur(['Le serveur local ne répond pas. Vérifiez que python webapp.py est toujours lancé.']));
    } finally {
      btn.disabled = false;
      btn.textContent = 'Analyser ce cas';
    }
  }

  async function chargerCas(index, cle, libelle) {
    casActif = index;
    scenarioActif = cle;
    const btnAnalyser = $('btnAnalyser');
    if (btnAnalyser) btnAnalyser.disabled = true;
    $('erreurChargement').style.display = 'none';
    document.querySelectorAll('.chip').forEach(c => {
      const actif = c.dataset.cle === cle;
      c.classList.toggle('active', actif);
      c.setAttribute('aria-pressed', actif ? 'true' : 'false');
    });
    $('casTest').value = cle ? '' : String(index);
    $('contexteCas').textContent = 'Chargement du cas…';
    try {
      const rep = await fetch('/api/cases/' + index);
      const data = await rep.json();
      if (!rep.ok) throw new Error((data.erreurs || ['Cas introuvable.']).join(' '));
      origine = Object.assign({}, data.mesures);
      etat.casInfo = {numero: data.cas, libelle: libelle, etiquette: data.etiquette_connue};
      etat.etiquetteVisible = false;
      etat.guess = null;
      etat.modifPrecedent = false;
      dernierResultat = null;
      dernierNonModifie = null;
      remplirFormulaire(data.mesures);
      majDrapeau();
      rendreContexteCas();
      if (btnAnalyser) btnAnalyser.disabled = false;
      await analyser();
    } catch (e) {
      $('contexteCas').textContent = 'Cas indisponible';
      const box = $('erreurChargement');
      box.textContent = 'Impossible de charger le cas : ' + e.message;
      box.style.display = 'block';
    }
  }

  // ---------- Visite guidée ----------
  function scenariosTries() {
    return scenarios.slice().sort((a, b) => (a.etape || 99) - (b.etape || 99));
  }

  function majGuideUI() {
    const liste = scenariosTries();
    const steps = $('guideEtapes');
    steps.replaceChildren();
    liste.forEach((s, i) => {
      const li = el('li');
      const b = el('button', 'guide-step-btn');
      b.type = 'button';
      b.append(el('span', 'guide-step-num', String(i + 1)));
      b.append(el('span', 'guide-step-name', s.libelle));
      if (i === etat.etape) b.setAttribute('aria-current', 'step');
      b.addEventListener('click', () => {
        if (i !== etat.etape) { etat.etiquetteVisible = false; etat.guess = null; allerEtape(i); }
      });
      li.append(b);
      steps.append(li);
    });
    const s = liste[etat.etape];
    if (!s) return;
    $('guideProgression').textContent = 'Étape ' + (etat.etape + 1) + ' sur ' + liste.length;
    $('guideEtapeTitre').textContent = s.libelle;
    $('guideEtapeTexte').textContent = s.description;
    $('guideObservation').textContent = 'À remarquer : ' + (s.observation || '');
    $('btnGuidePrecedent').disabled = etat.etape === 0;
    const derniere = etat.etape === liste.length - 1;
    $('btnGuideSuivant').disabled = derniere;
    $('btnGuideSuivant').textContent = derniere ? 'Dernière étape' : 'Étape suivante →';
  }

  async function allerEtape(n) {
    const liste = scenariosTries();
    if (!liste.length) return;
    etat.etape = Math.max(0, Math.min(liste.length - 1, n));
    majGuideUI();
    const s = liste[etat.etape];
    etat.etiquetteVisible = false;
    etat.guess = null;
    await chargerCas(s.index, s.cle, s.libelle);
  }

  function activerGuide(actif) {
    etat.guided = actif;
    const btn = $('btnGuide');
    btn.setAttribute('aria-pressed', actif ? 'true' : 'false');
    btn.setAttribute('aria-expanded', actif ? 'true' : 'false');
    btn.textContent = actif ? 'Quitter la visite guidée' : 'Démarrer la visite guidée';
    $('guideCorps').hidden = !actif;
    if (actif) {
      etat.etape = 0;
      etat.etiquetteVisible = false;
      etat.guess = null;
      majGuideUI();
      const premier = scenariosTries()[0];
      if (premier) allerEtape(0);
    } else {
      etat.etiquetteVisible = false;
      etat.guess = null;
      rendreContexteCas();
      if (dernierResultat) afficherResultat(dernierResultat);
    }
  }

  async function initialiser() {
    const box = $('erreurChargement');
    const btnAnalyser = $('btnAnalyser');
    if (btnAnalyser) btnAnalyser.disabled = true;
    if ($('resultat')) $('resultat').replaceChildren(el('div', 'loading', 'Chargement de la démonstration…'));
    try {
      const [repSc, repCas, repInfo] = await Promise.all([
        fetch('/api/scenarios'), fetch('/api/cases'), fetch('/api/info')
      ]);
      if (!repSc.ok || !repCas.ok || !repInfo.ok) throw new Error('API indisponible');
      scenarios = await repSc.json();
      const cas = await repCas.json();
      const info = await repInfo.json();

      $('pointModele').classList.remove('off');
      $('texteModele').textContent = 'Modèle chargé (' + info.fichier + ') · ' + info.nb_variables + ' mesures · ' + info.nb_groupes + ' groupes';

      const zoneChips = $('scenarios');
      zoneChips.replaceChildren();
      for (const s of scenarios) {
        const b = el('button', 'chip');
        b.type = 'button';
        b.dataset.cle = s.cle;
        b.setAttribute('aria-pressed', 'false');
        b.append(el('strong', null, s.libelle));
        b.append(el('span', null, s.description));
        b.addEventListener('click', () => {
          if (etat.guided) {
            const idx = scenariosTries().findIndex(x => x.cle === s.cle);
            if (idx >= 0) { etat.etape = idx; majGuideUI(); }
          }
          etat.etiquetteVisible = false;
          etat.guess = null;
          chargerCas(s.index, s.cle, s.libelle);
        });
        zoneChips.append(b);
      }

      const sel = $('casTest');
      for (const c of cas) {
        const opt = el('option', null, 'Cas ' + c.cas);
        opt.value = String(c.index);
        sel.append(opt);
      }
      sel.addEventListener('change', () => {
        if (sel.value === '') return;
        etat.etiquetteVisible = false;
        etat.guess = null;
        chargerCas(Number(sel.value), null, null);
      });

      if (scenarios.length) {
        const premier = scenarios[0];
        await chargerCas(premier.index, premier.cle, premier.libelle);
      }
      if (btnAnalyser) btnAnalyser.disabled = false;
    } catch (e) {
      box.textContent = 'Le serveur local ne répond pas correctement. Rechargez la page ou vérifiez que python webapp.py est lancé.';
      box.style.display = 'block';
      $('pointModele').classList.add('off');
      $('texteModele').textContent = 'Service indisponible';
      $('contexteCas').textContent = 'Aucun cas chargé';
    }
  }

  for (const e of entrees) e.addEventListener('input', majDrapeau);
  $('btnAnalyser').addEventListener('click', analyser);
  $('btnReinitialiser').addEventListener('click', () => {
    if (casActif === null) return;
    const s = scenarios.find(x => x.index === casActif);
    etat.etiquetteVisible = false;
    etat.guess = null;
    chargerCas(casActif, scenarioActif || (s ? s.cle : null), s ? s.libelle : null);
  });
  $('btnGuide').addEventListener('click', () => activerGuide(!etat.guided));
  $('btnGuidePrecedent').addEventListener('click', () => { if (etat.etape > 0) allerEtape(etat.etape - 1); });
  $('btnGuideSuivant').addEventListener('click', () => { allerEtape(etat.etape + 1); });
  $('btnGroupes').addEventListener('click', () => {
    const groupes = Array.from(document.querySelectorAll('details.measure-group'));
    const toutOuvert = groupes.length > 0 && groupes.every(g => g.open);
    groupes.forEach(g => { g.open = !toutOuvert; });
    const btn = $('btnGroupes');
    btn.textContent = toutOuvert ? 'Tout ouvrir' : 'Tout replier';
    btn.setAttribute('aria-expanded', toutOuvert ? 'false' : 'true');
  });
  initialiser();
})();
