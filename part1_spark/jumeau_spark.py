"""
jumeau_spark.py : jumeau numérique du Lagrange Spark (IQM, 5 qubits en étoile)
==============================================================================

Simule les circuits de partie1.ipynb avec le bruit MESURÉ sur le Spark (rapport de
calibration du 12/12/2026), au lieu du profil générique « sample-chip » d'IQMFakeAdonis.

Modèle : 4 sources de bruit, chacune activable séparément (voir bilan_erreurs) :
  - "portes"  : chaque PRX et chaque CZ a exactement la fidélité mesurée (RB / IRB) :
                relaxation T1/T2 pendant la porte + dépolarisation qui complète ;
  - "attente" : relaxation des qubits qui attendent. Le circuit est ordonnancé au plus
                tôt (ASAP, comme le compilateur iqm.pulse). Sans DD : T2 Ramsey ;
                avec DD : T2 écho (= DD idéal, borne optimiste) ;
  - "lecture" : erreurs de lecture asymétriques mesurées, P(1|0) et P(0|1) ;
  - "init"    : population excitée résiduelle au départ du circuit.
Les qubits sont placés exactement comme le sérialiseur IQM les envoie à la machine
(layout initial du circuit transpilé, indice physique i = QB(i+1)).

Utilisation dans partie1.ipynb : nouvelle cellule APRÈS la section 7, contenant
    %run -i jumeau_spark.py
puis, au choix :
    comparer_ordres()               # prédit les 24 ORDRE_BRANCHES possibles
    bilan_erreurs([3, 0, 4, 1])     # part de chaque source d'erreur
    BACKEND = "jumeau"              # puis sections 8 à 11 : tableau complet prédit
Nouvelle calibration (rapport .zip du tableau de bord Lagrange) :
    CALIBRATION = charger_calibration("report.zip")
"""
import re
import zipfile
from itertools import permutations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Delay
from qiskit.transpiler import InstructionDurations, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, ASAPScheduleAnalysis, PadDelay
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, ReadoutError, RelaxationNoisePass, depolarizing_error,
                              pauli_error, thermal_relaxation_error)

QUBITS = ["QB1", "QB2", "QB3", "QB4", "QB5"]  # indice physique i <-> QB(i+1), centre = QB3
SOURCES = ("portes", "attente", "lecture", "init")
NOMS_COURTS = {"ghz": "GHZ F", "graphe_etoile": "Etoile S", "cluster_lineaire": "Cluster S"}

# Valeurs finales du run.log du rapport 78ca3e2f (calibration du 12/12/2026, 03:05-03:43 à Turin).
# PRX, CZ et lecture : mêmes chiffres que le tableau de bord. Lecture : porte "measure"
# (celle des circuits) ; le tableau de bord affiche "measure_fidelity" (taux global équivalent).
CALIBRATION = {
    "source": "calibration Spark du 12/12/2026 (rapport 78ca3e2f)",
    "T1": {"QB1": 51.49e-6, "QB2": 51.23e-6, "QB3": 33.99e-6, "QB4": 45.96e-6, "QB5": 46.17e-6},
    "T2": {"QB1": 22.12e-6, "QB2": 10.05e-6, "QB3": 11.95e-6, "QB4": 11.76e-6, "QB5": 12.20e-6},
    "T2_echo": {"QB1": 29.21e-6, "QB2": 21.96e-6, "QB3": 25.56e-6, "QB4": 24.87e-6, "QB5": 26.58e-6},
    "F_prx": {"QB1": 0.9997, "QB2": 0.9994, "QB3": 0.9997, "QB4": 0.9996, "QB5": 0.9996},
    "F_cz": {("QB1", "QB3"): 0.9902, ("QB2", "QB3"): 0.9888,
             ("QB3", "QB4"): 0.9957, ("QB3", "QB5"): 0.9939},
    "P1_si_0": {"QB1": 0.003267, "QB2": 0.01599, "QB3": 0.003066, "QB4": 0.002884, "QB5": 0.00823},
    "P0_si_1": {"QB1": 0.02961, "QB2": 0.03576, "QB3": 0.0184, "QB4": 0.09001, "QB5": 0.03169},
    "init": {"QB1": 0.007591, "QB2": 0.008412, "QB3": 0.007356, "QB4": 0.008873, "QB5": 0.004244},
    "duree_prx": 16e-9,
    "duree_cz": 60e-9,
    "duree_mesure": 5.3e-7,
}


# --------------------------------------------------------------------------
# Lecture d'un rapport de calibration Lagrange
# --------------------------------------------------------------------------
def charger_calibration(chemin_zip, lecture="measure"):
    """Lit le rapport de calibration (.zip téléchargé sur le tableau de bord Lagrange).

    lecture : "measure" (porte utilisée par les circuits, défaut) ou "measure_fidelity".
    Prend la DERNIÈRE occurrence de chaque grandeur dans run.log (= valeur finale).
    """
    with zipfile.ZipFile(chemin_zip) as z:
        nom = next(n for n in z.namelist() if n.endswith("run.log"))
        txt = z.read(nom).decode("utf-8", errors="replace")

    def val(*cles, defaut=None):
        for cle in cles:
            trouves = re.findall(re.escape(cle) + r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", txt)
            if trouves:
                return float(trouves[-1])
        if defaut is None:
            raise KeyError(f"grandeur introuvable dans le rapport : {cles[0]}")
        return defaut

    ssro = f"metrics.ssro.{lecture}.constant"
    init = "characterization.model.{q}.init_error:herald=measure.constant:measure={m}.constant"
    cal = {
        "source": f"rapport {chemin_zip}",
        "T1": {q: val(f"characterization.model.{q}.t1_time") for q in QUBITS},
        "T2": {q: val(f"characterization.model.{q}.t2_time") for q in QUBITS},
        "T2_echo": {q: val(f"characterization.model.{q}.t2_echo_time") for q in QUBITS},
        "F_prx": {q: val(f"metrics.rb.prx.drag_crf_sx.{q}.fidelity:par=d2") for q in QUBITS},
        "F_cz": {(a, b): val(f"metrics.irb.cz.crf_acstarkcrf.{a}__{b}.fidelity:par=d2")
                 for a, b in [("QB1", "QB3"), ("QB2", "QB3"), ("QB3", "QB4"), ("QB3", "QB5")]},
        "P1_si_0": {q: val(f"{ssro}.{q}.error_0_to_1:herald=measure.constant") for q in QUBITS},
        "P0_si_1": {q: val(f"{ssro}.{q}.error_1_to_0:herald=measure.constant") for q in QUBITS},
        "init": {q: val(init.format(q=q, m=lecture), init.format(q=q, m="measure"), defaut=0.0)
                 for q in QUBITS},
        "duree_prx": val("gates.prx.drag_crf_sx.QB1.duration", defaut=16e-9),
        "duree_cz": max(val(f"gates.cz.crf_acstarkcrf.{p}.duration", defaut=60e-9)
                        for p in ["QB1__QB3", "QB2__QB3", "QB3__QB4", "QB3__QB5"]),
        "duree_mesure": 5.3e-7,
    }
    return cal


def resume_calibration(cal=None):
    """Quelques chiffres clés (utile pour la colonne Optimizations)."""
    cal = cal or CALIBRATION
    lecture_ok = np.prod([1 - (cal["P1_si_0"][q] + cal["P0_si_1"][q]) / 2 for q in QUBITS])
    cz_ok = np.prod(list(cal["F_cz"].values()))
    print(f"{cal['source']}")
    print(f"  tirs sans aucune erreur de lecture (5 qubits) : {lecture_ok:.1%}")
    print(f"  produit des 4 fidélités CZ (circuit GHZ)      : {cz_ok:.1%}")
    meilleurs = sorted(cal["F_cz"].items(), key=lambda kv: -kv[1])
    print("  coupleurs du meilleur au pire : "
          + ", ".join(f"{a}-{b} {f:.2%}" for (a, b), f in meilleurs))


# --------------------------------------------------------------------------
# Modèle de bruit
# --------------------------------------------------------------------------
def _fid_processus_thermique(t, T1, T2):
    """Fidélité de processus d'une relaxation T1/T2 de durée t sur 1 qubit."""
    return (1 + 2 * np.exp(-t / T2) + np.exp(-t / T1)) / 4


def _lambda_depol(F_moyenne, Fpro_thermique, d):
    """λ (convention Qiskit) tel que relaxation puis dépolarisation redonne la fidélité mesurée."""
    Fpro_cible = ((d + 1) * F_moyenne - 1) / d
    lam = (Fpro_thermique - Fpro_cible) / (Fpro_thermique - 1 / d ** 2)
    return float(min(max(lam, 0.0), 1.0))


def _modele_bruit(cal, sources):
    nm = NoiseModel(basis_gates=["r", "cz"])
    idx = {q: i for i, q in enumerate(QUBITS)}
    if "portes" in sources:
        t = cal["duree_prx"]
        for q in QUBITS:
            T1, T2 = cal["T1"][q], cal["T2_echo"][q]
            lam = _lambda_depol(cal["F_prx"][q], _fid_processus_thermique(t, T1, T2), 2)
            erreur = thermal_relaxation_error(T1, T2, t).compose(depolarizing_error(lam, 1))
            nm.add_quantum_error(erreur, "r", [idx[q]])
        t = cal["duree_cz"]
        for (a, b), F in cal["F_cz"].items():
            tha = thermal_relaxation_error(cal["T1"][a], cal["T2_echo"][a], t)
            thb = thermal_relaxation_error(cal["T1"][b], cal["T2_echo"][b], t)
            Fth = (_fid_processus_thermique(t, cal["T1"][a], cal["T2_echo"][a])
                   * _fid_processus_thermique(t, cal["T1"][b], cal["T2_echo"][b]))
            dep = depolarizing_error(_lambda_depol(F, Fth, 4), 2)
            nm.add_quantum_error(tha.expand(thb).compose(dep), "cz", [idx[a], idx[b]])
            nm.add_quantum_error(thb.expand(tha).compose(dep), "cz", [idx[b], idx[a]])
    if "lecture" in sources:
        for q in QUBITS:
            p10, p01 = cal["P1_si_0"][q], cal["P0_si_1"][q]
            nm.add_readout_error(ReadoutError([[1 - p10, p10], [p01, 1 - p01]]), [idx[q]])
    return nm


def _vers_physique(circ):
    """Réécrit un circuit transpilé sur les qubits PHYSIQUES (indice i = QB(i+1)), avec la
    même règle que le sérialiseur IQM (iqm.qiskit_iqm.qiskit_to_iqm.serialize_instructions).
    Indispensable : le transpileur IQM réordonne les qubits du circuit."""
    lay = circ.layout
    if lay is not None and lay.initial_layout.get_registers() == set(circ.qregs):
        phys = {q: p for p, q in lay.initial_layout.get_physical_bits().items()}
    else:
        phys = {q: circ.find_bit(q).index for q in circ.qubits}
    out = QuantumCircuit(len(QUBITS), circ.num_clbits, name=circ.name)
    for ci in circ.data:
        out.append(ci.operation, [out.qubits[phys[q]] for q in ci.qubits],
                   [out.clbits[circ.find_bit(c).index] for c in ci.clbits])
    return out


class JumeauSpark:
    """Simulateur du Spark avec la même interface run() que les backends du notebook."""

    def __init__(self, cal=None, dd=False, sources=SOURCES, ordonnancement="asap"):
        self.cal = cal or CALIBRATION
        self.dd = bool(dd)
        self.sources = tuple(sources)
        if set(self.sources) - set(SOURCES):
            raise ValueError(f"sources possibles : {SOURCES}")
        self.name = f"jumeau_spark (DD {'idéal' if self.dd else 'off'})"
        self._sim = AerSimulator(method="density_matrix",
                                 noise_model=_modele_bruit(self.cal, self.sources))
        ns = lambda s: int(round(s * 1e9))  # durées en ns (dt = 1 ns)
        durees = InstructionDurations([("r", None, ns(self.cal["duree_prx"])),
                                       ("cz", None, ns(self.cal["duree_cz"])),
                                       ("measure", None, ns(self.cal["duree_mesure"]))], dt=1e-9)
        analyse = {"asap": ASAPScheduleAnalysis, "alap": ALAPScheduleAnalysis}[ordonnancement]
        self._ordonnancer = PassManager([analyse(durees), PadDelay(durations=durees)])
        T2_attente = self.cal["T2_echo" if self.dd else "T2"]
        self._relaxer = PassManager([RelaxationNoisePass(
            [self.cal["T1"][q] for q in QUBITS], [T2_attente[q] for q in QUBITS],
            dt=1e-9, op_types=Delay)])

    def _preparer(self, circ):
        qc = _vers_physique(circ)
        if "attente" in self.sources:
            qc = self._relaxer.run(self._ordonnancer.run(qc))
        if "init" in self.sources:
            debut = QuantumCircuit(len(QUBITS))
            for i, q in enumerate(QUBITS):
                p = self.cal["init"][q]
                if p > 0:
                    debut.append(pauli_error([("X", p), ("I", 1 - p)]).to_instruction(), [i])
            qc = qc.compose(debut, qubits=range(len(QUBITS)), front=True)
        return qc

    def run(self, circuits, shots=4000, seed_simulator=None, **options):
        if isinstance(circuits, QuantumCircuit):
            circuits = [circuits]
        return self._sim.run([self._preparer(c) for c in circuits], shots=shots,
                             seed_simulator=seed_simulator)


# --------------------------------------------------------------------------
# Intégration au notebook
# --------------------------------------------------------------------------
def _verifier_notebook():
    manquants = [f for f in ("catalogue", "preparer", "analyser") if f not in globals()]
    if manquants:
        raise RuntimeError("Fonctions du notebook introuvables (" + ", ".join(manquants) + ") : "
                           "exécute d'abord les sections 1 à 7, puis « %run -i jumeau_spark.py ».")


def _comptes(job, noms):
    res = job.result()
    return {nom: dict(res.get_counts(k)) for k, nom in enumerate(noms)}


def comparer_ordres(ordres=None, shots=200_000, seed=1234):
    """Prédit les résultats raw (sans DD et DD idéal) pour chaque ORDRE_BRANCHES.

    Par défaut les 24 permutations de [0, 1, 3, 4]. Trié par cluster (le plus fragile).
    Résolution statistique : environ ±0,002 avec 200 000 tirs.
    """
    import pandas as pd
    from iqm.qiskit_iqm import IQMFakeAdonis
    _verifier_notebook()
    etats = catalogue(variantes_ghz=False, controles=False)
    backend_t = IQMFakeAdonis()
    ordres = [list(p) for p in permutations([0, 1, 3, 4])] if ordres is None else [list(o) for o in ordres]
    jumeaux = {"sans DD": JumeauSpark(CALIBRATION, dd=False), "DD idéal": JumeauSpark(CALIBRATION, dd=True)}
    lignes = []
    for i, ordre in enumerate(ordres):
        print(f"  ordre {i + 1}/{len(ordres)} : {ordre}   ", end="\r")
        noms, circuits = preparer(etats, backend_t, ordre, seed)
        ligne = {"ORDRE_BRANCHES": str(ordre), "v1 v2 v3 v4": " ".join(QUBITS[q] for q in ordre)}
        for cle, jumeau in jumeaux.items():
            comptes = _comptes(jumeau.run(circuits, shots=shots, seed_simulator=seed), noms)
            for l in analyser(etats, [comptes]):
                if l["mode"] == "raw":
                    ligne[f"{NOMS_COURTS[l['etat']]} ({cle})"] = round(l["resultat"], 4)
        lignes.append(ligne)
    return (pd.DataFrame(lignes).sort_values("Cluster S (sans DD)", ascending=False)
            .reset_index(drop=True))


def bilan_erreurs(ordre=None, shots=200_000, seed=1234, dd=False):
    """Part de chaque source d'erreur dans les résultats raw prédits.

    Une ligne par source activée SEULE, plus « aucune » (idéal) et « toutes » (prédiction).
    La perte « toutes » n'est pas exactement la somme des pertes (les erreurs se combinent).
    """
    import pandas as pd
    from iqm.qiskit_iqm import IQMFakeAdonis
    _verifier_notebook()
    ordre = list(ordre or globals().get("ORDRE_BRANCHES", [0, 1, 3, 4]))
    etats = catalogue(variantes_ghz=False, controles=False)
    noms, circuits = preparer(etats, IQMFakeAdonis(), ordre, seed)
    configs = [("aucune (idéal)", ())] + [(s, (s,)) for s in SOURCES] + [("toutes", SOURCES)]
    lignes = []
    for nom_cfg, sources in configs:
        jumeau = JumeauSpark(CALIBRATION, dd=dd, sources=sources)
        ligne = {"source active": nom_cfg}
        for l in analyser(etats, [_comptes(jumeau.run(circuits, shots=shots, seed_simulator=seed), noms)]):
            if l["mode"] != "raw":
                continue
            if l["etat"] == "ghz":
                ligne["GHZ P"], ligne["GHZ C"] = round(l["P"], 4), round(l["C"], 4)
            ligne[NOMS_COURTS[l["etat"]]] = round(l["resultat"], 4)
        lignes.append(ligne)
    df = pd.DataFrame(lignes)
    df["perte GHZ F"] = (df["GHZ F"].iloc[0] - df["GHZ F"]).round(4)
    df["perte Cluster S"] = (df["Cluster S"].iloc[0] - df["Cluster S"]).round(4)
    print(f"ORDRE_BRANCHES = {ordre}, DD {'idéal' if dd else 'off'}, {CALIBRATION['source']}")
    return df


# Ajoute BACKEND = "jumeau" à obtenir_backend() du notebook (sans toucher aux autres backends).
if "obtenir_backend" in globals() and "_obtenir_backend_notebook" not in globals():
    _obtenir_backend_notebook = obtenir_backend


def obtenir_backend(nom, *args, **kwargs):
    if nom == "jumeau":
        from iqm.qiskit_iqm import IQMFakeAdonis
        dd = bool(globals().get("DD", False))
        print(f"Jumeau du Spark : {CALIBRATION['source']}, DD {'idéal (T2 écho)' if dd else 'off (T2 Ramsey)'}")
        return IQMFakeAdonis(), JumeauSpark(CALIBRATION, dd=dd), False
    if "_obtenir_backend_notebook" not in globals():
        raise RuntimeError("obtenir_backend du notebook introuvable : exécute la section 4, puis ce fichier.")
    return _obtenir_backend_notebook(nom, *args, **kwargs)


print("Jumeau du Spark chargé. Utilisation : comparer_ordres(), bilan_erreurs(ORDRE_BRANCHES), "
      'ou BACKEND = "jumeau" puis sections 8 à 11.')
resume_calibration()
