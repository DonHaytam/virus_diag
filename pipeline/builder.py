"""pipeline/builder.py — Patron Builder : construction pas à pas du système de diagnostic.

VirusModelBuilder configure chaque étape (données, séparation, modèle) puis
`construire()` les exécute dans l'ordre et renvoie un VirusDiagnosisSystem,
l'objet final prêt à diagnostiquer. Le choix du modèle est délégué à une
stratégie (pipeline/strategies.py).
"""

import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from core.clinical_predictor import ClinicalPredictor
from core.dataset import Dataset
from pipeline.evaluator import Evaluator
from pipeline.strategies import obtenir_strategie


class Trainer:
    """Orchestre l'entraînement d'un modèle IA (n'importe lequel)."""

    def __init__(self, modele, lr=None, epochs=None, verbose=True):
        self.modele = modele
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose

    def entrainer(self, dataset_train):
        """Entraîne le modèle sur un Dataset d'entraînement et le renvoie."""
        if self.verbose:
            print(f"[Trainer] Entraînement de « {self.modele.nom} » "
                  f"sur {len(dataset_train)} patients...")
        self.modele.entrainer(
            dataset_train.X,
            dataset_train.y,
            epochs=self.epochs,
            lr=self.lr,
            verbose=self.verbose,
        )
        if self.verbose:
            perte = self.modele.historique_perte[-1]
            print(f"[Trainer] Terminé. Perte finale = {perte:.4f}")
        return self.modele


class VirusDiagnosisSystem:
    """Produit final du Builder : modèle entraîné, données et diagnostic clinique."""

    def __init__(self, modele, dataset, train, test, seuil=0.5):
        self.modele = modele
        self.dataset = dataset
        self.train = train
        self.test = test
        self.predictor = ClinicalPredictor(modele, seuil)

    def evaluer(self, verbose=True):
        """Évalue le modèle sur le jeu de test."""
        return Evaluator(self.modele, self.predictor.seuil).evaluer(self.test, verbose=verbose)

    def diagnostiquer(self, patient_brut):
        """Diagnostique un patient donné en valeurs brutes (ordre des features)."""
        return self.predictor.diagnose(self.dataset.normaliser_patient(patient_brut))


class VirusModelBuilder:
    """Assemble un VirusDiagnosisSystem étape par étape."""

    def __init__(self, verbose=True):
        self._verbose = verbose
        self._chemin = None
        self._colonne_cible = "infection"
        self._ratio_test = 0.2
        self._seed = 42
        self._strategie = obtenir_strategie("logistique")
        self._options = {}

    def charger_donnees(self, chemin, colonne_cible="infection"):
        """Étape 1 : fichier CSV et colonne à prédire."""
        self._chemin = chemin
        self._colonne_cible = colonne_cible
        return self

    def separer(self, ratio_test=0.2, seed=42):
        """Étape 2 : proportion et graine du jeu de test."""
        self._ratio_test = ratio_test
        self._seed = seed
        return self

    def choisir_modele(self, nom, **options):
        """Étape 3 : modèle choisi par stratégie, et ses hyperparamètres."""
        self._strategie = obtenir_strategie(nom)
        self._options = options
        return self

    def construire(self):
        """Étapes 4 à 7 : normalisation, séparation, entraînement, assemblage."""
        if self._chemin is None:
            raise ValueError("Appelez charger_donnees() avant construire().")
        dataset = Dataset.depuis_csv(self._chemin, self._colonne_cible).normaliser()
        train, test = dataset.separer(ratio_test=self._ratio_test, seed=self._seed)
        modele = self._strategie.construire(**self._options)
        Trainer(modele, verbose=self._verbose).entrainer(train)
        return VirusDiagnosisSystem(modele, dataset, train, test)
