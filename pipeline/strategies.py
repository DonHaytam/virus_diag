"""pipeline/strategies.py — Patron Stratégie : choix interchangeable du modèle.

Chaque modèle est une stratégie qui sait se construire (`construire`). Le Builder
ne contient plus de `if` sur le nom du modèle : il demande la stratégie au registre.
Ajouter un modèle (ex. SVM) = une classe + une entrée dans `_REGISTRE`.
"""

import os
import sys
from abc import ABC, abstractmethod

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from core.logistic_regression import RegressionLogistique
from core.neural_network import ReseauNeurones


class StrategieModele(ABC):
    """Contrat commun : fabriquer un modèle non entraîné."""

    @abstractmethod
    def construire(self, **options):
        """Renvoie une instance de modèle prête à être entraînée."""


class StrategieLogistique(StrategieModele):
    def construire(self, **options):
        return RegressionLogistique(**options)


class StrategieReseauNeurones(StrategieModele):
    def construire(self, **options):
        return ReseauNeurones(**options)


_REGISTRE = {
    ("logistique", "logistic", "regression", "régression"): StrategieLogistique(),
    ("neurones", "neural", "reseau", "réseau", "mlp"): StrategieReseauNeurones(),
}
STRATEGIES = {alias: strategie for aliases, strategie in _REGISTRE.items() for alias in aliases}


def obtenir_strategie(nom):
    """Renvoie la stratégie associée à un nom (insensible à la casse)."""
    strategie = STRATEGIES.get(nom.lower())
    if strategie is None:
        raise ValueError(f"Modèle inconnu : {nom}")
    return strategie
