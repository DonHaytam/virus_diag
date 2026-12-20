"""Tests du Builder (VirusModelBuilder) et de la Stratégie (choix du modèle)."""

import pytest

from core.logistic_regression import RegressionLogistique
from core.neural_network import ReseauNeurones
from pipeline.builder import VirusDiagnosisSystem, VirusModelBuilder
from pipeline.strategies import StrategieLogistique, obtenir_strategie


def test_builder_produit_un_systeme(petit_csv):
    systeme = (VirusModelBuilder(verbose=False)
               .charger_donnees(petit_csv)
               .separer(ratio_test=0.5)
               .choisir_modele("neurones", neurones_cache=3, epochs=5)
               .construire())
    assert isinstance(systeme, VirusDiagnosisSystem)
    assert isinstance(systeme.modele, ReseauNeurones)
    assert len(systeme.train) + len(systeme.test) == 6
    assert systeme.evaluer(verbose=False)["modele"] == "Réseau de neurones"
    assert systeme.diagnostiquer([45, 39.2, 105, 1]) in ("Infecté", "Sain")


def test_builder_exige_des_donnees():
    with pytest.raises(ValueError, match="charger_donnees"):
        VirusModelBuilder(verbose=False).construire()


def test_strategie_choisit_le_modele():
    assert isinstance(obtenir_strategie("logistique"), StrategieLogistique)
    assert isinstance(obtenir_strategie("neurones").construire(), ReseauNeurones)
    assert isinstance(obtenir_strategie("Régression").construire(), RegressionLogistique)
    with pytest.raises(ValueError, match="inconnu"):
        obtenir_strategie("svm")
