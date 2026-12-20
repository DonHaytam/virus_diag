"""pipeline/trainer.py — Point d'entrée de l'entraînement.

Les fonctions ci-dessous s'appuient sur le Builder (pipeline/builder.py) pour
assembler le pipeline, et sur les stratégies (pipeline/strategies.py) pour
choisir le modèle. Le Trainer, le Builder et le système final vivent dans
builder.py ; ils sont réexportés ici pour la compatibilité des imports.
"""

import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from pipeline.builder import Trainer, VirusModelBuilder  # noqa: F401 (réexport)
from pipeline.strategies import obtenir_strategie


def construire_modele(nom="logistique", **options):
    """Fabrique un modèle à partir d'un simple nom (délègue à la stratégie choisie)."""
    return obtenir_strategie(nom).construire(**options)


def entrainer_depuis_csv(chemin_csv, nom_modele="logistique", colonne_cible="infection",
                         ratio_test=0.2, seed=42, verbose=True):
    """Pipeline complet : CSV -> normalisation -> séparation -> entraînement.

    Renvoie (modele_entraine, dataset_complet, dataset_train, dataset_test).
    """
    systeme = (VirusModelBuilder(verbose=verbose)
               .charger_donnees(chemin_csv, colonne_cible)
               .separer(ratio_test=ratio_test, seed=seed)
               .choisir_modele(nom_modele)
               .construire())
    return systeme.modele, systeme.dataset, systeme.train, systeme.test


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    chemin = os.path.join(RACINE, "data", "patient_data.csv")
    print("=== Entraînement de la régression logistique ===")
    modele_lr, dataset, train, test = entrainer_depuis_csv(chemin, "logistique")
    print()
    print("=== Entraînement du réseau de neurones ===")
    modele_nn, _, _, _ = entrainer_depuis_csv(chemin, "neurones")
    print()
    print(dataset.resume())
