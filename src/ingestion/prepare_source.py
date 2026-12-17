"""
Étape 1 - Préparation de la source MASSIVE (fr-FR + ar-SA).

Convertit les CSV de data/processed en Parquet et ajoute les deux
identifiants du contrat de message :
  - command_id : UUID unique et stable pour chaque commande
  - user_id    : utilisateur simulé (user_001 ... user_020)

Les identifiants sont déterministes (uuid5) : relancer le script
redonne exactement les mêmes valeurs.
"""
from pathlib import Path
import uuid

import pandas as pd

# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

FILES = [
    "massive_train",
    "massive_validation",
    "massive_test"
]

# Espace de noms fixe pour générer des UUID reproductibles
NAMESPACE = uuid.UUID("3f6c9a52-1d7e-4b8a-9c2f-5e0a7b4d1c11")
NUM_USERS = 20


def add_identifiers(df, file_name):
    """Ajoute command_id et user_id à chaque ligne."""
    command_ids = [
        uuid.uuid5(NAMESPACE, f"{file_name}|{locale}|{row_id}")
        for locale, row_id in zip(df["locale"], df["id"])
    ]
    df["command_id"] = [str(cid) for cid in command_ids]
    df["user_id"] = [
        f"user_{cid.int % NUM_USERS + 1:03d}" for cid in command_ids
    ]

    if df["command_id"].duplicated().any():
        raise ValueError(f"command_id en double dans {file_name}")

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PREPARATION MASSIVE FR + AR ===")

    total_rows = 0

    for file_name in FILES:
        csv_path = INPUT_DIR / f"{file_name}.csv"
        parquet_path = OUTPUT_DIR / f"{file_name}.parquet"

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {csv_path}"
            )

        df = pd.read_csv(csv_path)
        df = add_identifiers(df, file_name)

        # Sauvegarde au format Parquet
        df.to_parquet(
            parquet_path,
            engine="pyarrow",
            index=False
        )

        total_rows += len(df)

        print(f"\nFichier : {file_name}")
        print(f"Nombre de lignes : {len(df)}")
        print(f"Nombre de colonnes : {len(df.columns)}")
        print(f"Utilisateurs simulés : {df['user_id'].nunique()}")
        print(f"Parquet créé : {parquet_path.name}")

    print("\n=== RESULTAT FINAL ===")
    print(f"Total des commandes : {total_rows}")
    print("Conversion CSV -> Parquet terminée avec succès !")


if __name__ == "__main__":
    main()
