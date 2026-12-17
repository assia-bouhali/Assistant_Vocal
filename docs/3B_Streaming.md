## Partie 3B : Streaming en temps réel

**Rôle :** traiter les commandes vocales dès leur arrivée dans Kafka, calculer des indicateurs en temps réel et les écrire dans MinIO pour le tableau de bord.

### Fichiers
| Fichier | Rôle |
|---|---|
| `jobs/streaming.py` | job continu (4 requêtes Structured Streaming) |
| `notebooks/07_streaming.ipynb` | version commentée, étape par étape |

### Sorties (Parquet, mode append)
| Table | Chemin | Contenu |
|---|---|---|
| `predictions` | `s3a://datalake-vocal/streaming/predictions` | commande + intention prédite + confiance |
| `activite_minute` | `s3a://datalake-vocal/streaming/activite_minute` | commandes par minute, langue, appareil, pièce + latence moyenne |
| `intentions_5min` | `s3a://datalake-vocal/streaming/intentions_5min` | top des intentions, fenêtre de 5 min glissante (pas de 1 min) |
| `rejets_minute` | `s3a://datalake-vocal/streaming/rejets_minute` | taux de rejet par minute, `alerte = true` si > 5 % |

Checkpoints : `s3a://datalake-vocal/_checkpoints/streaming_<nom>` (les checkpoints `bronze_*` ne sont jamais utilisés).

### Prérequis
1. Plateforme démarrée : `docker compose up -d --build`, bucket `datalake-vocal` créé.
2. `bronze.py` et `silver.py` exécutés.
3. Modèle entraîné par la partie 3A (chemin `s3a://datalake-vocal/ml/intent_model`, ou variable d'environnement `MODEL_PATH`).

### Lancement
```
docker compose exec jupyter spark-submit /opt/jobs/streaming.py
```
Arrêt : `Ctrl+C`. Les agrégats par fenêtre apparaissent environ 3 minutes après le démarrage (fin de fenêtre + watermark de 2 minutes).

### Paramètres
| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_PATH` | `s3a://datalake-vocal/ml/intent_model` | modèle MLlib à charger |
| `TRIGGER` | `15 seconds` | fréquence des micro-lots |
| `KAFKA_BOOTSTRAP` | `kafka:9092` | adresse de Kafka |
