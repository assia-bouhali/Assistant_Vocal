# ISSE-14 · Analyse des commandes vocales d'assistants connectés

Pipeline Big Data complet : des commandes vocales (jeu MASSIVE, français et arabe) sont envoyées par
50 appareils simulés, ingérées dans Kafka, stockées dans un Data Lake (MinIO + Apache Hudi), analysées
par Spark (MLlib et Structured Streaming), orchestrées par Airflow et affichées dans un tableau de bord.

```
Simulateur ─MQTT─▶ Mosquitto ─▶ Passerelle ─▶ Kafka ─┬─▶ Bronze ─▶ Silver (Hudi) ─▶ Gold ─┐
                                                     │                │                   ├─▶ Dashboard
                                                     │                └─▶ Modèle MLlib    │   (Streamlit)
                                                     └─▶ Streaming (indicateurs temps réel)┘
                                    Airflow : bronze → silver → gold, ré-entraînement du modèle
```

## Organisation du projet

| Partie | Rôle | Fichiers |
|---|---|---|
| 1 | Sources et ingestion Kafka + MQTT | `src/ingestion/`, `Dockerfile.gateway`, `Dockerfile.simulator`, `notebooks/01_data_exploration.ipynb` |
| 2 | Data Lake : Bronze, Silver, Gold | `jobs/bronze.py`, `jobs/silver.py`, `jobs/gold.py`, `notebooks/02` à `05`, `Dockerfile.spark`, `conf/` |
| 3A | Classification de l'intention (MLlib) | `jobs/train_intent_classifier.py`, `notebooks/06_mllib_intent_classification.ipynb`, `docs/3A_MLlib.md`, `reports/` |
| 3B | Streaming temps réel | `jobs/streaming.py`, `notebooks/07_streaming.ipynb`, `docs/3B_Streaming.md` |
| 4 | Orchestration + tableau de bord | `dags/`, `Dockerfile.airflow`, `streamlit_app/`, `docs/4_Airflow_Dashboard.md` |

```
├── conf/                 configuration Spark (Hudi, MinIO)
├── dags/                 DAGs Airflow
├── data/                 jeu MASSIVE (brut et préparé)
├── docs/                 documentation des parties 3A, 3B et 4
├── jobs/                 jobs Spark lancés par spark-submit (monté dans /opt/jobs)
├── mosquitto/            configuration du broker MQTT
├── notebooks/            notebooks 01 à 07 (montés dans JupyterLab)
├── reports/              résultats du modèle MLlib
├── src/ingestion/        simulateur, passerelle MQTT → Kafka
└── streamlit_app/        tableau de bord
```

## Démarrage

Prérequis : Docker Desktop démarré, avec 6 à 8 Go de mémoire. Aucun environnement Python local n'est
nécessaire : tout s'exécute dans Docker.

1. Construire et démarrer tous les services :

   ```
   docker compose up -d --build
   ```

2. Créer le bucket `datalake-vocal` dans la console MinIO (<http://localhost:9001>, `admin` / `password`).

3. Laisser le simulateur envoyer des commandes quelques minutes (visible dans Kafka UI), puis remplir le Data Lake :

   ```
   docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/bronze.py
   docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/silver.py
   docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/gold.py
   ```

4. Entraîner le modèle (voir `docs/3A_MLlib.md`) :

   ```
   docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/train_intent_classifier.py --extra-train /opt/spark-data/processed/massive_train.parquet,/opt/spark-data/processed/massive_validation.parquet --test-fraction 1.0
   ```

5. Lancer le streaming (voir `docs/3B_Streaming.md`), qui tourne en continu :

   ```
   docker exec -d vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/streaming.py
   ```

6. Ouvrir le tableau de bord <http://localhost:8501>. Pour automatiser les étapes 3 à 5, activer les
   DAGs dans Airflow (voir `docs/4_Airflow_Dashboard.md`).

Arrêt sans perte de données : `docker compose stop`. Ne pas utiliser `docker compose down -v`, qui supprime
les volumes, donc tout le Data Lake.

## Interfaces et ports

| Service | Adresse |
|---|---|
| Tableau de bord (Streamlit) | <http://localhost:8501> |
| Airflow | <http://localhost:8081> |
| Spark Master | <http://localhost:8080> |
| JupyterLab | <http://localhost:8888> |
| Console MinIO | <http://localhost:9001> (API S3 : `9000`) |
| Kafka UI | <http://localhost:8085> |
| Kafka | `localhost:29092` depuis Windows, `kafka:9092` entre conteneurs |
| Mosquitto (MQTT) | `1883` |

Tous les services sont sur le réseau Docker `vocal_network`.

## Partie 1 : sources et ingestion

```
50 appareils simulés ──MQTT──▶ Mosquitto ──▶ Passerelle ──▶ Kafka
(device_simulator.py)          (1883)        (mqtt_to_kafka.py)
                                                 ├─ valide   ─▶ commandes_vocales  (3 partitions, clé = device_id)
                                                 └─ invalide ─▶ commandes_rejetees (avec la raison)
```

### Contrat de message (topic `commandes_vocales`)

| Champ | Exemple | Rôle |
|---|---|---|
| `command_id` | `"8b1d…"` (UUID) | identifiant unique de la commande, nouveau à chaque envoi, clé d'upsert Hudi |
| `utt_id` | `"3f6c…"` (UUID) | phrase MASSIVE d'origine (stable) ; une même phrase peut être envoyée plusieurs fois |
| `device_id` | `"lampe_007"` | appareil émetteur, clé Kafka |
| `device_type` | `"lampe"` | enceinte, tv, thermostat, lampe |
| `room` | `"salon"` | pièce de la maison |
| `user_id` | `"user_004"` | utilisateur simulé (20 utilisateurs) |
| `locale` | `"fr-FR"` / `"ar-SA"` | langue de la commande |
| `text` | `"allume la lumière"` | texte de la commande vocale |
| `event_ts` | `"2026-12-10T10:15:00+00:00"` | horodatage UTC |
| `true_intent` | `"iot_hue_lighton"` | vraie intention, **uniquement pour l'évaluation** |
| `source` | `"MASSIVE"` | origine des données |

La passerelle ajoute `mqtt_topic` et `gateway_received_at`. Les messages invalides vont dans
`commandes_rejetees` avec `original_message`, `rejection_reason` et `rejected_at`.

Les fichiers `data/processed/*.parquet` sont déjà préparés. Pour les régénérer à partir de `data/raw/`
(optionnel, hors Docker) : `python src/ingestion/prepare_source.py`, avec un environnement Python
local (`python -m venv .venv`, puis `pip install -r requirements.txt`, et `requirements-notebook.txt`
pour le notebook 01).

## Partie 2 : Data Lake (MinIO + Apache Hudi)

Bucket `s3a://datalake-vocal`, architecture médaillon :

| Couche | Chemin | Contenu |
|---|---|---|
| Bronze | `bronze/commandes_vocales`, `bronze/commandes_rejetees` | messages Kafka bruts (Parquet) + métadonnées, ingestion exactly-once par checkpoint |
| Silver | `silver/commandes`, `silver/rejets` | tables **Hudi** nettoyées et typées, upsert sur `command_id` (partition `locale`) et `rejet_id` (partition `type_erreur`) |
| Gold | `gold/kpis`, `gold/intents_par_langue`, `gold/activite_horaire`, `gold/par_appareil`, `gold/qualite_rejets` | indicateurs agrégés (Parquet), recalculés à chaque exécution |

Lecture de Silver dans un notebook : `spark.read.format("hudi").load("s3a://datalake-vocal/silver/commandes")`.
Les notebooks `02` à `05` détaillent chaque couche et les fonctions Lakehouse de Hudi (timeline,
time travel, upsert, lecture incrémentale).

## Partie 3A : classification de l'intention (MLlib)

TF-IDF (unigrammes + bigrammes) + régression logistique multinomiale, évaluée globalement et par langue.
Sorties : `ml/intent_model` (modèle), `ml/predictions`, `ml/metrics/summary` et `ml/metrics/per_class`.
Détails : `docs/3A_MLlib.md` ; résultats : `reports/3A_MLlib_resultats.md`.

## Partie 3B : Streaming temps réel (Structured Streaming)

**Prérequis important :** Cette partie dépend du modèle de classification entraîné dans la Partie 3A. Avant de lancer le streaming, il faut exécuter `jobs/train_intent_classifier.py` afin de générer le modèle MLlib dans `s3a://datalake-vocal/ml/intent_model`. Le job utilise `PipelineModel.load(MODEL_PATH)` pour charger ce modèle. Si le modèle n'a pas été entraîné ou si le chemin est incorrect, le chargement échouera et le streaming ne pourra pas démarrer.

Cette partie utilise Apache Spark Structured Streaming pour traiter en continu les commandes vocales provenant des topics Kafka `commandes_vocales` et `commandes_rejetees`.

Quatre requêtes de streaming sont implémentées :

- **Prédictions temps réel** : traitement des commandes vocales et prédiction de leurs intentions.
- **Activité par minute** : calcul du nombre de commandes par minute, avec répartition par langue et par appareil.
- **Intentions sur 5 minutes** : suivi des intentions les plus fréquentes à l'aide de fenêtres temporelles glissantes.
- **Rejets et alertes** : suivi du taux de commandes rejetées par minute, avec déclenchement d'une alerte lorsque ce taux dépasse 5 %.

Les résultats sont enregistrés au format Parquet dans MinIO :

| Indicateur | Chemin de sortie |
|---|---|
| Prédictions temps réel | `streaming/predictions` |
| Activité par minute | `streaming/activite_minute` |
| Intentions sur 5 minutes | `streaming/intentions_5min` |
| Rejets et alertes | `streaming/rejets_minute` |

**Fichiers de cette partie :**
- Notebook : `notebooks/07_streaming.ipynb`
- Job Spark : `jobs/streaming.py`
- Documentation : `docs/3B_Streaming.md`

**Lancement du job :**

```bash
docker exec -d vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/streaming.py
```

Le traitement fonctionne en continu grâce à Structured Streaming et permet d'alimenter les indicateurs du tableau de bord en temps réel.
## Partie 4 : orchestration et tableau de bord

DAGs Airflow (pipeline toutes les 15 minutes, ré-entraînement hebdomadaire, démarrage du streaming) et
tableau de bord Streamlit à 6 onglets. Détails : `docs/4_Airflow_Dashboard.md`.
