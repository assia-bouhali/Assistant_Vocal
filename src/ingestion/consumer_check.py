"""
Étape 4 - Vérification : lit les deux topics Kafka et compte les messages.

À lancer depuis Windows (hors Docker), pendant que le simulateur tourne :
    python src/ingestion/consumer_check.py
"""
import json
import os

from kafka import KafkaConsumer

# Depuis Windows, Kafka est exposé sur localhost:29092
KAFKA_HOST = os.getenv("KAFKA_HOST", "localhost:29092")
TOPICS = ["commandes_vocales", "commandes_rejetees"]

consumer = KafkaConsumer(
    *TOPICS,
    bootstrap_servers=KAFKA_HOST,
    auto_offset_reset="latest",
    enable_auto_commit=False,
    group_id=None,
    key_deserializer=lambda key: key.decode("utf-8") if key else None,
    value_deserializer=lambda data: json.loads(data.decode("utf-8")),
    consumer_timeout_ms=15000
)

valid_count = 0
rejected_count = 0

print("=== KAFKA CONSUMER CHECK ===")
print("Kafka :", KAFKA_HOST)
print("Topics surveillés :", TOPICS)
print("En attente de nouveaux messages (arrêt après 15 s sans message)...")

try:
    for message in consumer:
        data = message.value

        if message.topic == "commandes_vocales":
            valid_count += 1
            print(
                f"[VALIDE] partition={message.partition} "
                f"key={message.key} "
                f"locale={data.get('locale')} "
                f"text={data.get('text')!r}"
            )
        else:
            rejected_count += 1
            print(
                f"[REJETE] partition={message.partition} "
                f"raison={data.get('rejection_reason')}"
            )

finally:
    consumer.close()

print("\n=== RESULTATS KAFKA ===")
print("Messages valides reçus :", valid_count)
print("Messages rejetés reçus :", rejected_count)
print("Total reçu :", valid_count + rejected_count)
