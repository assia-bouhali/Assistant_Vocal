"""
Étape 3 - Passerelle MQTT -> Kafka.

S'abonne à maison/+/+/commande, valide chaque message puis :
  - message valide  -> topic Kafka « commandes_vocales »  (clé = device_id)
  - message invalide -> topic Kafka « commandes_rejetees » (avec la raison)
"""
import json
import os
from datetime import datetime, timezone

import paho.mqtt.client as mqtt
from kafka import KafkaProducer

# ================= CONFIGURATION =================

# MQTT Configuration
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "maison/+/+/commande")

# Kafka Configuration
# Dans Docker : kafka:9092  |  Depuis Windows : localhost:29092
KAFKA_HOST = os.getenv("KAFKA_HOST", "localhost:29092")
VALID_TOPIC = os.getenv("KAFKA_VALID_TOPIC", "commandes_vocales")
REJECTED_TOPIC = os.getenv("KAFKA_REJECTED_TOPIC", "commandes_rejetees")

# Champs obligatoires du contrat de message.
# true_intent n'est PAS obligatoire : un vrai appareil ne connaît pas
# l'intention, c'est le modèle qui doit la prédire.
REQUIRED_FIELDS = [
    "command_id",
    "device_id",
    "locale",
    "text",
    "event_ts"
]

SUPPORTED_LOCALES = ["fr-FR", "ar-SA"]

producer = None

# ================= KAFKA PRODUCER =================


def create_producer():
    return KafkaProducer(
        bootstrap_servers=KAFKA_HOST,
        key_serializer=lambda key: key.encode("utf-8"),
        value_serializer=lambda data: json.dumps(
            data, ensure_ascii=False
        ).encode("utf-8"),
        acks="all",
        retries=3
    )

# ================= VALIDATION =================


def validate_message(data):
    if not isinstance(data, dict):
        return False, "Message must be a JSON object"

    for field in REQUIRED_FIELDS:
        if field not in data:
            return False, f"Missing field: {field}"

        if data[field] is None:
            return False, f"Null field: {field}"

        if not isinstance(data[field], str):
            return False, f"Invalid type: {field}"

        if not data[field].strip():
            return False, f"Empty field: {field}"

    if data["locale"] not in SUPPORTED_LOCALES:
        return False, f"Unsupported locale: {data['locale']}"

    return True, "Valid message"


# ================= MQTT CALLBACKS =================

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connexion MQTT réussie !", flush=True)
        client.subscribe(MQTT_TOPIC, qos=1)
        print(f"Abonné au topic : {MQTT_TOPIC}", flush=True)
    else:
        print(f"Erreur MQTT : {reason_code}", flush=True)


def send_rejected(rejected, key):
    producer.send(REJECTED_TOPIC, key=key, value=rejected).get(timeout=10)


def on_message(client, userdata, msg):
    raw_payload = msg.payload.decode("utf-8", errors="replace")
    now = datetime.now(timezone.utc).isoformat()

    try:
        data = json.loads(raw_payload)

        is_valid, reason = validate_message(data)

        if is_valid:
            data["mqtt_topic"] = msg.topic
            data["gateway_received_at"] = now

            device_id = data["device_id"]

            producer.send(
                VALID_TOPIC,
                key=device_id,
                value=data
            ).get(timeout=10)

            print(
                f"[VALIDE] {device_id} -> Kafka {VALID_TOPIC}",
                flush=True
            )

        else:
            rejected = {
                "original_message": data,
                "rejection_reason": reason,
                "mqtt_topic": msg.topic,
                "rejected_at": now
            }

            key = "unknown"
            if isinstance(data, dict) and isinstance(data.get("device_id"), str):
                key = data["device_id"] or "unknown"

            send_rejected(rejected, key)

            print(
                f"[REJETE] Raison : {reason} -> {REJECTED_TOPIC}",
                flush=True
            )

    except json.JSONDecodeError as error:
        rejected = {
            "original_payload": raw_payload,
            "rejection_reason": f"Invalid JSON: {error}",
            "mqtt_topic": msg.topic,
            "rejected_at": now
        }

        try:
            send_rejected(rejected, "invalid_json")
            print("[REJETE] JSON invalide", flush=True)

        except Exception as kafka_error:
            print(f"Erreur Kafka : {kafka_error}", flush=True)

    except Exception as error:
        print(f"Erreur Gateway : {error}", flush=True)


# ================= MAIN =================

def main():
    global producer

    print("=== MQTT TO KAFKA GATEWAY ===", flush=True)
    print(f"MQTT : {MQTT_HOST}:{MQTT_PORT}", flush=True)
    print(f"Kafka : {KAFKA_HOST}", flush=True)

    producer = create_producer()

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="mqtt_to_kafka_gateway"
    )

    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(MQTT_HOST, MQTT_PORT, 60)
        client.loop_forever()

    except KeyboardInterrupt:
        print("\nArrêt de la Gateway...", flush=True)

    except Exception as error:
        print(f"Erreur de connexion : {error}", flush=True)
        raise

    finally:
        producer.flush()
        producer.close()
        client.disconnect()


if __name__ == "__main__":
    main()
