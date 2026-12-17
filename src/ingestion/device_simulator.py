"""
Étape 2 - Simulation de 50 appareils domotiques.

Chaque appareil envoie des commandes vocales MASSIVE (jeu de TEST,
jamais vu par le modèle) au broker MQTT sur le topic :
    maison/{room}/{device_id}/commande

Format du message (contrat commun à toute l'équipe) :
    command_id, utt_id, device_id, device_type, room, user_id,
    locale, text, event_ts, true_intent, source

Identifiants :
  - command_id : UUID aléatoire (uuid4), NOUVEAU à chaque envoi.
    Une même phrase MASSIVE peut être envoyée plusieurs fois :
    chaque envoi est une commande différente.
  - utt_id     : identifiant stable de la phrase MASSIVE utilisée
    (colonne command_id du Parquet), pour la traçabilité.
"""
import os
import argparse
import random
import time
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_DIR / "data" / "processed" / "massive_test.parquet"

# Configuration MQTT (Windows ou Docker)
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))

DEVICE_TYPES = ["enceinte", "tv", "thermostat", "lampe"]
ROOMS = ["salon", "cuisine", "chambre", "bureau", "salle_de_bain"]
NUM_DEVICES = 50


def create_devices():
    devices = []
    for i in range(1, NUM_DEVICES + 1):
        device_type = random.choice(DEVICE_TYPES)
        room = random.choice(ROOMS)
        devices.append({
            "device_id": f"{device_type}_{i:03d}",
            "device_type": device_type,
            "room": room
        })
    return devices


def get_traffic_rate(base_rate):
    hour = datetime.now().hour
    if 18 <= hour <= 23:
        return base_rate * 1.5
    elif 0 <= hour <= 6:
        return base_rate * 0.5
    return base_rate


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connexion MQTT réussie !", flush=True)
    else:
        print(f"Erreur MQTT : {reason_code}", flush=True)


def generate_message(device, row):
    message = {
        # Nouvelle commande à chaque envoi (uuid4)
        "command_id": str(uuid.uuid4()),
        # Phrase MASSIVE d'origine (stable, sert à la traçabilité)
        "utt_id": str(row["command_id"]),
        "device_id": device["device_id"],
        "device_type": device["device_type"],
        "room": device["room"],
        "user_id": str(row["user_id"]),
        "locale": str(row["locale"]),
        "text": str(row["utt"]),
        "event_ts": datetime.now(timezone.utc).isoformat(),
        # Vraie intention : sert uniquement à évaluer le modèle
        "true_intent": str(row["intent_name"]),
        "source": "MASSIVE"
    }

    topic = f"maison/{device['room']}/{device['device_id']}/commande"
    return topic, message


def corrupt_message(message):
    """Introduit volontairement une erreur dans le message."""
    error_type = random.choice([
        "empty_text",
        "missing_device_id",
        "missing_command_id",
        "invalid_locale"
    ])

    if error_type == "empty_text":
        message["text"] = ""
    elif error_type == "missing_device_id":
        message.pop("device_id", None)
    elif error_type == "missing_command_id":
        message.pop("command_id", None)
    elif error_type == "invalid_locale":
        message["locale"] = "en-US"

    return error_type


def main():
    parser = argparse.ArgumentParser(
        description="Simulation de 50 appareils MQTT"
    )
    parser.add_argument("--rate", type=float, default=10,
                        help="Débit de base (5 à 20 msg/s)")
    parser.add_argument("--duration", type=int, default=0,
                        help="Durée en secondes (0 = flux continu)")
    parser.add_argument("--invalid-rate", type=float, default=0.02,
                        help="Part de messages défectueux (0 à 1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Graine aléatoire (reproductibilité)")

    args = parser.parse_args()

    if not 5 <= args.rate <= 20:
        parser.error("Le débit doit être entre 5 et 20 messages/s.")
    if args.duration < 0:
        parser.error("La durée doit être positive (0 = continu).")
    if not 0 <= args.invalid_rate <= 1:
        parser.error("invalid-rate doit être entre 0 et 1.")

    random.seed(args.seed)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET_PATH}\n"
            "Lancer d'abord : python src/ingestion/prepare_source.py"
        )

    print("Chargement du dataset MASSIVE (test)...")
    dataset = pd.read_parquet(DATASET_PATH)

    required = {"command_id", "user_id", "utt", "locale", "intent_name"}
    if not required.issubset(dataset.columns):
        raise ValueError(
            f"Colonnes manquantes : {required - set(dataset.columns)}\n"
            "Relancer : python src/ingestion/prepare_source.py"
        )

    devices = create_devices()
    print(f"Nombre d'appareils : {len(devices)}")
    print(f"Nombre de commandes : {len(dataset)}")

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="massive_device_simulator"
    )
    client.on_connect = on_connect
    client.connect(MQTT_HOST, MQTT_PORT, 60)
    client.loop_start()
    time.sleep(1)

    sent = 0
    valid_sent = 0
    invalid_sent = 0
    errors = 0
    start_time = time.time()

    print("\n=== SIMULATION MQTT DEMARREE ===")
    print(f"Débit de base : {args.rate} msg/s")
    print(f"Messages défectueux ciblés : {args.invalid_rate * 100:.1f}%")
    if args.duration:
        print(f"Durée : {args.duration} secondes")
    else:
        print("Durée : flux continu (Ctrl+C pour arrêter)")

    try:
        while not args.duration or time.time() - start_time < args.duration:
            current_rate = get_traffic_rate(args.rate)
            interval = 1.0 / current_rate

            device = random.choice(devices)
            row = dataset.iloc[random.randrange(len(dataset))]
            topic, message = generate_message(device, row)

            is_invalid = random.random() < args.invalid_rate
            error_type = corrupt_message(message) if is_invalid else None

            payload = json.dumps(message, ensure_ascii=False)

            result = client.publish(topic, payload=payload, qos=1)

            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                sent += 1
                if is_invalid:
                    invalid_sent += 1
                    print(f"Message défectueux injecté : {error_type}",
                          flush=True)
                else:
                    valid_sent += 1
                if sent % 50 == 0:
                    print(f"Messages publiés : {sent}", flush=True)
            else:
                errors += 1
                print(f"Erreur publication MQTT : {result.rc}", flush=True)

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nArrêt demandé.")

    finally:
        client.loop_stop()
        client.disconnect()

        elapsed = time.time() - start_time
        print("\n=== RESULTATS SIMULATION ===")
        print(f"Appareils : {len(devices)}")
        print(f"Total publié : {sent}")
        print(f"Messages valides : {valid_sent}")
        print(f"Messages défectueux : {invalid_sent}")
        print(f"Erreurs publication : {errors}")
        print(f"Durée : {elapsed:.2f} secondes")
        if sent:
            print(f"Taux défectueux réel : {invalid_sent / sent * 100:.2f}%")
        if elapsed > 0:
            print(f"Débit moyen : {sent / elapsed:.2f} msg/s")


if __name__ == "__main__":
    main()
