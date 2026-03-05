import pickle
import os
import numpy as np
import cv2
import shutil
from config import FACE_DB_FILE, KNOWN_FACES_FOLDER, FACE_MATCH_THRESHOLD

def _init_folders():
    os.makedirs(KNOWN_FACES_FOLDER, exist_ok=True)
    os.makedirs(os.path.dirname(FACE_DB_FILE), exist_ok=True)

def load_db():
    if os.path.exists(FACE_DB_FILE):
        with open(FACE_DB_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_db(db):
    _init_folders()
    with open(FACE_DB_FILE, "wb") as f:
        pickle.dump(db, f)

def add_person(name, embedding, face_image=None):
    """Save a new face embedding (and optionally the face image) to the DB."""
    _init_folders()
    db = load_db()
    if name not in db:
        db[name] = []
    db[name].append(embedding.flatten().tolist())
    save_db(db)

    # Optionally save the face image
    if face_image is not None:
        person_folder = os.path.join(KNOWN_FACES_FOLDER, name)
        os.makedirs(person_folder, exist_ok=True)
        count    = len(os.listdir(person_folder))
        img_path = os.path.join(person_folder, f"{name}_{count+1}.jpg")
        cv2.imwrite(img_path, face_image)
        print(f"[DB] Photo saved → {img_path}")

    print(f"[DB] '{name}' saved — {len(db[name])} sample(s) total")

def find_match(embedding):
    """
    Cosine similarity match.
    Returns (name, score) if confident match, else (None, score).
    """
    db = load_db()
    if not db:
        return None, 0.0

    best_name   = None
    best_score  = -1.0
    second_best = -1.0
    emb         = np.array(embedding.flatten())

    for name, embeddings in db.items():
        for stored in embeddings:
            s      = np.array(stored)
            cosine = np.dot(emb, s) / (np.linalg.norm(emb) * np.linalg.norm(s) + 1e-9)
            if cosine > best_score:
                second_best = best_score
                best_score  = cosine
                best_name   = name
            elif cosine > second_best:
                second_best = cosine

    print(f"  [FACE] best='{best_name}' score={best_score:.3f} (threshold={FACE_MATCH_THRESHOLD})")

    if best_score >= FACE_MATCH_THRESHOLD:
        return best_name, best_score
    return None, best_score

def list_persons():
    db = load_db()
    if db:
        print("\n[DB] Known persons:")
        for name, embs in db.items():
            print(f"  {name}: {len(embs)} sample(s)")
    else:
        print("[DB] Empty")
    return list(db.keys())

def delete_person(name):
    db = load_db()
    if name in db:
        del db[name]
        save_db(db)
    folder = os.path.join(KNOWN_FACES_FOLDER, name)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    print(f"[DB] Deleted '{name}'")

def clear_db():
    save_db({})
    if os.path.exists(KNOWN_FACES_FOLDER):
        shutil.rmtree(KNOWN_FACES_FOLDER)
    os.makedirs(KNOWN_FACES_FOLDER, exist_ok=True)
    print("[DB] Cleared all faces!")
