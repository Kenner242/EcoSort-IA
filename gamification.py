"""
gamification.py - Sistema de Eco-Puntos con persistencia en SQLite.

La clase EcoPointsManager administra usuarios, escaneos, ranking, insignias
y la detección de escaneos duplicados (misma imagen en una ventana de tiempo).
"""

import hashlib
import hmac
import logging
import secrets
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import BADGES, DB_PATH, DUPLICATE_WINDOW_HOURS

logger = logging.getLogger(__name__)


class EcoPointsManager:
    """Gestiona usuarios, puntos y escaneos en SQLite."""

    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self.init_db()

    @contextmanager
    def _connect(self):
        """Context manager: abre la conexión, hace commit/rollback y siempre la cierra."""
        conn = sqlite3.connect(self.db_path, timeout=30)  # timeout evita 'database is locked'
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self):
        """Crea las tablas si no existen."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        total_points INTEGER NOT NULL DEFAULT 0,
                        pin_salt TEXT,
                        pin_hash TEXT
                    )"""
                )
                user_columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(users)")
                }
                if "pin_salt" not in user_columns:
                    conn.execute("ALTER TABLE users ADD COLUMN pin_salt TEXT")
                if "pin_hash" not in user_columns:
                    conn.execute("ALTER TABLE users ADD COLUMN pin_hash TEXT")
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS scans (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        class_name TEXT NOT NULL,
                        points INTEGER NOT NULL,
                        confidence REAL NOT NULL,
                        timestamp TEXT NOT NULL,
                        image_hash TEXT,
                        event_id TEXT,
                        FOREIGN KEY (user_id) REFERENCES users(id)
                    )"""
                )
                scan_columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(scans)")
                }
                if "event_id" not in scan_columns:
                    conn.execute("ALTER TABLE scans ADD COLUMN event_id TEXT")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_user ON scans(user_id, timestamp)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_hash ON scans(image_hash)")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scans_event_user "
                    "ON scans(event_id, user_id)"
                )
        except sqlite3.Error as exc:
            logger.error("Error inicializando la base de datos: %s", exc)
            raise

    def get_or_create_user(self, username):
        """Devuelve el id del usuario, creándolo si no existe."""
        username = str(username).strip()
        if not username:
            raise ValueError("El nombre de usuario no puede estar vacío")
        try:
            with self._connect() as conn:
                conn.execute("INSERT OR IGNORE INTO users (username) VALUES (?)", (username,))
                row = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
                return int(row["id"])
        except sqlite3.Error as exc:
            logger.error("Error en get_or_create_user: %s", exc)
            raise

    def authenticate_or_create_user(self, username, pin):
        """Crea un apodo protegido con PIN o autentica a su participante."""
        username = str(username).strip()
        pin = str(pin)
        if not 3 <= len(username) <= 24:
            raise ValueError("El apodo debe tener entre 3 y 24 caracteres.")
        if not pin.isdigit() or not 6 <= len(pin) <= 8:
            raise ValueError("El PIN debe contener entre 6 y 8 dígitos.")

        salt = secrets.token_bytes(16)
        pin_hash = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, 200_000)
        salt_hex = salt.hex()
        hash_hex = pin_hash.hex()
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, total_points, pin_salt, pin_hash "
                    "FROM users WHERE username = ? COLLATE NOCASE",
                    (username,),
                ).fetchone()
                if row is None:
                    cursor = conn.execute(
                        "INSERT INTO users (username, pin_salt, pin_hash) "
                        "VALUES (?, ?, ?)",
                        (username, salt_hex, hash_hex),
                    )
                    return int(cursor.lastrowid)

                if row["pin_hash"] is None:
                    if int(row["total_points"]) > 0:
                        raise ValueError(
                            "Ese apodo ya tiene puntos y no tiene PIN. "
                            "Elige otro apodo para proteger tu cuenta."
                        )
                    conn.execute(
                        "UPDATE users SET pin_salt = ?, pin_hash = ? WHERE id = ?",
                        (salt_hex, hash_hex, int(row["id"])),
                    )
                    return int(row["id"])

                candidate = hashlib.pbkdf2_hmac(
                    "sha256",
                    pin.encode("utf-8"),
                    bytes.fromhex(row["pin_salt"]),
                    200_000,
                )
                if not hmac.compare_digest(candidate.hex(), row["pin_hash"]):
                    raise ValueError("Apodo o PIN incorrecto.")
                return int(row["id"])
        except sqlite3.IntegrityError as exc:
            logger.error("No se pudo crear el participante: %s", exc)
            raise ValueError("No se pudo registrar ese apodo; prueba con otro.") from exc
        except sqlite3.Error as exc:
            logger.error("Error autenticando participante: %s", exc)
            raise

    def add_scan(
        self,
        user_id,
        class_name,
        points,
        confidence,
        image_hash,
        event_id=None,
    ):
        """Registra un escaneo y suma los puntos al usuario (en una sola transacción)."""
        timestamp = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO scans "
                    "(user_id, class_name, points, confidence, timestamp, image_hash, event_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        user_id,
                        class_name,
                        int(points),
                        float(confidence),
                        timestamp,
                        image_hash,
                        event_id,
                    ),
                )
                conn.execute(
                    "UPDATE users SET total_points = total_points + ? WHERE id = ?",
                    (int(points), user_id),
                )
        except sqlite3.Error as exc:
            logger.error("Error en add_scan: %s", exc)
            raise

    def get_user_points(self, user_id):
        """Devuelve los puntos totales del usuario (0 si no existe)."""
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT total_points FROM users WHERE id = ?", (user_id,)).fetchone()
                return int(row["total_points"]) if row else 0
        except sqlite3.Error as exc:
            logger.error("Error en get_user_points: %s", exc)
            return 0

    def get_leaderboard(self, limit=10):
        """Devuelve los mejores usuarios: [{'rank', 'username', 'total_points', 'badge'}]."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT username, total_points FROM users ORDER BY total_points DESC, username ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [
                {
                    "rank": i + 1,
                    "username": r["username"],
                    "total_points": int(r["total_points"]),
                    "badge": self._badge_for_points(int(r["total_points"])),
                }
                for i, r in enumerate(rows)
            ]
        except sqlite3.Error as exc:
            logger.error("Error en get_leaderboard: %s", exc)
            return []

    def get_user_event_points(self, user_id, event_id):
        """Devuelve los puntos que una persona obtuvo en un evento."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(points), 0) AS total FROM scans "
                    "WHERE user_id = ? AND event_id = ?",
                    (user_id, event_id),
                ).fetchone()
            return int(row["total"])
        except sqlite3.Error as exc:
            logger.error("Error en get_user_event_points: %s", exc)
            raise

    def get_event_leaderboard(self, event_id, limit=10):
        """Devuelve el ranking de Eco-Puntos de un evento concreto."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT users.username, SUM(scans.points) AS total_points "
                    "FROM scans JOIN users ON users.id = scans.user_id "
                    "WHERE scans.event_id = ? "
                    "GROUP BY users.id, users.username "
                    "ORDER BY total_points DESC, users.username COLLATE NOCASE ASC "
                    "LIMIT ?",
                    (event_id, int(limit)),
                ).fetchall()
            return [
                {
                    "rank": index + 1,
                    "username": row["username"],
                    "total_points": int(row["total_points"]),
                    "badge": self._badge_for_points(int(row["total_points"])),
                }
                for index, row in enumerate(rows)
            ]
        except sqlite3.Error as exc:
            logger.error("Error en get_event_leaderboard: %s", exc)
            raise

    def get_user_event_rank(self, user_id, event_id):
        """Devuelve el puesto de una persona en un evento, o None sin puntos."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "WITH totals AS ("
                    " SELECT users.id, users.username, SUM(scans.points) AS points"
                    " FROM scans JOIN users ON users.id = scans.user_id"
                    " WHERE scans.event_id = ?"
                    " GROUP BY users.id, users.username"
                    "), ranked AS ("
                    " SELECT id, ROW_NUMBER() OVER ("
                    " ORDER BY points DESC, username COLLATE NOCASE ASC"
                    " ) AS rank FROM totals"
                    ") SELECT rank FROM ranked WHERE id = ?",
                    (event_id, user_id),
                ).fetchone()
            return int(row["rank"]) if row else None
        except sqlite3.Error as exc:
            logger.error("Error en get_user_event_rank: %s", exc)
            raise

    def is_duplicate_scan(
        self,
        image_hash,
        user_id,
        hours=DUPLICATE_WINDOW_HOURS,
        event_id=None,
    ):
        """True si el usuario ya registró esa imagen en las últimas `hours` horas."""
        if not image_hash:
            return False
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        try:
            with self._connect() as conn:
                if event_id is None:
                    row = conn.execute(
                        "SELECT 1 FROM scans "
                        "WHERE image_hash = ? AND user_id = ? AND timestamp >= ? "
                        "LIMIT 1",
                        (image_hash, user_id, cutoff),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT 1 FROM scans "
                        "WHERE image_hash = ? AND user_id = ? AND timestamp >= ? "
                        "AND event_id = ? LIMIT 1",
                        (image_hash, user_id, cutoff, event_id),
                    ).fetchone()
                return row is not None
        except sqlite3.Error as exc:
            logger.error("Error en is_duplicate_scan: %s", exc)
            return False

    def get_category_counts(self, user_id=None):
        """Cantidad de escaneos por categoría: {'plastic': 12, ...}. Sin user_id = toda la comunidad."""
        try:
            with self._connect() as conn:
                if user_id is None:
                    rows = conn.execute("SELECT class_name, COUNT(*) AS n FROM scans GROUP BY class_name").fetchall()
                else:
                    rows = conn.execute(
                        "SELECT class_name, COUNT(*) AS n FROM scans WHERE user_id = ? GROUP BY class_name",
                        (user_id,),
                    ).fetchall()
            return {r["class_name"]: int(r["n"]) for r in rows}
        except sqlite3.Error as exc:
            logger.error("Error en get_category_counts: %s", exc)
            return {}

    @staticmethod
    def _badge_for_points(points):
        """Devuelve la insignia más alta alcanzada con `points`."""
        current = "Sin insignia"
        for name, threshold in sorted(BADGES.items(), key=lambda kv: kv[1]):
            if points >= threshold:
                current = name
        return current

    def get_user_badge(self, user_id):
        """Devuelve la insignia actual del usuario."""
        return self._badge_for_points(self.get_user_points(user_id))

    def get_user_history(self, user_id, limit=5):
        """Últimos escaneos del usuario: [{'class_name','points','confidence','timestamp'}]."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT class_name, points, confidence, timestamp FROM scans "
                    "WHERE user_id = ? ORDER BY timestamp DESC, id DESC LIMIT ?",
                    (user_id, int(limit)),
                ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error as exc:
            logger.error("Error en get_user_history: %s", exc)
            return []


if __name__ == "__main__":
    # Simulación de 3 escaneos con una base de datos temporal
    with tempfile.TemporaryDirectory() as tmp:
        manager = EcoPointsManager(Path(tmp) / "demo.db")
        ana = manager.get_or_create_user("ana")
        luis = manager.get_or_create_user("luis")

        manager.add_scan(ana, "plastic", 150, 0.91, "hash_a")
        manager.add_scan(ana, "metal", 200, 0.88, "hash_b")
        manager.add_scan(luis, "paper", 100, 0.75, "hash_c")

        print("¿Duplicado hash_a (ana)?:", manager.is_duplicate_scan("hash_a", ana))
        print("¿Duplicado hash_z (ana)?:", manager.is_duplicate_scan("hash_z", ana))
        print("Badge de ana:", manager.get_user_badge(ana))
        print("Historial de ana:", manager.get_user_history(ana))
        print("\n🏆 Leaderboard")
        for row in manager.get_leaderboard():
            print(f"{row['rank']}. {row['username']:<10} {row['total_points']:>5} pts  [{row['badge']}]")
