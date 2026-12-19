"""Persistencia SQLite para EcoSort Feria."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import (
    FERIA_COOLDOWN_SECONDS,
    FERIA_DB_PATH,
    FERIA_DUPLICATE_MINUTES,
    FERIA_MAX_POINTS_PER_USER,
    FERIA_PHASH_MAX_DISTANCE,
    POINTS_SYSTEM,
)
from twin.fusion import BIN_NAMES, CONF_MIN, decide


@contextmanager
def _connection(db_path=FERIA_DB_PATH):
    connection = sqlite3.connect(
        str(db_path),
        timeout=30,
        check_same_thread=False,
        isolation_level=None,
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        yield connection
    finally:
        connection.close()


def inicializar_db(db_path=FERIA_DB_PATH):
    """Crea el esquema de feria y activa WAL."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connection(path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS usuarios (
                apodo TEXT PRIMARY KEY COLLATE NOCASE,
                creado TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS eventos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                apodo TEXT NOT NULL COLLATE NOCASE,
                categoria TEXT NOT NULL,
                contenedor TEXT NOT NULL,
                puntos INTEGER NOT NULL CHECK (puntos >= 0),
                hash_foto TEXT,
                hora TEXT NOT NULL,
                FOREIGN KEY (apodo) REFERENCES usuarios(apodo)
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feria_eventos_apodo_hora "
            "ON eventos(apodo, hora)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feria_eventos_hash_hora "
            "ON eventos(hash_foto, hora)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feria_eventos_contenedor "
            "ON eventos(contenedor)"
        )


def apodo_disponible(apodo, db_path=FERIA_DB_PATH):
    apodo = str(apodo).strip()
    if not apodo:
        return False
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT 1 FROM usuarios WHERE apodo = ? COLLATE NOCASE",
            (apodo,),
        ).fetchone()
    return row is None


def registrar_usuario(apodo, db_path=FERIA_DB_PATH, ahora=None):
    apodo = str(apodo).strip()
    if not 3 <= len(apodo) <= 16:
        raise ValueError("El apodo debe tener entre 3 y 16 caracteres.")
    created = (ahora or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    try:
        with _connection(db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO usuarios (apodo, creado) VALUES (?, ?)",
                (apodo, created),
            )
            connection.commit()
    except sqlite3.IntegrityError as exc:
        raise ValueError("Ese apodo ya está en uso. Elige otro.") from exc
    except Exception:
        if "connection" in locals() and connection.in_transaction:
            connection.rollback()
        raise
    return apodo


def _parse_hash(hash_value):
    if not hash_value:
        return None
    import imagehash

    try:
        return imagehash.hex_to_hash(str(hash_value))
    except (TypeError, ValueError) as exc:
        raise ValueError("El hash perceptual de la foto no es válido.") from exc


def _hash_reciente_en_conexion(connection, hash_foto, minutos, ahora):
    candidate = _parse_hash(hash_foto)
    if candidate is None:
        return False
    cutoff = (ahora - timedelta(minutes=minutos)).isoformat()
    rows = connection.execute(
        "SELECT hash_foto FROM eventos "
        "WHERE hash_foto IS NOT NULL AND hora >= ?",
        (cutoff,),
    ).fetchall()
    for row in rows:
        previous = _parse_hash(row["hash_foto"])
        if candidate - previous <= FERIA_PHASH_MAX_DISTANCE:
            return True
    return False


def hash_reciente(
    hash_foto,
    minutos=FERIA_DUPLICATE_MINUTES,
    db_path=FERIA_DB_PATH,
    ahora=None,
):
    if minutos <= 0:
        raise ValueError("La ventana de duplicados debe ser mayor que cero.")
    current_time = (ahora or datetime.now(timezone.utc)).astimezone(timezone.utc)
    with _connection(db_path) as connection:
        return _hash_reciente_en_conexion(
            connection,
            hash_foto,
            minutos,
            current_time,
        )


def sumar_evento(
    apodo,
    categoria,
    contenedor,
    puntos,
    hash_foto,
    db_path=FERIA_DB_PATH,
    ahora=None,
):
    """Aplica límites antiabuso e inserta el evento en una transacción atómica."""
    apodo = str(apodo).strip()
    categoria = str(categoria).strip().lower()
    if categoria not in POINTS_SYSTEM and categoria not in {"electronic", "hazardous"}:
        raise ValueError("La categoría del residuo no está admitida.")
    expected_points = int(POINTS_SYSTEM.get(categoria, 0))
    if int(puntos) != expected_points:
        raise ValueError("Los puntos no coinciden con POINTS_SYSTEM.")
    expected_bin = decide(categoria, CONF_MIN, None).bin
    expected_container = BIN_NAMES[expected_bin]
    if contenedor != expected_container:
        raise ValueError("El contenedor no corresponde a la decisión de la categoría.")
    if _parse_hash(hash_foto) is None:
        raise ValueError("Se requiere el hash perceptual de la foto.")

    now = (ahora or datetime.now(timezone.utc)).astimezone(timezone.utc)
    timestamp = now.isoformat()
    cooldown_cutoff = (now - timedelta(seconds=FERIA_COOLDOWN_SECONDS)).isoformat()

    with _connection(db_path) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
            user = connection.execute(
                "SELECT apodo FROM usuarios WHERE apodo = ? COLLATE NOCASE",
                (apodo,),
            ).fetchone()
            if user is None:
                raise ValueError("El apodo no está registrado.")

            last_event = connection.execute(
                "SELECT hora FROM eventos "
                "WHERE apodo = ? COLLATE NOCASE ORDER BY hora DESC, id DESC LIMIT 1",
                (apodo,),
            ).fetchone()
            if last_event is not None and last_event["hora"] >= cooldown_cutoff:
                remaining = FERIA_COOLDOWN_SECONDS - int(
                    (now - datetime.fromisoformat(last_event["hora"])).total_seconds()
                )
                raise ValueError(
                    f"Espera {max(1, remaining)} segundos antes de confirmar otro residuo."
                )

            if _hash_reciente_en_conexion(
                connection,
                hash_foto,
                FERIA_DUPLICATE_MINUTES,
                now,
            ):
                raise ValueError(
                    f"Esta foto ya se registró en los últimos "
                    f"{FERIA_DUPLICATE_MINUTES} minutos."
                )

            current_points = connection.execute(
                "SELECT COALESCE(SUM(puntos), 0) AS total "
                "FROM eventos WHERE apodo = ? COLLATE NOCASE",
                (apodo,),
            ).fetchone()["total"]
            if int(current_points) + expected_points > FERIA_MAX_POINTS_PER_USER:
                raise ValueError(
                    f"Este apodo alcanzó el tope de "
                    f"{FERIA_MAX_POINTS_PER_USER} puntos."
                )

            cursor = connection.execute(
                "INSERT INTO eventos "
                "(apodo, categoria, contenedor, puntos, hash_foto, hora) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    user["apodo"],
                    categoria,
                    expected_container,
                    expected_points,
                    hash_foto,
                    timestamp,
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise


def ranking(n=10, db_path=FERIA_DB_PATH):
    if int(n) < 1:
        raise ValueError("El tamaño del ranking debe ser al menos uno.")
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT apodo, SUM(puntos) AS puntos FROM eventos "
            "GROUP BY apodo "
            "ORDER BY puntos DESC, apodo COLLATE NOCASE ASC LIMIT ?",
            (int(n),),
        ).fetchall()
    return [
        {"puesto": index + 1, "apodo": row["apodo"], "puntos": int(row["puntos"])}
        for index, row in enumerate(rows)
    ]


def puesto_usuario(apodo, db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        row = connection.execute(
            "WITH puntajes AS ("
            " SELECT apodo, SUM(puntos) AS total FROM eventos GROUP BY apodo"
            "), puestos AS ("
            " SELECT apodo, ROW_NUMBER() OVER ("
            " ORDER BY total DESC, apodo COLLATE NOCASE ASC"
            " ) AS puesto FROM puntajes"
            ") SELECT puesto FROM puestos WHERE apodo = ? COLLATE NOCASE",
            (str(apodo).strip(),),
        ).fetchone()
    return int(row["puesto"]) if row else None


def puntos_usuario(apodo, db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT COALESCE(SUM(puntos), 0) AS total FROM eventos "
            "WHERE apodo = ? COLLATE NOCASE",
            (str(apodo).strip(),),
        ).fetchone()
    return int(row["total"])


def totales(db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS eventos, COALESCE(SUM(puntos), 0) AS puntos "
            "FROM eventos"
        ).fetchone()
        users = connection.execute(
            "SELECT COUNT(*) AS participantes FROM usuarios"
        ).fetchone()
    return {
        "eventos": int(row["eventos"]),
        "residuos": int(row["eventos"]),
        "puntos": int(row["puntos"]),
        "participantes": int(users["participantes"]),
    }


def por_contenedor(db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT contenedor, COUNT(*) AS eventos, COALESCE(SUM(puntos), 0) AS puntos "
            "FROM eventos GROUP BY contenedor"
        ).fetchall()
    result = {
        label: {"eventos": 0, "puntos": 0}
        for label in BIN_NAMES.values()
    }
    for row in rows:
        result[row["contenedor"]] = {
            "eventos": int(row["eventos"]),
            "puntos": int(row["puntos"]),
        }
    return result


def conteos_categoria(db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT categoria, COUNT(*) AS eventos FROM eventos GROUP BY categoria"
        ).fetchall()
    return {row["categoria"]: int(row["eventos"]) for row in rows}


def ultimo_evento(apodo, db_path=FERIA_DB_PATH):
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, apodo, categoria, contenedor, puntos, hash_foto, hora "
            "FROM eventos WHERE apodo = ? COLLATE NOCASE "
            "ORDER BY hora DESC, id DESC LIMIT 1",
            (str(apodo).strip(),),
        ).fetchone()
    return dict(row) if row else None


def segundos_para_confirmar(apodo, db_path=FERIA_DB_PATH, ahora=None):
    current_time = (ahora or datetime.now(timezone.utc)).astimezone(timezone.utc)
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT hora FROM eventos WHERE apodo = ? COLLATE NOCASE "
            "ORDER BY hora DESC, id DESC LIMIT 1",
            (str(apodo).strip(),),
        ).fetchone()
    if row is None:
        return 0
    last_time = datetime.fromisoformat(row["hora"])
    remaining = FERIA_COOLDOWN_SECONDS - (current_time - last_time).total_seconds()
    return max(0, int(remaining + 0.999))
