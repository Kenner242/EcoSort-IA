import sqlite3

from gamification import EcoPointsManager


def test_event_scores_and_ranking_are_isolated_from_other_events(tmp_path):
    manager = EcoPointsManager(tmp_path / "eco.db")
    luna = manager.get_or_create_user("EcoLuna")
    sol = manager.get_or_create_user("EcoSol")

    manager.add_scan(luna, "plastic", 150, 0.9, "luna-1", event_id="feria-a")
    manager.add_scan(luna, "metal", 200, 0.9, "luna-2", event_id="feria-b")
    manager.add_scan(sol, "paper", 100, 0.9, "sol-1", event_id="feria-a")

    assert manager.is_duplicate_scan("luna-1", luna, event_id="feria-a")
    assert not manager.is_duplicate_scan("luna-1", luna, event_id="feria-b")
    assert manager.get_user_event_points(luna, "feria-a") == 150
    assert manager.get_user_points(luna) == 350
    assert manager.get_user_event_rank(luna, "feria-a") == 1
    assert manager.get_user_event_rank(sol, "feria-a") == 2
    assert manager.get_user_event_rank(luna, "feria-b") == 1
    assert manager.get_event_leaderboard("feria-a")[0]["username"] == "EcoLuna"
    assert manager.get_event_leaderboard("feria-b")[0]["total_points"] == 200
    assert manager.get_user_event_rank(sol, "feria-b") is None


def test_existing_scans_database_is_migrated_with_event_id(tmp_path):
    database = tmp_path / "legacy.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE users ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "username TEXT UNIQUE NOT NULL, "
            "total_points INTEGER NOT NULL DEFAULT 0)"
        )
        connection.execute(
            "CREATE TABLE scans ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "user_id INTEGER NOT NULL, "
            "class_name TEXT NOT NULL, "
            "points INTEGER NOT NULL, "
            "confidence REAL NOT NULL, "
            "timestamp TEXT NOT NULL, "
            "image_hash TEXT)"
        )

    manager = EcoPointsManager(database)
    user_id = manager.get_or_create_user("Legacy")
    assert manager.authenticate_or_create_user("Legacy", "123456") == user_id
    manager.add_scan(user_id, "glass", 120, 0.9, "new", event_id="feria-a")

    assert manager.get_user_event_points(user_id, "feria-a") == 120


def test_participant_pin_protects_the_public_score_account(tmp_path):
    manager = EcoPointsManager(tmp_path / "eco.db")

    participant_id = manager.authenticate_or_create_user("EcoLuna", "123456")

    assert manager.authenticate_or_create_user("ecoluna", "123456") == participant_id
    with sqlite3.connect(manager.db_path) as connection:
        salt, stored_hash = connection.execute(
            "SELECT pin_salt, pin_hash FROM users WHERE id = ?",
            (participant_id,),
        ).fetchone()
    assert len(salt) == 32
    assert stored_hash != "123456"
    try:
        manager.authenticate_or_create_user("EcoLuna", "654321")
    except ValueError as exc:
        assert "incorrecto" in str(exc)
    else:
        raise AssertionError("El PIN equivocado no debe autenticar al participante.")


def test_participant_pin_validation_and_legacy_account_claim(tmp_path):
    manager = EcoPointsManager(tmp_path / "eco.db")
    legacy_id = manager.get_or_create_user("EcoLegacy")
    manager.add_scan(legacy_id, "plastic", 150, 0.9, "legacy")

    for username, pin in (
        ("x", "123456"),
        ("EcoNuevo", "12ab56"),
        ("EcoNuevo", "12345"),
    ):
        try:
            manager.authenticate_or_create_user(username, pin)
        except ValueError:
            pass
        else:
            raise AssertionError("Deben rechazarse apodos o PIN no válidos.")

    try:
        manager.authenticate_or_create_user("EcoLegacy", "123456")
    except ValueError as exc:
        assert "ya tiene puntos" in str(exc)
    else:
        raise AssertionError("No debe permitirse reclamar una cuenta con puntos.")
