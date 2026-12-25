from polaris.config import DEFAULT_DATABASE_URL, load_settings


def test_defaults_when_env_is_empty() -> None:
    settings = load_settings({})
    assert settings.database_url == DEFAULT_DATABASE_URL
    assert settings.redis_url == "redis://localhost:6379/0"


def test_env_overrides_defaults() -> None:
    settings = load_settings(
        {
            "POLARIS_DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x",
            "POLARIS_REDIS_URL": "redis://cache:6379/1",
        }
    )
    assert settings.database_url == "postgresql+psycopg://u:p@db:5432/x"
    assert settings.redis_url == "redis://cache:6379/1"


def test_libpq_url_drops_driver_suffix() -> None:
    settings = load_settings({"POLARIS_DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x"})
    assert settings.libpq_database_url == "postgresql://u:p@db:5432/x"
