from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

backend_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_root))

from app.database import Base  # noqa: E402
from app import models  # noqa: F401,E402


target_metadata = Base.metadata


def run_migrations_offline():
    connection = config.attributes.get("connection")
    if connection is not None:
        url = connection.engine.url
    else:
        from app.database import DATABASE_URL

        url = DATABASE_URL
    context.configure(
        url=str(url),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    connection = config.attributes.get("connection")
    if connection is not None:
        # The caller owns this connection. Do not close it here.
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    # Preserve normal application behavior for CLI commands, but import the
    # lazily initialized engine only when no explicit connection was supplied.
    from app.database import get_engine

    with get_engine().connect() as application_connection:
        context.configure(
            connection=application_connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
