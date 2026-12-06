import os
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_environment(dotenv_path: Path | None = None) -> None:
    """Load project defaults without overriding even explicitly empty variables.

    An empty provider key is an intentional way for isolated processes to
    disable external AI access. python-dotenv's default is non-overriding;
    spell it out here to preserve that safety contract.
    """
    load_dotenv(dotenv_path or PROJECT_ROOT / ".env", override=False)


load_project_environment()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://localhost:5432/intellihire"
)

Base = declarative_base()
_engine = None
_engine_lock = RLock()


def get_engine():
    """Return the shared application engine, creating it only when requested."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = create_engine(DATABASE_URL)
    return _engine


class _LazySessionMaker:
    """Lazy callable facade retaining the common ``sessionmaker`` interface."""

    def __init__(self):
        self._options = {"autocommit": False, "autoflush": False}
        self._factory = None

    def _get_factory(self):
        with _engine_lock:
            if self._factory is None:
                options = dict(self._options)
                if options.get("bind") is None:
                    options["bind"] = get_engine()
                self._factory = sessionmaker(**options)
            return self._factory

    def __call__(self, *args, **kwargs):
        return self._get_factory()(*args, **kwargs)

    def configure(self, **kwargs):
        """Update factory options; an unbound factory is intentionally refused."""
        if "bind" in kwargs and kwargs["bind"] is None:
            raise ValueError("SessionLocal.configure(bind=None) would create an unbound session factory.")
        with _engine_lock:
            self._options.update(kwargs)
            if self._factory is not None:
                self._factory.configure(**kwargs)

    @property
    def kw(self):
        return self._get_factory().kw

    @property
    def class_(self):
        return self._get_factory().class_

    def __getattr__(self, name):
        # Preserve other standard sessionmaker methods such as begin() and
        # close_all() without eagerly constructing the application engine.
        return getattr(self._get_factory(), name)

    def __repr__(self):
        return f"<{type(self).__name__} (lazy sessionmaker facade)>"


SessionLocal = _LazySessionMaker()


def __getattr__(name):
    # Keep compatibility with legacy ``from app.database import engine``
    # imports while ensuring model-metadata imports alone create no engine.
    if name == "engine":
        return get_engine()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
