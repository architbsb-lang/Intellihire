import socket
from unittest.mock import Mock

import pytest
from sqlalchemy.engine import make_url

from conftest import (
    _FUNCTIONAL_TEST_DATABASE,
    _validated_test_url,
    _verify_test_database_identity,
    _verify_then_create_schema,
)


SAFE_URL = "postgresql+psycopg://localhost:5432/intellihire_functional_test"


@pytest.mark.parametrize(
    "value,development,match",
    [
        (None, "postgresql://localhost/intellihire", "Set TEST_DATABASE_URL"),
        ("not a URL", "postgresql://localhost/intellihire", "malformed"),
        (
            "postgresql://localhost/intellihire",
            "postgresql://localhost/intellihire",
            "intellihire_functional_test",
        ),
        (
            "postgresql://localhost/intellihire_phase2_test",
            "postgresql://localhost/intellihire",
            "legacy",
        ),
        (
            "postgresql://localhost/other_test_db",
            "postgresql://localhost/intellihire",
            "intellihire_functional_test",
        ),
    ],
)
def test_unsafe_or_ambiguous_database_urls_are_rejected(value, development, match):
    with pytest.raises(pytest.UsageError, match=match):
        _validated_test_url(value, development)


def test_url_validator_rejects_invalid_port_without_disclosing_url():
    with pytest.raises(pytest.UsageError, match="malformed|invalid port|invalid PostgreSQL port"):
        _validated_test_url(
            "postgresql://localhost:99999/intellihire_functional_test",
            "postgresql://localhost/intellihire",
        )


def _resolver_for_localhost(host, port, type):
    assert host == "localhost"
    assert port == 5432
    return [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0)),
    ]


def test_connected_database_and_server_identity_must_match_configured_target():
    url = make_url(SAFE_URL)
    connection = Mock()
    connection.execute.return_value.one.return_value = (
        _FUNCTIONAL_TEST_DATABASE,
        "127.0.0.1",
        5432,
    )
    _verify_test_database_identity(connection, url, _resolver_for_localhost)

    # PostgreSQL inet text output may include a host-length suffix.
    connection.execute.return_value.one.return_value = (
        _FUNCTIONAL_TEST_DATABASE,
        "127.0.0.1/32",
        5432,
    )
    _verify_test_database_identity(connection, url, _resolver_for_localhost)

    for actual in (
        ("intellihire", "127.0.0.1", 5432),
        (_FUNCTIONAL_TEST_DATABASE, "192.0.2.1", 5432),
        (_FUNCTIONAL_TEST_DATABASE, "127.0.0.1", 5433),
        (_FUNCTIONAL_TEST_DATABASE, None, 5432),
    ):
        connection.execute.return_value.one.return_value = actual
        with pytest.raises(pytest.UsageError, match="identity could not be verified"):
            _verify_test_database_identity(connection, url, _resolver_for_localhost)


def test_schema_creation_uses_the_same_connection_after_identity_verification():
    url = make_url(SAFE_URL)
    connection = Mock()
    connection.execute.return_value.one.return_value = (
        _FUNCTIONAL_TEST_DATABASE,
        "127.0.0.1",
        5432,
    )
    context = Mock()
    context.__enter__ = Mock(return_value=connection)
    context.__exit__ = Mock(return_value=False)
    engine = Mock()
    engine.connect.return_value = context
    metadata = Mock()

    _verify_then_create_schema(engine, url, metadata, _resolver_for_localhost)

    metadata.create_all.assert_called_once_with(bind=connection)
    connection.rollback.assert_called_once_with()
    connection.commit.assert_called_once_with()


def test_failed_identity_check_prevents_schema_creation():
    url = make_url(SAFE_URL)
    connection = Mock()
    connection.execute.return_value.one.return_value = ("intellihire", "127.0.0.1", 5432)
    context = Mock()
    context.__enter__ = Mock(return_value=connection)
    context.__exit__ = Mock(return_value=False)
    engine = Mock()
    engine.connect.return_value = context
    metadata = Mock()

    with pytest.raises(pytest.UsageError):
        _verify_then_create_schema(engine, url, metadata, _resolver_for_localhost)
    metadata.create_all.assert_not_called()
    connection.rollback.assert_not_called()
