import requests

from streamlit_app.api_client import APIRequestFailure, api_request


def test_api_client_distinguishes_timeout_and_marks_uncertain_writes(monkeypatch):
    def timeout(*_args, **_kwargs):
        raise requests.Timeout()

    monkeypatch.setattr("streamlit_app.api_client.requests.request", timeout)

    read_result = api_request("GET", "/jobs")
    write_result = api_request("POST", "/jobs")

    assert isinstance(read_result, APIRequestFailure)
    assert read_result.category == "timeout"
    assert not read_result.write_may_have_succeeded
    assert isinstance(write_result, APIRequestFailure)
    assert write_result.category == "timeout"
    assert write_result.write_may_have_succeeded


def test_api_client_distinguishes_connection_failure_without_exposing_exception(monkeypatch):
    def connection_error(*_args, **_kwargs):
        raise requests.ConnectionError("sensitive host detail")

    monkeypatch.setattr("streamlit_app.api_client.requests.request", connection_error)
    result = api_request("GET", "/jobs")

    assert isinstance(result, APIRequestFailure)
    assert result.category == "connection"
    assert "sensitive host detail" not in repr(result)


def test_api_client_returns_success_response_unchanged(monkeypatch):
    response = object()
    monkeypatch.setattr("streamlit_app.api_client.requests.request", lambda *_a, **_k: response)
    assert api_request("GET", "/jobs") is response
