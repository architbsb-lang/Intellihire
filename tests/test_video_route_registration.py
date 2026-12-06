from backend.app.main import app


EXPECTED_VIDEO_ROUTES = {
    ("POST", "/applications/{application_id}/video"),
    ("GET", "/applications/{application_id}/video"),
    ("DELETE", "/applications/{application_id}/video"),
    ("POST", "/applications/{application_id}/video/process"),
    ("GET", "/applications/{application_id}/video/transcript"),
    ("POST", "/applications/{application_id}/video-analysis"),
    ("GET", "/applications/{application_id}/video-analysis"),
    ("POST", "/applications/{application_id}/video-analysis/reanalyze"),
    ("POST", "/applications/{application_id}/video-score"),
    ("GET", "/applications/{application_id}/video-score"),
    ("POST", "/applications/{application_id}/video-score/reanalyze"),
}


def test_video_routes_are_registered_in_application_and_openapi():
    registered = {
        (method, route.path)
        for route in app.routes
        for method in getattr(route, "methods", set())
        if "video" in route.path or "transcript" in route.path
    }
    assert registered == EXPECTED_VIDEO_ROUTES

    paths = app.openapi()["paths"]
    openapi_routes = {
        (method.upper(), path)
        for path, operations in paths.items()
        for method in operations
        if "video" in path or "transcript" in path
    }
    assert openapi_routes == EXPECTED_VIDEO_ROUTES

    upload_operation = paths["/applications/{application_id}/video"]["post"]
    request_schema = upload_operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    schema_name = request_schema["$ref"].rsplit("/", 1)[-1]
    assert "file" in app.openapi()["components"]["schemas"][schema_name]["required"]
