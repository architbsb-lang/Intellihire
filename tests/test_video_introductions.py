import asyncio
import io
import json
import logging
import struct
import wave
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from backend.app import main as api_main
from backend.app import transcription_service, video_service
from backend.app.models import Application, Job, User, VideoIntroduction
from backend.app.video_service import VideoServiceError
from conftest import login_user, register_user


def _probe_result(*, duration=12.5, audio=True, formats="mov,mp4,m4a,3gp,3g2,mj2", video=True):
    streams = []
    if video:
        streams.append({"codec_type": "video", "codec_name": "h264"})
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    return SimpleNamespace(returncode=0, stdout=json.dumps({"format": {"format_name": formats, "duration": str(duration)}, "streams": streams}), stderr="")


def test_ffprobe_accepts_mp4_and_mov_and_preserves_duration(tmp_path, monkeypatch):
    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: "/usr/bin/ffprobe")
    monkeypatch.setattr(video_service.subprocess, "run", lambda *args, **kwargs: _probe_result())
    mp4 = tmp_path / "synthetic.mp4"
    mov = tmp_path / "synthetic.mov"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00isom")
    mov.write_bytes(b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00")
    mp4_media = video_service.inspect_video(mp4)
    mov_media = video_service.inspect_video(mov)
    assert mp4_media["duration_seconds"] == 12.5
    assert mp4_media["audio_codec"] == "aac"
    assert mp4_media["container_format"] == "mp4" and mp4_media["mime_type"] == "video/mp4"
    assert mov_media["container_format"] == "mov" and mov_media["mime_type"] == "video/quicktime"


@pytest.mark.parametrize(
    "probe_result,expected_status,expected_detail",
    [
        (SimpleNamespace(returncode=1, stdout="", stderr="bad media"), 422, "corrupted"),
        (_probe_result(formats="matroska,webm"), 422, "supported video metadata"),
        (_probe_result(audio=False), 422, "no extractable audio"),
        (_probe_result(duration=301), 413, "5-minute limit"),
        (_probe_result(video=False), 422, "supported video metadata"),
    ],
)
def test_ffprobe_rejects_corrupt_unsupported_silent_and_long_media(tmp_path, monkeypatch, probe_result, expected_status, expected_detail):
    source = tmp_path / "candidate.mp4"
    source.write_bytes(b"synthetic")
    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: "/usr/bin/ffprobe")
    monkeypatch.setattr(video_service.subprocess, "run", lambda *args, **kwargs: probe_result)
    with pytest.raises(VideoServiceError) as error:
        video_service.inspect_video(source)
    assert error.value.status_code == expected_status
    assert expected_detail in str(error.value)


def test_upload_service_rejects_extension_mime_empty_and_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(video_service, "VIDEO_STORAGE_DIR", tmp_path)
    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: "/usr/bin/ffprobe")

    unsupported = UploadFile(filename="candidate.avi", file=io.BytesIO(b"video"), headers=Headers({"content-type": "video/x-msvideo"}))
    with pytest.raises(VideoServiceError, match="MP4 or MOV"):
        asyncio.run(video_service.save_video_upload(unsupported))

    wrong_mime = UploadFile(filename="candidate.mp4", file=io.BytesIO(b"video"), headers=Headers({"content-type": "video/webm"}))
    with pytest.raises(VideoServiceError, match="MIME type"):
        asyncio.run(video_service.save_video_upload(wrong_mime))

    empty = UploadFile(filename="empty.mov", file=io.BytesIO(b""), headers=Headers({"content-type": "video/quicktime"}))
    monkeypatch.setattr(video_service, "inspect_video", lambda _path: pytest.fail("empty uploads must not reach FFprobe"))
    with pytest.raises(VideoServiceError, match="empty"):
        asyncio.run(video_service.save_video_upload(empty))

    monkeypatch.setattr(video_service, "MAX_VIDEO_BYTES", 4)
    oversized = UploadFile(filename="large.mp4", file=io.BytesIO(b"12345"), headers=Headers({"content-type": "video/mp4"}))
    with pytest.raises(VideoServiceError) as error:
        asyncio.run(video_service.save_video_upload(oversized))
    assert error.value.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_upload_service_streams_to_private_unique_name_and_cleans_on_validation_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(video_service, "VIDEO_STORAGE_DIR", tmp_path)
    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: "/usr/bin/ffprobe")
    monkeypatch.setattr(video_service, "inspect_video", lambda _path: {"duration_seconds": 8.0, "container_format": "mp4/mov", "audio_codec": "aac"})
    uploaded = UploadFile(filename="../../candidate introduction.mp4", file=io.BytesIO(b"synthetic video"), headers=Headers({"content-type": "video/mp4"}))
    filename, key, size, media = asyncio.run(video_service.save_video_upload(uploaded))
    assert filename == "candidate introduction.mp4"
    assert key != filename and "/" not in key and ".." not in key
    assert size == len(b"synthetic video")
    assert media["mime_type"] == "video/mp4"
    stored = video_service.resolve_storage_key(key)
    assert stored.is_file() and stored.stat().st_mode & 0o777 == 0o600

    def invalid(_path):
        raise VideoServiceError("The uploaded file is corrupted or is not a supported MP4/MOV video.")

    monkeypatch.setattr(video_service, "inspect_video", invalid)
    rejected = UploadFile(filename="bad.mov", file=io.BytesIO(b"not a movie"), headers=Headers({"content-type": "video/quicktime"}))
    with pytest.raises(VideoServiceError):
        asyncio.run(video_service.save_video_upload(rejected))
    assert len(list(tmp_path.iterdir())) == 1


def test_audio_extraction_uses_mono_16khz_and_handles_ffmpeg_failure(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    audio = tmp_path / "output.wav"
    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: "/usr/bin/ffmpeg")

    def success(command, **_kwargs):
        assert "-ac" in command and command[command.index("-ac") + 1] == "1"
        assert "-ar" in command and command[command.index("-ar") + 1] == "16000"
        audio.write_bytes(b"RIFF" + b"\x00" * 64)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(video_service.subprocess, "run", success)
    video_service.extract_audio_wav(video, audio)
    assert audio.exists()

    monkeypatch.setattr(video_service.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="private path"))
    with pytest.raises(VideoServiceError, match="Audio extraction failed"):
        video_service.extract_audio_wav(video, audio)

    monkeypatch.setattr(video_service.shutil, "which", lambda _binary: None)
    with pytest.raises(VideoServiceError) as missing_tool:
        video_service.extract_audio_wav(video, audio)
    assert missing_tool.value.status_code == 503


def test_local_transcription_preserves_text_timestamps_and_language(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)
    segments = [SimpleNamespace(start=0.1254, end=1.25, text=" Hello there "), SimpleNamespace(start=1.3, end=2.75, text="This is a test.")]

    class MockModel:
        def transcribe(self, _path, **kwargs):
            assert kwargs["vad_filter"] is True
            return iter(segments), SimpleNamespace(language="en")

    monkeypatch.setattr(transcription_service, "_get_model", lambda: MockModel())
    output = transcription_service.transcribe_wav(audio)
    assert output["transcript_text"] == "Hello there This is a test."
    assert output["transcript_segments"][0] == {"start_seconds": 0.125, "end_seconds": 1.25, "text": "Hello there"}
    assert output["language"] == "en"
    assert output["model_identifier"].startswith("faster-whisper:")
    assert json.loads(json.dumps(output))["transcript_segments"] == output["transcript_segments"]


def test_faster_whisper_audio_decoder_accepts_wav_without_removed_pyav_argument(tmp_path):
    from faster_whisper.audio import decode_audio

    wav_path = tmp_path / "decoder-regression.wav"
    with wave.open(str(wav_path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16000)
        audio_file.writeframes(struct.pack("<1600h", *([0] * 1600)))

    decoded = decode_audio(str(wav_path), sampling_rate=16000)
    assert len(decoded) == 1600


def test_transcription_failure_logs_traceback_but_returns_safe_error(tmp_path, monkeypatch, caplog):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)

    class IncompatibleDecoder:
        def transcribe(self, *_args, **_kwargs):
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")

    monkeypatch.setattr(transcription_service, "_get_model", lambda: IncompatibleDecoder())
    with caplog.at_level(logging.ERROR, logger="backend.app.transcription_service"):
        with pytest.raises(VideoServiceError, match=r"Local transcription failed \(TypeError\)") as error:
            transcription_service.transcribe_wav(audio)

    assert error.value.status_code == 422
    failure = next(record for record in caplog.records if record.message == "Local Faster-Whisper transcription failed")
    assert failure.exc_info is not None
    assert failure.exc_info[0] is TypeError
    assert str(tmp_path) not in str(error.value)


def test_local_transcription_rejects_empty_and_failed_results(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)

    class EmptyModel:
        def transcribe(self, *_args, **_kwargs):
            return iter([SimpleNamespace(start=0, end=1, text=" ")]), SimpleNamespace(language=None)

    monkeypatch.setattr(transcription_service, "_get_model", lambda: EmptyModel())
    with pytest.raises(VideoServiceError, match="No speech"):
        transcription_service.transcribe_wav(audio)

    class BrokenModel:
        def transcribe(self, *_args, **_kwargs):
            raise RuntimeError("private inference details")

    monkeypatch.setattr(transcription_service, "_get_model", lambda: BrokenModel())
    with pytest.raises(VideoServiceError, match="Local transcription failed") as error:
        transcription_service.transcribe_wav(audio)
    assert "private inference details" not in str(error.value)


def test_video_upload_authorization_processing_persistence_and_history(client, db_session, monkeypatch, tmp_path):
    owner = register_user(client, role="candidate")
    other_candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    other_recruiter = register_user(client, role="recruiter")
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Software development")
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=owner["id"])
    db_session.add(application)
    other_application = Application(job_id=job.id, candidate_id=other_candidate["id"])
    db_session.add(other_application)
    db_session.commit()

    stored_keys = iter(["a" * 32 + ".mp4", "b" * 32 + ".mov"])

    async def fake_save(upload):
        return upload.filename, next(stored_keys), 1024, {"duration_seconds": 15.0, "mime_type": "video/mp4", "container_format": "mp4/mov", "audio_codec": "aac"}

    monkeypatch.setattr(api_main, "save_video_upload", fake_save)
    candidate_headers = {"Authorization": f"Bearer {login_user(client, owner['email'])}"}
    other_headers = {"Authorization": f"Bearer {login_user(client, other_candidate['email'])}"}
    recruiter_headers = {"Authorization": f"Bearer {login_user(client, recruiter['email'])}"}
    other_recruiter_headers = {"Authorization": f"Bearer {login_user(client, other_recruiter['email'])}"}
    path = f"/applications/{application.id}/video"

    assert client.post(path, headers=recruiter_headers, files={"file": ("x.mp4", b"data", "video/mp4")}).status_code == 403
    assert client.get(path, headers=other_headers).status_code == 404
    assert client.get(path, headers=other_recruiter_headers).status_code == 404
    assert client.post(f"/applications/{other_application.id}/video", headers=candidate_headers, files={"file": ("x.mp4", b"data", "video/mp4")}).status_code == 404

    first = client.post(path, headers=candidate_headers, files={"file": ("intro.mp4", b"fake", "video/mp4")})
    assert first.status_code == 201, first.text
    assert "storage_key" not in first.json() and "file_path" not in first.json()
    record_id = first.json()["id"]
    assert client.get(path, headers=recruiter_headers).json()["status"] == "uploaded"
    assert client.get(path + "/transcript", headers=recruiter_headers).status_code == 409

    def fake_extract(_video, audio_path):
        audio_path.write_bytes(b"RIFF" + b"\x00" * 64)

    monkeypatch.setattr(api_main, "resolve_storage_key", lambda _key: tmp_path / "video.mp4")
    (tmp_path / "video.mp4").write_bytes(b"synthetic")
    monkeypatch.setattr(api_main, "inspect_video", lambda _path: {"duration_seconds": 15.0})
    monkeypatch.setattr(api_main, "extract_audio_wav", fake_extract)
    transcribe_calls = []

    def fake_transcribe(_audio_path):
        transcribe_calls.append(True)
        return {"transcript_text": "Hello from my introduction.", "transcript_segments": [{"start_seconds": 0.0, "end_seconds": 1.6, "text": "Hello from my introduction."}], "language": "en", "model_identifier": "mock-whisper"}

    monkeypatch.setattr(api_main, "transcribe_wav", fake_transcribe)
    processed = client.post(path + "/process", headers=candidate_headers)
    assert processed.status_code == 200, processed.text
    assert processed.json()["status"] == "completed"
    assert processed.json()["transcript_text"] == "Hello from my introduction."
    assert processed.json()["transcript_segments"][0]["start_seconds"] == 0
    assert client.get(path + "/transcript", headers=recruiter_headers).json()["language"] == "en"
    repeated = client.post(path + "/process", headers=candidate_headers)
    assert repeated.status_code == 200 and repeated.json()["id"] == record_id
    assert len(transcribe_calls) == 1

    replacement = client.post(path, headers=candidate_headers, files={"file": ("intro.mov", b"fake", "video/quicktime")})
    assert replacement.status_code == 201, replacement.text
    rows = db_session.query(VideoIntroduction).filter_by(application_id=application.id).order_by(VideoIntroduction.id).all()
    assert len(rows) == 2 and rows[0].is_active is False and rows[1].is_active is True
    assert rows[0].transcript_text == "Hello from my introduction."

    def fail_transcription(_audio_path):
        raise VideoServiceError("No speech could be transcribed from this video.", 422)

    monkeypatch.setattr(api_main, "transcribe_wav", fail_transcription)
    failed = client.post(path + "/process", headers=candidate_headers)
    assert failed.status_code == 422 and failed.json()["detail"] == "No speech could be transcribed from this video."
    db_session.expire_all()
    assert db_session.query(VideoIntroduction).filter_by(id=rows[1].id).one().status == "failed"

    assert client.delete(path, headers=candidate_headers).status_code == 204
    db_session.expire_all()
    assert db_session.query(VideoIntroduction).filter_by(id=rows[1].id).one().status == "deleted"
    assert db_session.query(VideoIntroduction).filter_by(application_id=application.id).count() == 2
    assert client.get(path, headers=candidate_headers).status_code == 404


def test_video_upload_endpoint_rejects_unsupported_and_empty_upload(client, db_session):
    candidate = register_user(client, role="candidate")
    recruiter = register_user(client, role="recruiter")
    job = Job(recruiter_id=recruiter["id"], title="Engineer", description="Work")
    db_session.add(job)
    db_session.flush()
    application = Application(job_id=job.id, candidate_id=candidate["id"])
    db_session.add(application)
    db_session.commit()
    headers = {"Authorization": f"Bearer {login_user(client, candidate['email'])}"}
    path = f"/applications/{application.id}/video"
    assert client.post(path, headers=headers, files={"file": ("unsupported.avi", b"data", "video/x-msvideo")}).status_code == 415
    assert client.post(path, headers=headers, files={"file": ("empty.mp4", b"", "video/mp4")}).status_code == 422
