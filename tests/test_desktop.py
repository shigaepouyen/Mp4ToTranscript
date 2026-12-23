import json
import os
import tempfile
import sys
import unittest
from pathlib import Path
from unittest import mock

from mp4_to_transcript import desktop_worker as worker
from mp4_to_transcript import runtime


class RuntimeTests(unittest.TestCase):
    def test_frozen_worker_uses_bundled_tools(self):
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(sys, "_MEIPASS", "/some movable app/Contents/Frameworks", create=True), mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            runtime.configure_runtime()
            self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], "/some movable app/Contents/Frameworks/bin")


def options():
    return dict(model="test-model", language="fr", prompt="", format="md", mode="clean",
                timestamps=False, output="", cloud=False, api_key="")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(worker, "resolve_model", return_value="/local/test-model")
        self.model = patcher.start()
        self.addCleanup(patcher.stop)

    def test_cache_reuses_transcription_for_new_render_but_invalidates_audio_and_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "réunion.mp4"
            source.write_bytes(b"audio")
            config = options()
            result = {"text": "Bonjour", "segments": [{"text": "Bonjour", "start": 0, "end": 1}]}
            with mock.patch.object(worker.cli, "ensure_ffmpeg_available"), mock.patch.object(worker.cli, "load_whisper_module"), mock.patch.object(worker.cli, "run_whisper", return_value=result) as transcribe, mock.patch.object(worker.cli, "render_transcription", return_value="Bonjour"):
                first = worker.process(source, config, root / "cache")
                config.update(mode="raw", timestamps=True)
                second = worker.process(source, config, root / "cache")
                self.assertEqual(transcribe.call_count, 1)
                self.assertEqual(self.model.call_count, 1)
                self.assertEqual(transcribe.call_args.args[0], "/local/test-model")
                self.assertNotEqual(first, second)
                self.assertEqual(Path(first["outputs"][0]).read_text(), "Bonjour")
                config["prompt"] = "Nouveau contexte"
                worker.process(source, config, root / "cache")
                self.assertEqual(transcribe.call_count, 2)
                source.write_bytes(b"other")
                worker.process(source, config, root / "cache")
                self.assertEqual(transcribe.call_count, 3)

    def test_exports_never_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = worker.write_unique(root, "same", "md", "original")
            b = worker.write_unique(root, "same", "md", "new")
            self.assertNotEqual(a, b)
            self.assertEqual(a.read_text(), "original")

    def test_both_formats_only_transcribe_once_and_cloud_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "audio.wav"
            source.write_bytes(b"audio")
            config = options()
            config.update(format="both", output=str(root / "exports"))
            with mock.patch.object(worker.cli, "ensure_ffmpeg_available"), mock.patch.object(worker.cli, "load_whisper_module"), mock.patch.object(worker.cli, "run_whisper", return_value={"segments": []}) as transcribe, mock.patch.object(worker.cli, "render_transcription", return_value="Text") as render:
                outputs = worker.process(source, config, root / "cache")["outputs"]
                self.assertEqual(len(outputs), 2)
                self.assertEqual(transcribe.call_count, 1)
                self.assertTrue(all(call.kwargs["llm_provider"] == "none" for call in render.call_args_list))


class ModelResolutionTests(unittest.TestCase):
    def model_directory(self, root):
        root.mkdir()
        (root / "config.json").write_text("{}")
        (root / "weights.npz").write_bytes(b"weights")
        return root

    def test_cached_model_never_requests_download(self):
        with tempfile.TemporaryDirectory() as directory:
            local = self.model_directory(Path(directory) / "snapshot")
            with mock.patch("huggingface_hub.snapshot_download", return_value=str(local)) as download, mock.patch.object(worker, "emit") as emit:
                self.assertEqual(worker.resolve_model("owner/model"), str(local))
                download.assert_called_once_with(repo_id="owner/model", local_files_only=True)
                self.assertTrue(any("aucun téléchargement" in c.kwargs.get("text", "") for c in emit.call_args_list))

    def test_incomplete_cache_triggers_download_and_does_not_claim_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = root / "partial"
            partial.mkdir()
            (partial / "config.json").write_text("{}")
            local = self.model_directory(root / "complete")
            with mock.patch("huggingface_hub.snapshot_download", side_effect=[str(partial), str(local)]) as download, mock.patch.object(worker, "emit") as emit:
                self.assertEqual(worker.resolve_model("owner/model"), str(local))
                self.assertEqual(download.call_count, 2)
                self.assertNotIn("local_files_only", download.call_args.kwargs)
                self.assertTrue(any("Téléchargement du modèle" == c.kwargs.get("text") for c in emit.call_args_list))
                self.assertFalse(any("déjà présent" in c.kwargs.get("text", "") for c in emit.call_args_list))


if __name__ == "__main__":
    unittest.main()
