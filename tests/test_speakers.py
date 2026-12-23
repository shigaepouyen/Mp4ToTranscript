import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mp4_to_transcript import desktop_worker as worker, speakers

try:
    import numpy as np
except ImportError:
    np = None


def options(**changes):
    return {"model": "test-model", "language": "fr", "prompt": "", "format": "md", "mode": "clean",
            "timestamps": False, "output": "", "cloud": False, "api_key": "", **changes}


def spoken(text, start):
    words = [{"word": f" {word}", "start": start + i, "end": start + i + 0.9} for i, word in enumerate(text.split())]
    return {"text": text, "start": start, "end": words[-1]["end"], "words": words}


WHISPER = {"language": "fr", "segments": [
    spoken("Le planning est prêt pour demain matin.", 0), spoken("Merci beaucoup pour ce travail.", 10)]}
TURNS = [{"start": 0, "end": 8, "speaker": "Intervenant 1"}, {"start": 9, "end": 16, "speaker": "Intervenant 2"}]


@unittest.skipUnless(np, "numpy absent")
class GroupVoicesTests(unittest.TestCase):
    def voices(self, *sizes, noise=0.25):
        """Tours simulés : `sizes[i]` tours de la voix i, autour de directions éloignées."""
        random = np.random.default_rng(3)
        truth = [voice for voice, size in enumerate(sizes) for _ in range(size)]
        centers = np.eye(32)
        return truth, np.array([centers[voice] + random.normal(0, noise / 5.6, 32) for voice in truth])

    def same_groups(self, found, truth):
        self.assertEqual(len(set(zip(found, truth))), len(set(truth)))
        self.assertEqual(len(set(found)), len(set(truth)))

    def test_automatic_finds_the_voices(self):
        truth, vectors = self.voices(12, 8, 5)
        self.same_groups(speakers.group_voices([4.0] * 25, vectors, speakers.AUTOMATIC), truth)

    def test_known_count_is_not_wasted_on_a_scrap(self):
        # Une bribe très différente ne doit pas prendre la place d'une vraie personne.
        truth, vectors = self.voices(12, 8, 1)
        durations = [4.0] * 20 + [1.1]
        found = speakers.group_voices(durations, vectors, 2)
        self.same_groups(found[:20], truth[:20])
        self.assertEqual(len(set(found)), 2)

    def test_known_count_can_merge_or_split(self):
        _, vectors = self.voices(6, 6, 6)
        self.assertEqual(len(set(speakers.group_voices([4.0] * 18, vectors, 2))), 2)
        self.assertEqual(len(set(speakers.group_voices([4.0] * 18, vectors, 4))), 4)

    def test_a_voice_too_many_is_reported(self):
        truth, vectors = self.voices(12, 8)
        durations = [4.0] * 20
        for count in (3, 4):
            found = speakers.group_voices(durations, vectors, count)
            self.assertEqual(len(set(found)), count)
            groups = speakers.similar_voices(durations, vectors, found)
            # Réunir les voix signalées redonne les deux personnes de départ.
            merged = {voice: group[0] for group in groups for voice in group}
            self.same_groups([merged.get(voice, voice) for voice in found], truth)

    def test_different_people_are_not_reported(self):
        for sizes in ((12, 8), (6, 6, 6, 6)):
            truth, vectors = self.voices(*sizes)
            self.assertEqual(speakers.similar_voices([4.0] * sum(sizes), vectors, truth), [])

    def test_scraps_are_never_reported(self):
        _, vectors = self.voices(3)
        self.assertEqual(speakers.similar_voices([4.0, 0.5, 0.5], vectors, [0, 1, 1]), [])
        self.assertEqual(speakers.similar_voices([0.5] * 3, vectors, [0, 1, 1]), [])

    def test_few_or_short_turns(self):
        _, vectors = self.voices(1)
        self.assertEqual(speakers.group_voices([0.4], vectors, speakers.AUTOMATIC), [0])
        self.assertEqual(speakers.group_voices([0.4], vectors, 4), [0])

    def test_merge_order_matches_a_full_search(self):
        random = np.random.default_rng(0)
        vectors = random.normal(size=(40, 8))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        weights = random.uniform(1, 9, 40)
        clusters = {i: [i] for i in range(40)}
        for distance, labels in speakers._merge_history(vectors, weights)[1:]:
            def between(a, b):
                pair = np.outer(weights[clusters[a]], weights[clusters[b]])
                return ((1 - vectors[clusters[a]] @ vectors[clusters[b]].T) * pair).sum() / pair.sum()
            best, a, b = min((between(a, b), a, b) for a in clusters for b in clusters if a < b)
            self.assertAlmostEqual(distance, best)
            clusters[a] += clusters.pop(b)
            self.assertEqual({tuple(sorted(c)) for c in clusters.values()},
                             {tuple(np.flatnonzero(labels == k)) for k in np.unique(labels)})


class OverlapTests(unittest.TestCase):
    def test_longest_turn_wins(self):
        self.assertEqual(speakers.without_overlaps([(0, 10, 1), (4, 5, 2)]), [(0, 10, 1)])
        self.assertEqual(speakers.without_overlaps([(0, 10, 1), (7, 20, 2)]), [(0, 7, 1), (7, 20, 2)])

    def test_short_handover_is_shared(self):
        self.assertEqual(speakers.without_overlaps([(0, 10, 1), (9, 12, 2)]), [(0, 9.5, 1), (9.5, 12, 2)])
        self.assertEqual(speakers.without_overlaps([(0, 2, 1), (1, 12, 2)]), [(0, 1.5, 1), (1.5, 12, 2)])

    def test_silence_is_kept_between_turns(self):
        self.assertEqual(speakers.without_overlaps([(0, 2, 1), (3, 4, 1)]), [(0, 2, 1), (3, 4, 1)])


class SpeakerWorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "réunion.mp4"
        self.source.write_bytes(b"audio")
        self.cache = self.root / "cache"
        for target, name, value in ((worker, "resolve_model", "/local"), (worker.cli, "ensure_ffmpeg_available", None),
                                    (worker.cli, "load_whisper_module", None), (worker.cli, "probe_duration_seconds", 16.0)):
            patcher = mock.patch.object(target, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for target, name, value in ((worker.cli, "run_whisper", WHISPER), (speakers, "detect_voices", {"segments": TURNS, "similar": []})):
            patcher = mock.patch.object(target, name, return_value=value)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        silence = mock.patch.object(worker, "emit")
        self.emit = silence.start()
        self.addCleanup(silence.stop)

    def run_worker(self, **changes):
        return worker.process(self.source, options(**changes), self.cache)

    def test_off_by_default_and_requests_from_the_qt_app_are_unchanged(self):
        done = self.run_worker()
        self.assertEqual(list(done), ["outputs"])
        self.detect_voices.assert_not_called()
        self.assertFalse(self.run_whisper.call_args.kwargs["word_timestamps"])
        self.assertNotIn("Intervenant", Path(done["outputs"][0]).read_text())

    def test_speakers_are_written_and_described(self):
        done = self.run_worker(speakers=2)
        text = Path(done["outputs"][0]).read_text()
        self.assertIn("Intervenant 1: Le planning est prêt", text)
        self.assertIn("Intervenant 2: Merci beaucoup", text)
        self.assertTrue(self.run_whisper.call_args.kwargs["word_timestamps"])
        self.assertEqual([voice["label"] for voice in done["speakers"]], ["Intervenant 1", "Intervenant 2"])
        self.assertEqual(done["speakers"][1]["excerpt"], "Merci beaucoup pour ce travail.")
        json.dumps(done)

    def test_changing_the_count_does_not_transcribe_again(self):
        self.run_worker(speakers=2)
        self.run_worker(speakers=2)
        self.assertEqual(self.detect_voices.call_count, 1)
        self.run_worker(speakers=3)
        self.assertEqual(self.detect_voices.call_count, 2)
        # Un texte détaillé sert aussi sans séparation des voix.
        self.run_worker(speakers=0)
        self.assertEqual(self.run_whisper.call_count, 1)

    def test_no_voice_found_still_produces_the_text(self):
        self.detect_voices.return_value = {"segments": [], "similar": []}
        done = self.run_worker(speakers=-1)
        self.assertEqual(list(done), ["outputs"])
        self.assertIn("planning", Path(done["outputs"][0]).read_text())

    def test_invalid_count_is_refused_before_transcribing(self):
        with self.assertRaises(ValueError):
            self.run_worker(speakers=99)
        self.run_whisper.assert_not_called()

    def test_names_can_be_set_then_corrected_in_both_formats(self):
        done = self.run_worker(speakers=2, format="both", mode="meeting-plus")
        record = Path(done["record"])
        paths = worker.rename(record, done["outputs"], {"Intervenant 1": " Alice ", "Intervenant 2": ""})
        self.assertEqual(paths, done["outputs"])
        for path in paths:
            text = Path(path).read_text()
            self.assertIn("Alice: Le planning", text)
            self.assertIn("Intervenant 2: Merci", text)
            self.assertNotIn("Intervenant 1", text)
        # Corriger un nom, puis revenir au numéro : toujours dans le même fichier.
        worker.rename(record, paths, {"Intervenant 1": "Bob", "Intervenant 2": "Alice"})
        self.assertIn("Bob: Le planning", Path(paths[0]).read_text())
        self.assertIn("Alice: Merci", Path(paths[0]).read_text())
        worker.rename(record, paths, {})
        self.assertIn("Intervenant 1: Le planning", Path(paths[0]).read_text())
        self.assertEqual(len(list(Path(paths[0]).parent.iterdir())), 2)

    def test_similar_voices_are_passed_on_and_cached(self):
        pair = ["Intervenant 1", "Intervenant 2"]
        # L'intervenant 3 n'a aucun mot dans le texte : il n'est pas mentionné.
        self.detect_voices.return_value = {"segments": TURNS, "similar": [[*pair, "Intervenant 3"], ["Intervenant 2", "Intervenant 3"]]}
        for _ in range(2):
            self.assertEqual(self.run_worker(speakers=3)["similar"], [pair])
        self.assertEqual(self.detect_voices.call_count, 1)

    def test_same_name_joins_the_lines_in_every_output(self):
        # Une phrase coupée entre les voix 1 et 3, puis une réponse de la voix 2.
        self.run_whisper.return_value = {"language": "fr", "segments": [
            spoken("On va donc reprendre le planning ensemble lundi matin.", 0), spoken("Merci beaucoup pour ce travail.", 10)]}
        self.detect_voices.return_value = {"segments": [
            {"start": 0, "end": 5, "speaker": "Intervenant 1"}, {"start": 5, "end": 9, "speaker": "Intervenant 3"},
            {"start": 9, "end": 16, "speaker": "Intervenant 2"}], "similar": []}
        for mode in ("raw", "clean", "meeting", "meeting-plus"):
            for timestamps in (False, True):
                with self.subTest(mode=mode, timestamps=timestamps):
                    done = self.run_worker(speakers=3, format="both", mode=mode, timestamps=timestamps)
                    original = [Path(path).read_text() for path in done["outputs"]]
                    self.assertTrue(all("Intervenant 3: " in text for text in original))
                    record = Path(done["record"])
                    names = {"Intervenant 1": "Alice", "Intervenant 2": "Bob", "Intervenant 3": "alice"}
                    self.assertEqual(worker.rename(record, done["outputs"], names), done["outputs"])
                    for path in done["outputs"]:
                        text = Path(path).read_text()
                        self.assertIn("Alice: On va donc reprendre le planning ensemble lundi matin.", text)
                        self.assertEqual(text.count("Alice: "), 1)
                        self.assertNotIn("alice", text)
                        self.assertNotIn("Intervenant ", text)
                        if "Intervenants detectes" in text:
                            self.assertIn("Intervenants detectes: Alice, Bob\n", text)
                        self.assertLessEqual(text.count("- Alice\n"), 1)
                    # Des noms différents : les deux voix redeviennent distinctes, dans le même fichier.
                    worker.rename(record, done["outputs"], {})
                    self.assertEqual([Path(path).read_text() for path in done["outputs"]], original)

    def test_a_voice_can_be_named_after_the_number_of_another(self):
        self.detect_voices.return_value = {"segments": [
            {"start": 0, "end": 4, "speaker": "Intervenant 1"}, {"start": 4, "end": 16, "speaker": "Intervenant 2"}], "similar": []}
        done = self.run_worker(speakers=2)
        worker.rename(Path(done["record"]), done["outputs"], {"Intervenant 2": "Intervenant 1"})
        text = Path(done["outputs"][0]).read_text()
        self.assertIn("Intervenant 1: Le planning est prêt pour demain matin. Merci beaucoup", text)
        self.assertNotIn("Intervenant 2", text)

    def test_records_of_the_previous_version_can_still_be_named(self):
        done = self.run_worker(speakers=2)
        record = Path(done["record"])
        saved = json.loads(record.read_text())
        record.write_text(json.dumps({"texts": saved["texts"], "names": {}}))
        self.assertEqual(worker.rename(record, done["outputs"], {"Intervenant 1": "Al", "Intervenant 2": "Al"}), done["outputs"])
        self.assertIn("Al: Merci", Path(done["outputs"][0]).read_text())

    def test_a_file_edited_by_hand_is_never_overwritten(self):
        done = self.run_worker(speakers=2)
        edited = Path(done["outputs"][0])
        edited.write_text("mes corrections")
        [named] = worker.rename(Path(done["record"]), [str(edited)], {"Intervenant 1": "Alice"})
        self.assertEqual(edited.read_text(), "mes corrections")
        self.assertNotEqual(named, str(edited))
        self.assertIn("Alice: Le planning", Path(named).read_text())

    def test_rename_after_the_cache_was_emptied_explains_what_to_do(self):
        with self.assertRaisesRegex(RuntimeError, "Relancez-la"):
            worker.rename(self.cache / "absent.json", [], {})

    def test_names_do_not_mix_up_numbers(self):
        text = "Intervenant 1, Intervenant 12 et l’intervenant 2"
        self.assertEqual(worker.apply_names(text, {"Intervenant 1": r"A\1", "Intervenant 2": "Zoé"}),
                         r"A\1, Intervenant 12 et Zoé")

    def test_rename_request_goes_through_the_worker_protocol(self):
        done = self.run_worker(speakers=2)
        request = {"action": "rename", "record": done["record"], "outputs": done["outputs"],
                   "names": {"Intervenant 2": "Bob"}}
        with mock.patch.object(sys, "stdin") as stdin:
            stdin.readline.return_value = json.dumps(request)
            self.assertEqual(worker.main(), 0)
        self.emit.assert_called_with("done", outputs=done["outputs"])
        self.assertIn("Bob: Merci", Path(done["outputs"][0]).read_text())


class ModelDownloadTests(unittest.TestCase):
    def test_unexpected_content_is_refused(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(speakers, "MODELS", {"m.onnx": ("https://example.com/m", None, "0" * 64)}), \
                mock.patch.object(speakers, "_download", return_value=b"autre chose"):
            with self.assertRaises(RuntimeError):
                speakers.ensure_models(Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
