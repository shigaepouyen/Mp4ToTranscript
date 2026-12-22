from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mp4_to_transcript import cli
from mp4_to_transcript.cli import (
    assign_speakers_to_segments,
    build_diarization_options,
    build_batch_output_file,
    build_temperature_schedule,
    build_transcribe_options,
    clean_macos_malloc_environment,
    cleanup_transcript_text,
    collect_input_files,
    diarization_annotation_to_spans,
    count_pending_transcriptions,
    extract_structured_action_items,
    format_timestamp,
    parse_args,
    render_transcript_text,
    resolve_output_targets,
)


class CollectInputFilesTests(unittest.TestCase):
    def test_collect_input_files_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "meeting.m4a"
            source.write_text("placeholder", encoding="utf-8")

            files = collect_input_files(source)

            self.assertEqual(files, [source])

    def test_collect_input_files_recursive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "nested").mkdir()
            top_level = root / "a.mp3"
            nested = root / "nested" / "b.wav"
            ignored = root / "notes.txt"
            top_level.write_text("placeholder", encoding="utf-8")
            nested.write_text("placeholder", encoding="utf-8")
            ignored.write_text("placeholder", encoding="utf-8")

            files = collect_input_files(root, recursive=True)

            self.assertEqual(files, [top_level, nested])


class OutputResolutionTests(unittest.TestCase):
    def test_resolve_output_targets_for_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "meeting.m4a"
            source.write_text("placeholder", encoding="utf-8")

            target_output, transcript_dir = resolve_output_targets(source, None, "bundle.txt")

            self.assertEqual(target_output, Path(tmp_dir) / "transcripts" / "meeting.txt")
            self.assertEqual(transcript_dir, Path(tmp_dir) / "transcripts")

    def test_resolve_output_targets_for_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_dir = Path(tmp_dir) / "audios"
            source_dir.mkdir()

            target_output, transcript_dir = resolve_output_targets(source_dir, None, "mon_lot.txt")

            self.assertEqual(target_output, source_dir / "transcripts" / "mon_lot.txt")
            self.assertEqual(transcript_dir, source_dir / "transcripts" / "files")

    def test_build_batch_output_file_preserves_relative_path(self) -> None:
        input_root = Path("/tmp/input")
        transcript_dir = Path("/tmp/output/files")
        file_path = input_root / "clients" / "meeting.mp4"

        output_file = build_batch_output_file(input_root, transcript_dir, file_path)

        self.assertEqual(output_file, transcript_dir / "clients" / "meeting.txt")

    def test_count_pending_transcriptions_uses_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source_dir = root / "audios"
            source_dir.mkdir()
            media_file = source_dir / "meeting.mp3"
            media_file.write_text("placeholder", encoding="utf-8")
            combined_output, transcript_dir = resolve_output_targets(source_dir, None, "bundle.txt")
            transcript_file = build_batch_output_file(source_dir, transcript_dir, media_file)
            transcript_file.parent.mkdir(parents=True, exist_ok=True)
            transcript_file.write_text("already done", encoding="utf-8")

            pending = count_pending_transcriptions(
                input_path=source_dir,
                files=[media_file],
                transcript_dir=transcript_dir,
                target_output=combined_output,
                overwrite=False,
                skip_existing=True,
            )

            self.assertEqual(pending, 0)


class TranscriptRenderingTests(unittest.TestCase):
    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(3661.7), "01:01:01")

    def test_render_transcript_with_timestamps(self) -> None:
        result = {
            "text": "Texte global",
            "segments": [
                {"start": 0.0, "end": 4.4, "text": " Bonjour  a tous "},
                {"start": 4.4, "end": 8.2, "text": " on commence "},
            ],
        }

        rendered = render_transcript_text(result, include_timestamps=True)

        self.assertEqual(
            rendered,
            "[00:00:00 -> 00:00:04] Bonjour a tous\n[00:00:04 -> 00:00:08] on commence",
        )

    def test_cleanup_transcript_text_removes_simple_disfluencies(self) -> None:
        self.assertEqual(cleanup_transcript_text("euh bonjour , on avance"), "Bonjour, on avance")

    def test_render_transcript_markdown_meeting_mode(self) -> None:
        result = {
            "language": "fr",
            "segments": [
                {"start": 0.0, "end": 6.0, "speaker": "SPEAKER_00", "text": "bonjour a tous"},
                {"start": 6.0, "end": 14.0, "speaker": "SPEAKER_01", "text": "on valide le budget et je prends l'action"},
            ],
        }

        rendered = render_transcript_text(
            result,
            include_timestamps=False,
            cleanup_mode="meeting",
            output_format="md",
            speaker_separation=True,
            source_name="reunion.m4a",
            duration_seconds=14.0,
        )

        self.assertIn("# CR de reunion - reunion.m4a", rendered)
        self.assertIn("- Intervenants detectes: Intervenant 1, Intervenant 2", rendered)
        self.assertIn("## Points reperes automatiquement", rendered)
        self.assertIn("## Deroule", rendered)

    def test_render_transcript_with_speaker_separation(self) -> None:
        result = {
            "segments": [
                {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00", "text": "bonjour"},
                {"start": 4.0, "end": 8.0, "speaker": "SPEAKER_00", "text": "on commence"},
                {"start": 8.0, "end": 12.0, "speaker": "SPEAKER_01", "text": "tres bien"},
            ],
        }

        rendered = render_transcript_text(
            result,
            include_timestamps=True,
            speaker_separation=True,
        )

        self.assertEqual(
            rendered,
            "[00:00:00 -> 00:00:08] Intervenant 1: bonjour on commence\n"
            "[00:00:08 -> 00:00:12] Intervenant 2: tres bien",
        )

    def test_assign_speakers_to_segments_uses_strongest_overlap(self) -> None:
        segments = [
            {"start": 0.0, "end": 3.0, "text": "bonjour"},
            {"start": 3.0, "end": 7.0, "text": "on avance"},
        ]
        speaker_spans = [
            {"start": 0.0, "end": 2.0, "speaker": "Intervenant 1"},
            {"start": 2.0, "end": 6.5, "speaker": "Intervenant 2"},
        ]

        assigned = assign_speakers_to_segments(segments, speaker_spans)

        self.assertEqual(assigned[0]["speaker"], "Intervenant 1")
        self.assertEqual(assigned[1]["speaker"], "Intervenant 2")

    def test_assign_speakers_splits_segment_on_word_level_speaker_change(self) -> None:
        segments = [
            {
                "id": 0,
                "start": 0.0,
                "end": 4.0,
                "text": " On valide le budget ? Oui, d'accord.",
                "tokens": [1, 2, 3],
                "words": [
                    {"word": " On", "start": 0.0, "end": 0.3},
                    {"word": " valide", "start": 0.3, "end": 0.8},
                    {"word": " le", "start": 0.8, "end": 1.0},
                    {"word": " budget", "start": 1.0, "end": 1.6},
                    {"word": " ?", "start": 1.6, "end": 1.7},
                    {"word": " Oui,", "start": 2.5, "end": 2.9},
                    {"word": " d'accord.", "start": 2.9, "end": 3.5},
                ],
            }
        ]
        speaker_spans = [
            {"start": 0.0, "end": 2.0, "speaker": "Intervenant 1"},
            {"start": 2.4, "end": 4.0, "speaker": "Intervenant 2"},
        ]

        assigned = assign_speakers_to_segments(segments, speaker_spans)

        self.assertEqual(len(assigned), 2)
        self.assertEqual(assigned[0]["speaker"], "Intervenant 1")
        self.assertEqual(assigned[0]["text"], "On valide le budget ?")
        self.assertEqual((assigned[0]["start"], assigned[0]["end"]), (0.0, 1.7))
        self.assertEqual(assigned[1]["speaker"], "Intervenant 2")
        self.assertEqual(assigned[1]["text"], "Oui, d'accord.")
        self.assertEqual((assigned[1]["start"], assigned[1]["end"]), (2.5, 3.5))
        self.assertNotIn("tokens", assigned[0])
        self.assertNotIn("id", assigned[1])

    def test_assign_speakers_word_in_gap_inherits_neighbour_speaker(self) -> None:
        segments = [
            {
                "start": 0.0,
                "end": 3.0,
                "text": " bonjour à tous",
                "words": [
                    {"word": " bonjour", "start": 0.0, "end": 0.8},
                    {"word": " à", "start": 1.05, "end": 1.15},
                    {"word": " tous", "start": 1.2, "end": 1.8},
                ],
            }
        ]
        speaker_spans = [
            {"start": 0.0, "end": 1.0, "speaker": "Intervenant 1"},
            {"start": 1.2, "end": 3.0, "speaker": "Intervenant 1"},
        ]

        assigned = assign_speakers_to_segments(segments, speaker_spans)

        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0]["speaker"], "Intervenant 1")
        self.assertEqual(assigned[0]["text"], " bonjour à tous")

    def test_diarized_labels_keep_their_number_through_rendering(self) -> None:
        class FakeTurn:
            def __init__(self, start: float, end: float) -> None:
                self.start, self.end = start, end

        class FakeAnnotation:
            def itertracks(self, yield_label: bool = False):
                yield FakeTurn(0.0, 2.0), None, "SPEAKER_00"
                yield FakeTurn(2.0, 4.0), None, "SPEAKER_01"

        result = {
            "segments": assign_speakers_to_segments(
                [
                    {"start": 0.0, "end": 2.0, "text": "bonjour"},
                    {"start": 2.0, "end": 4.0, "text": "salut"},
                ],
                diarization_annotation_to_spans(FakeAnnotation()),
            )
        }

        rendered = render_transcript_text(result, include_timestamps=False, speaker_separation=True)

        self.assertEqual(rendered, "Intervenant 1: bonjour\nIntervenant 2: salut")

    def test_assign_speakers_falls_back_to_segment_overlap_without_words(self) -> None:
        segments = [{"start": 0.0, "end": 4.0, "text": "bonjour", "words": []}]
        speaker_spans = [
            {"start": 0.0, "end": 1.0, "speaker": "Intervenant 1"},
            {"start": 1.0, "end": 4.0, "speaker": "Intervenant 2"},
        ]

        assigned = assign_speakers_to_segments(segments, speaker_spans)

        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0]["speaker"], "Intervenant 2")

    def test_word_level_split_renders_one_line_per_speaker(self) -> None:
        result = {
            "language": "fr",
            "segments": assign_speakers_to_segments(
                [
                    {
                        "start": 0.0,
                        "end": 3.0,
                        "text": " On commence ? Oui.",
                        "words": [
                            {"word": " On", "start": 0.0, "end": 0.4},
                            {"word": " commence", "start": 0.4, "end": 1.0},
                            {"word": " ?", "start": 1.0, "end": 1.1},
                            {"word": " Oui.", "start": 2.0, "end": 2.4},
                        ],
                    },
                    {"start": 3.0, "end": 5.0, "text": " Très bien, allons-y."},
                ],
                [
                    {"start": 0.0, "end": 1.5, "speaker": "Intervenant 1"},
                    {"start": 1.5, "end": 5.0, "speaker": "Intervenant 2"},
                ],
            ),
        }

        rendered = render_transcript_text(
            result,
            include_timestamps=False,
            speaker_separation=True,
        )

        self.assertEqual(
            rendered,
            "Intervenant 1: On commence ?\n"
            "Intervenant 2: Oui. Très bien, allons-y.",
        )

    def test_extract_structured_action_items_infers_owner_and_due_date(self) -> None:
        segments = [
            {
                "start": 0.0,
                "end": 6.0,
                "speaker": "Intervenant 2",
                "text": "je prends le suivi du budget d'ici vendredi",
            }
        ]

        items = extract_structured_action_items(segments)

        self.assertEqual(
            items,
            [
                {
                    "owner": "Intervenant 2",
                    "task": "Je prends le suivi du budget d'ici vendredi",
                    "due_date": "D'ici vendredi",
                    "status": "a clarifier",
                }
            ],
        )

    def test_extract_structured_action_items_detects_richer_due_date_and_status(self) -> None:
        segments = [
            {
                "start": 0.0,
                "end": 7.0,
                "speaker": "Intervenant 1",
                "text": "on doit lancer la communication avant le prochain CA, a lancer",
            }
        ]

        items = extract_structured_action_items(segments)

        self.assertEqual(
            items,
            [
                {
                    "owner": "Collectif",
                    "task": "On doit lancer la communication avant le prochain CA, a lancer",
                    "due_date": "Avant le prochain CA",
                    "status": "a faire",
                }
            ],
        )

    def test_extract_structured_action_items_prefers_named_owner_over_speaker(self) -> None:
        segments = [
            {
                "start": 0.0,
                "end": 7.0,
                "speaker": "Intervenant 1",
                "text": "Paul prend le suivi budget pour le 15 avril",
            }
        ]

        items = extract_structured_action_items(segments)

        self.assertEqual(
            items,
            [
                {
                    "owner": "Paul",
                    "task": "Paul prend le suivi budget pour le 15 avril",
                    "due_date": "15 avril",
                    "status": "a clarifier",
                }
            ],
        )

    def test_render_transcript_markdown_meeting_plus_mode(self) -> None:
        result = {
            "language": "fr",
            "segments": [
                {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00", "text": "bonjour on fait le point sur le budget"},
                {"start": 5.0, "end": 11.0, "speaker": "SPEAKER_01", "text": "Marie envoie le compte-rendu"},
                {"start": 11.0, "end": 16.0, "speaker": "SPEAKER_00", "text": "reste a voir la date de lancement ?"},
            ],
        }

        rendered = render_transcript_text(
            result,
            include_timestamps=False,
            cleanup_mode="meeting-plus",
            output_format="md",
            speaker_separation=True,
            source_name="reunion.m4a",
            duration_seconds=16.0,
        )

        self.assertIn("# CR enrichi - reunion.m4a", rendered)
        self.assertIn("## Participants", rendered)
        self.assertIn("## Resume", rendered)
        self.assertIn("## Sujets abordes", rendered)
        self.assertIn("## Actions structurees", rendered)
        self.assertIn("Responsable: Marie", rendered)
        self.assertIn("Statut:", rendered)
        self.assertIn("## Verbatim annexe", rendered)
        self.assertIn("- Generation CR: `heuristique locale`", rendered)


class WhisperOptionsTests(unittest.TestCase):
    def test_clean_macos_malloc_environment_removes_noisy_native_flags(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"MallocStackLogging": "0", "MallocStackLoggingNoCompact": "0", "OTHER": "kept"},
            clear=True,
        ):
            cleaned = clean_macos_malloc_environment()

            self.assertNotIn("MallocStackLogging", cleaned)
            self.assertNotIn("MallocStackLoggingNoCompact", cleaned)
            self.assertEqual(cleaned["OTHER"], "kept")

    def test_temperature_schedule_matches_whisper_fallback_defaults(self) -> None:
        self.assertEqual(
            build_temperature_schedule(0.0, 0.2),
            (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        )

    def test_transcribe_options_avoid_previous_text_repetition_loops_by_default(self) -> None:
        options = build_transcribe_options(language="fr", prompt="Contexte", temperature=0.0, device="cpu")

        self.assertFalse(options["condition_on_previous_text"])
        self.assertEqual(options["temperature"], (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        # MLX manages precision itself; the former CPU/CUDA option is omitted.
        self.assertNotIn("fp16", options)

    def test_hallucination_silence_threshold_enables_word_timestamps(self) -> None:
        options = build_transcribe_options(
            language="fr",
            prompt=None,
            temperature=0.0,
            device="cpu",
            hallucination_silence_threshold=2.0,
        )

        self.assertTrue(options["word_timestamps"])
        self.assertEqual(options["hallucination_silence_threshold"], 2.0)


class OutputFormatTests(unittest.TestCase):
    def test_resolve_output_targets_for_single_file_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "meeting.m4a"
            source.write_text("placeholder", encoding="utf-8")

            target_output, transcript_dir = resolve_output_targets(source, None, "bundle", output_format="md")

            self.assertEqual(target_output, Path(tmp_dir) / "transcripts" / "meeting.md")
            self.assertEqual(transcript_dir, Path(tmp_dir) / "transcripts")

    def test_build_batch_output_file_uses_markdown_extension(self) -> None:
        input_root = Path("/tmp/input")
        transcript_dir = Path("/tmp/output/files")
        file_path = input_root / "clients" / "meeting.mp4"

        output_file = build_batch_output_file(input_root, transcript_dir, file_path, output_format="md")

        self.assertEqual(output_file, transcript_dir / "clients" / "meeting.md")


class DotRunTests(unittest.TestCase):
    def texts(self, *texts: str) -> list[str]:
        return [segment["text"] for segment in cli.extract_segments({"segments": [{"text": text} for text in texts]})]

    def test_silences_written_as_dots_are_removed(self) -> None:
        self.assertEqual(self.texts("...", " … ", "Bon. . . . . . . .", "........ on range"), ["Bon...", "... on range"])

    def test_normal_punctuation_is_kept(self) -> None:
        self.assertEqual(self.texts("Je pense... enfin.", "はい。", "Version 1.2.3"), ["Je pense... enfin.", "はい。", "Version 1.2.3"])


class SpeakerSmoothingTests(unittest.TestCase):
    A, B = "Intervenant 1", "Intervenant 2"

    def assign(self, words: list[tuple[str, float, float]], spans: list[tuple[float, float, str]]):
        segment = {
            "start": words[0][1],
            "end": words[-1][2],
            "text": "".join(word for word, _, _ in words),
            "words": [{"word": word, "start": start, "end": end} for word, start, end in words],
        }
        assigned = assign_speakers_to_segments(
            [segment], [{"start": start, "end": end, "speaker": speaker} for start, end, speaker in spans]
        )
        return [(piece.get("speaker"), piece["text"].strip()) for piece in assigned]

    def test_word_torn_from_sentence_returns_to_speaker(self) -> None:
        pieces = self.assign(
            [(" un", 0.0, 0.2), (" thé", 0.2, 0.6), (" et", 0.6, 0.8), (" gâteau", 0.8, 1.2), (" et", 1.2, 1.4), (" pas", 1.4, 1.8)],
            [(0.0, 0.8, self.B), (0.8, 1.2, self.A), (1.2, 2.0, self.B)],
        )
        self.assertEqual(pieces, [(self.B, "un thé et gâteau et pas")])

    def test_isolated_word_is_absorbed_across_whisper_segments(self) -> None:
        def segment(word: str, start: float, end: float) -> dict:
            return {"start": start, "end": end, "text": word, "words": [{"word": word, "start": start, "end": end}]}

        assigned = assign_speakers_to_segments(
            [segment(" specs", 0.0, 0.5), segment(" parce", 0.5, 0.8), segment(" que", 0.8, 1.0)],
            [
                {"start": 0.0, "end": 0.5, "speaker": self.B},
                {"start": 0.5, "end": 0.8, "speaker": self.A},
                {"start": 0.8, "end": 1.0, "speaker": self.B},
            ],
        )
        self.assertEqual([piece["speaker"] for piece in assigned], [self.B] * 3)

    def test_real_short_replies_are_kept(self) -> None:
        for reply in (" Oui.", " d'accord,"):
            with self.subTest(reply=reply):
                pieces = self.assign(
                    [(" bon", 0.0, 0.4), (reply, 0.4, 0.7), (" donc", 0.7, 1.0)],
                    [(0.0, 0.4, self.A), (0.4, 0.7, self.B), (0.7, 1.0, self.A)],
                )
                self.assertEqual([speaker for speaker, _ in pieces], [self.A, self.B, self.A])

    def test_word_after_pause_is_kept(self) -> None:
        pieces = self.assign(
            [(" bon", 0.0, 0.4), (" mardi", 1.2, 1.6), (" donc", 2.4, 2.8)],
            [(0.0, 0.4, self.A), (1.2, 1.6, self.B), (2.4, 2.8, self.A)],
        )
        self.assertEqual(len(pieces), 3)

    def test_first_word_stretched_over_a_silence_goes_to_the_new_speaker(self) -> None:
        # Whisper fait commencer « je » dès la fin de « mardi ».
        pieces = self.assign(
            [(" on", 0.0, 0.3), (" range", 0.3, 0.7), (" mardi", 0.7, 1.0), (" je", 1.0, 1.9), (" préfère", 1.9, 2.3), (" jeudi", 2.3, 2.8)],
            [(0.0, 1.5, self.A), (1.75, 3.0, self.B)],
        )
        self.assertEqual(pieces, [(self.A, "on range mardi"), (self.B, "je préfère jeudi")])

    def timed(self, text: str, change_after: int) -> tuple[list, list]:
        """Mots réguliers de 0,3 s, avec un changement de voix après N mots."""
        words = [(f" {word}", index * 0.3, index * 0.3 + 0.3) for index, word in enumerate(text.split())]
        middle = change_after * 0.3
        return words, [(0.0, middle, self.A), (middle, len(words) * 0.3, self.B)]

    def test_late_change_moves_back_to_sentence_start(self) -> None:
        pieces = self.assign(*self.timed("On range les livres. C'est ce que je voulais dire.", 7))
        self.assertEqual(pieces, [(self.A, "On range les livres."), (self.B, "C'est ce que je voulais dire.")])

    def test_early_change_moves_forward_to_sentence_end(self) -> None:
        pieces = self.assign(*self.timed("Il faut ranger tous les livres demain matin. Je suis partant.", 6))
        self.assertEqual(
            pieces, [(self.A, "Il faut ranger tous les livres demain matin."), (self.B, "Je suis partant.")]
        )

    def test_short_answer_is_not_swallowed(self) -> None:
        pieces = self.assign(*self.timed("Tu as autre chose ? Non, vraiment, c'est tout.", 6))
        self.assertEqual(pieces[1], (self.B, "vraiment, c'est tout."))

    def test_change_far_from_any_sentence_limit_is_kept(self) -> None:
        pieces = self.assign(*self.timed("on range tous les livres ce soir et moi je lave le sol", 7))
        self.assertEqual([len(text.split()) for _, text in pieces], [7, 6])

    def test_reply_before_a_change_is_not_moved(self) -> None:
        pieces = self.assign(*self.timed("On range les livres. Oui, il faut le faire.", 5))
        self.assertEqual(pieces[0], (self.A, "On range les livres. Oui,"))

    def test_interruption_with_new_sentence_is_kept(self) -> None:
        pieces = self.assign(*self.timed("Il faut ranger tous les Quelle idée. On verra bien.", 5))
        self.assertEqual(pieces[0], (self.A, "Il faut ranger tous les"))

    def test_lone_connector_returns_even_after_a_pause(self) -> None:
        pieces = self.assign(
            [(" livres", 0.0, 0.4), (" et", 1.5, 3.9), (" puis", 4.0, 4.3)],
            [(0.0, 0.4, self.A), (1.5, 3.9, self.B), (4.0, 4.3, self.A)],
        )
        self.assertEqual(pieces, [(self.A, "livres et puis")])

    def test_isolated_word_does_not_attract_end_of_sentence(self) -> None:
        words, _ = self.timed("on range tous ces livres, en fait. On verra.", 0)
        pieces = self.assign(words, [(0.0, 0.9, self.A), (0.9, 1.2, self.B), (1.2, 3.0, self.A)])
        self.assertEqual(pieces, [(self.A, "on range tous ces livres, en fait. On verra.")])

    def test_apostrophe_never_splits_a_word(self) -> None:
        pieces = self.assign(
            [(" idées", 0.0, 0.5), (" c", 0.5, 0.6), ("'est", 0.6, 1.0), (" déjà", 1.0, 1.4)],
            [(0.0, 0.6, self.B), (0.6, 1.4, self.A)],
        )
        self.assertEqual(pieces, [(self.B, "idées"), (self.A, "c'est déjà")])

    def test_languages_without_spaces_can_still_be_split(self) -> None:
        pieces = self.assign([("はい", 0.0, 0.5), ("元気", 0.5, 1.0)], [(0.0, 0.5, self.A), (0.5, 1.0, self.B)])
        self.assertEqual(pieces, [(self.A, "はい"), (self.B, "元気")])

    def test_segment_just_outside_a_turn_takes_nearest_speaker(self) -> None:
        self.assertEqual(self.assign([(" Oui.", 0.0, 0.4)], [(0.8, 3.0, self.B)]), [(self.B, "Oui.")])
        self.assertEqual(self.assign([(" Oui.", 0.0, 0.4)], [(5.0, 8.0, self.B)]), [(None, "Oui.")])


class DiarizationPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        cli.PYANNOTE_PIPELINE_CACHE.clear()
        self.addCleanup(cli.PYANNOTE_PIPELINE_CACHE.clear)

    def run_main_with_diarization(self, env: dict[str, str], fetch: mock.Mock) -> tuple[int, mock.Mock]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "reunion.m4a"
            source.write_bytes(b"audio")
            with (
                mock.patch.dict("os.environ", env, clear=True),
                mock.patch.object(cli, "ensure_ffmpeg_available"),
                mock.patch.object(cli, "load_whisper_module"),
                mock.patch.object(cli, "estimate_total_duration_seconds", return_value=None),
                mock.patch.object(cli, "load_whisper_model") as load_model,
                mock.patch.object(cli, "fetch_pyannote_pipeline", fetch),
                mock.patch.object(cli, "console"),
            ):
                code = cli.main(["--input", str(source), "--speakers", "2"])
        return code, load_model

    def test_gated_model_fails_before_whisper_runs(self) -> None:
        fetch = mock.Mock(side_effect=RuntimeError("403 Client Error"))

        code, load_model = self.run_main_with_diarization({"HF_TOKEN": "hf_test"}, fetch)

        self.assertEqual(code, 1)
        fetch.assert_called_once_with(cli.DEFAULT_DIARIZATION_MODEL, "hf_test")
        load_model.assert_not_called()

    def test_missing_token_fails_before_whisper_runs(self) -> None:
        fetch = mock.Mock()

        code, load_model = self.run_main_with_diarization({}, fetch)

        self.assertEqual(code, 1)
        fetch.assert_not_called()
        load_model.assert_not_called()

    def test_diarization_receives_torch_device_not_mlx(self) -> None:
        for option, expected in (("mps", "mps"), ("cpu", "cpu")):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as tmp_dir:
                source = Path(tmp_dir) / "reunion.m4a"
                source.write_bytes(b"audio")
                result = {"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour"}]}
                with (
                    mock.patch.dict(
                        "os.environ", {"HF_TOKEN": "hf_test", "MP4_TRANSCRIPT_CACHE_DIR": tmp_dir}, clear=True
                    ),
                    mock.patch.object(cli, "ensure_ffmpeg_available"),
                    mock.patch.object(cli, "load_whisper_module"),
                    mock.patch.object(cli, "estimate_total_duration_seconds", return_value=None),
                    mock.patch.object(cli, "fetch_pyannote_pipeline"),
                    mock.patch.object(cli, "run_whisper", return_value=result),
                    mock.patch.object(cli, "load_pyannote_pipeline") as load_pipeline,
                    mock.patch.object(cli, "load_audio_for_diarization") as load_audio,
                    mock.patch.object(cli, "diarization_annotation_to_spans", return_value=[]),
                    mock.patch.object(cli, "console"),
                ):
                    code = cli.main(["--input", str(source), "--speakers", "2", "--device", option])

                self.assertEqual(code, 0)
                self.assertEqual(load_pipeline.call_args.args[2], expected)
                # pyannote reçoit l'audio décodé, jamais le chemin du fichier.
                self.assertIs(load_pipeline.return_value.call_args.args[0], load_audio.return_value)

    def test_no_silent_cpu_fallback(self) -> None:
        with (
            mock.patch.object(cli, "fetch_pyannote_pipeline"),
            mock.patch.object(cli, "detect_device", return_value="cpu"),
        ):
            with self.assertRaisesRegex(RuntimeError, "--device cpu"):
                cli.preflight_diarization("m", "hf_test", "auto")
            cli.preflight_diarization("m", "hf_test", "cpu")

        torch = mock.Mock()
        pipeline = mock.Mock()
        pipeline.to.side_effect = RuntimeError("boom")
        with (
            mock.patch.dict("sys.modules", {"torch": torch}),
            mock.patch.object(cli, "fetch_pyannote_pipeline", return_value=pipeline),
            self.assertRaisesRegex(RuntimeError, "--device cpu"),
        ):
            cli.load_pyannote_pipeline("m", "hf_test", "mps")

    def test_failed_diarization_does_not_lose_transcription(self) -> None:
        result = {"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour"}]}
        diarized = {"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour", "speaker": "Intervenant 1"}]}
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "reunion.m4a"
            source.write_bytes(b"audio")
            command = ["--input", str(source), "--speakers", "1", "--device", "cpu"]
            with (
                mock.patch.dict(
                    "os.environ", {"HF_TOKEN": "hf_test", "MP4_TRANSCRIPT_CACHE_DIR": tmp_dir + "/cache"}, clear=True
                ),
                mock.patch.object(cli, "ensure_ffmpeg_available"),
                mock.patch.object(cli, "load_whisper_module"),
                mock.patch.object(cli, "estimate_total_duration_seconds", return_value=None),
                mock.patch.object(cli, "fetch_pyannote_pipeline"),
                mock.patch.object(cli, "free_whisper_memory") as free_memory,
                mock.patch.object(cli, "run_whisper", return_value=result) as whisper,
                mock.patch.object(
                    cli, "apply_speaker_diarization", side_effect=[KeyboardInterrupt(), diarized, diarized]
                ) as diarization,
                mock.patch.object(cli, "console"),
            ):
                self.assertEqual(cli.main(command), 130)
                free_memory.assert_called_once()
                self.assertEqual(cli.main(command), 0)
                whisper.assert_called_once()
                self.assertEqual(diarization.call_args.kwargs["result"], result)

                self.assertEqual(cli.main([*command, "--langue", "en", "--overwrite"]), 0)
                self.assertEqual(whisper.call_count, 2)

    def test_names_reach_the_written_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source, output = Path(tmp_dir) / "reunion.m4a", Path(tmp_dir) / "sortie.txt"
            source.write_bytes(b"audio")
            with (
                mock.patch.dict("os.environ", {"HF_TOKEN": "hf_test", "MP4_TRANSCRIPT_CACHE_DIR": tmp_dir}, clear=True),
                mock.patch.object(cli, "ensure_ffmpeg_available"),
                mock.patch.object(cli, "load_whisper_module"),
                mock.patch.object(cli, "estimate_total_duration_seconds", return_value=None),
                mock.patch.object(cli, "probe_duration_seconds", return_value=None),
                mock.patch.object(cli, "preflight_diarization"),
                mock.patch.object(cli, "load_pyannote_pipeline"),
                mock.patch.object(cli, "load_audio_for_diarization"),
                mock.patch.object(
                    cli,
                    "diarization_annotation_to_spans",
                    return_value=[{"start": 0.0, "end": 1.0, "speaker": "Intervenant 1"}],
                ),
                mock.patch.object(
                    cli, "run_whisper", return_value={"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour"}]}
                ),
                mock.patch.object(cli, "console"),
            ):
                code = cli.main(["--input", str(source), "--output", str(output), "--speaker-names", "Alice"])
            self.assertEqual(code, 0)
            self.assertEqual(output.read_text(encoding="utf-8").strip(), "Alice: bonjour")

    def test_free_whisper_memory_drops_model(self) -> None:
        holder = mock.Mock(model="modele", model_path="chemin")
        module = mock.Mock(ModelHolder=holder)
        core = mock.Mock()
        with mock.patch.dict("sys.modules", {"mlx_whisper.transcribe": module, "mlx.core": core}):
            cli.free_whisper_memory()

        self.assertIsNone(holder.model)
        self.assertIsNone(holder.model_path)
        core.clear_cache.assert_called_once_with()

    def test_unreadable_audio_reports_ffmpeg_error(self) -> None:
        failed = mock.Mock(returncode=1, stdout=b"", stderr=b"Invalid data")
        with (
            mock.patch.dict("sys.modules", {"torch": mock.Mock()}),
            mock.patch.object(cli.subprocess, "run", return_value=failed),
            self.assertRaisesRegex(RuntimeError, "Invalid data"),
        ):
            cli.load_audio_for_diarization(Path("/tmp/a.m4a"))

    def test_empty_diarization_warns_and_keeps_text(self) -> None:
        class EmptyAnnotation:
            def __bool__(self) -> bool:
                return False

            def itertracks(self, yield_label: bool = False):
                return iter(())

        class Output:
            speaker_diarization = EmptyAnnotation()
            exclusive_speaker_diarization = EmptyAnnotation()

        result = {"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour"}]}
        with (
            mock.patch.object(cli, "load_pyannote_pipeline", return_value=lambda *_, **__: Output()),
            mock.patch.object(cli, "load_audio_for_diarization"),
            mock.patch.object(cli, "console") as console,
        ):
            enriched = self.diarize_in_temporary_cache(result, runs=1)

        self.assertEqual(enriched["segments"], result["segments"])
        self.assertIn("Aucune voix", str(console.print.call_args_list))

    def diarize_in_temporary_cache(self, result: dict, runs: int) -> dict:
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "a.m4a"
            source.write_bytes(b"audio")
            with mock.patch.dict("os.environ", {"MP4_TRANSCRIPT_CACHE_DIR": tmp_dir + "/cache"}):
                for _ in range(runs):
                    enriched = cli.apply_speaker_diarization(result, source, "m", "t", "cpu", 2, 2)
        return enriched

    def test_speaker_numbers_are_reused_between_runs(self) -> None:
        spans = [{"start": 0.0, "end": 1.0, "speaker": "Intervenant 1"}]
        result = {"segments": [{"start": 0.0, "end": 1.0, "text": "bonjour"}]}
        with (
            mock.patch.object(cli, "load_pyannote_pipeline") as load_pipeline,
            mock.patch.object(cli, "load_audio_for_diarization"),
            mock.patch.object(cli, "diarization_annotation_to_spans", return_value=spans),
            mock.patch.object(cli, "console"),
        ):
            enriched = self.diarize_in_temporary_cache(result, runs=2)

        load_pipeline.return_value.assert_called_once()
        self.assertEqual(enriched["segments"][0]["speaker"], "Intervenant 1")

    def test_speaker_names_are_refused_on_a_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch.object(cli, "console"):
            self.assertEqual(cli.main(["--input", tmp_dir, "--speaker-names", "Alice"]), 1)

    def test_pipeline_is_downloaded_once_and_reused(self) -> None:
        fake_pipeline_class = mock.Mock()
        fake_module = mock.Mock(Pipeline=fake_pipeline_class)
        with mock.patch.dict("sys.modules", {"pyannote": mock.Mock(), "pyannote.audio": fake_module}):
            first = cli.fetch_pyannote_pipeline("org/modele", "hf_test")
            second = cli.fetch_pyannote_pipeline("org/modele", "hf_test")

        self.assertIs(first, second)
        fake_pipeline_class.from_pretrained.assert_called_once_with("org/modele", token="hf_test")


class SpeakerNamesTests(unittest.TestCase):
    def result(self) -> dict:
        return {
            "segments": [
                {"start": float(index), "end": index + 1.0, "text": text, "speaker": f"Intervenant {number}"}
                for index, (number, text) in enumerate([(1, "bonjour"), (2, "salut"), (3, "coucou")])
            ]
        }

    def render(self, names: list[str]) -> str:
        return render_transcript_text(
            cli.rename_speakers(self.result(), names), include_timestamps=False, speaker_separation=True
        )

    def test_names_replace_numbers_in_rendered_text(self) -> None:
        self.assertEqual(self.render(["Alice", "Bruno", "Chloé"]), "Alice: bonjour\nBruno: salut\nChloé: coucou")

    def test_empty_name_keeps_number(self) -> None:
        self.assertEqual(self.render(["Alice", "", "Chloé"]), "Alice: bonjour\nIntervenant 2: salut\nChloé: coucou")

    def test_same_name_twice_merges_two_voices(self) -> None:
        self.assertEqual(self.render(["Alice", "Alice", "Chloé"]), "Alice: bonjour salut\nChloé: coucou")

    def test_unused_name_is_reported(self) -> None:
        with mock.patch.object(cli, "console") as console:
            self.render(["Alice", "Bruno", "Chloé", "David"])
        self.assertIn("David", console.print.call_args.args[0])

    def test_parse_args_speaker_names(self) -> None:
        args = parse_args(["--input", "/tmp/meeting.m4a", "--speaker-names", " Alice , ,Chloé"])
        self.assertEqual(args.speaker_names, ["Alice", "", "Chloé"])
        self.assertTrue(args.diarize)
        self.assertEqual(parse_args(["--input", "/tmp/meeting.m4a"]).speaker_names, [])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--input", "/tmp/meeting.m4a", "--speaker-names", " , "])


class ArgParsingTests(unittest.TestCase):
    def test_parse_args_enables_speaker_separation_when_diarize_is_set(self) -> None:
        args = parse_args(["--input", "/tmp/meeting.m4a", "--diarize"])

        self.assertTrue(args.diarize)
        self.assertTrue(args.speaker_separation)
        self.assertTrue(args.word_timestamps)

    def test_parse_args_speakers_sets_exact_count_and_enables_diarization(self) -> None:
        args = parse_args(["--input", "/tmp/meeting.m4a", "--speakers", "3"])

        self.assertEqual((args.min_speakers, args.max_speakers), (3, 3))
        self.assertTrue(args.diarize)
        self.assertTrue(args.speaker_separation)
        self.assertTrue(args.word_timestamps)

    def test_parse_args_speaker_range_enables_diarization(self) -> None:
        for extra in (["--min-speakers", "1", "--max-speakers", "4"], ["--max-speakers", "4"], ["--min-speakers", "2"]):
            with self.subTest(extra=extra):
                args = parse_args(["--input", "/tmp/meeting.m4a", *extra])
                self.assertTrue(args.diarize)
                self.assertTrue(args.speaker_separation)
                self.assertTrue(args.word_timestamps)
        self.assertFalse(parse_args(["--input", "/tmp/meeting.m4a"]).diarize)

    def test_build_diarization_options_uses_num_speakers_for_exact_count(self) -> None:
        self.assertEqual(build_diarization_options(3, 3), {"num_speakers": 3})
        self.assertEqual(build_diarization_options(2, 4), {"min_speakers": 2, "max_speakers": 4})
        self.assertEqual(build_diarization_options(None, 4), {"max_speakers": 4})
        self.assertEqual(build_diarization_options(None, None), {})

    def test_parse_args_rejects_invalid_speakers(self) -> None:
        for extra in (["--speakers", "0"], ["--speakers", "2", "--max-speakers", "4"]):
            with self.subTest(extra=extra), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args(["--input", "/tmp/meeting.m4a", *extra])

    def test_parse_args_keeps_explicit_hf_token(self) -> None:
        args = parse_args(["--input", "/tmp/meeting.m4a", "--diarize", "--hf-token", "hf_test_token"])

        self.assertEqual(args.hf_token, "hf_test_token")
        self.assertTrue(args.diarize)

    def test_parse_args_supports_llm_options(self) -> None:
        args = parse_args(
            [
                "--input",
                "/tmp/meeting.m4a",
                "--mode-rendu",
                "meeting-plus",
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-5-mini",
                "--openai-api-key",
                "sk-test",
            ]
        )

        self.assertEqual(args.mode_rendu, "meeting-plus")
        self.assertEqual(args.llm_provider, "openai")
        self.assertEqual(args.llm_model, "gpt-5-mini")
        self.assertEqual(args.openai_api_key, "sk-test")

    def test_parse_args_enables_word_timestamps_for_hallucination_guard(self) -> None:
        args = parse_args(
            [
                "--input",
                "/tmp/meeting.m4a",
                "--hallucination-silence-threshold",
                "2.0",
            ]
        )

        self.assertTrue(args.word_timestamps)
        self.assertEqual(args.hallucination_silence_threshold, 2.0)

    def test_parse_args_can_reenable_previous_text_context(self) -> None:
        args = parse_args(["--input", "/tmp/meeting.m4a", "--condition-on-previous-text"])

        self.assertTrue(args.condition_on_previous_text)


if __name__ == "__main__":
    unittest.main()
