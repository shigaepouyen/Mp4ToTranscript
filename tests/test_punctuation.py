import contextlib
import io
import sys
import types
import unittest
from dataclasses import dataclass, field
from unittest import mock

from mp4_to_transcript import punctuation


def rows(words, **marks):
    """No mark likely anywhere, except those given as after_<index>=(comma, stop, question, exclamation)."""
    return [list(marks.get(f"after_{index}", (0.0, 0.0, 0.0, 0.0))) for index in range(len(words))]


def add(words, probabilities, is_open=None):
    groups = [[word] for word in words]
    result = punctuation.add_marks(words, groups, is_open or [True] * len(words), probabilities, "fr", lambda text: [text])
    return "".join(token for group in result[1] for token in group)


class BareWordsTests(unittest.TestCase):
    def test_only_long_runs_without_any_mark_are_open(self):
        long_run = [f" mot{i}" for i in range(punctuation.MIN_BARE_WORDS)]
        self.assertEqual(punctuation.bare_words([" Bonjour", ".", *long_run]), set(range(2, 2 + len(long_run))))
        self.assertEqual(punctuation.bare_words(long_run[1:]), set())
        self.assertEqual(punctuation.bare_words([*long_run[:12], ",", *long_run[:12]]), set())

    def test_timestamps_neither_count_nor_cut_a_run(self):
        half = [f" mot{i}" for i in range(punctuation.MIN_BARE_WORDS // 2)]
        found = punctuation.bare_words([*half, "<|4.00|>", "<|4.20|>", *half])
        self.assertEqual(len(found), 2 * len(half))
        self.assertNotIn(len(half), found)


class AddMarksTests(unittest.TestCase):
    def test_marks_and_capitals_are_added_and_words_are_kept(self):
        words = [" tu", " viens", " oui", " demain", " matin"]
        text = add(words, rows(words, after_1=(0.1, 0.1, 0.6, 0), after_2=(0.7, 0.1, 0, 0), after_4=(0.1, 0.6, 0, 0)))
        self.assertEqual(text, " tu viens ? Oui, demain matin.")

    def test_an_unlikely_mark_is_left_out(self):
        words = [" le", " chat"]
        self.assertEqual(add(words, rows(words, after_0=(0.1, 0.1, 0, 0))), " le chat")

    def test_a_close_call_ends_the_sentence(self):
        words = [" fini", " alors"]
        self.assertEqual(add(words, rows(words, after_0=(0.4, 0.2, 0, 0))), " fini. Alors")

    def test_nothing_is_added_in_closed_passages_inside_words_or_before_a_mark(self):
        sure = (0, 1.0, 0, 0)
        words = [" bon", " week", "-end", " merci", ","]
        self.assertEqual(add(words, rows(words, after_0=sure, after_1=sure, after_3=sure), [False, True, True, True, True]),
                         " bon week-end merci,")

    def test_the_capital_goes_past_the_timestamps(self):
        words = [" fini", "<|4.00|>", "<|4.20|>", " alors"]
        self.assertEqual(add(words, rows(words, after_0=(0, 1.0, 0, 0))), " fini.<|4.00|><|4.20|> Alors")


@dataclass
class Result:
    language: str = "fr"
    tokens: list = field(default_factory=lambda: [" mot"] * 25)
    audio_features: object = None
    text: str = ""


class RestoredTests(unittest.TestCase):
    def setUp(self):
        class Whisper:
            def decode(self, mel, options):
                return Result()
        self.whisper = Whisper
        modules = {"mlx_whisper": types.ModuleType("mlx_whisper"), "mlx_whisper.whisper": types.ModuleType("mlx_whisper.whisper")}
        modules["mlx_whisper.whisper"].Whisper = Whisper
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_each_window_is_punctuated_then_whisper_is_left_as_it_was(self):
        original = self.whisper.decode
        with mock.patch.object(punctuation, "punctuate", return_value="ponctué") as punctuate:
            with punctuation.restored():
                self.assertEqual(self.whisper().decode(None, None), "ponctué")
            self.assertIs(self.whisper.decode, original)
            self.whisper().decode(None, None)
        self.assertEqual(punctuate.call_count, 1)

    def test_a_failure_keeps_the_transcription_and_is_reported_once(self):
        errors = io.StringIO()
        with mock.patch.object(punctuation, "punctuate", side_effect=RuntimeError("panne")) as punctuate, \
                contextlib.redirect_stderr(errors), punctuation.restored():
            for _ in range(3):
                self.assertEqual(self.whisper().decode(None, None), Result())
        self.assertEqual(punctuate.call_count, 1)
        self.assertEqual(errors.getvalue().count("panne"), 1)

    def test_other_languages_are_left_alone(self):
        result = Result(language="de")
        self.assertIs(punctuation.punctuate(None, result), result)


if __name__ == "__main__":
    unittest.main()
