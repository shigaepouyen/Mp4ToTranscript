"""Give back the punctuation Whisper sometimes drops for whole passages.

Whisper decodes each window of about 30 s on its own, and now and then writes one of them as a
single unpunctuated run of words. The words are right, so they are kept: Whisper is only asked,
for the same audio, how likely a mark is between two of them. No word is added, removed or replaced.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import sys

# Part of the cache keys: a change here must not leave earlier texts in use.
VERSION = 1

# Written before the words, as if already said: Whisper goes on in the same punctuated style.
# Without it, unpunctuated words call for more unpunctuated words. One text per supported language.
EXAMPLES = {
    "fr": "Bonjour, ça va ? Oui, très bien, merci. Alors, on en était où ? Eh bien, je pense qu'il "
          "faut commencer par le premier point. Oui, exactement.",
    "en": "Hello, how are you? Fine, thanks. So, where were we? Well, I think we should start with "
          "the first point. Yes, exactly.",
}
MARKS = {"fr": (",", ".", " ?", " !"), "en": (",", ".", "?", "!")}
SENTENCE_ENDS = ".?!…"
ANY_MARK = SENTENCE_ENDS + ",;:"
# Marks are only added in a run of at least this many words without any.
MIN_BARE_WORDS = 20
MIN_PROBABILITY = 0.3
# Read this way, Whisper prefers a comma where it would have ended the sentence by itself. Measured on
# French dialogues: 3 finds 71 % of the sentence ends instead of 51 %; above, sentences get chopped.
SENTENCE_END_WEIGHT = 3.0
# A mark makes the next ones easier to see: the text is read again after each pass.
PASSES = 3


def bare_words(words: list[str]) -> set[int]:
    """Indexes of the words in long runs without any mark (timestamps are not words)."""
    found: set[int] = set()
    run: list[int] = []
    for index, word in enumerate([*words, "."]):
        text = word.strip()
        if text.startswith("<|") or not text:
            continue
        if any(character.isalnum() for character in text):
            run.append(index)
        if text[-1] in ANY_MARK:
            if len(run) >= MIN_BARE_WORDS:
                found.update(run)
            run = []
    return found


def mark_probabilities(model, tokenizer, audio_features, groups: list[list[int]],
                       language: str) -> list[list[float]] | None:
    """For each word, the probability of each mark right after it, the words being given.

    None when the window already holds too much text for one more reading.
    """
    import mlx.core as mx
    import numpy as np

    start = [tokenizer.sot_prev, *tokenizer.encode(" " + EXAMPLES[language]), *tokenizer.sot_sequence]
    tokens = [token for group in groups for token in group]
    if len(start) + len(tokens) > model.dims.n_text_ctx:
        return None
    logits = model.logits(mx.array([start + tokens]), audio_features[None])[0]
    ends = np.cumsum([len(group) for group in groups]) + len(start) - 1
    probabilities = mx.softmax(logits[mx.array(ends)].astype(mx.float32), axis=-1)
    marks = [tokenizer.encode(mark)[0] for mark in MARKS[language]]
    return probabilities[:, mx.array(marks)].tolist()


def add_marks(words: list[str], groups: list[list[int]], is_open: list[bool], probabilities,
              language: str, encode) -> tuple[list[str], list[list[int]], list[bool]]:
    """The same words with the likely marks added, and a capital after those that end a sentence."""
    result: list[tuple[str, list[int], bool]] = []
    capital = False
    for index, (word, group) in enumerate(zip(words, groups)):
        text = word.strip()
        if not text or text.startswith("<|"):
            result.append((word, group, False))
            continue
        if capital and text[0].islower():
            word = " " + text[0].upper() + text[1:]
            group = encode(word)
        capital = False
        result.append((word, group, is_open[index]))
        following = words[index + 1] if index + 1 < len(words) else " "
        # "-end" goes on with "week": there is no room for a mark between them.
        together = not following.startswith((" ", "<|"))
        if not is_open[index] or together or following.strip()[:1] in set(ANY_MARK):
            continue
        chances = dict(zip(MARKS[language], probabilities[index]))
        if sum(chances.values()) >= MIN_PROBABILITY:
            mark = max(chances, key=lambda m: chances[m] * (1 if m == "," else SENTENCE_END_WEIGHT))
            result.append((mark, encode(mark), False))
            capital = mark.strip() in SENTENCE_ENDS
    words, groups, is_open = (list(column) for column in zip(*result))
    return words, groups, is_open


def punctuate(model, result):
    """The decoding result of one window, with the missing marks."""
    language = result.language
    if language not in EXAMPLES or not result.tokens:
        return result
    from mlx_whisper.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                              language=language, task="transcribe")
    words, groups = tokenizer.split_to_word_tokens([int(token) for token in result.tokens])
    bare = bare_words(words)
    if not bare:
        return result
    is_open = [index in bare for index in range(len(words))]
    for _ in range(PASSES):
        probabilities = mark_probabilities(model, tokenizer, result.audio_features, groups, language)
        if probabilities is None:
            break
        count = len(words)
        words, groups, is_open = add_marks(words, groups, is_open, probabilities, language, tokenizer.encode)
        if len(words) == count:
            break
    tokens = [token for group in groups for token in group]
    return replace(result, tokens=tokens, text=tokenizer.decode([t for t in tokens if t < tokenizer.eot]).strip())


@contextmanager
def restored():
    """While active, every window decoded by mlx-whisper gets its missing punctuation back."""
    try:
        from mlx_whisper.whisper import Whisper
    except ImportError:  # another engine, or a stand-in in the tests
        yield
        return
    original = Whisper.decode
    failed = False

    def decode(model, mel, options):
        nonlocal failed
        result = original(model, mel, options)
        if failed or isinstance(result, list):
            return result
        try:
            return punctuate(model, result)
        except Exception as error:  # an hour of transcription matters more than its commas
            failed = True
            print(f"Ponctuation non rétablie : {error}", file=sys.stderr)
            return result

    Whisper.decode = decode
    try:
        yield
    finally:
        Whisper.decode = original
