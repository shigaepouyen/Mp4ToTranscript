"""JSON-line worker for the desktop app. No Qt dependency; CLI stays unchanged."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from . import cli, punctuation, speakers

CACHE_VERSION = 1


def status(step: int, text: str, detail: str = "", **extra) -> None:
    emit("status", step=step, text=text, detail=detail, **extra)


def complete_model(path: Path) -> bool:
    return (path / "config.json").is_file() and any(
        (path / name).is_file() and (path / name).stat().st_size > 0
        for name in ("weights.safetensors", "weights.npz"))


def resolve_model(model: str) -> str:
    """Return a usable local directory; cached models never invoke the network."""
    status(2, "Vérification du modèle", "Recherche des fichiers du modèle sur votre Mac…")
    if complete_model(Path(model)):
        local = Path(model)
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            local = Path(snapshot_download(repo_id=model, local_files_only=True))
        except LocalEntryNotFoundError:
            local = None
        if local is None or not complete_model(local):
            emit("model", text="Modèle absent ou incomplet : téléchargement nécessaire.")
            status(2, "Téléchargement du modèle", "Téléchargement depuis Hugging Face. Il sera réutilisé aux prochains lancements.")
            with contextlib.redirect_stdout(sys.stderr):
                local = Path(snapshot_download(repo_id=model,
                    allow_patterns=["config.json", "weights.safetensors", "weights.npz"]))
            if not complete_model(local):
                raise RuntimeError("Le téléchargement du modèle est incomplet. Réessayez lorsque la connexion est disponible.")
            emit("model", text="Modèle téléchargé et enregistré sur votre Mac.")
            return str(local)
    emit("model", text="Modèle déjà présent sur ce Mac · aucun téléchargement du modèle.")
    return str(local)


def emit(kind: str, **data) -> None:
    print(json.dumps({"event": kind, **data}, ensure_ascii=False), flush=True)


def content_key(source: Path, parameters: dict) -> str:
    # Hash content, not just filename/mtime: replacing an audio must invalidate it.
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(json.dumps(parameters, sort_keys=True).encode())
    return digest.hexdigest()


def cache_key(source: Path, options: dict, words: bool = False) -> str:
    parameters = {"v": CACHE_VERSION, "model": options["model"],
                  "language": options["language"], "prompt": options["prompt"],
                  "punctuation": punctuation.VERSION}
    # Added only when needed: transcripts cached by earlier versions stay valid.
    return content_key(source, {**parameters, "words": True} if words else parameters)


def read_cache(path: Path) -> dict | None:
    try:
        result = json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    return result if isinstance(result, dict) and isinstance(result.get("segments"), list) else None


def save_cache(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(result, stream, ensure_ascii=False,
                      default=lambda value: value.item() if hasattr(value, "item") else list(value))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_unique(directory: Path, stem: str, suffix: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = directory / f"{stem}{'' if index == 1 else f' ({index})'}.{suffix}"
        try:
            with candidate.open("x", encoding="utf-8") as stream:
                stream.write(text)
            return candidate
        except FileExistsError:
            index += 1


def speaker_turns(source: Path, count: int, cache_dir: Path) -> dict:
    """Who speaks when, see `speakers.detect_voices`. Cached, so that the numbers stay the same from one run to the next."""
    cache = cache_dir / "speakers" / (content_key(
        source, {"engine": speakers.ENGINE_VERSION, "count": count}) + ".json")
    cached = read_cache(cache)
    if cached is not None:
        return cached
    status(4, "Séparation des voix", "Repérage de qui parle et quand, sur votre Mac…", voices=True)

    def progress(done: float, total: float) -> None:
        # Same shape as Whisper's progress bar: the app reads both on stderr.
        print(f"{int(done)}/{int(total)} [voix]", file=sys.stderr, flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        detected = speakers.detect_voices(source, count, progress)
    save_cache(cache, detected)
    return detected


def describe_speakers(result: dict) -> list[dict]:
    """What the app shows to recognise each voice: its longest passage and its speaking time."""
    voices: dict[str, dict] = {}
    for segment in cli.group_segments_by_speaker(cli.extract_segments(result)):
        if not segment["speaker"]:
            continue
        length = segment["end"] - segment["start"]
        voice = voices.setdefault(segment["speaker"], {
            "label": segment["speaker"], "seconds": 0.0, "start": 0.0, "excerpt": "", "longest": -1.0})
        voice["seconds"] += length
        if length > voice["longest"]:
            voice.update(longest=length, start=segment["start"], excerpt=cli.shorten_text(segment["text"], 160))
    for voice in voices.values():
        del voice["longest"]
    return sorted(voices.values(), key=lambda voice: int(voice["label"].split()[-1]))


def apply_names(text: str, names: dict[str, str]) -> str:
    """Replace « Intervenant N » by its name; also « l’intervenant N », written by OpenAI."""
    def name(match: re.Match) -> str:
        return names.get(f"Intervenant {match[1]}") or match[0]
    return re.sub(r"(?:\bl[’'])?\bintervenant (\d+)\b", name, text, flags=re.IGNORECASE)


def verbatim(segments: list[dict], layout: dict) -> str:
    """The lines of the transcript, exactly as `cli.render_transcription` writes them."""
    report = layout["mode"] in {"meeting", "meeting-plus"}
    body = cli.render_plain_segments(segments, layout["timestamps"] or report,
                                     "clean" if report else layout["mode"], True)
    return "\n".join(f"- {line}" for line in body.splitlines()) if layout["format"] == "md" else body


def with_names(text: str, names: dict[str, str], segments: list[dict], layout: dict) -> str:
    """The text with its names. Voices given the same name become one, and their lines are joined.

    Lines are rebuilt from the segments, so that a sentence cut between two voices is whole
    again. The report above them is kept: nothing is sent to OpenAI a second time.
    """
    labels = cli.collect_detected_speakers(segments)
    first: dict[str, str] = {}
    kept = {label: first.setdefault(names.get(label, label).casefold(), label) for label in labels}
    if len(first) < len(labels):
        joined = [{**segment, "speaker": kept.get(segment["speaker"])} for segment in segments]
        remaining = list(first.values())
        text = text.replace(verbatim(segments, layout), verbatim(joined, layout))
        text = text.replace(f"Intervenants detectes: {', '.join(labels)}\n",
                            f"Intervenants detectes: {', '.join(remaining)}\n", 1)
        text = text.replace("\n".join(f"- {label}" for label in labels) + "\n",
                            "\n".join(f"- {label}" for label in remaining) + "\n", 1)
        names = {**names, **{label: names.get(kept[label], kept[label]) for label in labels}}
    return apply_names(text, names)


def rename(record_path: Path, outputs: list[str], names: dict[str, str]) -> list[str]:
    """Write the names into the exports of an earlier job, without transcribing again.

    The record keeps the text as it was generated, with « Intervenant N ». An export edited
    by hand since then is left alone: the named version is written next to it.
    """
    try:
        record = json.loads(record_path.read_text())
    except (ValueError, OSError):
        raise RuntimeError("Le cache de cette transcription a été vidé. Relancez-la pour nommer les intervenants.") from None
    if len(outputs) != len(record["texts"]):
        raise RuntimeError("Un des fichiers de cette transcription est introuvable. Relancez la transcription.")
    names = {label: " ".join(name.split()) for label, name in names.items() if name.strip()}
    # Absent from the records of version 0.7.0: names are written, lines are not joined.
    segments = record.get("segments", [])
    layouts = record.get("layouts", [{}] * len(outputs))
    paths = []
    for output, text, layout in zip(map(Path, outputs), record["texts"], layouts):
        named = with_names(text, names, segments, layout)
        if output.read_text(encoding="utf-8") == with_names(text, record["names"], segments, layout):
            fd, temporary = tempfile.mkstemp(dir=output.parent, prefix=".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(named)
                os.chmod(temporary, output.stat().st_mode & 0o777)
                os.replace(temporary, output)
            finally:
                Path(temporary).unlink(missing_ok=True)
            paths.append(str(output))
        else:
            paths.append(str(write_unique(output.parent, output.stem, output.suffix.lstrip("."), named)))
    save_cache(record_path, {**record, "names": names})
    return paths


def process(source: Path, options: dict, cache_dir: Path) -> dict:
    """Transcribe one file; returns the content of the `done` event."""
    cli.ensure_ffmpeg_available()
    # 0: no speakers, -1: automatic, otherwise the number of people.
    count = int(options.get("speakers") or 0)
    if count and count != speakers.AUTOMATIC and not 1 <= count <= speakers.MAX_SPEAKERS:
        raise ValueError(f"Nombre d’intervenants non pris en charge : {count}")
    status(1, "Vérification du fichier", "Lecture de l’empreinte du fichier et recherche d’une transcription existante…")
    # Speakers need the time of each word; a transcript that has them also serves without speakers.
    detailed = cache_dir / f"{cache_key(source, options, words=True)}.json"
    cache = detailed if count else cache_dir / f"{cache_key(source, options)}.json"
    result = read_cache(cache)
    if result is None and not count:
        result = read_cache(detailed)
    if result is None:
        model_path = resolve_model(options["model"])
        status(3, "Préparation du moteur", "Initialisation de Whisper et du calcul local sur le Mac…")
        with contextlib.redirect_stdout(sys.stderr):
            cli.load_whisper_module()
        status(4, "Transcription de l’audio", "Chargement du modèle en mémoire, puis analyse de l’audio. Cette étape peut prendre plusieurs minutes.")
        with contextlib.redirect_stdout(sys.stderr):
            result = cli.run_whisper(model_path, source, options["language"] or None,
                                     options["prompt"] or None, 0.0, "mlx",
                                     word_timestamps=bool(count))
        save_cache(cache, result)
    else:
        emit("model", text="Transcription déjà en cache · aucun modèle à charger ou télécharger.")
        status(4, "Transcription réutilisée", "Le texte existant est prêt : l’analyse audio est ignorée.")
    similar: list[list[str]] = []
    if count:
        if "mlx_whisper" in sys.modules:
            cli.free_whisper_memory()
        result = cli.clone_result_with_segments(result)
        detected = speaker_turns(source, count, cache_dir)
        similar = detected["similar"]
        result["segments"] = cli.assign_speakers_to_segments(result["segments"], detected["segments"])
    voices = describe_speakers(result) if count else []
    formats = ["txt", "md"] if options["format"] == "both" else [options["format"]]
    directory = Path(options["output"]) if options["output"] else source.parent / "transcripts"
    paths, texts = [], []
    for fmt in formats:
        status(5, "Création du compte rendu" if options["mode"] == "meeting-plus" else "Création du fichier texte",
               "Enrichissement du texte avec OpenAI, puis enregistrement…" if options.get("cloud") else "Mise en forme et enregistrement sur votre Mac…")
        with contextlib.redirect_stdout(sys.stderr):
            text = cli.render_transcription(result, source, options["timestamps"],
                                            options["mode"], fmt, bool(voices),
                                            llm_provider="openai" if options.get("cloud") else "none",
                                            openai_api_key=options.get("api_key") or None)
        paths.append(str(write_unique(directory, f"{source.stem} - {options['mode']}", fmt, text)))
        texts.append(text)
    done: dict = {"outputs": paths}
    if voices:
        # Read back by `rename`; one record per job, next to the cached turns.
        fd, record = tempfile.mkstemp(dir=cache_dir / "speakers", prefix="names-", suffix=".json")
        os.close(fd)
        save_cache(Path(record), {
            "texts": texts, "names": {}, "segments": cli.extract_segments(result),
            "layouts": [{"format": fmt, "mode": options["mode"], "timestamps": options["timestamps"]}
                        for fmt in formats]})
        # A voice without any word is not in the text: nothing to say about it.
        written = {voice["label"] for voice in voices}
        similar = [[label for label in group if label in written] for group in similar]
        done.update(speakers=voices, record=record, similar=[group for group in similar if len(group) > 1])
    return done


def main() -> int:
    try:
        request = json.loads(sys.stdin.readline())
        if request.get("action") == "rename":
            emit("done", outputs=rename(Path(request["record"]), request["outputs"], request["names"]))
        else:
            emit("done", **process(Path(request["source"]), request["options"], Path(request["cache_dir"])))
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        detail = f"{exc}\n{exc.__cause__}" if exc.__cause__ else str(exc)
        emit("error", text=detail)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
