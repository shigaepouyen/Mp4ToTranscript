"""Séparation par voix de l'app Mac : sherpa-onnx, sans PyTorch ni compte Hugging Face.

sherpa-onnx découpe l'audio en tours de parole et calcule une empreinte par voix.
Le regroupement final est fait ici : celui de sherpa-onnx, quand on lui impose un
nombre de personnes, en réserve souvent une à de simples bribes.
"""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16000
# À augmenter dès qu'un changement ici modifie le résultat : invalide le cache.
ENGINE_VERSION = 3
AUTOMATIC = -1
MAX_SPEAKERS = 20
# Assez pour aller vite, sans prendre toute la machine.
THREADS = 4
# Un long fichier est analysé par blocs : la mémoire du moteur croît avec le carré
# de la durée, et les voix sont de toute façon regroupées ensuite sur tout le fichier.
BLOCK_SECONDS = 600
# Volontairement bas : mieux vaut trop de voix à ce stade, elles sont fusionnées après.
FIRST_PASS_THRESHOLD = 0.4
SAME_VOICE_DISTANCE = 0.6
RELIABLE_TURN_SECONDS = 1.0
MIN_SPEECH_SHARE = 0.02
# Au-delà, ce n'est plus un simple passage de parole : le tour le plus long l'emporte.
MAX_HANDOVER_SECONDS = 1.0

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION = "segmentation.onnx"
EMBEDDING = "embedding.onnx"
# nom local : (adresse, membre de l'archive ou None, empreinte du fichier final)
MODELS = {
    SEGMENTATION: (
        f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    ),
    EMBEDDING: (
        f"{_RELEASES}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
        None,
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    ),
}


def model_directory() -> Path:
    """Dans l'app, les modèles sont embarqués ; sinon ils sont gardés dans le cache."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "speaker_models"
    root = os.environ.get("MP4_TRANSCRIPT_CACHE_DIR") or Path.home() / "Library/Caches/Mp4ToTranscript"
    return Path(root) / "speaker_models"


def _download(url: str) -> bytes:
    import ssl
    import urllib.request

    context = None
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            # Le Python de python.org n'utilise pas les certificats de macOS.
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            pass
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        return response.read()


def ensure_models(directory: Path | None = None) -> Path:
    """Télécharge les modèles absents (environ 35 Mo) et vérifie leur empreinte."""
    directory = directory or model_directory()
    for name, (url, member, digest) in MODELS.items():
        target = directory / name
        if target.is_file():
            continue
        if getattr(sys, "frozen", False):
            raise RuntimeError("Les modèles de séparation des voix manquent dans l’application. Réinstallez-la.")
        data = _download(url)
        if member:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
                data = archive.extractfile(member).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Modèle de séparation des voix inattendu : {url}")
        directory.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".tmp")
        partial.write_bytes(data)
        os.replace(partial, target)
    return directory


def load_samples(source: Path) -> Any:
    import numpy as np

    process = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=False)
    if process.returncode != 0 or not process.stdout:
        detail = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Lecture de l’audio impossible pour séparer les voix : {detail or 'aucun son trouvé'}")
    return np.frombuffer(process.stdout, np.float32)


def _merge_history(vectors: Any, weights: Any) -> list[tuple[float, Any]]:
    """Regroupe les empreintes deux par deux, des plus proches aux plus éloignées."""
    import numpy as np

    count = len(vectors)
    distances = 1 - vectors @ vectors.T
    np.fill_diagonal(distances, np.inf)
    weights = np.array(weights, dtype=float)
    labels = np.arange(count)
    history = [(0.0, labels.copy())]
    # Le plus proche voisin de chaque ligne évite de relire toute la matrice à chaque fusion.
    nearest = distances.argmin(1)
    closest = distances[np.arange(count), nearest]
    for _ in range(count - 1):
        kept = int(closest.argmin())
        gone = int(nearest[kept])
        distance = float(closest[kept])
        total = weights[kept] + weights[gone]
        row = (distances[kept] * weights[kept] + distances[gone] * weights[gone]) / total
        row[[kept, gone]] = np.inf
        distances[kept] = distances[:, kept] = row
        distances[gone] = distances[:, gone] = np.inf
        weights[kept] = total
        labels[labels == gone] = kept
        history.append((distance, labels.copy()))

        closest[gone] = np.inf
        stale = np.flatnonzero((nearest == kept) | (nearest == gone))
        stale = np.union1d(stale[stale != gone], [kept])
        nearest[stale] = distances[stale].argmin(1)
        closest[stale] = distances[stale, nearest[stale]]
        better = np.flatnonzero(row < closest)
        nearest[better], closest[better] = kept, row[better]
    return history


def group_voices(durations: Sequence[float], vectors: Any, count: int) -> list[int]:
    """Donne un numéro de voix à chaque tour ; `count` vaut AUTOMATIC ou le nombre de personnes.

    Les voix sont établies sur les tours assez longs pour être fiables ; les bribes
    rejoignent ensuite la voix la plus proche.
    """
    import numpy as np

    vectors = np.asarray(vectors, dtype=float)
    durations = np.asarray(durations, dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    reliable = np.flatnonzero(durations >= RELIABLE_TURN_SECONDS)
    if len(reliable) < max(count, 2):
        reliable = np.sort(np.argsort(-durations, kind="stable")[: max(count, 2)])
    known, weights = vectors[reliable], durations[reliable]
    history = _merge_history(known, weights)

    def real_voices(labels: Any) -> list[int]:
        return [int(label) for label in np.unique(labels)
                if weights[labels == label].sum() >= MIN_SPEECH_SHARE * weights.sum()]

    if count == AUTOMATIC:
        labels = [labels for distance, labels in history if distance <= SAME_VOICE_DISTANCE][-1]
        voices = real_voices(labels)
    else:
        levels = [(abs(distance - SAME_VOICE_DISTANCE), index) for index, (distance, labels) in enumerate(history)
                  if len(real_voices(labels)) == count]
        if levels:
            labels = history[min(levels)[1]][1]
            voices = real_voices(labels)
        else:
            labels = history[max(0, len(history) - count)][1]
            voices = []
    voices = voices or [int(label) for label in np.unique(labels)]
    centers = np.array([(known[labels == voice] * weights[labels == voice, None]).sum(0) for voice in voices])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
    return (vectors @ centers.T).argmax(1).tolist()


def similar_voices(durations: Sequence[float], vectors: Any, voices: Sequence[int]) -> list[list[int]]:
    """Voix si proches que le mode automatique les aurait réunies : sans doute une seule personne.

    Sert à prévenir quand le nombre de personnes demandé est trop grand.
    """
    import numpy as np

    vectors = np.asarray(vectors, dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    # Une bribe ne dit rien de fiable sur la voix.
    weights = np.where(np.asarray(durations, dtype=float) >= RELIABLE_TURN_SECONDS, durations, 0.0)
    totals = {voice: weights[np.equal(voices, voice)].sum() for voice in sorted(set(voices))}
    known = [voice for voice, total in totals.items() if total > 0]
    if len(known) < 2:
        return []
    # Moyennes non normalisées : leur produit donne la distance moyenne entre les tours des deux voix.
    means = np.array([weights[np.equal(voices, voice)] @ vectors[np.equal(voices, voice)] / totals[voice]
                      for voice in known])
    history = _merge_history(means, [totals[voice] for voice in known])
    labels = [labels for distance, labels in history if distance <= SAME_VOICE_DISTANCE][-1]
    groups = [[voice for voice, label in zip(known, labels) if label == group] for group in np.unique(labels)]
    return [group for group in groups if len(group) > 1]


def without_overlaps(turns: Sequence[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """Un seul tour à la fois.

    Une personne qui prend la parole juste avant que l'autre finisse : le chevauchement
    est partagé en son milieu, sinon ses premiers mots iraient à l'autre. Sinon, le tour
    le plus long l'emporte : c'est lui que Whisper transcrit.
    """
    turns = sorted(turns)
    for index, (start, end, voice) in enumerate(turns):
        for later in range(index + 1, len(turns)):
            next_start, next_end, next_voice = turns[later]
            if next_start >= end:
                break
            if voice != next_voice and start < next_start and end < next_end and end - next_start <= MAX_HANDOVER_SECONDS:
                middle = (next_start + end) / 2
                turns[index], turns[later] = (start, middle, voice), (middle, next_end, next_voice)
                end = middle
    edges = sorted({edge for start, end, _ in turns for edge in (start, end)})
    result: list[tuple[float, float, int]] = []
    pending = sorted(turns)
    active: list[tuple[float, float, int]] = []
    position = 0
    for start, end in zip(edges, edges[1:]):
        while position < len(pending) and pending[position][0] <= start:
            active.append(pending[position])
            position += 1
        active = [turn for turn in active if turn[1] > start]
        if not active:
            continue
        voice = max(active, key=lambda turn: turn[1] - turn[0])[2]
        if result and result[-1][2] == voice and result[-1][1] == start:
            result[-1] = (result[-1][0], end, voice)
        else:
            result.append((start, end, voice))
    return result


def detect_voices(source: Path, count: int, progress: Callable[[float, float], None] | None = None,
                  ) -> dict[str, Any]:
    """Qui parle et quand.

    `segments` : les tours, au format attendu par `cli.assign_speakers_to_segments`.
    `similar` : les groupes de voix qui sont peut-être une seule personne.
    """
    import sherpa_onnx

    models = ensure_models()
    samples = load_samples(source)
    embedding = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(models / EMBEDDING), num_threads=THREADS)
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(models / SEGMENTATION)),
            num_threads=THREADS),
        embedding=embedding,
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=FIRST_PASS_THRESHOLD),
        min_duration_on=0.2, min_duration_off=0.3))
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(embedding)

    turns: list[tuple[float, float]] = []
    vectors: list[Any] = []
    total = len(samples) / SAMPLE_RATE
    block = BLOCK_SECONDS * SAMPLE_RATE
    for offset in range(0, len(samples), block):
        part = samples[offset : offset + block]

        def advance(done: int, chunks: int, offset: int = offset, length: int = len(part)) -> int:
            if progress:
                progress((offset + length * done / max(chunks, 1)) / SAMPLE_RATE, total)
            return 0

        for turn in diarizer.process(part, callback=advance).sort_by_start_time():
            stream = extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, part[int(turn.start * SAMPLE_RATE) : int(turn.end * SAMPLE_RATE)])
            stream.input_finished()
            if not extractor.is_ready(stream):
                continue
            turns.append((offset / SAMPLE_RATE + turn.start, offset / SAMPLE_RATE + turn.end))
            vectors.append(extractor.compute(stream))
    if not turns:
        return {"segments": [], "similar": []}

    durations = [end - start for start, end in turns]
    voices = group_voices(durations, vectors, count)
    spans = without_overlaps([(start, end, voice) for (start, end), voice in zip(turns, voices)])
    # Numérotés par ordre de première prise de parole.
    order = {voice: index for index, voice in enumerate(dict.fromkeys(voice for *_, voice in spans), start=1)}
    similar = [] if count == AUTOMATIC else [
        [f"Intervenant {number}" for number in sorted(order[voice] for voice in group if voice in order)]
        for group in similar_voices(durations, vectors, voices)]
    return {"segments": [{"start": round(start, 3), "end": round(end, 3), "speaker": f"Intervenant {order[voice]}"}
                         for start, end, voice in spans],
            "similar": similar}
