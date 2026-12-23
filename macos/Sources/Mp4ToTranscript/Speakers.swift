import Foundation
import SwiftUI

/// Number of people in the recording, sent to the worker as `speakers`.
enum SpeakerCount {
    static let off = 0
    static let automatic = -1
    static let known = 2...10

    static func title(_ count: Int) -> String {
        switch count {
        case off: "Ne pas séparer les voix"
        case automatic: "Nombre de personnes inconnu"
        default: "\(count) personnes"
        }
    }

    /// Toolbar label. The number stays visible: a wrong one, kept from the
    /// previous recording, would split or merge voices.
    static func short(_ count: Int) -> String {
        switch count {
        case off: "Sans voix"
        case automatic: "Voix : auto"
        default: "\(count) voix"
        }
    }
}

/// A voice found in the recording, as sent by the worker in the `done` event.
struct Speaker: Codable, Hashable, Identifiable {
    /// « Intervenant 1 »: never changes, even once named.
    var label: String
    var seconds: Double
    /// Start of the excerpt in the recording.
    var start: Double
    var excerpt: String
    var name: String?

    var id: String { label }

    init?(event: [String: Any]) {
        guard let label = event["label"] as? String else { return nil }
        self.label = label
        seconds = event["seconds"] as? Double ?? 0
        start = event["start"] as? Double ?? 0
        excerpt = event["excerpt"] as? String ?? ""
    }
}

/// Voices the engine finds too close to be sure they are different people: the number
/// of people was probably too high.
struct SpeakerDoubt: Equatable {
    /// « Intervenant 1 et Intervenant 3 ».
    let voices: [String]
    /// Number of people if each group is a single person.
    let suggestedCount: Int

    /// Nil when there is no doubt, or once every voice in doubt has a name: the question is settled.
    init?(speakers: [Speaker], similar: [[String]]) {
        let unnamed = Set(speakers.filter { $0.name == nil }.map(\.label))
        let groups = similar.filter { !unnamed.isDisjoint(with: $0) }
        guard !groups.isEmpty else { return nil }
        voices = groups.map { group in
            group.dropLast().joined(separator: ", ") + " et " + (group.last ?? "")
        }
        suggestedCount = speakers.count - groups.reduce(0) { $0 + $1.count - 1 }
    }

    var message: String {
        voices.map { "\($0) se ressemblent beaucoup : c’est peut-être la même personne." }
            .joined(separator: "\n")
    }
}

/// Runs the worker once to write the names into the exported files.
enum SpeakerRenamer {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static func rename(record: String, outputs: [URL], names: [String: String]) async throws -> [URL] {
        guard let worker = await TranscriptionEngine.workerURL else {
            throw Failure(message: "Le moteur de transcription est absent de l’application. Réinstallez-la.")
        }
        let request: [String: Any] = ["action": "rename", "record": record,
                                      "outputs": outputs.map(\.path), "names": names]
        var line = try JSONSerialization.data(withJSONObject: request)
        line.append(0x0A)
        let input = line
        return try await Task.detached { try run(worker, input: input) }.value
    }

    private static func run(_ worker: URL, input line: Data) throws -> [URL] {
        let process = Process()
        process.executableURL = worker
        let input = Pipe(), output = Pipe()
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        try input.fileHandleForWriting.write(contentsOf: line)
        try input.fileHandleForWriting.close()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        for text in data.split(separator: 0x0A) {
            guard let event = try? JSONSerialization.jsonObject(with: Data(text)) as? [String: Any] else { continue }
            if event["event"] as? String == "done" {
                return (event["outputs"] as? [String] ?? []).map { URL(filePath: $0) }
            }
            if event["event"] as? String == "error" {
                throw Failure(message: event["text"] as? String ?? "Erreur inconnue.")
            }
        }
        throw Failure(message: "Le moteur s’est arrêté de façon inattendue.")
    }
}

/// « Nommer les intervenants » : one field per voice, with an excerpt to recognise it.
struct SpeakerNamesSheet: View {
    let entry: HistoryEntry
    let history: HistoryStore
    @Environment(\.dismiss) private var dismiss
    @State private var names: [String: String] = [:]
    @State private var saving = false
    @State private var failure: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Nommer les intervenants").font(.headline)
                Text("Un champ vide garde le numéro. Donnez le même nom à deux voix si c’est la même personne : leurs lignes seront réunies.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let doubt = entry.speakerDoubt {
                Label(doubt.message, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(entry.speakers ?? []) { speaker in
                        field(speaker)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 8)
            }
            .frame(minHeight: 120, maxHeight: 380)
            if let failure {
                Label(failure, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if saving { ProgressView().controlSize(.small) }
                Spacer()
                Button("Annuler", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Enregistrer", action: save)
                    .keyboardShortcut(.defaultAction)
            }
            .disabled(saving)
        }
        .padding(20)
        .frame(width: 460)
        .interactiveDismissDisabled(saving)
        .onAppear {
            for speaker in entry.speakers ?? [] { names[speaker.label] = speaker.name ?? "" }
        }
    }

    private func field(_ speaker: Speaker) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(speaker.label)
                Spacer()
                Text("\(time(speaker.seconds)) de parole")
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }
            .font(.callout)
            TextField(speaker.label, text: Binding(get: { names[speaker.label] ?? "" },
                                                   set: { names[speaker.label] = $0 }),
                      prompt: Text("Nom"))
                .textFieldStyle(.roundedBorder)
                .labelsHidden()
            Text("À \(time(speaker.start)) : « \(speaker.excerpt) »")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(3)
                .textSelection(.enabled)
        }
        .disabled(saving)
    }

    private func time(_ seconds: Double) -> String {
        Duration.seconds(seconds.rounded())
            .formatted(.time(pattern: seconds >= 3600 ? .hourMinuteSecond : .minuteSecond))
    }

    private func save() {
        guard let record = entry.speakerRecord else { return }
        let outputs = entry.outputs.compactMap { $0.resolve() }
        let chosen = names.mapValues { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        saving = true
        failure = nil
        Task {
            do {
                let files = try await SpeakerRenamer.rename(record: record, outputs: outputs, names: chosen)
                history.update(entry.id) { entry in
                    entry.outputs = files.map(StoredFile.init)
                    entry.speakers = entry.speakers?.map { speaker in
                        var speaker = speaker
                        speaker.name = chosen[speaker.label]?.nilIfEmpty
                        return speaker
                    }
                }
                dismiss()
            } catch {
                failure = error.localizedDescription
                saving = false
            }
        }
    }
}
