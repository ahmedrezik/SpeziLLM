//
// This source file is part of the Stanford Spezi open source project
//
// SPDX-FileCopyrightText: 2025 Stanford University and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

#if canImport(FoundationModels)
import FoundationModels
#endif
import Foundation
import os
import SpeziChat
import SpeziLLM


/// Represents an executing ``LLMFoundationModelsSchema``.
///
/// The session bridges SpeziLLM's `LLMSession` surface (`generate() -> AsyncThrowingStream<String, ...>`)
/// to Apple's `LanguageModelSession` from the `FoundationModels` framework. A single SpeziLLM session
/// owns a single `LanguageModelSession` and reuses it across calls so that conversational state
/// is preserved on the framework side.
///
/// In addition to the streaming text generation contract, this session exposes a typed
/// ``LLMFoundationModelsSession/generate(generating:)`` overload that streams the partial values of an
/// Apple `@Generable` type — this is the recommended path for structured output on Apple OSes.
///
/// - Warning: ``LLMFoundationModelsSession`` shouldn't be constructed manually. Always go through
/// the SpeziLLM `LLMRunner`.
@Observable
public final class LLMFoundationModelsSession: LLMSession, Sendable {
    static let logger = Logger(subsystem: "edu.stanford.spezi", category: "SpeziLLMFoundationModels")

    let platform: LLMFoundationModelsPlatform
    let schema: LLMFoundationModelsSchema

    /// Holds currently generating continuations so they can be cancelled.
    let continuationHolder = LLMInferenceQueueContinuationHolder()

    @MainActor public var state: LLMState = .uninitialized
    @MainActor public var context: LLMContext = []

#if canImport(FoundationModels)
    /// The underlying framework session, lazily created on first use.
    @MainActor private var languageModelSession: AnyObject?
    /// Tracks which part of the ``context`` the `LanguageModelSession` already holds.
    @MainActor private var contextTracker = LLMFoundationModelsContextTracker()
#endif


    init(_ platform: LLMFoundationModelsPlatform, schema: LLMFoundationModelsSchema) {
        self.platform = platform
        self.schema = schema
    }

    /// Initializes the underlying `LanguageModelSession` ahead of time.
    ///
    /// Calling this before first user interaction reduces latency on the first prompt.
    public func setup() async throws {
        try await ensureSessionReady()
#if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) {
            await MainActor.run { self.prepareLanguageModelSession() }
        }
#endif
    }

    public func cancel() {
        self.continuationHolder.cancelAll()
    }

    deinit {
        self.cancel()
    }
}


#if canImport(FoundationModels)
@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
extension LLMFoundationModelsSession {
    /// Creates the underlying `LanguageModelSession` ahead of the first generation, if there is none yet.
    @MainActor
    private func prepareLanguageModelSession() {
        guard languageModelSession == nil else {
            return
        }
        let (instructions, messages) = contextTracker.prepareSession(instructions: schema.parameters.instructions)
        languageModelSession = makeLanguageModelSession(instructions: instructions, history: messages)
    }

    /// Determines the next turn from the ``context``, and the `LanguageModelSession` to generate it with.
    ///
    /// The existing `LanguageModelSession` is continued as long as its history matches the ``context``.
    /// Otherwise, e.g. if messages were edited or removed, a new one is created from the context's history.
    ///
    /// Every turn must be concluded via ``completeTurn(_:reply:)`` or ``abandonTurn()``.
    ///
    /// - Throws: ``LLMFoundationModelsError/missingPrompt`` if there is no unanswered user message.
    @MainActor
    func beginTurn() throws -> (session: LanguageModelSession, turn: LLMFoundationModelsContextTracker.Turn) {
        guard let turn = contextTracker.nextTurn(for: context, instructions: schema.parameters.instructions) else {
            throw LLMFoundationModelsError.missingPrompt
        }

        if !turn.requiresNewSession, let existing = languageModelSession as? LanguageModelSession {
            return (existing, turn)
        }

        let session = makeLanguageModelSession(instructions: turn.instructions, history: turn.history)
        languageModelSession = session
        return (session, turn)
    }

    /// Records that the `LanguageModelSession` now also holds the turn's prompt and its reply.
    @MainActor
    func completeTurn(_ turn: LLMFoundationModelsContextTracker.Turn, reply: String) {
        contextTracker.complete(turn, reply: reply, in: context)
    }

    /// Discards the `LanguageModelSession` after a failed or cancelled turn, as it may still be responding or hold a partial turn.
    @MainActor
    func abandonTurn() {
        languageModelSession = nil
        contextTracker.invalidate()
    }

    private func makeLanguageModelSession(
        instructions: [String],
        history: [LLMFoundationModelsContextTracker.Message]
    ) -> LanguageModelSession {
        LanguageModelSession(
            model: .default,
            transcript: Transcript(
                instructions: instructions,
                history: history,
                options: schema.parameters.generationOptions
            )
        )
    }
}


@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
extension Transcript {
    /// Creates a transcript from an existing conversation, without generating any of its replies.
    init(instructions: [String], history: [LLMFoundationModelsContextTracker.Message], options: GenerationOptions) {
        var entries: [Entry] = []
        if !instructions.isEmpty {
            entries.append(.instructions(.init(
                segments: instructions.map { .text(.init(content: $0)) },
                toolDefinitions: []
            )))
        }
        entries += history.map { message in
            let segments: [Segment] = [.text(.init(content: message.content))]
            return switch message.role {
            case .user:
                .prompt(.init(segments: segments, options: options))
            case .assistant:
                .response(.init(assetIDs: [], segments: segments))
            }
        }
        self.init(entries: entries)
    }
}
#endif


extension LLMFoundationModelsSession {
    /// Verifies that the framework is available on the current OS, and that the on-device model can be used.
    func ensureSessionReady() async throws {
#if canImport(FoundationModels)
        guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else {
            throw LLMFoundationModelsError.frameworkUnavailable
        }
        await MainActor.run { self.state = .loading }
        do {
            try Self.checkModelAvailability()
            await MainActor.run { self.state = .ready }
        } catch {
            await MainActor.run {
                if let llmError = error as? LLMFoundationModelsError {
                    self.state = .error(error: llmError)
                } else {
                    self.state = .error(error: LLMFoundationModelsError.generationFailed(underlying: String(describing: error)))
                }
            }
            throw error
        }
#else
        throw LLMFoundationModelsError.frameworkUnavailable
#endif
    }

#if canImport(FoundationModels)
    @available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
    private static func checkModelAvailability() throws {
        switch SystemLanguageModel.default.availability {
        case .available:
            break
        case .unavailable(let reason):
            throw LLMFoundationModelsError.modelUnavailable(reason: String(describing: reason))
        @unknown default:
            throw LLMFoundationModelsError.modelUnavailable(reason: "Unknown availability state.")
        }
    }
#endif
}
