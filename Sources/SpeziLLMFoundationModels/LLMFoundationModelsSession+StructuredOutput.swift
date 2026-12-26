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
import SpeziLLM


#if canImport(FoundationModels)
/// Structured output generation using Apple's `@Generable` types.
///
/// ### Usage
///
/// ```swift
/// @Generable
/// struct MedicalSummary {
///     var diagnosis: String
///     var confidence: Double
/// }
///
/// let session: LLMFoundationModelsSession = runner(
///     with: LLMFoundationModelsSchema()
/// )
///
/// // Append user message, then generate a complete value:
/// await MainActor.run { session.context.append(userInput: "Summarize the diagnosis.") }
/// let summary = try await session.generate(generating: MedicalSummary.self)
/// ```
@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
extension LLMFoundationModelsSession {
    /// Streams partial values of a `@Generable` type during generation.
    ///
    /// Each yielded value is a `T.PartiallyGenerated` snapshot — the partially populated
    /// representation of the final `T`. Use ``generate(generating:)`` if you only need the final result.
    ///
    /// The generation is scheduled on the platform's queue, like `generate()`. It is stopped by ``cancel()``,
    /// in which case the stream throws a `CancellationError`, and by dropping the returned stream.
    ///
    /// - Parameter type: The `@Generable` type to generate.
    /// - Returns: An `AsyncThrowingStream` of progressively more complete partial values. Errors, such as
    ///   ``LLMFoundationModelsError/missingPrompt``, are thrown by the stream.
    public func streamStructured<T: Generable>(
        generating type: T.Type
    ) async throws -> AsyncThrowingStream<T.PartiallyGenerated, any Error> where T.PartiallyGenerated: Sendable {
        try self.submitStructured(generating: type) { $0.content }
    }

    /// Generates structured output and returns the final complete value.
    ///
    /// The generation is scheduled on the platform's queue, like `generate()`. It is stopped by ``cancel()``
    /// and by cancelling the calling `Task`, in which case a `CancellationError` is thrown.
    ///
    /// - Parameter type: The `@Generable` type to generate.
    /// - Returns: The fully-generated value of type `T`.
    public func generate<T: Generable>(
        generating type: T.Type
    ) async throws -> T {
        let contents = try self.submitStructured(generating: type, requiresCompleteValue: true) { $0.rawContent }

        var finalContent: GeneratedContent?
        for try await content in contents {
            finalContent = content
        }
        // If the calling task is cancelled, the stream ends without an error, and possibly with an incomplete value.
        try Task.checkCancellation()

        guard let finalContent else {
            throw CancellationError()
        }
        return try T(finalContent)
    }


    /// Schedules a structured output generation on the platform's queue.
    ///
    /// - Parameters:
    ///   - type: The `@Generable` type to generate.
    ///   - requiresCompleteValue: Whether the generation fails if the final output can't be decoded into the `type`.
    ///   - transform: Maps the snapshots of the framework to the values of the returned stream.
    private func submitStructured<T: Generable, Output: Sendable>(
        generating type: T.Type,
        requiresCompleteValue: Bool = false,
        transform: @escaping @Sendable (LanguageModelSession.ResponseStream<T>.Snapshot) -> Output
    ) throws -> AsyncThrowingStream<Output, any Error> {
        try self.platform.queue.submit(yielding: Output.self) { continuation in
            let continuationObserver = ContinuationObserver(track: continuation)

            await self.continuationHolder.withContinuationHold(continuation: continuation) {
                do {
                    try await self.ensureSessionReady()
                    try await self.streamStructured(
                        generating: type,
                        requiresCompleteValue: requiresCompleteValue,
                        into: continuationObserver,
                        transform: transform
                    )
                    continuation.finish()
                } catch where continuationObserver.isCancelled || error is CancellationError {
                    Self.logger.warning("SpeziLLMFoundationModels: Structured output generation cancelled by the user.")
                    await MainActor.run {
                        self.abandonTurn()
                        self.state = .ready
                    }
                    continuation.finish(throwing: CancellationError())
                } catch {
                    Self.logger.error("SpeziLLMFoundationModels: Structured output generation failed: \(error)")
                    let wrappedError = Self.structuredOutputError(for: error)
                    await MainActor.run {
                        if wrappedError != .missingPrompt {
                            self.abandonTurn()
                        }
                        self.state = .error(error: wrappedError)
                    }
                    continuation.finish(throwing: wrappedError)
                }
            }
        }
    }

    private func streamStructured<T: Generable, Output: Sendable>(
        generating type: T.Type,
        requiresCompleteValue: Bool,
        into continuationObserver: ContinuationObserver<Output, any Error>,
        transform: @Sendable (LanguageModelSession.ResponseStream<T>.Snapshot) -> Output
    ) async throws {
        if continuationObserver.isCancelled {
            throw CancellationError()
        }

        let (session, turn) = try await self.beginTurn()
        await MainActor.run {
            self.state = .generating
        }

        let stream = session.streamResponse(
            to: turn.prompt.content,
            generating: type,
            includeSchemaInPrompt: self.schema.parameters.includeSchemaInPrompt,
            options: self.schema.parameters.generationOptions
        )

        var finalContent: GeneratedContent?
        for try await snapshot in stream {
            // A stream that was dropped before this job started is only noticed when yielding.
            if case .terminated = continuationObserver.continuation.yield(transform(snapshot)) {
                throw CancellationError()
            }
            finalContent = snapshot.rawContent
        }

        if continuationObserver.isCancelled {
            throw CancellationError()
        }

        guard let finalContent else {
            throw LLMFoundationModelsError.structuredOutputDecodingFailed(underlying: "The model returned no content")
        }
        if requiresCompleteValue {
            _ = try T(finalContent)
        }

        await MainActor.run {
            self.completeTurn(turn, reply: finalContent.jsonString)
            self.state = .ready
        }
    }

    private static func structuredOutputError(for error: any Error) -> LLMFoundationModelsError {
        error as? LLMFoundationModelsError ?? .structuredOutputDecodingFailed(underlying: String(describing: error))
    }
}
#endif
