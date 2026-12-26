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
import SpeziChat
import SpeziLLM


extension LLMFoundationModelsSession {
    @discardableResult
    public func generate() async throws -> AsyncThrowingStream<String, any Error> {
        if await self.context.isEmpty {
            if let instructions = self.schema.parameters.instructions {
                await MainActor.run {
                    self.context.append(systemMessage: instructions)
                }
            }
        }

        return try self.platform.queue.submit { continuation in
            let continuationObserver = ContinuationObserver(track: continuation)
            defer {
                continuationObserver.continuation.finish()
            }

            await self.continuationHolder.withContinuationHold(continuation: continuation) {
                if continuationObserver.isCancelled {
                    Self.logger.warning("SpeziLLMFoundationModels: Generation cancelled by the user.")
                    return
                }

                do {
                    try await self.ensureSessionReady()
                } catch {
                    await self.finishGenerationWithError(
                        LLMFoundationModelsError.generationFailed(underlying: String(describing: error)),
                        on: continuation
                    )
                    return
                }

                await self._generate(with: continuationObserver)
            }
        }
    }

    // swiftlint:disable:next function_body_length cyclomatic_complexity
    private func _generate(with continuationObserver: ContinuationObserver<String, any Error>) async {
        if continuationObserver.isCancelled {
            Self.logger.warning("SpeziLLMFoundationModels: Generation cancelled by the user.")
            return
        }

        await MainActor.run {
            self.state = .generating
        }

#if canImport(FoundationModels)
        guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else {
            await self.finishGenerationWithError(
                LLMFoundationModelsError.frameworkUnavailable,
                on: continuationObserver.continuation
            )
            return
        }

        do {
            let (session, turn) = try await self.beginTurn()

            let stream = session.streamResponse(
                to: turn.prompt.content,
                generating: String.self,
                options: self.schema.parameters.generationOptions
            )

            var fullResponse = ""
            for try await snapshot in stream {
                if continuationObserver.isCancelled {
                    throw CancellationError()
                }

                let currentText = snapshot.content
                let delta: String
                if currentText.count > fullResponse.count {
                    delta = String(currentText[currentText.index(currentText.startIndex, offsetBy: fullResponse.count)...])
                } else {
                    delta = ""
                }

                if !delta.isEmpty {
                    continuationObserver.continuation.yield(delta)

                    if self.schema.injectIntoContext {
                        await MainActor.run {
                            self.context.append(assistantOutput: delta)
                        }
                    }
                }

                fullResponse = currentText
            }

            if continuationObserver.isCancelled {
                throw CancellationError()
            }

            await MainActor.run {
                if self.schema.injectIntoContext {
                    self.context.completeAssistantStreaming()
                }
                self.completeTurn(turn, reply: fullResponse)
                self.state = .ready
            }
            continuationObserver.continuation.finish()
        } catch LLMFoundationModelsError.missingPrompt {
            await self.finishGenerationWithError(LLMFoundationModelsError.missingPrompt, on: continuationObserver.continuation)
        } catch where continuationObserver.isCancelled || error is CancellationError {
            Self.logger.warning("SpeziLLMFoundationModels: Generation cancelled by the user.")
            await MainActor.run {
                if self.schema.injectIntoContext {
                    self.context.completeAssistantStreaming()
                }
                self.abandonTurn()
                self.state = .ready
            }
            continuationObserver.continuation.finish(throwing: CancellationError())
        } catch {
            Self.logger.error("SpeziLLMFoundationModels: Generation failed: \(error)")
            await self.abandonTurn()
            await self.finishGenerationWithError(
                LLMFoundationModelsError.generationFailed(underlying: String(describing: error)),
                on: continuationObserver.continuation
            )
        }
#else
        await self.finishGenerationWithError(
            LLMFoundationModelsError.frameworkUnavailable,
            on: continuationObserver.continuation
        )
#endif
    }
}
