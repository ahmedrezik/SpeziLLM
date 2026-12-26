//
// This source file is part of the Stanford Spezi open source project
//
// SPDX-FileCopyrightText: 2026 Stanford University and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

@testable import SpeziLLM
import Testing


@Suite("LLM Inference Queue")
struct LLMInferenceQueueTests {
    private actor Log {
        private(set) var events: [String] = []

        func append(_ event: String) {
            events.append(event)
        }
    }

    @Test("Work with different output types shares the queue's concurrency limit")
    func sharedConcurrencyLimit() async throws {
        let queue = LLMInferenceQueue<String>(maxConcurrentTasks: 1)
        let log = Log()

        let texts = try queue.submit { continuation in
            await log.append("text started")
            try? await Task.sleep(for: .milliseconds(50))
            continuation.yield("text")
            await log.append("text finished")
            continuation.finish()
        }
        let numbers = try queue.submit(yielding: Int.self) { continuation in
            await log.append("number started")
            continuation.yield(42)
            continuation.finish()
        }

        let runner = Task { try await queue.runQueue() }
        defer {
            queue.shutdown()
            runner.cancel()
        }

        #expect(try await numbers.reduce(into: []) { $0.append($1) } == [42])
        #expect(try await texts.reduce(into: []) { $0.append($1) } == ["text"])
        #expect(await log.events == ["text started", "text finished", "number started"])
    }

    @Test("Cancelling a session stops streams of any output type")
    func cancelNonTextStream() async throws {
        let (stream, continuation) = AsyncThrowingStream<Int, any Error>.makeStream()
        let observer = ContinuationObserver(track: continuation)
        let holder = LLMInferenceQueueContinuationHolder()
        _ = holder.add(continuation)

        holder.cancelAll()

        #expect(observer.isCancelled)
        await #expect(throws: CancellationError.self) {
            for try await _ in stream {}
        }
    }
}
