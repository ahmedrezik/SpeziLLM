//
// This source file is part of the Stanford Spezi open source project
//
// SPDX-FileCopyrightText: 2026 Stanford University and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

import SpeziLLM
@testable import SpeziLLMFoundationModels
import Testing


@Suite("Foundation Models Context Tracker")
struct LLMFoundationModelsContextTrackerTests {
    private typealias Tracker = LLMFoundationModelsContextTracker

    private static let instructions = "Be brief."

    private let hello = LLMContextEntity(role: .user, content: "Hello")
    private let helloReply = LLMContextEntity(role: .assistant(), content: "Hi there")
    private let question = LLMContextEntity(role: .user, content: "How are you?")


    /// A tracker whose framework session answered the last user message of the context.
    private func tracker(answering context: LLMContext, reply: String, contextAfterwards: LLMContext? = nil) throws -> Tracker {
        var tracker = Tracker()
        let turn = try #require(tracker.nextTurn(for: context, instructions: Self.instructions))
        tracker.complete(turn, reply: reply, in: contextAfterwards ?? context)
        return tracker
    }

    @Test("Existing history seeds the first session, including the original replies")
    func existingHistory() throws {
        let turn = try #require(Tracker().nextTurn(for: [hello, helloReply, question], instructions: nil))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello", "Hi there"])
        #expect(turn.history.map(\.role) == [.user, .assistant])
        #expect(turn.prompt.content == "How are you?")
    }

    @Test("A growing context continues the session, whether or not replies are injected", arguments: [true, false])
    func continuesSession(injectIntoContext: Bool) throws {
        let answered = injectIntoContext ? [hello, helloReply] : [hello]
        var tracker = try tracker(answering: [hello], reply: helloReply.content, contextAfterwards: answered)

        let second = try #require(tracker.nextTurn(for: answered + [question], instructions: Self.instructions))
        #expect(!second.requiresNewSession)
        #expect(second.history.map(\.content) == ["Hello", "Hi there"])

        tracker.complete(second, reply: "Fine", in: answered + [question])
        let third = try #require(tracker.nextTurn(
            for: answered + [question, .init(role: .user, content: "Great")],
            instructions: Self.instructions
        ))
        #expect(!third.requiresNewSession)
        #expect(third.history.map(\.content) == ["Hello", "Hi there", "How are you?", "Fine"])
    }

    @Test("A reply that the app appends to the context itself continues the session")
    func replyAppendedLater() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content)
        let turn = try #require(tracker.nextTurn(for: [hello, helloReply, question], instructions: Self.instructions))

        #expect(!turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello", "Hi there"])
    }

    @Test("Replacing an earlier message requires a new session, without the outdated reply")
    func editedMessage() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content)
        let edited = LLMContextEntity(role: .user, content: "Good evening", id: hello.id)
        let turn = try #require(tracker.nextTurn(for: [edited, question], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Good evening"])
    }

    @Test("An edited reply requires a new session")
    func editedReply() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content, contextAfterwards: [hello, helloReply])
        let edited = LLMContextEntity(role: .assistant(), content: "Welcome", id: helloReply.id)
        let turn = try #require(tracker.nextTurn(for: [hello, edited, question], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello", "Welcome"])
    }

    @Test("Clearing and refilling the context requires a new session, even if the text is identical")
    func clearedAndRefilled() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content)
        let refilled = LLMContextEntity(role: .user, content: hello.content)
        let turn = try #require(tracker.nextTurn(for: [refilled, question], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello"])
    }

    @Test("Removing an injected reply regenerates it in a new session")
    func removedReply() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content, contextAfterwards: [hello, helloReply])
        let turn = try #require(tracker.nextTurn(for: [hello], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.isEmpty)
        #expect(turn.prompt.content == "Hello")
    }

    @Test("An earlier user message that was never answered requires a new session")
    func unansweredMessage() throws {
        let tracker = try tracker(answering: [hello], reply: helloReply.content)
        let followUp = LLMContextEntity(role: .user, content: "Hello?")
        let turn = try #require(tracker.nextTurn(for: [hello, question, followUp], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello", "Hi there", "How are you?"])
        #expect(turn.prompt.content == "Hello?")
    }

    @Test("There is no turn without an unanswered user message")
    func noUnansweredMessage() throws {
        #expect(Tracker().nextTurn(for: [], instructions: Self.instructions) == nil)
        #expect(Tracker().nextTurn(for: [hello, helloReply], instructions: nil) == nil)

        let tracker = try tracker(answering: [hello], reply: helloReply.content)
        #expect(tracker.nextTurn(for: [hello], instructions: Self.instructions) == nil)
    }

    @Test("Instructions are only used once, and changing them requires a new session")
    func instructions() throws {
        let system = LLMContextEntity(role: .system, content: Self.instructions)
        let tracker = try tracker(answering: [system, hello], reply: helloReply.content)
        #expect(tracker.instructions == [Self.instructions])

        let unchanged = try #require(tracker.nextTurn(for: [system, hello, question], instructions: Self.instructions))
        #expect(!unchanged.requiresNewSession)

        let extra = LLMContextEntity(role: .system, content: "Answer in German.")
        let changed = try #require(tracker.nextTurn(for: [system, extra, hello, question], instructions: Self.instructions))
        #expect(changed.requiresNewSession)
        #expect(changed.instructions == [Self.instructions, "Answer in German."])
        #expect(changed.history.map(\.content) == ["Hello", "Hi there"])
    }

    @Test("After a failed or cancelled turn, a new session keeps the replies that aren't in the context")
    func invalidated() throws {
        var tracker = try tracker(answering: [hello], reply: helloReply.content)
        tracker.invalidate()
        let turn = try #require(tracker.nextTurn(for: [hello, question], instructions: Self.instructions))

        #expect(turn.requiresNewSession)
        #expect(turn.history.map(\.content) == ["Hello", "Hi there"])
        #expect(turn.prompt.content == "How are you?")
    }

    @Test("A session prepared during setup is used for a new conversation, but not for existing history")
    func preparedSession() throws {
        var tracker = Tracker()
        let prepared = tracker.prepareSession(instructions: Self.instructions)
        #expect(prepared.instructions == [Self.instructions])
        #expect(prepared.messages.isEmpty)

        let new = try #require(tracker.nextTurn(for: [hello], instructions: Self.instructions))
        #expect(!new.requiresNewSession)
        let existing = try #require(tracker.nextTurn(for: [hello, helloReply, question], instructions: Self.instructions))
        #expect(existing.requiresNewSession)
    }
}
