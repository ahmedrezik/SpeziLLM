//
// This source file is part of the Stanford Spezi open source project
//
// SPDX-FileCopyrightText: 2026 Stanford University and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

import Foundation
import SpeziLLM


/// Tracks which part of an `LLMContext` the underlying `LanguageModelSession` already holds.
///
/// Before each generation, ``nextTurn(for:instructions:)`` compares the current context against what the framework session holds,
/// and decides whether that session can be continued or has to be replaced by one that is seeded with the context's history.
///
/// This type deliberately doesn't depend on `FoundationModels`, so that it can be tested without the on-device model.
struct LLMFoundationModelsContextTracker: Sendable {
    /// A message of the conversation, as held by the framework session.
    struct Message: Equatable, Sendable {
        enum Role: Sendable {
            case user
            case assistant
        }

        /// The identifier of the matching context entity.
        ///
        /// `nil` for a reply that the framework session holds but that hasn't been seen in the context,
        /// which is the regular case if `injectIntoContext` is disabled.
        let id: UUID?
        let role: Role
        let content: String
    }

    /// The input of a single generation.
    struct Turn: Equatable, Sendable {
        let instructions: [String]
        /// The conversation before the ``prompt``.
        let history: [Message]
        let prompt: Message
        /// Whether a new framework session, seeded with the ``instructions`` and the ``history``, is required.
        let requiresNewSession: Bool
    }


    private(set) var instructions: [String] = []
    private(set) var messages: [Message] = []
    private var needsNewSession = true


    /// Determines the next generation, based on the current context.
    ///
    /// - Parameters:
    ///   - context: The current context of the session.
    ///   - schemaInstructions: The instructions configured in the schema.
    /// - Returns: The next turn, or `nil` if the context has no unanswered user message.
    func nextTurn(for context: LLMContext, instructions schemaInstructions: String?) -> Turn? {
        guard let promptIndex = context.lastIndex(where: { $0.role == .user }),
              let prompt = Message(context[promptIndex]),
              !context[promptIndex...].contains(where: { $0.complete && Message($0)?.role == .assistant }) else {
            return nil
        }

        let instructions = Self.instructions(in: context, schemaInstructions: schemaInstructions)
        var requiresNewSession = needsNewSession || instructions != self.instructions
        var inSync = true
        var held = messages[...]
        var history: [Message] = []

        for entry in context[..<promptIndex].compactMap({ Message($0) }) {
            if inSync {
                if entry.role == .user, let reply = held.first, reply.id == nil {
                    history.append(reply)
                    held.removeFirst()
                }
                inSync = held.popFirst()?.matches(entry) ?? false
            }
            history.append(entry)
        }

        if inSync {
            if let reply = held.first, reply.id == nil {
                history.append(reply)
                held.removeFirst()
            }
            if held.first == prompt, held.dropFirst().allSatisfy({ $0.id == nil }), instructions == self.instructions {
                return nil // already answered, and nothing changed since
            }
            inSync = held.isEmpty
        }

        requiresNewSession = requiresNewSession || !inSync
        return Turn(instructions: instructions, history: history, prompt: prompt, requiresNewSession: requiresNewSession)
    }

    /// Records that the framework session answered the turn.
    ///
    /// - Parameters:
    ///   - turn: The turn that was answered.
    ///   - reply: The full reply of the model.
    ///   - context: The current context, used to find the reply if it was injected.
    mutating func complete(_ turn: Turn, reply: String, in context: LLMContext) {
        let hiddenReply = Message(id: nil, role: .assistant, content: reply)
        let nextEntry = context
            .drop { $0.id != turn.prompt.id }
            .dropFirst()
            .first
            .flatMap { Message($0) }

        instructions = turn.instructions
        messages = turn.history + [turn.prompt]
        if let nextEntry, hiddenReply.matches(nextEntry) {
            messages.append(nextEntry)
        } else {
            messages.append(hiddenReply)
        }
        needsNewSession = false
    }

    /// Records that the framework session must not be used anymore, e.g. as a generation failed or was cancelled midway.
    ///
    /// The messages of the completed turns are kept, so that the next session can be seeded with replies that aren't part of the context.
    mutating func invalidate() {
        needsNewSession = true
    }

    /// Records that a framework session is created ahead of the first turn, seeded with the returned instructions and messages.
    mutating func prepareSession(instructions schemaInstructions: String?) -> (instructions: [String], messages: [Message]) {
        if instructions.isEmpty {
            instructions = Self.instructions(in: [], schemaInstructions: schemaInstructions)
        }
        needsNewSession = false
        return (instructions, messages)
    }


    /// The schema's instructions followed by the context's system messages.
    ///
    /// The session also adds the schema's instructions to an empty context as a system message, hence duplicates are dropped.
    private static func instructions(in context: LLMContext, schemaInstructions: String?) -> [String] {
        let systemMessages = context.filter { $0.role == .system }.map(\.content)
        return ([schemaInstructions].compactMap(\.self) + systemMessages).reduce(into: []) { instructions, instruction in
            if !instructions.contains(instruction) {
                instructions.append(instruction)
            }
        }
    }
}


extension LLMFoundationModelsContextTracker.Message {
    /// Creates a message from a context entity, or `nil` if the entity isn't a user message or a textual reply.
    init?(_ entity: LLMContextEntity) {
        switch entity.role {
        case .user:
            self.init(id: entity.id, role: .user, content: entity.content)
        case .assistant(let toolCalls) where toolCalls.isEmpty:
            self.init(id: entity.id, role: .assistant, content: entity.content)
        case .assistant, .system, .tool:
            return nil
        }
    }

    /// Whether this held message represents the given message of the context.
    ///
    /// Identifiers are compared as well, so that clearing and refilling a context counts as a new conversation.
    fileprivate func matches(_ entry: Self) -> Bool {
        role == entry.role && content == entry.content && (id == nil || id == entry.id)
    }
}
