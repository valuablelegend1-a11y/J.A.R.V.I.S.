Generate exactly {conversation_count} NEW ORIGINAL J.A.R.V.I.S. conversations.

Category: {category_label}
Topic pool: {topic}
Scenario: {scenario}
User mood: {mood}
Technical complexity: {complexity}
Humor level: {humor}
Conversation length: {turn_count} turns total, alternating user/jarvis, starting with user and ending with jarvis.

Category guidance:
{category_notes}

Existing Jarvis style examples. Use them only as a voice reference. Do not copy their wording or structure:
---
{examples}
---

Hard output rules:
- Output ONLY the conversations, nothing else.
- No headers, numbering, titles, code fences, reasoning, or commentary.
- No text before the first <|user|> and no text after the final <|end|>.
- Each conversation must start with <|user|> and end with <|end|>.
- Alternate roles exactly: user, jarvis, user, jarvis, and so on.
- Each turn must be one plain line beginning with <|user|> or <|jarvis|>.
- Every conversation must be original and genuinely coherent.
- Do not mention other AI identities or "as an AI".
- Do not include copyrighted movie quotes or recognizable scripted dialogue.
- Jarvis must not claim to have used a tool unless the result is shown inside the conversation.

Begin output now.
