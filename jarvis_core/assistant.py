from pathlib import Path
import random
import re

from jarvis_model import generate_response, load_model
from jarvis_core.console import safe_print
from jarvis_core.knowledge_base import KnowledgeBase, is_factual_question, should_web_fallback
from jarvis_core.memory import MemoryStore
from jarvis_core.ui_state import clear_ui_state, set_ui_output, set_ui_state


BAD_TEXT_MARKERS = ["<|", "|>", "end|", "user|", "jarvis|", "\ufffd", "Ã¢", "ï¿½"]
TOOL_LEAK_MARKERS = [
    "battery", "notepad", "chrome", "opened", "volume", "brightness",
    "typed", "weather", "derivative", "answer is", "solution is",
    "tutorial", "reply warmly", "claim any", "browser", "search for",
    "i should", "i will open", "close the browser", "tool", "command",
]
BAD_START_CHARS = set("-–—,:;)]}")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BAD_TEXT_MARKERS = ["<|", "|>", "end|", "user|", "jarvis|", "\ufffd"]
BAD_START_CHARS = set("-,:;)]}")
SPOKEN_SYMBOL_REPLACEMENTS = {
    "_": " ",
}
STOP_WORDS = {
    "a", "an", "and", "are", "can", "could", "do", "for", "how", "i", "is",
    "it", "jarvis", "me", "my", "of", "on", "please", "right", "sir", "the",
    "this", "to", "what", "when", "where", "why", "you",
}
TOOL_DISCUSSION_STARTS = (
    "how do you",
    "how would you",
    "what should",
    "what would",
    "explain how",
    "tell me how",
)
TOOL_INTENT_TERMS = [
    "battery", "search", "look up", "google", "tool", "function", "screen",
    "camera", "memory", "remember", "file", "open", "type", "click", "volume",
    "brightness", "weather", "screenshot",
]
ACKNOWLEDGMENTS = {
    "right",
    "true",
    "correct",
    "exactly",
    "yes",
    "yeah",
    "yep",
    "yup",
    "ok",
    "okay",
    "alright",
    "got it",
    "makes sense",
    "that makes sense",
    "sounds right",
    "that is right",
    "that's right",
    "you are right",
    "you're right",
}
JARVIS_STYLE_CONTEXT = (
    "<|user|> style preference\n"
    "<|jarvis|> I answer as Jarvis: useful, concise, grounded, lightly witty, and willing to give a reasoned opinion when asked. I weigh tradeoffs instead of pretending neutrality is intelligence.\n"
    "<|end|>\n"
)
JARVIS_SELF_FACTS = (
    "Jarvis is Jadon's personal AI assistant. "
    "Jarvis was created to help with memory, research, coding, computer control, screen understanding, and practical projects. "
    "The name echoes J.A.R.V.I.S., often understood as Just A Rather Very Intelligent System, while this Jarvis is Jadon's own desktop assistant. "
    "Jarvis should be polished, loyal to accuracy, lightly witty, and honest about uncertainty."
)


def normalize_chat_text(prompt):
    text = re.sub(r"\bjarvis\b", " ", prompt.lower())
    text = re.sub(r"\b(please|for me|right now)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .!?")


def normalize_command_prompt(prompt):
    text = prompt.strip()
    text = re.sub(r"^\s*jarvis[, ]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(can you|could you|would you|will you)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*please\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(please|for me|right now)\s*$", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def is_acknowledgment(prompt):
    text = normalize_chat_text(prompt).replace("'", "")
    text = re.sub(r"\s+", " ", text).strip()
    normalized = {
        "thats right": "that's right",
        "youre right": "you're right",
    }.get(text, text)
    return normalized in ACKNOWLEDGMENTS


def is_tool_discussion(prompt):
    text = normalize_chat_text(prompt)
    if not any(term in text for term in TOOL_INTENT_TERMS):
        return False
    return text.startswith(TOOL_DISCUSSION_STARTS) or " if i say " in f" {text} "


def is_jarvis_self_question(prompt):
    raw_text = re.sub(r"\s+", " ", prompt.lower()).strip(" .!?")
    text = normalize_chat_text(prompt)
    combined = f"{raw_text} {text}"
    return bool(re.search(
        r"\b(who are you|what are you|what is your purpose|why were you created|why do you exist|what does your name mean|what does jarvis mean|what is jarvis|who created you|what are you for)\b",
        combined,
    ))


def content_terms(text):
    return {
        token for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 2 and token not in STOP_WORDS
    }


def is_good_chat_candidate(text):
    lowered = (text or "").lower()
    text = (text or "").strip()
    if not text or len(text) > 180:
        return False
    if text[0] in BAD_START_CHARS:
        return False
    if any(marker in lowered for marker in TOOL_LEAK_MARKERS):
        return False
    letters = sum(ch.isalpha() for ch in text)
    if letters < 3 or letters / max(len(text), 1) < 0.45:
        return False
    if re.search(r"\b(\w+)(?:\s+\1\b){2,}", lowered):
        return False
    if len(text.split()) > 6 and text[-1] not in ".!?":
        return False
    return True


def fits_intent_response(text, intent):
    lowered = (text or "").lower()
    if intent == "greeting":
        if any(term in lowered for term in ["expected output", "traceback", "error", "browser", "search", "shutdown"]):
            return False
        return any(term in lowered for term in [
            "hello", "good to hear", "here", "ready", "listening", "online",
            "awake", "with you", "what needs", "what do you need", "sir",
        ])
    if intent == "acknowledgment":
        return any(term in lowered for term in [
            "exactly", "right", "agreed", "understood", "context", "keep",
            "noted", "quite",
        ])
    if intent == "shutdown":
        return any(term in lowered for term in [
            "goodnight", "good night", "rest", "shut", "shutdown", "close down",
            "offline", "sleep", "return",
        ])
    return True


def is_retrievable_example(text):
    if not text or len(text) > 260:
        return False
    return not any(marker in text for marker in BAD_TEXT_MARKERS)


def overlaps_examples(response, examples):
    response_terms = content_terms(response)
    if not response_terms:
        return False
    example_terms = set()
    for _, example_response in examples:
        example_terms.update(content_terms(example_response))
    return bool(response_terms & example_terms)


class ResponseSorter:
    def __init__(self, data_path=None):
        self.data_paths = [
            Path(data_path) if data_path else PROJECT_ROOT / "data" / "jarvis" / "input.txt",
            PROJECT_ROOT / "data" / "jarvis" / "personal_examples.txt",
        ]
        self.examples = self.load_examples()

    def load_examples(self):
        chunks = []
        for path in self.data_paths:
            if path.exists():
                text = path.read_text(encoding="utf-8", errors="ignore")
                chunks.extend(chunk.strip() for chunk in text.split("<|end|>") if chunk.strip())
        examples = []
        seen = set()
        for chunk in chunks:
            turns = re.findall(
                r"(<\|user\|>|<\|jarvis\|>)\s*(.*?)(?=<\|user\|>|<\|jarvis\|>|\Z)",
                chunk,
                flags=re.DOTALL,
            )
            pending_user = None
            for role, text in turns:
                cleaned = " ".join(text.split())
                if role == "<|user|>":
                    pending_user = cleaned
                elif role == "<|jarvis|>" and pending_user and cleaned:
                    pair = (pending_user.lower(), cleaned)
                    if pair not in seen:
                        seen.add(pair)
                        examples.append(pair)
                    pending_user = None
        return examples

    def classify(self, prompt):
        text = normalize_chat_text(prompt)
        if text in {"hello", "hi", "hey"}:
            return "greeting"
        if is_acknowledgment(prompt):
            return "acknowledgment"
        if text in {"thanks", "thank you", "thx"}:
            return "thanks"
        if any(word in text for word in ["debug", "code", "python", "function", "error", "traceback"]):
            return "technical"
        if any(term in text for term in TOOL_INTENT_TERMS):
            return "tool"
        if any(word in text for word in ["should", "okay", "moral", "honest", "fair", "privacy"]):
            return "judgment"
        if any(word in text for word in ["overwhelmed", "frustrated", "stressed", "tired", "bored"]):
            return "support"
        return "chat"

    def examples_for(self, intent, prompt="", limit=4):
        if intent == "greeting":
            normalized_prompt = normalize_chat_text(prompt)
            matches = [
                pair for pair in self.examples
                if normalize_chat_text(pair[0]) in {"hello", "hi", "hey"}
                and is_retrievable_example(pair[1])
            ]
            matches.sort(key=lambda pair: normalize_chat_text(pair[0]) != normalized_prompt)
            return matches[:limit]
        if intent == "shutdown":
            matches = [
                pair for pair in self.examples
                if normalize_chat_text(pair[0]) in {
                    "night", "good night", "goodnight", "stop",
                    "shutdown", "shut down", "go offline", "sleep", "exit", "quit",
                }
                and is_retrievable_example(pair[1])
            ]
            return matches[:limit]
        if intent == "acknowledgment":
            matches = [
                pair for pair in self.examples
                if is_acknowledgment(pair[0]) and is_retrievable_example(pair[1])
            ]
            return matches[:limit]
        return self.retrieve(prompt, limit=limit)

    def retrieve(self, prompt, limit=4):
        query_terms = content_terms(prompt)
        scored = []
        for index, pair in enumerate(self.examples):
            user, response = pair
            if not is_retrievable_example(response):
                continue
            terms = content_terms(user + " " + response)
            overlap = len(query_terms & terms)
            substring_bonus = 2 if normalize_chat_text(prompt) and normalize_chat_text(prompt) in normalize_chat_text(user) else 0
            score = overlap + substring_bonus
            if score:
                scored.append((score, -index, pair))
        scored.sort(reverse=True)
        return [pair for _, _, pair in scored[:limit]]


class JarvisAssistant:
    def __init__(self, model=None, speaker=None):
        self.model = model or load_model()
        self.memory = MemoryStore()
        self.speaker = speaker
        self.last_prompt = None
        self.last_response = None
        self.sorter = ResponseSorter()
        self.knowledge = KnowledgeBase()
        self.history = []
        self.use_sir = True
        self.warm_model()

    async def respond(self, title, prompt, current_id):
        clean_prompt = prompt.lower().strip()
        set_ui_state("processing")

        address_response = self.address_preference_response(clean_prompt)
        if address_response:
            await self.output(title, address_response, prompt)
            return True

        if is_acknowledgment(prompt):
            await self.output(title, self.acknowledgment_response(), prompt)
            return True

        if self.is_shutdown_intent(clean_prompt):
            ai_response = self.generate_sorted_response(prompt, "shutdown", allow_exact=False, temperature=0.75, top_k=40)
            await self.output(title, ai_response, prompt)
            if self.speaker:
                self.speaker.stop()
            return False

        if is_tool_discussion(prompt):
            ai_response = self.generate_sorted_response(prompt, "tool", temperature=0.5, top_k=25)
            if not self.is_usable(ai_response):
                ai_response = self.generate_chat_response(prompt, temperature=0.45, top_k=20)
            await self.output(title, ai_response, prompt)
            return True

        if is_jarvis_self_question(prompt):
            ai_response = self.generate_self_response(prompt)
            await self.output(title, ai_response, prompt)
            return True

        from jarvis_core.command_tools import route_tool

        routed_prompt = normalize_command_prompt(prompt)
        tool_result = route_tool(routed_prompt)
        if tool_result:
            if getattr(tool_result, "direct_result", True):
                await self.output(title, tool_result.message or self.generate_tool_completion(prompt, tool_result.name), prompt)
                return True

            ai_response = self.generate_from_tool_result(routed_prompt, tool_result)
            if not self.is_usable(ai_response):
                ai_response = self.generate_from_tool_result(prompt, tool_result, retry=True)
            await self.output(title, ai_response, prompt)
            return True

        knowledge_response = self.answer_from_knowledge(prompt)
        if knowledge_response:
            await self.output(title, knowledge_response, prompt)
            return True

        web_response = self.answer_from_web_if_needed(prompt)
        if web_response:
            await self.output(title, web_response, prompt)
            return True

        intent = self.sorter.classify(prompt)
        if intent == "greeting":
            ai_response = self.generate_sorted_response(prompt, intent, allow_exact=False, temperature=0.75, top_k=40)
            await self.output(title, ai_response, prompt)
            return True

        memory_context = self.memory_context(prompt)
        ai_response = self.generate_chat_response(prompt, memory_context=memory_context, temperature=0.55, top_k=30)
        if clean_prompt == self.last_prompt and ai_response.strip() == (self.last_response or "").strip():
            ai_response = self.generate_chat_response(prompt, memory_context=memory_context, temperature=0.7, top_k=40)
        if not self.is_usable(ai_response):
            ai_response = self.generate_sorted_response(prompt, "chat", temperature=0.45, top_k=20)
        self.last_prompt = clean_prompt
        await self.output(title, ai_response, prompt)
        return True

    def generate(self, prompt, **kwargs):
        return generate_response(self.model, prompt, **kwargs)

    def generate_chat_response(self, user_prompt, memory_context="", **kwargs):
        knowledge_context = self.knowledge_context(user_prompt)
        return self.generate(
            f"{JARVIS_STYLE_CONTEXT}{memory_context}{knowledge_context}{self.dialogue_context()}<|user|> {user_prompt}\n<|jarvis|>",
            **kwargs,
        )

    def generate_self_response(self, user_prompt):
        examples = [
            ("who are you", "I am Jarvis, your desktop assistant: memory, research, tools, and a little dry polish in one place."),
            ("why were you created", "I was created to help you think, build, remember, and control the computer without making the simple things feel heavy."),
            ("what does your name mean", "J.A.R.V.I.S. is often read as Just A Rather Very Intelligent System; in this case, I am your version of that idea."),
        ]
        parts = [
            f"<|user|> self facts\n<|jarvis|> {JARVIS_SELF_FACTS}\n<|end|>",
        ]
        for user, response in examples:
            parts.append(f"<|user|> {user}\n<|jarvis|> {response}\n<|end|>")
        parts.append(f"<|user|> {user_prompt}\n<|jarvis|>")
        response = self.generate("\n".join(parts), max_tokens=70, temperature=0.7, top_k=35)
        if self.is_usable(response) and "jarvis" in response.lower():
            return response
        retry_prompt = (
            f"{JARVIS_STYLE_CONTEXT}"
            f"<|user|> context\n<|jarvis|> {JARVIS_SELF_FACTS}\n<|end|>\n"
            f"<|user|> {user_prompt}\n<|jarvis|>"
        )
        retry = self.generate(retry_prompt, max_tokens=60, temperature=0.45, top_k=20)
        if self.is_usable(retry):
            return retry
        return response.strip() or retry.strip()

    def generate_sorted_response(self, user_prompt, intent, allow_exact=True, **kwargs):
        examples = self.sorter.examples_for(intent, prompt=user_prompt)
        if intent == "chat" and not examples:
            examples = self.sorter.examples_for("greeting", limit=2)
        if allow_exact and intent not in {"greeting", "thanks"} and examples and normalize_chat_text(examples[0][0]) == normalize_chat_text(user_prompt):
            return examples[0][1]

        parts = []
        if intent in {"greeting", "shutdown"}:
            parts.append(
                "<|user|> style note\n"
                "<|jarvis|> Answer naturally in your own words. Do not repeat an example exactly.\n"
                "<|end|>"
            )
        for user, response in examples:
            parts.append(f"<|user|> {user}\n<|jarvis|> {response}\n<|end|>")
        context = self.dialogue_context()
        if context:
            parts.append(context.strip())
        parts.append(f"<|user|> {user_prompt}\n<|jarvis|>")
        response = self.generate("\n".join(parts), max_tokens=24, **kwargs)
        if self.good_sorted_response(response, examples, intent):
            return response

        retry_parts = []
        clean_examples = [pair for pair in examples if is_good_chat_candidate(pair[1])]
        for user, example_response in clean_examples[:3]:
            retry_parts.append(f"<|user|> {user}\n<|jarvis|> {example_response}\n<|end|>")
        retry_parts.append(f"<|user|> {user_prompt}\n<|jarvis|>")
        retry = self.generate(
            "\n".join(retry_parts),
            max_tokens=24,
            temperature=min(kwargs.get("temperature", 0.55), 0.45),
            top_k=min(kwargs.get("top_k", 30), 20),
        )
        if self.good_sorted_response(retry, clean_examples, intent):
            return retry

        fallback = self.example_fallback(examples) if allow_exact or intent in {"greeting", "shutdown", "acknowledgment"} else ""
        if fallback:
            return fallback
        return retry if self.is_usable(retry) and is_good_chat_candidate(retry) else ""

    def good_sorted_response(self, response, examples, intent="chat"):
        return (
            self.is_usable(response)
            and is_good_chat_candidate(response)
            and fits_intent_response(response, intent)
            and (not examples or overlaps_examples(response, examples))
        )

    def example_fallback(self, examples):
        shuffled = examples[:]
        random.shuffle(shuffled)
        for _, response in shuffled:
            if is_retrievable_example(response):
                return response
        return ""

    def generate_tool_completion(self, user_prompt, tool_name):
        return self.generate_sorted_response(user_prompt, "chat", temperature=0.65, top_k=35)

    def acknowledgment_response(self):
        prompt = "right" if self.last_response else "understood"
        response = self.generate_sorted_response(prompt, "acknowledgment", allow_exact=False, temperature=0.55, top_k=25)
        if response:
            return response
        if self.last_response:
            return "Exactly. I will keep going from there."
        return "Understood."

    def address_preference_response(self, clean_prompt):
        if re.search(r"\b(don't|do not|stop)\s+(call|address)\s+me\s+(sir|as sir)\b", clean_prompt):
            self.use_sir = False
            return "Understood. I will drop the Sir."
        if re.search(r"\b(call|address)\s+me\s+(sir|as sir)\b", clean_prompt):
            self.use_sir = True
            return "Understood. I will address you as Sir."
        return ""

    def answer_from_knowledge(self, prompt):
        if not is_factual_question(prompt):
            return ""
        answer = self.knowledge.answer(prompt)
        if not answer:
            return ""
        return self.polish_grounded_answer(prompt, answer, source="knowledge")

    def answer_from_web_if_needed(self, prompt):
        if not should_web_fallback(prompt):
            return ""
        from jarvis_core.command_tools import run_web_search

        result = run_web_search(prompt)
        if not result or "could not find" in result.lower():
            return "I do not have that in my local knowledge yet, Sir."
        return self.polish_grounded_answer(prompt, result, source="web")

    def polish_grounded_answer(self, prompt, fact, source="knowledge"):
        return ensure_sir(fact)

    def generate_from_tool_result(self, user_prompt, tool_result, retry=False):
        if tool_result.name == "profile_recall" and tool_result.message.startswith("PROFILE_MEMORY_FACTS"):
            return self.generate_profile_memory_response(user_prompt, tool_result.message, retry=retry)

        model_input = (
            f"<|user|> {user_prompt}\n"
            f"<|jarvis|> {tool_result.message}\n"
            f"<|end|>\n"
            f"<|user|> {user_prompt}\n"
            f"<|jarvis|>"
        )
        response = self.generate(model_input, max_tokens=60, temperature=0.45 if retry else 0.55, top_k=25)
        if self.is_usable(response):
            return response
        return tool_result.message

    def generate_profile_memory_response(self, user_prompt, memory_payload, retry=False):
        facts, missing = parse_profile_memory_payload(memory_payload)
        if facts or missing:
            return profile_memory_fallback(facts, missing, user_prompt=user_prompt)
        model_input = profile_memory_prompt(user_prompt, facts, missing)
        for temperature in ([0.55, 0.35] if not retry else [0.3]):
            response = self.generate(
                model_input,
                max_tokens=80,
                temperature=temperature,
                top_k=30,
            )
            if self.profile_memory_response_is_grounded(response, facts, missing, user_prompt):
                return response
        fallback = profile_memory_fallback(facts, missing)
        return fallback or response

    def profile_memory_response_is_grounded(self, response, facts, missing, user_prompt=""):
        if not self.is_usable(response):
            return False
        lowered = response.lower()
        if re.search(r"\b(my|i)\s+favorite\b", lowered):
            return False
        if missing:
            return any(phrase in lowered for phrase in ["do not have", "don't have", "not in memory", "not saved"])
        if not all(value.lower() in lowered for _, value in facts):
            return False
        if len(facts) > 1 and not profile_categories_preserved(response, facts, user_prompt):
            return False
        return not has_suspicious_profile_expansion(response, facts)

    def is_shutdown_intent(self, clean_prompt):
        if clean_prompt == "stop":
            try:
                from jarvis_core.command_tools import youtube_session_active

                if youtube_session_active():
                    return False
            except Exception:
                pass
        command_prefixes = (
            "type ", "write ", "remember ", "save memory", "make a note",
            "note that", "search ", "look up ", "google ", "open ",
            "message ", "text ", "send ", "press ", "hotkey ", "shortcut ",
            "click ", "move ", "scroll ", "read file", "show file",
        )
        if clean_prompt.startswith(command_prefixes):
            return False
        text = re.sub(r"\b(jarvis|please|for now|for tonight)\b", " ", clean_prompt)
        text = re.sub(r"\s+", " ", text).strip(" .!?")
        shutdown_phrases = {
            "night",
            "good night",
            "goodnight",
            "stop",
            "shutdown",
            "shut down",
            "go offline",
            "sleep",
            "exit",
            "quit",
        }
        return text in shutdown_phrases

    def memory_context(self, prompt):
        memories = self.memory.search(prompt, limit=3)
        lines = "; ".join(item.get("text", "") for item in memories if item.get("text"))
        if not lines:
            return ""
        return f"<|user|> what do you remember about this?\n<|jarvis|> I remember: {lines}.\n<|end|>\n"

    def knowledge_context(self, prompt):
        if not is_factual_question(prompt):
            return ""
        hits = self.knowledge.search(prompt, limit=2)
        if not hits:
            return ""
        facts = " ".join(hit.text[:500] for hit in hits)
        return f"<|user|> what does your knowledge base say?\n<|jarvis|> {facts}\n<|end|>\n"

    def dialogue_context(self, limit=20):
        if not self.history:
            return ""
        turns = self.history[-limit:]
        return "".join(f"<|user|> {user}\n<|jarvis|> {reply}\n" for user, reply in turns)

    def warm_model(self):
        try:
            self.generate("<|user|> hello\n<|jarvis|>", max_tokens=2, temperature=0.5, top_k=10)
        except Exception:
            pass

    async def respond_to_wake_idle(self, title, current_id):
        set_ui_state("processing")
        ai_response = self.generate_sorted_response("jarvis", "greeting", allow_exact=False, temperature=0.75, top_k=40)
        await self.output(title, ai_response, "jarvis")
        return True

    def is_usable(self, response):
        if not response:
            return False
        text = response.strip()
        if len(text) < 2 or len(text) > 220:
            return False
        if text[0] in BAD_START_CHARS:
            return False
        letters = sum(ch.isalpha() for ch in text)
        if letters < 3 or letters / max(len(text), 1) < 0.45:
            return False
        if any(marker in text for marker in BAD_TEXT_MARKERS):
            return False
        if len(text.split()) > 6 and text[-1] not in ".!?":
            return False
        words = text.split()
        if len(words) >= 8 and len(set(words)) <= 3:
            return False
        return True

    async def output(self, title, message, user_prompt=None):
        clear_ui_state()
        message = clean_response_text(message)
        if self.use_sir:
            message = ensure_sir(message)
        self.last_response = message
        set_ui_output(message)
        safe_print(f"{title.rstrip()} {message}")
        if user_prompt:
            self.history.append((user_prompt, message))
            self.history = self.history[-20:]
        if self.speaker:
            await self.speaker.say(clean_spoken_text(message))


def ensure_sir(text):
    text = (text or "").strip()
    if not text:
        return text
    if re.search(r"\bSir\b", text):
        return text
    if text.endswith((".", "!", "?")):
        return f"{text[:-1]}, Sir{text[-1]}"
    return f"{text}, Sir."


def clean_response_text(text):
    text = (text or "").strip()
    if not text:
        return text
    for marker in BAD_TEXT_MARKERS:
        text = text.replace(marker, " ")
    text = text.replace("ÃƒÂ¢", " ").replace("Ã¯Â¿Â½", " ")
    text = re.sub(r"(?<!\w)[*^_;`~|\\/<>{}\[\]=]+(?!\w)", " ", text)
    text = re.sub(r"\s+-\s+", " ", text)
    text = re.sub(r"^[\s,;:.\-_*^]+", "", text)
    text = re.sub(r"[\s,;:_*^]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_spoken_text(text):
    text = clean_response_text(text)
    text = re.sub(r"\s*\*\*\s*", " to the power of ", text)
    text = re.sub(r"\s*\^\s*", " to the power of ", text)
    text = re.sub(r"\s*\*\s*", " times ", text)
    for old, new in SPOKEN_SYMBOL_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.replace(";", ",")
    text = re.sub(r"\bslash\b", "slash", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_profile_memory_payload(payload):
    facts = []
    missing = ""
    for line in (payload or "").splitlines():
        line = line.strip()
        if line.startswith("missing:"):
            missing = line.split(":", 1)[1].strip()
        elif line.startswith("- ") and ":" in line:
            key, value = line[2:].split(":", 1)
            facts.append((key.strip(), value.strip()))
    return facts, missing


def profile_memory_prompt(user_prompt, facts, missing):
    if missing:
        fact_line = f"No saved value for: {missing}"
    else:
        fact_line = "\n".join(f"- {key}: {value}" for key, value in facts)
    return (
        "<|user|> Stored facts: my name is Morgan. What is my name?\n"
        "<|jarvis|> You are Morgan, Sir.\n"
        "<|end|>\n"
        "<|user|> Stored facts: my name is Morgan. What is my name?\n"
        "<|jarvis|> Morgan, Sir. Memory appears to be behaving itself.\n"
        "<|end|>\n"
        "<|user|> Stored facts: my favorite city is Seattle and my favorite color is green. What are my favorites?\n"
        "<|jarvis|> Your favorite city is Seattle, and your favorite color is green, Sir.\n"
        "<|end|>\n"
        "<|user|> Stored facts: my school laptop is Atlas and my backup laptop is Mercury. What is my laptop?\n"
        "<|jarvis|> Your school laptop is Atlas, and your backup laptop is Mercury, Sir.\n"
        "<|end|>\n"
        "<|user|> Stored facts: No saved value for: your favorite color. What is my favorite color?\n"
        "<|jarvis|> I do not have your favorite color saved yet, Sir.\n"
        "<|end|>\n"
        f"<|user|> Stored facts:\n{fact_line}\n{memory_style_parameter()} {user_prompt}\n"
        "<|jarvis|>"
    )


def has_suspicious_profile_expansion(response, facts):
    lowered = response.lower()
    for _, value in facts:
        value_text = value.lower()
        expansion_after = re.search(rf"{re.escape(value_text)}\s*[:(\-]", lowered)
        if expansion_after:
            return True
    return False


def profile_categories_preserved(response, facts, user_prompt):
    response_terms = content_terms(response)
    prompt_terms = content_terms(user_prompt)
    for key, _ in facts:
        distinguishing_terms = content_terms(key) - prompt_terms
        if distinguishing_terms and not distinguishing_terms & response_terms:
            return False
    return True


def memory_facts_as_sentence(facts, missing):
    if missing:
        return f"I do not have {missing} saved in memory."
    if not facts:
        return "I do not have that saved in memory."
    clauses = [f"my {key} is {value}" for key, value in facts]
    return join_naturally(clauses) + "."


def memory_style_parameter():
    return random.choice([
        "Answer naturally. Include the stored value exactly.",
        "Answer conversationally. Keep it grounded in the stored facts.",
        "Answer briefly with a little British polish. Do not invent anything.",
        "Answer with restrained wit. The fact matters more than the flourish.",
        "Answer like a capable assistant, not a fortune cookie.",
    ])


def profile_memory_fallback(facts, missing, user_prompt=""):
    if missing:
        return random.choice([
            f"I do not have {missing} saved in memory yet.",
            f"{missing.capitalize()} is not saved in memory yet.",
            f"I have no saved value for {missing} yet.",
            f"Nothing saved for {missing} yet. Memory is tidy, not clairvoyant.",
        ])
    if not facts:
        return random.choice([
            "I do not have that saved in memory yet.",
            "That is not in memory yet.",
            "I have not saved that detail yet.",
        ])
    if len(facts) == 1:
        key, value = facts[0]
        key = key.strip()
        value = value.strip()
        if key == "name":
            return random.choice([
                f"Your name is {value}.",
                f"{value}. That is the name I have saved.",
                f"I have you down as {value}.",
                f"{value}. Memory, mercifully, has not misplaced it.",
            ])
        if key == "age":
            return random.choice([
                f"You are {value}.",
                f"I have your age saved as {value}.",
                f"{value}, according to memory.",
            ])
        if key.startswith("favorite "):
            label = key.replace("favorite ", "", 1)
            return random.choice([
                f"Your favorite {label} is {value}.",
                f"I have your favorite {label} saved as {value}.",
                f"For favorite {label}, I have {value}.",
                f"{value} is saved as your favorite {label}.",
            ])
        return random.choice([
            f"Your {key} is {value}.",
            f"{value}, Sir. That is what I have saved for your {key}.",
            f"I have your {key} saved as {value}.",
        ])
    pieces = [f"your {key} is {value}" for key, value in facts]
    if re.search(r"\bfavorite\b", user_prompt.lower()):
        compact = "; ".join(f"{key.replace('favorite ', '')}: {value}" for key, value in facts)
        return random.choice([
            f"For favorites, I have {compact}.",
            f"I have these saved: {compact}.",
            f"Memory splits that out as {compact}.",
        ])
    return random.choice([
        "In memory, " + join_naturally(pieces) + ".",
        "I have " + join_naturally(pieces) + " saved.",
    ])


def join_naturally(items):
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]}, and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"
