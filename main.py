import asyncio
import re
import sys
import time

import msvcrt
import speech_recognition as sr
from spellchecker import SpellChecker

from jarvis_core.assistant import JarvisAssistant
from jarvis_core.audio import Speaker, clean_old_audio
from jarvis_core.ui_state import pop_ui_input

try:
    import arc_insight.bridge as glasses_bridge
except Exception:
    glasses_bridge = None


id = "Sir"
WAKE_WORD = "jarvis"



def typed_input_ready():
    return msvcrt.kbhit()


def queued_ui_input():
    text = pop_ui_input()
    if text:
        print(f"USER: {text}", flush=True)
    return text


def read_typed_input():
    first = msvcrt.getwch()
    if first in {"\x00", "\xe0"}:
        msvcrt.getwch()
        return ""
    if first == "\x03":
        raise KeyboardInterrupt
    if first in {"\r", "\n"}:
        print("USER: ")
        return ""
    if first == "\b":
        return input("USER: ")

    print(f"USER: {first}", end="", flush=True)
    return first + input()


def split_wake_command(text):
    match = re.match(rf"^\s*{re.escape(WAKE_WORD)}\b", text or "", flags=re.IGNORECASE)
    if not match:
        return None
    return text[match.end():].strip(" ,.!?")


def recognize_audio(recognizer, audio):
    try:
        return recognizer.recognize_google(audio).lower()
    except sr.UnknownValueError:
        return ""


def wait_for_wake_command(recognizer, source, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ui_text = queued_ui_input()
        if ui_text:
            return ui_text, "ui"
        if typed_input_ready():
            return read_typed_input(), "typed"
        try:
            audio = recognizer.listen(source, timeout=0.1, phrase_time_limit=25)
            return recognize_audio(recognizer, audio), "speech"
        except sr.WaitTimeoutError:
            continue
    return "", "wake_idle"


def speech_input(recognizer, source):
    while True:
        ui_text = queued_ui_input()
        if ui_text:
            return ui_text, "ui"
        if typed_input_ready():
            return read_typed_input(), "typed"

        try:
            audio = recognizer.listen(source, timeout=0.1, phrase_time_limit=3)
            heard = recognize_audio(recognizer, audio)
            wake_command = split_wake_command(heard)
            if wake_command is None:
                continue
            if wake_command:
                return wake_command, "speech"
            return wait_for_wake_command(recognizer, source)
        except sr.WaitTimeoutError:
            continue


def listen_any_input():
    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 1
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.1)
        while True:
            ui_text = queued_ui_input()
            if ui_text:
                return ui_text, "ui"
            if typed_input_ready():
                return read_typed_input(), "typed"
            try:
                audio = recognizer.listen(source, timeout=0.1, phrase_time_limit=30)
                return recognize_audio(recognizer, audio), "speech"
            except sr.WaitTimeoutError:
                continue


def parse_sequence_capture_start(prompt):
    match = re.match(
        r"^\s*(?:start|begin|record|learn)\s+(?:a\s+)?(?:sequence|process|recipe|procedure)(?:\s+(?:for|called|named))?\s*(.*)$",
        prompt,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    return match.group(1).strip(" :,.!?") or "Untitled sequence"


def is_sequence_finish(prompt):
    text = re.sub(r"\s+", " ", prompt.lower()).strip(" .!?")
    return text in {"save sequence", "finish sequence", "end sequence", "done sequence", "that's all", "thats all", "save recipe", "finish recipe"}


def is_sequence_cancel(prompt):
    text = re.sub(r"\s+", " ", prompt.lower()).strip(" .!?")
    return text in {"cancel sequence", "forget this sequence", "never mind", "nevermind", "cancel recipe"}


def normalize_prompt(raw, spell):
    lowered = raw.lower()
    passthrough_words = [
        "plus", "minus", "divided", "times", "solve", "factor", "expand",
        "derivative", "derivitave", "differentiate", "integral", "integrate",
        "limit", "absolute", "value", "log", "sine", "cosine", "tangent",
        "search", "look up", "google", "youtube", "video", "videos",
        "stl", "stls", "3d", "3d model", "3d print", "thingiverse", "printables", "makerworld",
        "research", "explain", "define",
        "distance", "how far", "how long", "drive from", "driving time", "miles from",
        "kilometers from", "between",
        "battery", "weather", "time", "date", "tool", "tools", "function",
        "functions",
        "sequence", "recipe", "procedure", "process", "start sequence", "save sequence",
        "remember", "recall", "memory", "forget", "open", "message", "text",
        "click", "mouse", "cursor", "scroll", "hotkey", "shortcut", "press",
        "screenshot", "screen shot", "project", "file", "grep", "read file",
        "looking at", "on my screen", "describe my screen", "read my screen",
        "look at my screen", "analyze my screen",
        "what do you see", "what can you see", "identify objects",
        "recognize objects", "object identification",
    ]
    profile_fact_starts = (
        "my name is ", "call me ", "my age is ", "i am ", "i'm ",
        "my current location is ", "my location is ", "my address is ", "my home address is ",
        "my favorite ", "i like ", "i love ", "i prefer ", "i hate ",
        "i use ", "i live in ", "i live at ", "i work on ", "i care about ",
    )
    if any(word in lowered for word in passthrough_words) or lowered.startswith(profile_fact_starts) or any(char.isdigit() for char in raw):
        return raw

    prompt_words = []
    for word in raw.split():
        stripped = re.sub(r"[^a-zA-Z]", "", word)
        punctuation = re.sub(r"[a-zA-Z]", "", word)
        corrected = spell.correction(stripped) or stripped
        prompt_words.append(corrected + punctuation)
    return " ".join(prompt_words)


async def main(title="JARVIS: ", current_id="Sir"):
    speaker = Speaker()
    if glasses_bridge:
        glasses_bridge.install(speaker, sys.modules[__name__])
    assistant_task = asyncio.to_thread(lambda: JarvisAssistant(speaker=speaker))
    spell_task = asyncio.to_thread(SpellChecker)

    assistant, spell = await asyncio.gather(
        assistant_task,
        spell_task,
    )
    current_user = "Jadon"
    current_id = "Sir"

    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 1
    print(f"{title.rstrip()} Jarvis Online. Welcome back, {current_id}.")
    running = True
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.1)
        await speaker.say(f"Jarvis Online. Welcome back, {current_id}.")

        while running:
            raw, source_name = await glasses_bridge.next_input(recognizer, source)
            if source_name == "wake_idle":
                running = await assistant.respond_to_wake_idle(title, current_id)
                continue
            if not raw:
                continue

            prompt = normalize_prompt(raw, spell)
            sequence_title = parse_sequence_capture_start(prompt)
            
            if source_name not in {"typed", "ui"}:
                print(f"USER: {prompt}")
            running = await assistant.respond(title, prompt, current_id)

    clean_old_audio()


if __name__ == "__main__":
    clean_old_audio()
    asyncio.run(main())
