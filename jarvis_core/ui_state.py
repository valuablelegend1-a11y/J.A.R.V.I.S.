from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = PROJECT_ROOT / "data" / "ui"
PROCESSING_FLAG = STATE_DIR / "processing.flag"
SPEAKING_FLAG = STATE_DIR / "speaking.flag"
INPUT_QUEUE = STATE_DIR / "input_queue.txt"
MINIMIZE_FLAG = STATE_DIR / "minimize.flag"
OUTPUT_LINE = STATE_DIR / "output_line.txt"


def set_ui_state(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    for flag in (PROCESSING_FLAG, SPEAKING_FLAG):
        try:
            flag.unlink()
        except FileNotFoundError:
            pass

    if state == "processing":
        PROCESSING_FLAG.write_text("processing", encoding="utf-8")
    elif state == "speaking":
        SPEAKING_FLAG.write_text("speaking", encoding="utf-8")


def get_ui_state():
    if SPEAKING_FLAG.exists():
        return "SPEAKING"
    if PROCESSING_FLAG.exists():
        return "PROCESSING"
    return "IDLE"


def clear_ui_state():
    set_ui_state("idle")
    try:
        MINIMIZE_FLAG.unlink()
    except FileNotFoundError:
        pass


def enqueue_ui_input(text):
    text = (text or "").strip()
    if not text:
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with INPUT_QUEUE.open("a", encoding="utf-8") as file:
        file.write(text.replace("\n", " ") + "\n")


def pop_ui_input():
    try:
        lines = INPUT_QUEUE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ""

    cleaned_lines = [line.strip() for line in lines if line.strip()]
    if not cleaned_lines:
        clear_ui_input()
        return ""

    next_input = cleaned_lines[0]
    remaining = cleaned_lines[1:]
    if remaining:
        INPUT_QUEUE.write_text("\n".join(remaining) + "\n", encoding="utf-8")
    else:
        clear_ui_input()
    return next_input


def clear_ui_input():
    try:
        INPUT_QUEUE.unlink()
    except FileNotFoundError:
        pass


def set_ui_output(text):
    text = (text or "").replace("\n", " ").strip()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LINE.write_text(text[:500], encoding="utf-8")


def get_ui_output():
    try:
        return OUTPUT_LINE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def request_ui_minimize():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    MINIMIZE_FLAG.write_text("minimize", encoding="utf-8")


def consume_ui_minimize_request():
    if not MINIMIZE_FLAG.exists():
        return False
    try:
        MINIMIZE_FLAG.unlink()
    except FileNotFoundError:
        pass
    return True
