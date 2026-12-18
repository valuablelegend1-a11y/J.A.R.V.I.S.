from datetime import datetime
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, quote_plus

from ddgs import DDGS
from jarvis_core.knowledge_base import KnowledgeBase, first_sentence, split_sentences
from jarvis_core.memory import MemoryStore, format_memories, infer_tags
from jarvis_core.sequence_memory import SequenceMemory, format_sequence_matches
from jarvis_core.tool_registry import Tool, ToolRegistry
import keyboard
import psutil
import pyautogui
import requests
import screen_brightness_control as sbc
pyautogui.FAILSAFE = True
from PIL import Image
import pytesseract
import cv2
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


APP_PATHS = {
    "notepad": "notepad.exe",
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "slicer": r"C:\Program Files\ElegooSlicer\elegoo-slicer.exe",
    "elegoo": r"C:\Program Files\ElegooSlicer\elegoo-slicer.exe",
    "code": r"C:\Users\jadon\AppData\Local\Programs\Microsoft VS Code\Code.exe",
    "design": r"C:\Users\jadon\AppData\Local\Autodesk\webdeploy\production\6a0c9611291d45bb9226980209917c3d\FusionLauncher.exe",
    "cad": r"C:\Users\jadon\AppData\Local\Autodesk\webdeploy\production\6a0c9611291d45bb9226980209917c3d\FusionLauncher.exe",
    "files": r"C:\Windows\explorer.exe",
    "mail": "%LOCALAPPDATA%\Microsoft\WindowsApps\olk.exe",
    "outlook": "%LOCALAPPDATA%\Microsoft\WindowsApps\olk.exe"
}

WEATHER_CODES = {
    0: "clear skies",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    51: "light drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    95: "thunderstorms",
    99: "heavy thunderstorms",
}

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)
MATH_NAMES = {
    "pi": sp.pi,
    "e": sp.E,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "factorial": sp.factorial,
}

EXPLICIT_SEARCH_PHRASES = ["search the web", "web search", "find online", "search"]
LOOKUP_PHRASES = ["look up", "google"]
CURRENT_SEARCH_TERMS = [
    "current",
    "latest",
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "right now",
    "recent",
    "newest",
    "live",
    "breaking",
    "this week",
    "this month",
    "this year",
    "2026",
]
WEB_DOMAINS = [
    "news",
    "headline",
    "score",
    "game",
    "stock",
    "share price",
    "market cap",
    "bitcoin",
    "crypto",
    "price of",
    "exchange rate",
    "schedule",
    "flight",
    "release date",
    "update",
    "version",
    "president",
    "governor",
    "mayor",
    "ceo",
    "weather radar",
    "traffic",
]
STATIC_QUESTION_STARTS = (
    "what is ",
    "what are ",
    "who was ",
    "why ",
    "how does ",
    "explain ",
    "define ",
)
MATH_TRIGGER_WORDS = [
    "plus",
    "minus",
    "divide",
    "divided",
    "times",
    "multiplied",
    "squared",
    "cubed",
    "square root",
    "sqrt",
    "percent",
    "percentage",
    "calculate",
    "compute",
    "solve",
    "simplify",
    "factor",
    "expand",
    "derivative",
    "derivitave",
    "differentiate",
    "rate of change",
    "absolute",
    "absolute value",
    "integral",
    "integrate",
    "limit",
]


class ToolResult:
    def __init__(self, name, message, direct_result=True):
        self.name = name
        self.message = message
        self.direct_result = direct_result


MEMORY = MemoryStore()
SEQUENCES = SequenceMemory()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = PROJECT_ROOT / "data" / "screenshots"
BROWSER_STATE_PATH = PROJECT_ROOT / "data" / "browser_state.json"
READ_TEXT_LIMIT = 5000
OBJECT_MODEL = None

def battery_status():
    battery = psutil.sensors_battery()
    if battery is None:
        return "I cannot read a battery sensor on this machine, Sir."

    state = "plugged in" if battery.power_plugged else "on battery"
    details = [f"Battery is at {battery.percent:.0f}% and is {state}"]
    if battery.secsleft == psutil.POWER_TIME_UNLIMITED:
        details.append("remaining time is unlimited while plugged in")
    elif battery.secsleft == psutil.POWER_TIME_UNKNOWN:
        details.append("Windows is not reporting time remaining")
    elif battery.secsleft and battery.secsleft > 0:
        hours, remainder = divmod(int(battery.secsleft), 3600)
        minutes = remainder // 60
        if hours:
            details.append(f"about {hours} hour{'s' if hours != 1 else ''} {minutes} minute{'s' if minutes != 1 else ''} remaining")
        else:
            details.append(f"about {minutes} minute{'s' if minutes != 1 else ''} remaining")
    return "; ".join(details) + "."


def gpu_status():
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except Exception:
        return ""

    lines = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        name, utilization, memory_used, memory_total, temperature = parts[:5]
        lines.append(
            f"GPU {name} is at {utilization}% load, using {memory_used} of {memory_total} MB VRAM, at {temperature} C"
        )
    return "; ".join(lines)


def system_resource_status(prompt=""):
    cpu_name = platform.processor() or "CPU"
    cpu_load = psutil.cpu_percent(interval=0.2)
    cpu_cores = psutil.cpu_count(logical=True) or 0
    ram = psutil.virtual_memory()
    disk = psutil.disk_usage(str(PROJECT_ROOT.anchor or Path.home().anchor or "C:\\"))
    parts = [
        f"{cpu_name} is at {cpu_load:.0f}% CPU load across {cpu_cores} logical cores",
        f"RAM is {ram.percent:.0f}% used, {ram.used / (1024 ** 3):.1f} of {ram.total / (1024 ** 3):.1f} GB",
        f"storage is {disk.percent:.0f}% used, {disk.free / (1024 ** 3):.1f} GB free",
    ]
    gpu = gpu_status()
    if gpu:
        parts.append(gpu)
    else:
        parts.append("I could not read GPU stats from nvidia-smi")
    if "battery" in prompt.lower():
        parts.append(battery_status().rstrip("."))
    return ". ".join(parts) + "."


def should_report_system_resources(prompt):
    text = prompt.lower().strip()
    resource_terms = [
        "cpu", "gpu", "ram", "vram", "resources", "resource", "performance",
        "usage", "utilization", "capacity", "computer stats", "system stats",
        "system status", "pc stats", "computer status", "specs", "storage",
    ]
    if any(term in text for term in resource_terms):
        return True
    if "battery" in text and any(term in text for term in ["system", "computer", "stats", "usage", "capacity"]):
        return True
    return False


def open_requested_app(prompt):
    for key, path in APP_PATHS.items():
        if key in prompt:
            try:
                os.startfile(path)
                return f"{key.capitalize()} opened."
            except FileNotFoundError:
                return f"I could not find the configured path for {key}."
    return "I do not have that application configured yet."


def clean_lookup_query(prompt):
    query = prompt.lower().strip()
    for phrase in LOOKUP_PHRASES:
        query = re.sub(rf"\b{re.escape(phrase)}\b", " ", query)
    query = re.sub(r"\b(jarvis|please|for me|right now)\b", " ", query)
    return re.sub(r"\s+", " ", query).strip(" ?.!") or prompt


def open_chrome_url(url, new_window=False):
    chrome = APP_PATHS.get("chrome")
    try:
        if chrome:
            args = [chrome]
            if new_window:
                args.extend(["--new-window", "--window-size=1100,760", "--window-position=80,60"])
            args.append(url)
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.startfile(url)
        return True
    except (FileNotFoundError, TypeError, OSError):
        return "I could not find Chrome."


def look_up_in_browser(prompt):
    query = clean_lookup_query(prompt)
    opened = open_chrome_url(f"https://www.google.com/search?q={quote_plus(query)}")
    if opened is not True:
        return opened
    return f"Opened Chrome and searched for {query}."


def should_look_up_in_browser(prompt):
    text = prompt.lower().strip()
    return any(re.search(rf"\b{re.escape(phrase)}\b", text) for phrase in LOOKUP_PHRASES)


def should_find_video(prompt):
    text = prompt.lower().strip()
    if should_find_3d_model(text):
        return False
    return bool(
        re.search(r"\b(find|search|look up|show me|get)\b.*\b(video|videos|youtube)\b", text)
        or re.search(r"\b(video|videos|youtube)\b.*\b(on|about|for|of)\b", text)
    )


def clean_video_query(prompt):
    query = prompt.lower().strip()
    query = re.sub(r"\b(jarvis|please|for me|right now)\b", " ", query)
    query = re.sub(r"\b(find|search|look up|show me|get|a|an|the)\b", " ", query)
    query = re.sub(r"\b(youtube|video|videos)\b", " ", query)
    query = re.sub(r"\b(on|about|for|of)\b", " ", query)
    query = re.sub(r"\s+", " ", query).strip(" ?.!")
    return query or clean_lookup_query(prompt)


def youtube_results_url(query):
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def resolve_first_youtube_video(query):
    try:
        response = requests.get(
            youtube_results_url(query),
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        response.raise_for_status()
    except Exception:
        return ""
    match = re.search(r"watch\?v=([A-Za-z0-9_-]{11})", response.text)
    if not match:
        return ""
    return f"https://www.youtube.com/watch?v={match.group(1)}"


def save_browser_state(**state):
    BROWSER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BROWSER_STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_browser_state():
    try:
        return json.loads(BROWSER_STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def youtube_session_active():
    state = load_browser_state()
    return state.get("type") == "youtube" and bool(state.get("results_url"))


def find_video(prompt):
    query = clean_video_query(prompt)
    results_url = youtube_results_url(query)
    first_video_url = resolve_first_youtube_video(query)
    save_browser_state(type="youtube", query=query, results_url=results_url, first_video_url=first_video_url)
    opened = open_chrome_url(results_url, new_window=True)
    if opened is not True:
        return opened
    return f"Opened YouTube results for {query}."


def should_play_youtube(prompt):
    text = prompt.lower().strip()
    return youtube_session_active() and text in {
        "play", "play it", "play video", "play the video", "play first video",
        "play the first video", "play the first one", "start video",
    }


def play_youtube(prompt):
    state = load_browser_state()
    first_video_url = state.get("first_video_url")
    if first_video_url:
        opened = open_chrome_url(first_video_url, new_window=False)
        if opened is not True:
            return opened
        state["playing"] = True
        save_browser_state(**state)
        return "Playing the first YouTube result."
    pyautogui.click(pyautogui.size().width * 0.38, pyautogui.size().height * 0.32)
    return "Playing the first visible YouTube result."


def should_pause_youtube(prompt):
    text = prompt.lower().strip()
    return youtube_session_active() and text in {"pause", "pause it", "pause video", "pause the video"}


def pause_youtube(prompt):
    pyautogui.press("k")
    return "Paused the YouTube video."


def should_stop_youtube(prompt):
    text = prompt.lower().strip()
    return youtube_session_active() and text in {
        "stop", "stop video", "stop the video", "go back", "back to results",
        "return to results", "go back to results",
    }


def stop_youtube(prompt):
    state = load_browser_state()
    results_url = state.get("results_url")
    if not results_url:
        return "I do not have YouTube results saved."
    opened = open_chrome_url(results_url, new_window=False)
    if opened is not True:
        return opened
    state["playing"] = False
    save_browser_state(**state)
    return "Returned to the YouTube results."


def should_find_3d_model(prompt):
    text = prompt.lower().strip()
    return bool(
        re.search(r"\b(find|search|look up|show me|get)\b.*\b(3d model|3d print|stl|thingiverse|printables|makerworld)\b", text)
        or re.search(r"\b(3d model|3d print|stl)\b.*\b(of|for)\b", text)
    )


def clean_3d_model_query(prompt):
    query = prompt.lower().strip()
    query = re.sub(r"\b(jarvis|please|for me|right now)\b", " ", query)
    query = re.sub(r"\b(find|search|look up|show me|get|a|an|the)\b", " ", query)
    query = re.sub(r"\b(3d model|3d models|3d print|3d printable|stl|stls|model)\b", " ", query)
    query = re.sub(r"\b(of|for|on|about)\b", " ", query)
    query = re.sub(r"\s+", " ", query).strip(" ?.!")
    return query or clean_lookup_query(prompt)


FREE_MODEL_DOMAINS = [
    "printables.com/model",
    "thingiverse.com/thing",
    "makerworld.com/en/models",
    "makerworld.com/models",
    "youmagine.com/designs",
]
DIRECT_MODEL_EXTENSIONS = (".stl", ".3mf", ".obj", ".step", ".stp", ".zip")


def google_search_url(query):
    return f"https://www.google.com/search?q={quote_plus(query)}"


def model_result_is_free(result):
    title = (result.get("title") or "").lower()
    body = (result.get("body") or "").lower()
    href = (result.get("href") or result.get("url") or "").lower()
    combined = f"{title} {body} {href}"
    if any(href.split("?", 1)[0].endswith(ext) for ext in DIRECT_MODEL_EXTENSIONS):
        return True
    if any(domain in href for domain in FREE_MODEL_DOMAINS):
        if "printables.com" in href:
            return "download free" in combined or "free 3d printable" in combined or "free stl" in combined
        return True
    return False


def first_model_result(query):
    search = f"{query} STL 3D model Printables Thingiverse MakerWorld"
    for result in web_results(search, limit=8):
        href = result.get("href") or result.get("url") or ""
        if href:
            return {
                "title": clean_whitespace(result.get("title") or "3D model"),
                "url": href,
                "verified_free": model_result_is_free(result),
            }
    return {}


def find_3d_model(prompt):
    query = clean_3d_model_query(prompt)
    search = f"{query} STL 3D model Printables Thingiverse MakerWorld"
    search_url = google_search_url(search)
    first_result = first_model_result(query)
    save_browser_state(
        type="model",
        query=query,
        search_url=search_url,
        first_model_url=first_result.get("url", ""),
        first_model_title=first_result.get("title", ""),
        first_model_verified_free=bool(first_result.get("verified_free")),
    )
    opened = open_chrome_url(search_url, new_window=True)
    if opened is not True:
        return opened
    return f"Opened 3D model search results for {query}."


def type_requested_text(prompt):
    for trigger in ["type", "write"]:
        if trigger in prompt:
            text = prompt.split(trigger, 1)[-1].strip()
            if text:
                keyboard.write(text)
                return "Typed the requested text."
    return "I did not catch what you wanted me to type."


def adjust_system_controls(prompt):
    if re.search(r"\b(volume|sound|mute|audio)\b", prompt):
        if re.search(r"\bmute\b", prompt):
            pyautogui.press("volumemute")
            return "Audio muted."
        if re.search(r"\bway up\b", prompt):
            pyautogui.press("volumeup", presses=12)
        elif re.search(r"\bway down\b", prompt):
            pyautogui.press("volumedown", presses=12)
        elif re.search(r"\bup\b", prompt):
            pyautogui.press("volumeup", presses=4)
        elif re.search(r"\bdown\b", prompt):
            pyautogui.press("volumedown", presses=4)
        return "Volume adjusted."

    if re.search(r"\b(brightness|screen)\b", prompt):
        current = sbc.get_brightness()[0]
        if re.search(r"\bway up\b", prompt):
            sbc.set_brightness(min(100, current + 30))
        elif re.search(r"\bway down\b", prompt):
            sbc.set_brightness(max(0, current - 30))
        elif re.search(r"\bup\b", prompt):
            sbc.set_brightness(min(100, current + 10))
        elif re.search(r"\bdown\b", prompt):
            sbc.set_brightness(max(0, current - 10))
        return "Brightness adjusted."

    return None


def should_handle_math(prompt):
    text = prompt.lower()
    conceptual_math = (
        "what is a derivative",
        "what is derivative",
        "define derivative",
        "what is an integral",
        "what is integral",
        "define integral",
        "what is absolute value",
        "define absolute value",
        "what is rate of change",
        "define rate of change",
    )
    if text.strip(" ?.!") in conceptual_math:
        return False
    expression_markers = bool(re.search(r"(\d|[a-z]\s*(?:\^|\*\*|=|\+|-|/)|\bof\s+-?\d|\bof\s+[a-z]\b)", text))
    calculus_terms = ["derivative", "derivitave", "differentiate", "rate of change", "integral", "integrate", "limit", "absolute"]
    if any(term in text for term in calculus_terms):
        return expression_markers
    if any(word in text for word in MATH_TRIGGER_WORDS):
        return True
    return bool(re.search(r"\d\s*[+\-*/^=]\s*\d", text))


def normalize_math_text(prompt):
    text = prompt.lower().strip()
    replacements = {
        "what is": "",
        "what's": "",
        "the": "",
        "find": "",
        "evaluate": "",
        "calculate": "",
        "compute": "",
        "please": "",
        "jarvis": "",
        "derivitave": "derivative",
        "rate of change of": "derivative ",
        "rate of change": "derivative",
        "absolute value of": "abs",
        "absolute value": "abs",
        "absolute of": "abs",
        "divided by": "/",
        "divided": "/",
        "over": "/",
        "times": "*",
        "multiplied by": "*",
        "plus": "+",
        "minus": "-",
        "to the power of": "^",
        "raised to": "^",
        "squared": "^2",
        "cubed": "^3",
        "square root of": "sqrt",
        "square root": "sqrt",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\bof\b", "", text)
    text = text.strip(" ?.!" )
    text = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", text)
    text = re.sub(r"\s+", " ", text)
    return text


def parse_math_expr(text):
    return parse_expr(
        text,
        local_dict=MATH_NAMES,
        transformations=TRANSFORMATIONS,
        evaluate=True,
    )


def format_math_value(value, simplify=True):
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_math_value(item, simplify=simplify) for item in value) + "]"
    if simplify:
        value = sp.simplify(value)
    if value.is_number:
        if value.is_Integer:
            return str(value)
        numeric = sp.N(value, 12)
        return str(numeric).rstrip("0").rstrip(".")
    return str(value)


def answer_math(prompt):
    text = normalize_math_text(prompt)
    x = sp.symbols("x")

    try:
        if text.startswith("solve "):
            expression = text.removeprefix("solve ").strip()
            if "=" in expression:
                left, right = expression.split("=", 1)
                equation = sp.Eq(parse_math_expr(left), parse_math_expr(right))
                result = sp.solve(equation, x)
            else:
                result = sp.solve(parse_math_expr(expression), x)
            return f"The solution is {format_math_value(result)}."

        if text.startswith("simplify "):
            expr = parse_math_expr(text.removeprefix("simplify ").strip())
            return f"Simplified: {format_math_value(sp.simplify(expr))}."

        if text.startswith("factor "):
            expr = parse_math_expr(text.removeprefix("factor ").strip())
            return f"Factored: {format_math_value(sp.factor(expr), simplify=False)}."

        if text.startswith("expand "):
            expr = parse_math_expr(text.removeprefix("expand ").strip())
            return f"Expanded: {format_math_value(sp.expand(expr), simplify=False)}."

        if text.startswith("derivative ") or text.startswith("differentiate "):
            expression = text.split(" ", 1)[1]
            expression = expression.replace("with respect to", "by")
            at_match = re.search(r"\bat\s+([a-z])\s*=\s*(.+)$", expression)
            point = None
            if at_match:
                point_var, point_text = at_match.groups()
                expression = expression[:at_match.start()].strip()
                point = (sp.symbols(point_var), parse_math_expr(point_text.strip()))
            if " by " in expression:
                expr_text, var_text = expression.rsplit(" by ", 1)
                var = sp.symbols(var_text.strip())
            else:
                expr_text, var = expression, x
            derivative = sp.diff(parse_math_expr(expr_text), var)
            if point:
                point_var, point_value = point
                return f"The derivative is {format_math_value(derivative)}; at {point_var} = {format_math_value(point_value)}, it is {format_math_value(derivative.subs(point_var, point_value))}."
            return f"The derivative is {format_math_value(derivative)}."

        if text.startswith("integral ") or text.startswith("integrate "):
            expression = text.split(" ", 1)[1]
            expression = expression.replace("with respect to", "by")
            if " by " in expression:
                expr_text, var_text = expression.rsplit(" by ", 1)
                var = sp.symbols(var_text.strip())
            else:
                expr_text, var = expression, x
            return f"The integral is {format_math_value(sp.integrate(parse_math_expr(expr_text), var))}."

        if text.startswith("limit "):
            match = re.match(r"limit (.+) as ([a-z]) goes to (.+)", text)
            if not match:
                return "I need a limit like: limit sin(x)/x as x goes to 0."
            expr_text, var_text, target_text = match.groups()
            var = sp.symbols(var_text)
            result = sp.limit(parse_math_expr(expr_text), var, parse_math_expr(target_text))
            return f"The limit is {format_math_value(result)}."

        percent_match = re.match(r"(.+?)%? percent (?:of )?(.+)", text)
        if percent_match:
            percent, amount = percent_match.groups()
            result = parse_math_expr(percent) / 100 * parse_math_expr(amount)
            return f"The answer is {format_math_value(result)}."

        if text.startswith("abs "):
            result = sp.Abs(parse_math_expr(text.removeprefix("abs ").strip()))
            return f"The absolute value is {format_math_value(result)}."

        if "=" in text:
            left, right = text.split("=", 1)
            equation = sp.Eq(parse_math_expr(left), parse_math_expr(right))
            result = sp.solve(equation, x)
            return f"The solution is {format_math_value(result)}."

        result = parse_math_expr(text)
        return f"The answer is {format_math_value(result)}."
    except Exception as exc:
        return f"I could not calculate that: {exc}"


def should_handle_date_time(prompt):
    return bool(re.search(r"\b(time|date|day)\b", prompt.lower()))


def current_date_time(prompt):
    now = datetime.now()
    if re.search(r"\btime\b", prompt.lower()):
        return f"The current time is {now.strftime('%I:%M %p')}."
    return f"The current date is {now.strftime('%A, %B %d, %Y')}."


def get_weather(prompt):
    location = prompt.split(" in ")[-1].strip() if " in " in prompt else "Waco Texas"
    geo_url = f"https://nominatim.openstreetmap.org/search?q={location}&format=json"
    geo_response = requests.get(geo_url, headers={"User-Agent": "jarvis"}, timeout=10)
    geo_response.raise_for_status()
    geo_data = geo_response.json()
    if not geo_data:
        return f"I could not find weather coordinates for {location}."

    lat = geo_data[0]["lat"]
    lon = geo_data[0]["lon"]
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
    weather_response = requests.get(weather_url, timeout=10)
    weather_response.raise_for_status()
    weather_data = weather_response.json()

    current = weather_data["current_weather"]
    temp_f = (current["temperature"] * 9 / 5) + 32
    condition = WEATHER_CODES.get(current["weathercode"], "unknown conditions")
    return f"It is {temp_f:.0f} degrees and {condition} in {location}."


def geocode_tokens(text):
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
        if len(token) > 2 and token not in {"the", "and", "from", "road", "drive", "street", "avenue", "lane", "place"}
    }


def geocode_result_score(query, item):
    query_terms = geocode_tokens(query)
    display = item.get("display_name", "")
    result_terms = geocode_tokens(display)
    if not query_terms:
        return 0
    score = len(query_terms & result_terms)
    address_type = item.get("addresstype") or item.get("type") or ""
    if address_type in {"house", "building", "residential", "road"}:
        score += 2
    return score


def best_geocode_result(location, data):
    if not data:
        return None
    scored = sorted(data, key=lambda item: geocode_result_score(location, item), reverse=True)
    best = scored[0]
    if geocode_result_score(location, best) == 0:
        return data[0]
    return best


def geocode_location(location):
    params = {"q": location, "format": "json", "limit": 5, "addressdetails": 1}
    us_state_terms = (
        "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
        "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana",
        "iowa", "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts",
        "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska",
        "nevada", "new hampshire", "new jersey", "new mexico", "new york",
        "north carolina", "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
        "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah",
        "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming",
        " al ", " ak ", " az ", " ar ", " ca ", " co ", " ct ", " de ", " fl ", " ga ",
        " hi ", " id ", " il ", " in ", " ia ", " ks ", " ky ", " la ", " me ", " md ",
        " ma ", " mi ", " mn ", " ms ", " mo ", " mt ", " ne ", " nv ", " nh ", " nj ",
        " nm ", " ny ", " nc ", " nd ", " oh ", " ok ", " or ", " pa ", " ri ", " sc ",
        " sd ", " tn ", " tx ", " ut ", " vt ", " va ", " wa ", " wv ", " wi ", " wy ",
    )
    padded_location = f" {location.lower().replace('.', ' ')} "
    if any(term in padded_location for term in us_state_terms):
        params["countrycodes"] = "us"
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params=params,
        headers={"User-Agent": "Jarvis/1.0"},
        timeout=8,
    )
    response.raise_for_status()
    data = response.json()
    item = best_geocode_result(location, data)
    if not item:
        return None
    display_parts = [part.strip() for part in item.get("display_name", location).split(",") if part.strip()]
    name = ", ".join(display_parts[:2]) if len(display_parts) > 1 else display_parts[0] if display_parts else location
    return {
        "name": name,
        "lat": float(item["lat"]),
        "lon": float(item["lon"]),
    }


def memory_location_text():
    location_patterns = [
        r"\bmy current location is\s+(.+)",
        r"\bmy location is\s+(.+)",
        r"\bi am at\s+(.+)",
        r"\bi'm at\s+(.+)",
        r"\bmy home address is\s+(.+)",
        r"\bmy address is\s+(.+)",
        r"\bi live at\s+(.+)",
        r"\bi live in\s+(.+)",
    ]
    candidates = MEMORY.search("current location home address live location", limit=8)
    for item in candidates:
        text = item.get("text", "")
        for pattern in location_patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip(" .")
    return ""


def ip_current_location():
    try:
        response = requests.get("http://ip-api.com/json/", params={"fields": "status,message,city,regionName,country,lat,lon"}, timeout=5)
        response.raise_for_status()
        data = response.json()
    except Exception:
        return None
    if data.get("status") != "success":
        return None
    city = data.get("city") or ""
    region = data.get("regionName") or ""
    country = data.get("country") or ""
    name = ", ".join(part for part in [city, region, country] if part)
    try:
        lat = float(data["lat"])
        lon = float(data["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    return {"name": name or "your approximate current location", "lat": lat, "lon": lon, "approximate": True}


def current_location():
    remembered = memory_location_text()
    if remembered:
        found = geocode_location(remembered)
        if found:
            found["name"] = f"{found['name']} (from memory)"
            return found
    return ip_current_location()


def haversine_miles(first, second):
    radius_miles = 3958.8
    lat1, lon1 = math.radians(first["lat"]), math.radians(first["lon"])
    lat2, lon2 = math.radians(second["lat"]), math.radians(second["lon"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return radius_miles * 2 * math.asin(math.sqrt(a))


def parse_distance_locations(prompt):
    text = re.sub(r"\s+", " ", prompt).strip(" ?.!").strip()
    original_text = text
    text = re.sub(
        r"^\s*(?:what(?:'s| is)?\s+)?(?:the\s+)?(?:distance|driving distance|drive time|driving time)\s+(?:is\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^\s*(?:how\s+far\s+(?:(?:is\s+it|is|to)\s+)?|how\s+long\s+(?:does\s+it\s+take\s+)?(?:to\s+)?drive\s+)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\s*(?:miles|kilometers|km)\s+(?:from\s+)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*drive\s+from\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(?:from|between)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:by car|driving|drive|distance|as the crow flies)\s*$", "", text, flags=re.IGNORECASE)
    patterns = [
        r"(.+?)\s+(?:to|through|toward)\s+(.+)",
        r"(.+?)\s+from\s+(.+)",
        r"(.+?)\s+(?:and|&)\s+(.+)",
    ]
    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            first, second = match.groups()
            return first.strip(), second.strip()
    single_destination = re.match(
        r"^(?:to\s+)?(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if single_destination and re.match(
        r"^\s*(?:how\s+far|how\s+long|distance|driving\s+distance|drive\s+time|driving\s+time|miles\s+from|kilometers\s+from|km\s+from)\b",
        original_text,
        flags=re.IGNORECASE,
    ):
        destination = single_destination.group(1).strip()
        if destination and destination.lower() not in {"distance", "driving distance", "how far", "drive time", "driving time"}:
            return "", destination
    return "", ""


def looks_like_location_pair(first, second, prompt):
    text = f" {prompt.lower()} "
    location_markers = (
        " road ", " rd ", " drive ", " dr ", " street ", " st ", " avenue ", " ave ",
        " lane ", " ln ", " boulevard ", " blvd ", " court ", " ct ", " highway ",
        " hwy ", " texas ", " tx ", " california ", " ca ", " florida ", " fl ",
        " new york ", " ny ", " washington ", " dc ", " united states ", " england ",
        " france ", " canada ", " mexico ",
    )
    if any(marker in text for marker in location_markers):
        return True
    first_terms = re.findall(r"[a-zA-Z0-9]+", first)
    second_terms = re.findall(r"[a-zA-Z0-9]+", second)
    return len(first_terms) >= 3 and len(second_terms) >= 3 and re.search(r"\b(to|between|from)\b", prompt, re.IGNORECASE)


def should_answer_distance(prompt):
    text = prompt.lower().strip()
    first, second = parse_distance_locations(prompt)
    if first and second and looks_like_location_pair(first, second, prompt):
        return True
    if first and second and (re.search(r"\b(distance|how far|how long|driving|miles|kilometers|km)\b", text) or re.search(r"^\s*\d+", text) or " drive " in f" {text} "):
        return True
    if second and not first and re.match(r"^\s*(?:how\s+far|how\s+long|distance|driving\s+distance|drive\s+time|driving\s+time|miles\s+from|kilometers\s+from|km\s+from)\b", text):
        return True
    return text in {"distance", "driving distance", "how far", "drive time", "driving time"}


def driving_route_miles_and_minutes(first, second):
    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{first['lon']},{first['lat']};{second['lon']},{second['lat']}"
    )
    response = requests.get(url, params={"overview": "false", "alternatives": "false"}, timeout=8)
    response.raise_for_status()
    data = response.json()
    routes = data.get("routes") or []
    if not routes:
        return None
    route = routes[0]
    miles = float(route.get("distance", 0)) / 1609.344
    minutes = float(route.get("duration", 0)) / 60
    if miles <= 0 or minutes <= 0:
        return None
    return miles, minutes


def format_drive_time(minutes):
    if minutes < 60:
        return f"{minutes:.0f} minutes"
    hours = int(minutes // 60)
    mins = int(round(minutes % 60))
    if mins == 60:
        hours += 1
        mins = 0
    if mins == 0:
        return f"{hours} hour" if hours == 1 else f"{hours} hours"
    hour_text = f"{hours} hour" if hours == 1 else f"{hours} hours"
    return f"{hour_text} {mins} minutes"


def answer_distance(prompt):
    first_text, second_text = parse_distance_locations(prompt)
    if not second_text:
        return "Tell me the two places in one sentence, Sir, and I will give the driving distance and average time."
    try:
        first = geocode_location(first_text) if first_text else current_location()
        second = geocode_location(second_text)
    except Exception as exc:
        return f"I could not look up those locations: {exc}."
    if not first_text and not first:
        return "I need your current location first, Sir. Tell me something like 'my current location is Waco Texas' and I can use that next time."
    if not first and not second:
        return "I could not find either location in the map database."
    if not first:
        return f"I could not find the starting location: {first_text}."
    if not second:
        return f"I could not find the destination: {second_text}."
    try:
        route = driving_route_miles_and_minutes(first, second)
    except Exception:
        route = None
    if route:
        miles, minutes = route
        qualifier = "approximately " if first.get("approximate") else "about "
        return f"{first['name']} to {second['name']} is {qualifier}{miles:.0f} miles by road, with an average drive time of about {format_drive_time(minutes)}."
    miles = haversine_miles(first, second) * 1.2
    minutes = (miles / 55) * 60
    qualifier = "approximately " if first.get("approximate") else "roughly "
    return f"{first['name']} to {second['name']} is {qualifier}{miles:.0f} driving miles, with an estimated average drive time of about {format_drive_time(minutes)}."


def clean_search_query(prompt):
    query = prompt.strip()
    for phrase in EXPLICIT_SEARCH_PHRASES:
        query = re.sub(rf"\b{re.escape(phrase)}\b", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(please|for me)\b", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\s+", " ", query).strip(" ?.!")
    return query or prompt


def summarize_search_result(result):
    title = clean_whitespace(result.get("title") or "")
    body = clean_whitespace(result.get("body") or "")
    href = clean_whitespace(result.get("href") or result.get("url") or "")
    low_body = body.lower().strip(" .")
    low_title = title.lower().strip(" .")
    generic_news = all(
        phrase in low_body
        for phrase in ["read full articles", "watch videos", "browse thousands"]
    )

    if generic_news or low_body in {"google news", "no summary available", "result"}:
        body = ""
    if generic_news or low_title in {"google news", "result"} or low_title.startswith("google news"):
        title = ""

    sentence = ""
    if body:
        sentence = re.split(r"(?<=[.!?])\s+", body)[0].strip()
    if not sentence and title:
        sentence = title

    if len(sentence) < 12 and title and title.lower() != sentence.lower():
        sentence = f"{title}: {sentence}" if sentence else title
    elif title and sentence and title.lower() not in sentence.lower():
        sentence = f"{title}: {sentence}"

    sentence = clean_web_sentence(sentence)
    if href and href.lower() in sentence.lower():
        sentence = sentence.replace(href, "").strip(" -")
    if len(sentence) > 180:
        sentence = sentence[:177].rstrip() + "..."
    return sentence


def clean_web_sentence(text):
    text = clean_whitespace(text)
    text = re.sub(r"\s+([,.:;!?])", r"\1", text)
    text = re.sub(r"(?<=\w)\s+-\s+(?=\w)", "-", text)
    text = re.sub(r"\bLi\s*\+\s*ions\b", "lithium ions", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" -")
    return text


def is_useful_web_result(result):
    title = clean_whitespace(result.get("title") or "")
    body = clean_whitespace(result.get("body") or "")
    href = clean_whitespace(result.get("href") or result.get("url") or "")
    combined = f"{title} {body} {href}".lower()
    blocked = ["youtube.com", "youtu.be", "tiktok.com", "facebook.com", "instagram.com", "pinterest.com"]
    if any(domain in combined for domain in blocked):
        return False
    if len(body) < 45:
        return False
    return True


def search_query_terms(query):
    ignored = set(CURRENT_SEARCH_TERMS + ["news", "search", "web", "please"])
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", query.lower())
        if (len(token) > 2 or token == "ai") and token not in ignored
    }


def is_relevant_search_result(query, result):
    terms = search_query_terms(query)
    if not terms:
        return True
    content = f"{result.get('title', '')} {result.get('body', '')}".lower()
    if "ai" in terms and ("artificial intelligence" in content or re.search(r"\bai\b", content)):
        return True
    return any(term in content for term in terms)


def run_web_search(query):
    cleaned_query = clean_search_query(query)
    wants_news = "news" in cleaned_query.lower() or "breaking" in cleaned_query.lower()
    results = web_news_results(cleaned_query, limit=3, timeout=4) if wants_news else []
    if not results:
        results = web_results(cleaned_query, limit=3, timeout=4)
    if not results:
        return "I could not reach a useful web result just now."
    fallback_summary = ""
    useful_results = [result for result in results if is_useful_web_result(result)] or results
    for result in useful_results:
        summary = summarize_search_result(result)
        if summary and not fallback_summary:
            fallback_summary = summary
        if summary and is_relevant_search_result(cleaned_query, result):
            return summary
    if fallback_summary:
        return fallback_summary
    return "I found results, but none had a useful short summary."


FACT_QUESTION_STARTS = (
    "what is ", "what are ", "who is ", "who was ", "where is ", "where are ",
    "when is ", "when was ", "when did ", "tell me about ", "define ",
)

SUBJECTIVE_FACT_TERMS = (
    "best", "better", "favorite", "favourite", "worst", "coolest", "nicest",
    "prettiest", "most beautiful", "most fun", "tastiest", "recommend",
    "should i choose", "which should", "what should", "do you think",
    "your opinion", "opinion",
)


def clean_fact_query(prompt):
    query = clean_search_query(prompt)
    if any(term in query.lower() for term in CURRENT_SEARCH_TERMS):
        return query
    volatile_roles = ["president", "governor", "mayor", "ceo", "prime minister", "chairman"]
    if any(role in query.lower() for role in volatile_roles):
        return f"{query} current 2026"
    return query


def fact_question_subject(prompt):
    text = clean_whitespace(prompt).lower().strip(" ?.!").replace("what's", "what is")
    prefixes = [
        "what is ", "what are ", "who is ", "who was ", "where is ", "where are ",
        "when is ", "when was ", "when did ", "tell me about ", "define ",
    ]
    for prefix in prefixes:
        if text.startswith(prefix):
            subject = text[len(prefix):].strip(" ?.!:")
            return re.sub(r"^(the|a|an)\s+", "", subject)
    return ""


def wikipedia_summary(subject):
    subject = clean_whitespace(subject)
    if not subject:
        return ""
    try:
        search_response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": subject, "format": "json", "srlimit": 1},
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        search_response.raise_for_status()
        hits = search_response.json().get("query", {}).get("search", [])
        if not hits:
            return ""
        title = hits[0].get("title", subject)
        summary_response = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        summary_response.raise_for_status()
        data = summary_response.json()
    except Exception:
        return ""
    extract = clean_web_sentence(data.get("extract") or "")
    if not extract or data.get("type") == "disambiguation":
        return ""
    sentence = re.split(r"(?<=[.!?])\s+", extract)[0].strip()
    return sentence


def wikidata_search_entity(query):
    try:
        response = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "search": query,
                "language": "en",
                "format": "json",
                "limit": 1,
            },
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        response.raise_for_status()
        results = response.json().get("search") or []
        return results[0].get("id") if results else ""
    except Exception:
        return ""


def wikidata_entity_label(qid):
    try:
        response = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": qid,
                "props": "labels",
                "languages": "en",
                "format": "json",
            },
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        response.raise_for_status()
        return response.json()["entities"][qid]["labels"]["en"]["value"]
    except Exception:
        return ""


def wikidata_current_claim_name(entity_id, property_id):
    try:
        response = requests.get(
            f"https://www.wikidata.org/wiki/Special:EntityData/{quote(entity_id)}.json",
            headers={"User-Agent": "Jarvis/1.0"},
            timeout=6,
        )
        response.raise_for_status()
        claims = response.json()["entities"][entity_id]["claims"].get(property_id, [])
    except Exception:
        return ""
    ranked = sorted(claims, key=lambda claim: claim.get("rank") != "preferred")
    for claim in ranked:
        qualifiers = claim.get("qualifiers") or {}
        if "P582" in qualifiers:
            continue
        value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        qid = value.get("id") if isinstance(value, dict) else ""
        if qid:
            label = wikidata_entity_label(qid)
            if label:
                return label
    return ""


def current_role_answer(prompt):
    text = prompt.lower().strip(" ?.!")
    match = re.search(r"\b(?:who is|who's|name)\s+(?:the\s+)?current\s+(president|prime minister|governor|mayor|ceo)\s+(?:of|for)\s+(.+)$", text)
    if not match:
        match = re.search(r"\b(?:who is|who's)\s+(?:the\s+)?(president|prime minister|governor|mayor|ceo)\s+(?:of|for)\s+(.+)\s+(?:right now|currently)$", text)
    if not match:
        return ""
    role, place = match.groups()
    property_by_role = {
        "president": "P35",
        "prime minister": "P6",
        "governor": "P6",
        "mayor": "P6",
        "ceo": "P169",
    }
    entity_id = wikidata_search_entity(place)
    property_id = property_by_role.get(role)
    if entity_id and property_id:
        name = wikidata_current_claim_name(entity_id, property_id)
        if name:
            return f"The current {role} of {place.title()} is {name}."
    query = f"current {role} of {place} 2026"
    results = web_results(query, limit=5, timeout=5)
    for result in results:
        title = clean_web_sentence(result.get("title") or "")
        body = clean_web_sentence(result.get("body") or "")
        combined = f"{title}. {body}"
        name_match = re.search(
            rf"(?:current\s+)?{re.escape(role)}(?:\s+of\s+[\w\s]+)?\s+(?:is|:)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{1,3}})|([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{1,3}})\s+is\s+(?:the\s+)?(?:current\s+)?{re.escape(role)}",
            combined,
            flags=re.IGNORECASE,
        )
        if name_match:
            name = next((group for group in name_match.groups() if group), "")
        else:
            name = ""
        if name and role not in name.lower():
            return f"The current {role} of {place.title()} is {name}."
    return ""


def should_answer_web_fact(prompt):
    text = prompt.lower().strip()
    if should_look_up_in_browser(text) or should_find_video(text) or should_find_3d_model(text):
        return False
    if should_answer_distance(text):
        return False
    if any(term in text for term in SUBJECTIVE_FACT_TERMS):
        return False
    if text.startswith(("what should", "should i", "should we", "how should", "can you", "could you", "would you")):
        return False
    return text.startswith(FACT_QUESTION_STARTS)


def run_web_fact(prompt):
    query = clean_fact_query(prompt)
    role_answer = current_role_answer(prompt)
    if role_answer:
        return role_answer
    subject = fact_question_subject(prompt)
    if subject and not any(term in query.lower() for term in CURRENT_SEARCH_TERMS + ["president", "governor", "mayor", "ceo", "prime minister"]):
        summary = wikipedia_summary(subject)
        if summary:
            return summary
    results = web_results(query, limit=5, timeout=5)
    useful_results = [result for result in results if is_useful_web_result(result)] or results
    for result in useful_results:
        if not is_relevant_search_result(query, result):
            continue
        summary = summarize_search_result(result)
        if summary:
            return conversational_fact_sentence(summary)
    return run_web_search(query)


def conversational_fact_sentence(summary):
    summary = clean_web_sentence(summary)
    summary = re.sub(r"^(wikipedia|britannica|official site)\s*:\s*", "", summary, flags=re.IGNORECASE)
    if len(summary) > 220:
        summary = summary[:217].rstrip() + "..."
    return summary


def clean_research_query(prompt):
    text = prompt.strip()
    text = re.sub(r"^\s*(research|do research on|research about|look into)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(please|for me|in detail|deeply)\s*$", "", text, flags=re.IGNORECASE)
    return text.strip(" ?.!") or prompt


def clean_explain_query(prompt):
    text = prompt.strip()
    text = re.sub(r"^\s*(explain|define|what does)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(mean|means)\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(please|for me)\s*$", "", text, flags=re.IGNORECASE)
    return text.strip(" ?.!") or prompt


def web_results(query, limit=5, timeout=8):
    try:
        try:
            ddgs = DDGS(timeout=timeout)
        except TypeError:
            ddgs = DDGS()
        with ddgs:
            return list(ddgs.text(query, max_results=limit))
    except Exception:
        return []


def web_news_results(query, limit=5, timeout=8):
    try:
        try:
            ddgs = DDGS(timeout=timeout)
        except TypeError:
            ddgs = DDGS()
        with ddgs:
            return list(ddgs.news(query, max_results=limit))
    except Exception:
        return []


def bible_reference_text(query):
    if not re.search(r"\b(?:genesis|exodus|leviticus|numbers|deuteronomy|joshua|judges|ruth|samuel|kings|chronicles|ezra|nehemiah|esther|job|psalm|psalms|proverbs|ecclesiastes|isaiah|jeremiah|ezekiel|daniel|hosea|joel|amos|obadiah|jonah|micah|nahum|habakkuk|zephaniah|haggai|zechariah|malachi|matthew|mark|luke|john|acts|romans|corinthians|galatians|ephesians|philippians|colossians|thessalonians|timothy|titus|philemon|hebrews|james|peter|jude|revelation)\b", query, re.IGNORECASE):
        return ""
    if not re.search(r"\d+\s*:\s*\d+", query):
        return ""
    try:
        response = requests.get(
            "https://bible-api.com/" + requests.utils.quote(query),
            timeout=6,
            headers={"User-Agent": "Jarvis/1.0"},
        )
        if response.status_code != 200:
            return ""
        data = response.json()
    except Exception:
        return ""
    reference = data.get("reference") or query
    text = clean_whitespace(data.get("text") or "")
    return f"{reference}: {text}" if text else ""


def clean_whitespace(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def short_source_label(source):
    source = source or "local knowledge"
    if source.startswith("wikipedia:"):
        return source.replace("wikipedia:", "Wikipedia: ")
    if source.startswith("hf:"):
        return "knowledge base"
    return source


def topic_terms(text):
    stop = {"a", "an", "and", "are", "about", "for", "from", "in", "into", "is", "of", "on", "or", "the", "to", "what", "does", "mean"}
    return {
        token for token in re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
        if len(token) > 2 and token not in stop
    }


def relevant_knowledge_hits(topic, hits):
    terms = topic_terms(topic)
    if not terms:
        return []
    relevant = []
    for hit in hits:
        title_terms = topic_terms(hit.title)
        title = re.sub(r"\s+\[\d+\]$", "", hit.title.lower())
        topic_clean = topic.lower().strip()
        if title == topic_clean or topic_clean in title or terms.issubset(title_terms) or len(terms & title_terms) >= max(1, min(2, len(terms))):
            relevant.append(hit)
    return relevant


def research_topic(prompt):
    topic = clean_research_query(prompt)
    kb = KnowledgeBase()
    knowledge_hits = kb.search(topic, limit=4)
    web_hits = web_results(topic, limit=5, timeout=8)
    if any(term in topic.lower() for term in CURRENT_SEARCH_TERMS + ["news"]):
        web_hits = web_news_results(topic, limit=3, timeout=8) + web_hits
    bible_text = bible_reference_text(topic)

    overview = ""
    points = []
    sources = []
    is_current_topic = any(term in topic.lower() for term in CURRENT_SEARCH_TERMS + ["news", "latest"])
    wiki_overview = "" if is_current_topic else wikipedia_summary(topic)
    if wiki_overview:
        overview = wiki_overview
        sources.append("Wikipedia")
    if bible_text:
        if not overview:
            overview = bible_text
        else:
            points.append(bible_text)
        sources.append("Bible API")

    for hit in relevant_knowledge_hits(topic, knowledge_hits)[:3]:
        sentence = first_sentence(hit.text) or hit.text[:220]
        if sentence:
            if not overview:
                overview = sentence
            else:
                points.append(sentence)
            sources.append(f"{hit.title} ({short_source_label(hit.source)})")

    useful_web_hits = [result for result in web_hits if is_useful_web_result(result)] or web_hits
    for result in useful_web_hits[:4]:
        title = clean_whitespace(result.get("title") or "Web result")
        body = clean_whitespace(result.get("body") or "")
        href = result.get("href") or result.get("url") or ""
        if not body:
            continue
        sentence = clean_web_sentence(re.split(r"(?<=[.!?])\s+", body)[0])
        title = clean_web_sentence(title)
        point = f"{title}: {sentence}" if title.lower() not in sentence.lower() else sentence
        if not overview:
            overview = point
        else:
            points.append(point)
        sources.append(href or title)

    if not overview and not points:
        return f"I could not find enough reliable material on {topic}, Sir."

    def research_dedupe_key(text):
        text = clean_web_sentence(text).lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    unique_points = []
    seen = set()
    overview_key = research_dedupe_key(overview)[:180]
    for point in points:
        cleaned_point = clean_web_sentence(point)
        core_point = cleaned_point.split(": ", 1)[-1]
        key = research_dedupe_key(core_point)[:180]
        titled_key = research_dedupe_key(cleaned_point)[:180]
        if overview_key and (key == overview_key or key in overview_key or overview_key in key or titled_key in overview_key or overview_key in titled_key):
            continue
        if key not in seen:
            seen.add(key)
            unique_points.append(cleaned_point)
        if len(unique_points) >= 7:
            break

    source_text = ", ".join(dict.fromkeys(sources[:5]))
    paragraph_parts = [f"Research on {topic}: {overview}"]
    for point in unique_points[:4]:
        cleaned = point.strip()
        if cleaned and cleaned[-1] not in ".!?":
            cleaned += "."
        paragraph_parts.append(cleaned)
    response = " ".join(paragraph_parts)
    if source_text:
        response += f" Sources checked: {source_text}."
    return response


def explain_topic(prompt):
    topic = clean_explain_query(prompt)
    bible_text = bible_reference_text(topic)
    if bible_text:
        passage, _, text = bible_text.partition(": ")
        return f"{passage} says: {text.strip()} In plain terms, this passage is about the central idea in that verse and why it matters in context."

    kb = KnowledgeBase()
    hits = relevant_knowledge_hits(topic, kb.search(topic, limit=6))
    if hits:
        hit = hits[0]
        sentences = split_sentences(hit.text)[:3]
        if sentences:
            simple = sentences[0]
            detail = " ".join(sentences[1:3])
            response = f"{topic}: {simple}."
            if detail:
                response += f" More context: {detail}."
            return response

    results = web_results(f"{topic} definition meaning", limit=3)
    for result in results:
        body = clean_whitespace(result.get("body") or "")
        if body:
            sentence = re.split(r"(?<=[.!?])\s+", body)[0]
            return f"{topic}: {sentence}"

    return f"I do not have enough information to explain {topic} well yet, Sir."


def should_research(prompt):
    return prompt.lower().strip().startswith(("research ", "do research on ", "research about ", "look into "))


def should_explain(prompt):
    text = prompt.lower().strip()
    return text.startswith(("explain ", "define ")) or re.match(r"what does .+ mean\??$", text) is not None


def should_search_web(prompt):
    text = prompt.lower().strip()
    if should_look_up_in_browser(text):
        return False
    if any(phrase in text for phrase in EXPLICIT_SEARCH_PHRASES):
        return True
    if any(text.startswith(start) for start in STATIC_QUESTION_STARTS) and not any(term in text for term in CURRENT_SEARCH_TERMS):
        return False
    temporal = any(term in text for term in CURRENT_SEARCH_TERMS)
    domain = any(term in text for term in WEB_DOMAINS)
    if temporal and domain:
        return True
    if temporal and re.search(r"\b(who|what|when|where|is|are|did|does|won|released)\b", text):
        return True
    if re.search(r"\b(who is|who\'s) the (current|sitting)\b", text):
        return True
    volatile_roles = ["president", "governor", "mayor", "ceo", "prime minister", "chairman"]
    if text.startswith(("who is ", "who\'s ", "name the ")) and any(role in text for role in volatile_roles):
        return True
    return False


def message_status(prompt):
    contacts_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "contacts.json")
    try:
        with open(contacts_path, "r", encoding="utf-8") as file:
            contacts = json.load(file)
    except FileNotFoundError:
        return "I cannot send messages until config/contacts.json exists (local-only, not committed)."

    for name in contacts:
        if name in prompt:
            return "I found the contact, but the SMS/email sending step is not configured yet."
    return "I could not find that contact."



def parse_coordinates(prompt):
    numbers = re.findall(r"-?\d+", prompt)
    if len(numbers) < 2:
        return None
    return int(numbers[0]), int(numbers[1])


def screen_size(prompt):
    width, height = pyautogui.size()
    return f"Screen size is {width} by {height}."


def take_screenshot(prompt):
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    output = SCREENSHOT_DIR / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    pyautogui.screenshot().save(output)
    return f"Screenshot saved to {output}."


def active_window_title():
    try:
        import win32gui

        window = win32gui.GetForegroundWindow()
        return win32gui.GetWindowText(window).strip()
    except Exception:
        return ""


def active_window_process_name():
    try:
        import win32gui
        import win32process

        hwnd = win32gui.GetForegroundWindow()
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        process = psutil.Process(pid)
        return process.name()
    except Exception:
        return ""


def ui_automation_text(limit=30):
    try:
        import comtypes.client
        import win32gui

        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen.UIAutomationClient import IUIAutomation

        uia = comtypes.client.CreateObject(
            "{ff48dba4-60ef-4201-aa87-54103eef594e}",
            interface=IUIAutomation,
        )
        element = uia.ElementFromHandle(win32gui.GetForegroundWindow())
        collection = element.FindAll(4, uia.CreateTrueCondition())
    except Exception:
        return []

    names = []
    for index in range(min(collection.Length, 200)):
        try:
            child = collection.GetElement(index)
            name = re.sub(r"\s+", " ", child.CurrentName or "").strip()
            control = re.sub(r"\s+", " ", child.CurrentClassName or "").strip()
        except Exception:
            continue
        value = name or control
        if value and value not in names:
            names.append(value)
        if len(names) >= limit:
            break
    return names


def capture_screen_image(max_width=1600):
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    image = pyautogui.screenshot()
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.width > max_width:
        ratio = max_width / image.width
        new_size = (max_width, max(1, int(image.height * ratio)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    output = SCREENSHOT_DIR / f"screen_view_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    image.save(output, format="JPEG", quality=85, optimize=True)
    return output, image


def screen_ocr(image):
    if not getattr(pytesseract.pytesseract, "tesseract_cmd", None):
        common_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for path in common_paths:
            if Path(path).exists():
                pytesseract.pytesseract.tesseract_cmd = path
                break
    try:
        text = pytesseract.image_to_string(image)
    except Exception:
        return ""
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if cleaned and cleaned not in lines:
            lines.append(cleaned)
    return "\n".join(lines[:18])


def image_overview(image):
    width, height = image.size
    gray = image.convert("L")
    pixels = list(gray.resize((80, 45)).getdata())
    avg = sum(pixels) / len(pixels)
    dark = sum(1 for pixel in pixels if pixel < 70) / len(pixels)
    light = sum(1 for pixel in pixels if pixel > 200) / len(pixels)

    if avg < 85:
        brightness = "mostly dark"
    elif avg > 185:
        brightness = "mostly light"
    else:
        brightness = "mixed light and dark"

    density = "text-heavy" if dark > 0.18 and light > 0.25 else "visual or sparse"
    return f"{width} by {height}, {brightness}, {density}"


def infer_screen_context(window_title, ocr_text):
    combined = f"{window_title}\n{ocr_text}".lower()
    hints = []
    if any(term in combined for term in ["visual studio code", ".py", "def ", "import ", "terminal", "powershell"]):
        hints.append("coding or terminal work")
    if any(term in combined for term in ["chrome", "edge", "http", "www.", "search"]):
        hints.append("a web browser or web page")
    if any(term in combined for term in ["error", "traceback", "exception", "failed"]):
        hints.append("an error or failure message")
    if any(term in combined for term in ["jarvis", "user:", "assistant", "codex"]):
        hints.append("a Jarvis/Codex conversation or project")
    if any(term in combined for term in ["notepad", ".txt", "document", "word"]):
        hints.append("a document or note")
    return hints


def describe_screen(prompt):
    screenshot_path, image = capture_screen_image()
    window_title = active_window_title()
    process_name = active_window_process_name()
    ui_text = ui_automation_text()
    ocr_text = screen_ocr(image)
    overview = image_overview(image)
    combined_text = "\n".join([window_title, process_name, "\n".join(ui_text), ocr_text])
    hints = infer_screen_context(window_title, combined_text)

    parts = []
    if window_title:
        app_name = process_name.removesuffix(".exe") if process_name else "the active app"
        parts.append(f"You are looking at {window_title} in {app_name}.")
    if hints:
        parts.append("It appears to be " + ", ".join(hints[:2]) + ".")
    else:
        parts.append(f"The screen is {overview}.")
    if ui_text:
        parts.append("I can make out: " + "; ".join(ui_text[:5]) + ".")
    if ocr_text:
        quoted = "; ".join(ocr_text.splitlines()[:4])
        parts.append(f"Text I can read: {quoted}.")
    else:
        parts.append("I cannot read much text clearly from this screenshot.")
    return " ".join(parts)


def should_describe_screen(prompt):
    text = prompt.lower().strip(" ?.!").replace("what's", "what is")
    screen_phrases = [
        "what am i looking at",
        "what is on my screen",
        "what is on the screen",
        "describe my screen",
        "describe the screen",
        "read my screen",
        "look at my screen",
        "look at the screen",
        "analyze my screen",
        "analyze the screen",
    ]
    return any(phrase in text for phrase in screen_phrases)


def get_object_model():
    global OBJECT_MODEL
    if OBJECT_MODEL is None:
        from ultralytics import YOLO

        OBJECT_MODEL = YOLO(str(PROJECT_ROOT / "yolo11x.pt"))
    return OBJECT_MODEL


def identify_camera_objects(prompt):
    cap = cv2.VideoCapture(0)
    try:
        for _ in range(8):
            cap.read()
        success, frame = cap.read()
    finally:
        cap.release()

    if not success:
        return "I could not access the camera for object identification."

    model = get_object_model()
    results = model(frame, stream=False, verbose=False)
    seen = {}
    ignored = {"person"}

    for result in results:
        for box in result.boxes:
            confidence = float(box.conf)
            if confidence < 0.3:
                continue
            label = model.names[int(box.cls)]
            if label in ignored:
                continue
            seen[label] = seen.get(label, 0) + 1

    if not seen:
        return "I did not identify any clear objects through the camera."

    items = []
    for label, count in sorted(seen.items()):
        if count == 1:
            items.append(f"1 {label}")
        else:
            items.append(f"{count} {label}s")
    return "Camera object detection: " + ", ".join(items) + "."


def should_identify_camera_objects(prompt):
    text = prompt.lower().strip(" ?.!").replace("what's", "what is")
    object_phrases = [
        "what do you see",
        "what can you see",
        "identify objects",
        "recognize objects",
        "object identification",
    ]
    return any(phrase in text for phrase in object_phrases)


def click_screen(prompt):
    coords = parse_coordinates(prompt)
    if not coords:
        return "Tell me coordinates, like: click at 500 300."
    x, y = coords
    if "right" in prompt:
        pyautogui.click(x=x, y=y, button="right")
        return f"Right clicked at {x}, {y}."
    if "double" in prompt:
        pyautogui.doubleClick(x=x, y=y)
        return f"Double clicked at {x}, {y}."
    pyautogui.click(x=x, y=y)
    return f"Clicked at {x}, {y}."


def move_mouse(prompt):
    coords = parse_coordinates(prompt)
    if not coords:
        return "Tell me coordinates, like: move mouse to 500 300."
    x, y = coords
    pyautogui.moveTo(x, y, duration=0.15)
    return f"Moved mouse to {x}, {y}."


def scroll_screen(prompt):
    amount_match = re.search(r"-?\d+", prompt)
    amount = int(amount_match.group()) if amount_match else 5
    if "down" in prompt:
        amount = -abs(amount)
    elif "up" in prompt:
        amount = abs(amount)
    pyautogui.scroll(amount)
    return f"Scrolled {'up' if amount > 0 else 'down'} {abs(amount)} clicks."


def press_key(prompt):
    text = prompt.lower().strip()
    if text.startswith("press "):
        key_text = text.removeprefix("press ").strip()
    elif text.startswith("hit "):
        key_text = text.removeprefix("hit ").strip()
    else:
        key_text = text
    key_text = key_text.replace(" key", "").replace("space bar", "space").strip()
    allowed = set(pyautogui.KEYBOARD_KEYS)
    if key_text not in allowed:
        return f"I do not recognize the key '{key_text}'."
    pyautogui.press(key_text)
    return f"Pressed {key_text}."


def press_hotkey(prompt):
    text = prompt.lower()
    for prefix in ["press", "hotkey", "shortcut"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    text = text.replace("control", "ctrl").replace(" plus ", " ").replace("+", " ")
    keys = [part for part in re.split(r"\s+", text) if part]
    allowed = set(pyautogui.KEYBOARD_KEYS)
    if len(keys) < 2:
        return "Tell me a shortcut like: hotkey ctrl c."
    invalid = [key for key in keys if key not in allowed]
    if invalid:
        return f"I do not recognize these keys: {', '.join(invalid)}."
    pyautogui.hotkey(*keys)
    return f"Pressed shortcut {'+'.join(keys)}."


def safe_project_path(raw_path):
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned or cleaned in {"project", "files"}:
        return PROJECT_ROOT
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    root = PROJECT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("That path is outside the Jarvis project folder.")
    return resolved


def list_project_files(prompt):
    files = []
    for path in PROJECT_ROOT.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and ".git" not in path.parts:
            files.append(str(path.relative_to(PROJECT_ROOT)))
        if len(files) >= 40:
            break
    if not files:
        return "I did not find project files."
    return "Project files: " + "; ".join(files)


def find_project_file(prompt):
    query = prompt.lower()
    for phrase in ["find file", "find project file", "locate file", "where is"]:
        query = query.replace(phrase, "")
    query = query.strip(" :,.?")
    if not query:
        return "Tell me the file name to find."
    matches = []
    for path in PROJECT_ROOT.rglob("*"):
        if path.is_file() and query in path.name.lower() and "__pycache__" not in path.parts:
            matches.append(str(path.relative_to(PROJECT_ROOT)))
        if len(matches) >= 10:
            break
    if not matches:
        return f"I could not find a project file matching {query}."
    return "Matching files: " + "; ".join(matches)


def search_project_text(prompt):
    query = prompt
    for phrase in ["search project for", "search files for", "find text", "grep"]:
        query = re.sub(phrase, "", query, flags=re.IGNORECASE)
    query = query.strip(" :,.?")
    if not query:
        return "Tell me the text to search for."
    matches = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix.lower() not in {".py", ".txt", ".md", ".json", ".csv", ".toml", ".yaml", ".yml"}:
            continue
        try:
            for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                if query.lower() in line.lower():
                    matches.append(f"{path.relative_to(PROJECT_ROOT)}:{line_no}: {line.strip()[:120]}")
                    break
        except OSError:
            continue
        if len(matches) >= 10:
            break
    if not matches:
        return f"I could not find '{query}' in project text files."
    return "Found matches: " + " | ".join(matches)


def read_project_file(prompt):
    target = prompt
    for phrase in ["read file", "open file", "show file", "cat"]:
        target = re.sub(phrase, "", target, flags=re.IGNORECASE)
    target = target.strip(" :,.?")
    if not target:
        return "Tell me which project file to read."
    try:
        path = safe_project_path(target)
    except ValueError as exc:
        return str(exc)
    if not path.exists() or not path.is_file():
        return f"I could not find {target}."
    if path.suffix.lower() not in {".py", ".txt", ".md", ".json", ".csv", ".toml", ".yaml", ".yml"}:
        return "I only read text-like project files right now."
    content = path.read_text(encoding="utf-8", errors="ignore")
    if len(content) > READ_TEXT_LIMIT:
        content = content[:READ_TEXT_LIMIT] + "\n...truncated..."
    return f"{path.relative_to(PROJECT_ROOT)}:\n{content}"


def project_summary(prompt):
    py_files = list(PROJECT_ROOT.rglob("*.py"))
    data_files = [path for path in PROJECT_ROOT.rglob("*") if path.is_file() and path.suffix.lower() in {".json", ".txt", ".bin"}]
    core_files = [path.name for path in (PROJECT_ROOT / "jarvis_core").glob("*.py")]
    return (
        f"Jarvis project summary: {len(py_files)} Python files, {len(data_files)} data/text files. "
        f"Core modules: {', '.join(core_files)}. Active entry point is main.py."
    )


def extract_memory_text(prompt):
    text = prompt.strip()
    for prefix in ["remember that", "remember", "save memory", "make a note that", "note that"]:
        if text.lower().startswith(prefix):
            return text[len(prefix):].strip(" :,.!")
    return ""


def memory_query(prompt):
    text = prompt.strip()
    lowered = text.lower()
    patterns = [
        "what do you remember about",
        "what do you know about",
        "recall",
        "search memory for",
        "do you remember",
    ]
    for pattern in patterns:
        if lowered.startswith(pattern):
            return text[len(pattern):].strip(" :,.?")
    return ""


PROFILE_FACT_PATTERNS = [
    re.compile(r"^(?:my name is|call me)\s+(.+)$", re.IGNORECASE),
    re.compile(r"^(?:my age is|i am|i'm)\s+(\d{1,3})(?:\s*(?:years old|year old|yo))?$", re.IGNORECASE),
    re.compile(r"^my favorite\s+(.+?)\s+(?:is|are)\s+(.+)$", re.IGNORECASE),
    re.compile(r"^my\s+(.+?)\s+(?:is|are)\s+(.+)$", re.IGNORECASE),
    re.compile(r"^i am\s+(.+)$", re.IGNORECASE),
    re.compile(r"^i'm\s+(.+)$", re.IGNORECASE),
    re.compile(r"^i (?:like|love|prefer|hate|use|live in|work on|care about)\s+(.+)$", re.IGNORECASE),
    re.compile(r"^my favorite\s+(.+)$", re.IGNORECASE),
]


def extract_profile_fact(prompt):
    text = prompt.strip(" .!?")
    lowered = text.lower()
    if lowered.startswith(("what ", "who ", "why ", "how ", "when ", "where ", "do ", "does ", "did ", "can ", "could ")):
        return ""
    for pattern in PROFILE_FACT_PATTERNS:
        if pattern.match(text):
            return text
    return ""


def remember_profile_fact(prompt):
    fact = extract_profile_fact(prompt)
    if not fact:
        return "I did not find a personal fact to remember, Sir."
    store_profile_fact(fact)
    if re.match(r"^(?:my name is|call me)\s+", fact, re.IGNORECASE):
        return "I will remember your name, Sir."
    if is_age_fact(fact):
        return "I will remember your age, Sir."
    return f"I will remember that, Sir."


def is_age_fact(text):
    return re.match(r"^(?:my age is|i am|i'm)\s+\d{1,3}(?:\s*(?:years old|year old|yo))?$", text.lower().strip()) is not None


def normalize_profile_fact(text):
    stripped = text.strip(" .!")
    age_match = re.match(r"^(?:my age is|i am|i'm)\s+(\d{1,3})(?:\s*(?:years old|year old|yo))?$", stripped, re.IGNORECASE)
    if age_match:
        return f"my age is {age_match.group(1)}"
    return stripped


def infer_profile_tags(text):
    lowered = text.lower()
    if re.match(r"^(?:my name is|call me)\s+", lowered):
        return ["profile", "name"]
    if is_age_fact(text):
        return ["profile", "age"]
    if lowered.startswith(("i am ", "i'm ")):
        return ["profile", "identity"]
    if lowered.startswith("my favorite "):
        return unique_tags(["profile", "favorite"] + infer_tags(text))
    return ["profile"] + infer_tags(text)[:5]


def unique_tags(tags):
    unique = []
    for tag in tags:
        if tag and tag not in unique:
            unique.append(tag)
    return unique[:8]


def clean_profile_key(key):
    key = re.sub(r"\s+", " ", key.lower()).strip(" .?!")
    key = re.sub(r"^(?:the|a|an)\s+", "", key)
    return key


def parse_profile_statement(text):
    text = (text or "").strip(" .!")
    patterns = [
        (r"^(?:my name is|call me)\s+(.+)$", "name", 1),
        (r"^my age is\s+(\d{1,3})$", "age", 1),
        (r"^(?:i am|i'm)\s+(\d{1,3})(?:\s*(?:years old|year old|yo))?$", "age", 1),
        (r"^my favorite\s+(.+?)\s+(?:is|are)\s+(.+)$", "favorite {0}", 2),
        (r"^my\s+(.+?)\s+(?:is|are)\s+(.+)$", "{0}", 2),
        (r"^i live in\s+(.+)$", "live in", 1),
        (r"^i (like|love|prefer|hate|use|work on|care about)\s+(.+)$", "{0}", 2),
    ]
    for pattern, key_template, value_group in patterns:
        match = re.match(pattern, text, re.IGNORECASE)
        if not match:
            continue
        if "{0}" in key_template:
            key = key_template.format(clean_profile_key(match.group(1)))
        else:
            key = key_template
        return clean_profile_key(key), match.group(value_group).strip(" .!")
    return None, None


def store_profile_fact(fact):
    normalized = normalize_profile_fact(fact)
    key, _ = parse_profile_statement(normalized)
    if not key:
        key, _ = parse_profile_statement(fact)
    if key:
        return MEMORY.remember_profile(key, normalized, tags=infer_profile_tags(normalized))
    return MEMORY.remember(normalized, tags=infer_profile_tags(normalized), source="profile")


def parse_profile_question(prompt):
    text = re.sub(r"\s+", " ", prompt.lower()).strip(" ?.!").replace("what's", "what is")
    if should_report_system_resources(text) or "battery" in text:
        return ""
    patterns = [
        (r"^(?:what is|what are|who is)\s+my\s+(.+)$", 1),
        (r"^do you know my\s+(.+)$", 1),
    ]
    for pattern, group in patterns:
        match = re.match(pattern, text)
        if match:
            return clean_profile_key(match.group(group))
    if text == "who am i":
        return "name"
    if text == "how old am i":
        return "age"
    match = re.match(r"^where do i live$", text)
    if match:
        return "live in"
    match = re.match(r"^what do i (like|love|prefer|hate|use|work on|care about)$", text)
    if match:
        return clean_profile_key(match.group(1))
    return ""


def answer_profile_question(prompt):
    key = parse_profile_question(prompt)
    if not key:
        return ""

    for item in MEMORY.search(key, limit=30):
        memory_key, value = parse_profile_statement(item.get("text", ""))
        if memory_key == key and value:
            return format_profile_memory_payload(key, [(memory_key, value)])
    related = related_profile_matches(key)
    if related:
        return format_profile_memory_payload(key, related)
    if key == "live in":
        return format_profile_memory_payload(key, [], missing="where you live")
    if key in {"like", "love", "prefer", "hate", "use", "work on", "care about"}:
        return format_profile_memory_payload(key, [], missing=f"what you {key}")
    return format_profile_memory_payload(key, [], missing=f"your {key}")


def format_profile_memory_answer(question_key, facts):
    if not facts:
        return f"I do not have your {question_key} saved in memory yet."
    if len(facts) == 1:
        key, value = facts[0]
        return f"Your {key} is {value}."
    pieces = [f"your {key} is {value}" for key, value in facts]
    return "In memory, " + join_naturally(pieces) + "."


def join_naturally(items):
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]}, and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def related_profile_matches(key):
    key_terms = profile_key_terms(key)
    if not key_terms:
        return []
    matches = {}
    for item in MEMORY.all():
        memory_key, value = parse_profile_statement(item.get("text", ""))
        if not memory_key or not value or memory_key == key:
            continue
        memory_terms = profile_key_terms(memory_key)
        if not key_terms.issubset(memory_terms):
            continue
        matches[memory_key] = value
    return list(matches.items())[:5]


def profile_key_terms(key):
    ignored = {"my", "the", "a", "an"}
    return {
        token for token in re.findall(r"[a-zA-Z0-9]+", clean_profile_key(key))
        if token not in ignored
    }


def format_profile_memory_payload(question_key, facts, missing=""):
    lines = [
        "PROFILE_MEMORY_FACTS",
        f"question_key: {question_key}",
    ]
    if missing:
        lines.append(f"missing: {missing}")
    if facts:
        lines.append("facts:")
        for key, value in facts:
            lines.append(f"- {key}: {value}")
    else:
        lines.append("facts: none")
    return "\n".join(lines)


def remember_fact(prompt):
    fact = extract_memory_text(prompt)
    if not fact:
        return "Tell me what to remember, Sir."
    if extract_profile_fact(fact):
        store_profile_fact(fact)
        if is_age_fact(fact):
            return "Remembered your age, Sir."
        if re.match(r"^(?:my name is|call me)\s+", fact, re.IGNORECASE):
            return "Remembered your name, Sir."
        return "Remembered that about you, Sir."
    item = MEMORY.remember(fact)
    return f"Remembered: {item.text}."


def recall_memory(prompt):
    query = memory_query(prompt)
    return format_memories(MEMORY.search(query, limit=5))


def list_memories(prompt):
    return format_memories(MEMORY.recent(limit=7))


def forget_memory(prompt):
    query = prompt.replace("forget", "", 1).replace("memory", "", 1).strip(" :,.?")
    if not query:
        return "Tell me what memory to forget, Sir."
    removed = MEMORY.forget(query)
    if not removed:
        return "I did not find a matching memory to forget, Sir."
    return f"Forgot {len(removed)} matching memory item{'s' if len(removed) != 1 else ''}."



def show_tools(prompt):
    return "Available tools: " + "; ".join(get_registry().describe())


def get_registry():
    registry = ToolRegistry()
    registry.register(Tool("system_status", "read actual CPU, GPU, RAM, storage, and battery stats", should_report_system_resources, system_resource_status))
    registry.register(Tool(
        "memory_remember",
        "store facts the user asks Jarvis to remember",
        lambda p: p.startswith(("remember ", "remember that ", "save memory", "make a note that", "note that")),
        remember_fact,
    ))
    registry.register(Tool(
        "profile_recall",
        "answer direct questions from Jarvis memory about the user",
        lambda p: bool(answer_profile_question(p)),
        answer_profile_question,
        direct_result=False,
    ))
    registry.register(Tool(
        "profile_remember",
        "store simple personal facts without needing the word remember",
        lambda p: bool(extract_profile_fact(p)),
        remember_profile_fact,
    ))
    registry.register(Tool(
        "memory_recall",
        "search Jarvis long-term memory",
        lambda p: p.startswith(("what do you remember about", "what do you know about", "recall", "search memory for", "do you remember")),
        recall_memory,
    ))
    registry.register(Tool(
        "memory_list",
        "list recent memories",
        lambda p: p in {"list memories", "show memories", "what do you remember"},
        list_memories,
    ))
    registry.register(Tool(
        "memory_forget",
        "delete memories matching a phrase",
        lambda p: p.startswith("forget ") and "memory" in p,
        forget_memory,
    ))
    registry.register(Tool(
        "tools",
        "list the tools Jarvis can currently use",
        lambda p: p in {"list tools", "show tools", "what tools do you have", "what can you do"},
        show_tools,
    ))
    registry.register(Tool("research", "pull together multiple local and web sources into a detailed answer", should_research, research_topic))
    registry.register(Tool("explain", "explain a word, concept, topic, or biblical reference", should_explain, explain_topic))
    registry.register(Tool("distance", "calculate straight-line distance between two places", should_answer_distance, answer_distance))
    registry.register(Tool("message", "check whether a contact can be messaged", lambda p: p.startswith(("message ", "text ", "send message", "send text")), message_status))
    registry.register(Tool("weather", "get current weather for a location", lambda p: "weather" in p and "weather radar" not in p, get_weather))
    registry.register(Tool("battery", "read laptop battery status", lambda p: "battery" in p, lambda p: battery_status()))
    registry.register(Tool("date_time", "answer current local date or time", should_handle_date_time, current_date_time))
    registry.register(Tool("screen_describe", "describe the current desktop screen using a vision model", should_describe_screen, describe_screen))
    registry.register(Tool("camera_objects", "identify visible objects through the camera", should_identify_camera_objects, identify_camera_objects))
    registry.register(Tool("screenshot", "capture the screen and save it under data/screenshots", lambda p: "screenshot" in p or "screen shot" in p, take_screenshot))
    registry.register(Tool("screen_size", "report current screen width and height", lambda p: p in {"screen size", "what is my screen size", "display size"}, screen_size))
    registry.register(Tool("mouse_move", "move the mouse pointer to x y coordinates", lambda p: p.startswith(("move mouse", "move cursor")), move_mouse))
    registry.register(Tool("mouse_click", "click, double click, or right click at x y coordinates", lambda p: "click" in p and re.search(r"\d+", p), click_screen))
    registry.register(Tool("scroll", "scroll the active window up or down", lambda p: p.startswith("scroll "), scroll_screen))
    registry.register(Tool("hotkey", "press a keyboard shortcut like ctrl c", lambda p: p.startswith(("hotkey ", "shortcut ")) or re.match(r"press (ctrl|alt|shift|win|command)\b", p), press_hotkey))
    registry.register(Tool("press_key", "press one keyboard key like enter, tab, escape, or space", lambda p: p.startswith(("press ", "hit ")), press_key))
    registry.register(Tool("project_summary", "summarize the local Jarvis project structure", lambda p: p in {"project summary", "summarize project", "summarize jarvis", "what is in this project"}, project_summary))
    registry.register(Tool("project_list", "list files in the Jarvis project", lambda p: p in {"list project files", "show project files", "list files"}, list_project_files))
    registry.register(Tool("project_find_file", "find project files by name", lambda p: p.startswith(("find file", "find project file", "locate file", "where is")), find_project_file))
    registry.register(Tool("project_search", "search text inside project files", lambda p: p.startswith(("search project for", "search files for", "find text", "grep")), search_project_text))
    registry.register(Tool("project_read", "read a text-like project file", lambda p: p.startswith(("read file", "show file", "cat")), read_project_file))
    registry.register(Tool("video_lookup", "open YouTube search results for requested videos", should_find_video, find_video))
    registry.register(Tool("model_lookup", "open browser results for 3D models and STL files", should_find_3d_model, find_3d_model))
    registry.register(Tool("youtube_play", "play the first saved YouTube search result", should_play_youtube, play_youtube))
    registry.register(Tool("youtube_pause", "pause the active YouTube video", should_pause_youtube, pause_youtube))
    registry.register(Tool("youtube_stop", "return from a YouTube video to the saved results page", should_stop_youtube, stop_youtube))
    registry.register(Tool("browser_lookup", "open Chrome and search a query for the user to read", should_look_up_in_browser, look_up_in_browser))
    registry.register(Tool("open", "open configured desktop applications", lambda p: "open" in p, open_requested_app))
    registry.register(Tool("type", "type requested text into the active window", lambda p: p.startswith(("type ", "write ")), type_requested_text))
    registry.register(Tool("math", "calculate arithmetic, algebra, calculus, limits, and percentages", should_handle_math, answer_math))
    registry.register(Tool(
        "system",
        "adjust volume, mute, sound, screen, and brightness controls",
        lambda p: re.search(r"\b(volume|brightness|mute|sound|screen|audio)\b", p) is not None,
        lambda p: adjust_system_controls(p) or "No system control matched.",
    ))
    registry.register(Tool("web_fact", "answer factual questions from the web when local memory does not have them", should_answer_web_fact, run_web_fact))
    registry.register(Tool("search", "search the web when the prompt needs current or online information", should_search_web, run_web_search))
    return registry


def split_compound_prompt(prompt):
    text = prompt.strip()
    parts = [
        part.strip()
        for part in re.split(r"\s+(?:and then|then|and)\s+", text, flags=re.IGNORECASE)
        if part.strip()
    ]
    if len(parts) < 2:
        return []
    actionable = ("open ", "type ", "write ", "press ", "hotkey ", "shortcut ", "click ", "move ", "scroll ")
    if not all(part.lower().startswith(actionable) for part in parts):
        return []
    return parts


def route_single_tool(prompt):
    try:
        routed = get_registry().route(prompt)
        if routed:
            name, message, tool = routed
            return ToolResult(name, message, direct_result=tool.direct_result)
    except Exception as exc:
        return ToolResult("error", f"I hit an error while using that tool: {exc}")

    return None


def route_tool(prompt):
    parts = split_compound_prompt(prompt)
    if parts:
        results = []
        direct = True
        for index, part in enumerate(parts):
            result = route_single_tool(part)
            if not result:
                results.append(f"I could not complete '{part}'.")
                direct = False
                continue
            results.append(result.message)
            direct = direct and result.direct_result
            if result.name in {"open", "browser_lookup"} and index < len(parts) - 1:
                pyautogui.sleep(0.8)
        return ToolResult("compound", " ".join(results), direct_result=direct)

    return route_single_tool(prompt)
