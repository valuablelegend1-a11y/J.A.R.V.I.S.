import asyncio
import subprocess
import sys

from jarvis_core.ui_state import clear_ui_state
from main import clean_old_audio, id, main


if __name__ == "__main__":
    clear_ui_state()
    ui_process = subprocess.Popen([sys.executable, "jarvis_ui.py"])
    clean_old_audio()
    try:
        asyncio.run(main("JARVIS: ", id))
    finally:
        clear_ui_state()
        if ui_process.poll() is None:
            ui_process.terminate()
