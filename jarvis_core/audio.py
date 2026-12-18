import asyncio
import msvcrt
import os
import random
import string
import time

import edge_tts
import numpy as np
import sounddevice as sd
from just_playback import Playback

from jarvis_core.ui_state import clear_ui_state, set_ui_state


class Speaker:
    def __init__(self, voice_name="en-GB-RyanNeural", interrupt_threshold=0.035):
        self.voice_name = voice_name
        self.playback = Playback()
        self.interrupt_threshold = interrupt_threshold

    async def say(self, words):
        random_id = "".join(random.choices(string.ascii_letters, k=5))
        output = f"speech_{random_id}.mp3"

        if self.playback.active:
            self.playback.stop()

        try:
            communicate = edge_tts.Communicate(words, self.voice_name)
            await communicate.save(output)
            self.playback.load_file(output)
            self.playback.play()
            set_ui_state("speaking")

            started_at = time.monotonic()
            speech_hits = 0
            try:
                with sd.InputStream(samplerate=16000, channels=1) as stream:
                    while self.playback.active:
                        if self.keyboard_interrupted():
                            self.playback.stop()
                            break
                        if time.monotonic() - started_at >= 0.35 and self.speech_interrupted(stream):
                            speech_hits += 1
                        else:
                            speech_hits = 0
                        if speech_hits >= 2:
                            self.playback.stop()
                            break
                        await asyncio.sleep(0.03)
            except Exception:
                while self.playback.active:
                    if self.keyboard_interrupted():
                        self.playback.stop()
                        break
                    await asyncio.sleep(0.03)

            self.playback.stop()
        finally:
            clear_ui_state()
            remove_file(output)

    def stop(self):
        if self.playback.active:
            self.playback.stop()
        clear_ui_state()

    def keyboard_interrupted(self):
        return msvcrt.kbhit()

    def speech_interrupted(self, stream):
        chunk, _ = stream.read(800)
        volume = np.linalg.norm(chunk) / np.sqrt(len(chunk))
        return volume > self.interrupt_threshold

    def interrupted(self, stream):
        return self.keyboard_interrupted() or self.speech_interrupted(stream)


def remove_file(path):
    if os.path.exists(path):
        try:
            os.remove(path)
        except PermissionError:
            pass


def clean_old_audio(directory="."):
    for file_name in os.listdir(directory):
        if file_name.startswith("speech_") and file_name.endswith(".mp3"):
            remove_file(os.path.join(directory, file_name))
