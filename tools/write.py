import keyboard

def write(prompt):
    sentence = prompt.split("type")[-1].strip()
    keyboard.write(sentence)