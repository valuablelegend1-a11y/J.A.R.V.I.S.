from jarvis_core.command_tools import get_weather


def weather(title, prompt, id):
    result = get_weather(prompt)
    print(f"{title} {result} {id}")
    return result
