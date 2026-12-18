from jarvis_core.command_tools import message_status


def message(title, prompt, id):
    result = message_status(prompt)
    print(f"{title} {result} {id}")
    return result
