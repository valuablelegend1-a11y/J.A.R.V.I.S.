from jarvis_core.command_tools import open_requested_app


def open_app(title, prompt, id):
    result = open_requested_app(prompt)
    print(f"{title} {result} {id}")
    return result
