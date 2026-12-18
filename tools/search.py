from jarvis_core.command_tools import run_web_search


def search(title, prompt, id):
    result = run_web_search(prompt)
    print(f"{title} {result} {id}")
    return result
