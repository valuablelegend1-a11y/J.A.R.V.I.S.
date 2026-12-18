import sys


def safe_print(*values, sep=" ", end="\n"):
    text = sep.join(str(value) for value in values)
    encoding = sys.stdout.encoding or "utf-8"
    safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    sys.stdout.write(safe_text + end)
