from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    matcher: Callable[[str], bool]
    handler: Callable[[str], str]
    direct_result: bool = True
    requires_confirmation: bool = False


class ToolRegistry:
    def __init__(self):
        self.tools = []

    def register(self, tool):
        self.tools.append(tool)
        return tool

    def route(self, prompt):
        original = prompt.strip()
        normalized = original.lower()
        for tool in self.tools:
            if tool.matcher(normalized):
                return tool.name, tool.handler(original), tool
        return None

    def describe(self):
        return [f"{tool.name}: {tool.description}" for tool in self.tools]
