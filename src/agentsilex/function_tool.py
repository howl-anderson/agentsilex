from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class FunctionTool:
    name: str
    description: str
    function: Callable
    parameters_specification: dict[str, Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)
