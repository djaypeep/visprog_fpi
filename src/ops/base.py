"""Abstract base class for executable DSL operators."""

from abc import ABC, abstractmethod
from typing import Any
from ..vis import format_val


class BaseModule(ABC):
    """Base contract for every VisProg operator."""

    name: str = ""
    signature: str = ""
    description: str = ""
    required_args: tuple[str, ...] = ()
    optional_args: tuple[str, ...] = ()
    coord_space_mode: str = "none"
    checks_image_region_space: bool = False

    @abstractmethod
    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Any:
        ...

    def get_candidates(self) -> list[Any]:
        """Return optional multi-candidate outputs produced by the latest execution."""
        return []

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        args_str = ", ".join(
            f"<span style='color:#d97706;font-weight:600;'>{k}</span>={format_val(v, 100)}"
            for k, v in args.items()
        )
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = "
            f"<b style='color:#b91c1c;'>{self.name}</b>({args_str}) &rarr; {format_val(output)}"
        )
