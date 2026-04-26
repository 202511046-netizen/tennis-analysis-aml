from pathlib import Path

import streamlit.components.v1 as components


_COMPONENT_FUNC = components.declare_component(
    "tennis_presentation",
    path=str(Path(__file__).parent / "components" / "tennis_presentation"),
)


def tennis_presentation(data: dict, height: int = 720, key: str | None = None):
    return _COMPONENT_FUNC(
        data=data,
        height=height,
        key=key,
        default=None,
    )
