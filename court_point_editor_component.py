from pathlib import Path

import streamlit.components.v1 as components


_COMPONENT_FUNC = components.declare_component(
    "court_point_editor",
    path=str(Path(__file__).parent / "components" / "court_point_editor"),
)


def court_point_editor(
    image_data_url: str,
    points,
    width: int = 1100,
    points_version: int = 0,
    key: str | None = None,
):
    return _COMPONENT_FUNC(
        image=image_data_url,
        points=points,
        width=width,
        points_version=points_version,
        key=key,
        default=points,
    )
