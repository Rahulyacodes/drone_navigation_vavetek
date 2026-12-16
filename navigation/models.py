"""Validated scene data shared by the navigation tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _check_point_size(value: object) -> object:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("expected exactly 3 coordinates [x, y, z]")
    return value


Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Point = Annotated[tuple[Number, Number, Number], BeforeValidator(_check_point_size)]
Identifier = Annotated[str, Field(pattern=r"\S")]
Preference = Literal["shortest", "clearance"]


class Box(BaseModel):
    """Axis-aligned box described by two opposite corners in metres."""

    model_config = ConfigDict(frozen=True)

    min: Point
    max: Point

    @model_validator(mode="after")
    def check_corners(self) -> "Box":
        for axis, low, high in zip("xyz", self.min, self.max):
            if low > high:
                raise ValueError(f"min exceeds max on the {axis} axis")
        return self


class Obstacle(Box):
    id: Identifier


class Scene(BaseModel):
    """One snapshot of the scene. Feasibility is checked after loading."""

    model_config = ConfigDict(frozen=True)

    id: Identifier
    bounds: Box
    start: Point
    goal: Point
    max_altitude: Number
    max_distance: Number = Field(gt=0)
    clearance: Number = Field(ge=0)
    obstacles: tuple[Obstacle, ...]
    preference: Preference = "shortest"
