"""The one film input shape every feature uses, plus shared limits."""

from pydantic import BaseModel, Field, field_validator

from core.features import GENRES

BUDGET_MIN, BUDGET_MAX = 1_000_000, 400_000_000
RUNTIME_MIN, RUNTIME_MAX = 60, 240
BREAKEVEN_DEFAULT, BREAKEVEN_MIN, BREAKEVEN_MAX = 2.5, 1.0, 5.0


class FilmInput(BaseModel):
    title: str | None = Field(None, max_length=100)
    budget: float = Field(..., ge=BUDGET_MIN, le=BUDGET_MAX, description="Production budget in US dollars")
    genres: list[str] = Field(..., min_length=1, max_length=3)
    release_month: int = Field(..., ge=1, le=12)
    runtime: float = Field(..., ge=RUNTIME_MIN, le=RUNTIME_MAX, description="Minutes")
    is_sequel: bool = False
    based_on_book: bool = False
    major_studio: bool = False
    english: bool = True

    @field_validator("genres")
    @classmethod
    def known_genres(cls, value):
        unknown = [g for g in value if g not in GENRES]
        if unknown:
            raise ValueError(f"unknown genre(s): {unknown}. Choose from: {GENRES}")
        return list(dict.fromkeys(value))  # drop duplicates, keep order
