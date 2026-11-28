"""Defines and validates the structured output for Gemini classifications.
Ensures consistent topics, sentiments, and side-effect flags.
Used by the Gemini Batch API.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Classification(BaseModel):
    """Validate one comment prediction before it is saved or evaluated."""

    model_config = ConfigDict(extra="forbid")

    topic: Literal[
        "effect", "side_effect", "price_availability",
        "usage_question", "other", "spam",
    ]
    sentiment: Literal["positive", "neutral", "negative"]
    side_effect_flag: bool
    reason: str = Field(min_length=3, max_length=600)

    @model_validator(mode="after")
    def consistent_side_effect(self):
        if self.side_effect_flag != (self.topic == "side_effect"):
            raise ValueError("side_effect topic and flag must agree")
        return self


# Gemini Batch API uses this to enforce structured responses for comment groups.
GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "results": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "comment_id": {"type": "STRING"},
                    "topic": {"type": "STRING", "enum": [
                        "effect", "side_effect", "price_availability",
                        "usage_question", "other", "spam",
                    ]},
                    "sentiment": {"type": "STRING", "enum": [
                        "positive", "neutral", "negative",
                    ]},
                    "side_effect_flag": {"type": "BOOLEAN"},
                    "reason": {"type": "STRING"},
                },
                "required": [
                    "comment_id", "topic", "sentiment",
                    "side_effect_flag", "reason",
                ],
            },
        }
    },
    "required": ["results"],
}
