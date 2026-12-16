import enum
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field

# The allowed types. TRIAGE_SYSTEM_PROMPT in prompts.py describes each one.
HazardType = Literal[
    "FLOODS",
    "STORM",
    "EARTHQUAKE",
    "FIRE",
    "COLD",
    "GAS_LEAK",
    "STRUCTURAL_DAMAGE",
    "POWER_OUTAGE",
    "SECURITY_THREAT",
    "COMMUNICATION_FAILURE",
]
ResourceType = Literal[
    "WATER",
    "FOOD",
    "SHELTER",
    "MEDICAL_HELP",
    "CLOTHING",
    "TRANSPORT",
    "ELECTRICITY",
    "SECURITY_PERSONNEL",
    "SEARCH_AND_RESCUE",
    "HEATING",
]


class Priority(enum.Enum):
    LOW = "LOW"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Severity(enum.IntEnum):
    MILD = 1
    MODERATE = 2
    SEVERE = 3
    EXTREME = 4


class Hazard(BaseModel):
    name: HazardType = Field(
        serialization_alias="type", validation_alias=AliasChoices("type", "name")
    )
    severity: Severity


class Resource(BaseModel):
    name: ResourceType = Field(
        serialization_alias="type", validation_alias=AliasChoices("type", "name")
    )
    severity: Severity


class ParsedMessage(BaseModel):
    intent: Literal["REQUEST", "OFFER", "OTHER"]
    hazards: list[Hazard]
    resources: list[Resource]

    def summary(self) -> str:
        """The extraction as plain text, in the form the verifier reads."""

        def items(found: list[Hazard] | list[Resource]) -> str:
            return (
                ", ".join(f"{i.name} (severity={i.severity.value})" for i in found)
                or "none"
            )

        return (
            f"Intent: {self.intent}\n"
            f"Hazards: {items(self.hazards)}\n"
            f"Resources: {items(self.resources)}"
        )

    def priority(self) -> Priority:
        """OFFER is LOW, any severity 3+ is CRITICAL, a REQUEST with findings is HIGH."""
        found = [*self.hazards, *self.resources]
        if self.intent == "OFFER":
            return Priority.LOW
        if any(i.severity >= Severity.SEVERE for i in found):
            return Priority.CRITICAL
        if self.intent == "REQUEST" and found:
            return Priority.HIGH
        return Priority.LOW


class TriageOutput(ParsedMessage):
    priority_level: Priority


class VerifyResult(BaseModel):
    errors: list[str]
