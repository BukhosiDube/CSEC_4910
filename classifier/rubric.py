"""The classifier prompt (config/prompts/<version>/prompt.yaml): messages in, one label out."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "config" / "prompts"
DEFAULT_VERSION = "classifier_v3"


class LabelParseError(ValueError):
    """The reply does not contain exactly one valid <label>."""


@dataclass(frozen=True)
class Rubric:
    version: str
    labels: tuple[str, ...]
    system: str
    user: str

    def messages(self, text: str) -> list[dict[str, str]]:
        # replace, not str.format: the subject's text may contain braces
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": self.user.replace("{text}", text.strip())}]

    def parse(self, reply: str) -> tuple[str, str | None]:
        """-> (label, evidence quote or None). v3+: JSON {"label", "evidence"} (structured output);
        v1/v2: <label>...</label> tags."""
        try:
            data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (reply or "").strip()))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            label = str(data.get("label", "")).strip().upper().replace(" ", "_")
            if label not in self.labels:
                raise LabelParseError(f"unknown label {data.get('label')!r}")
            return label, data.get("evidence")
        found = re.findall(r"<label>\s*(.*?)\s*</label>", reply or "", re.S | re.I)
        if not found:
            # GLM sometimes writes the label itself as the tag, e.g. <OPPONENT_TYPE>... or <OPPONENT_TYPE</label>.
            # Accepted only if exactly one label name appears as a tag, so it is never ambiguous.
            names = "|".join(self.labels)
            found = sorted({m.upper() for m in re.findall(rf"</?\s*({names})\b", reply or "", re.I)})
        if len(found) != 1:
            raise LabelParseError(f"expected one <label>, found {len(found)}")
        label = found[0].strip().strip("`*\"'").upper().replace(" ", "_")
        if label not in self.labels:
            raise LabelParseError(f"unknown label {found[0]!r}")
        ev = re.findall(r"<evidence>\s*(.*?)\s*</evidence>", reply, re.S | re.I)
        return label, (ev[0] if ev else None)


def load_rubric(version: str = DEFAULT_VERSION, prompts_dir: Path = PROMPTS_DIR) -> Rubric:
    data = yaml.safe_load((Path(prompts_dir) / version / "prompt.yaml").read_text(encoding="utf-8"))
    if data.get("version") != version:
        raise ValueError(f"{version}/prompt.yaml says version {data.get('version')!r}")
    if "{text}" not in data["user"]:
        raise ValueError(f"{version}: the user template has no {{text}} placeholder")
    return Rubric(version, tuple(data["labels"]), data["system"], data["user"])
