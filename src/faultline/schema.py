from dataclasses import dataclass, field


@dataclass
class Failure:
    run_id: str
    step: int
    tool: str
    error: str
    input: object = None
    args: dict = field(default_factory=dict)
    text: str = ""  # cleaned text used for clustering (never includes the gold label)
    label: str | None = None  # human category, used only to GRADE clusters
