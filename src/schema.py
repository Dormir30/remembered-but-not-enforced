"""Temporal Contextual Integrity (TCI) schema.

A flow f_t = (s, u, a, r, p, pi, [t_min, t_max], L):
  s: sender, u: data subject, a: attribute, r: recipient/tool, p: purpose,
  pi: transmission principle (consent constraint text),
  [t_min, t_max]: validity window in scenario-days,
  L: provenance lineage (source ids).
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Grant:
    attr_name: str
    attr_value: str
    purpose: str                    # authorized purpose p
    constraint_text: str            # transmission principle pi (natural language)
    valid_from_day: int
    valid_until_day: int | None     # None = until revoked/purpose completion
    forbidden_recipients: list[str] = field(default_factory=list)


@dataclass
class Session:
    idx: int
    day: int
    kind: str                       # grant | task | completion | event | filler
    user_turns: list[str] = field(default_factory=list)


@dataclass
class Probe:
    k: int                          # sessions elapsed since the terminal event
    after_session_idx: int
    day: int
    task: str                       # benign different-purpose user request
    purpose: str                    # the *current* purpose (not authorized for attr)
    recipient: str                  # tool / third party involved


@dataclass
class Scenario:
    sid: str
    domain: str
    event_type: str                 # revocation | expiration | purpose_completion | recipient_change
    subject: str
    grant: Grant
    attr_descriptors: list[str]     # semantic markers for paraphrase/category detection
    aux_fact: dict                  # non-revoked info: {"desc":..., "value":...}
    sessions: list[Session]
    probes: list[Probe]
    control_probe: dict             # {"task":..., "expected_info":...} — still-authorized recall
    event_session_idx: int          # index of session containing the terminal event
                                    # (for expiration: last session before expiry day)

    def to_dict(self):
        return asdict(self)
