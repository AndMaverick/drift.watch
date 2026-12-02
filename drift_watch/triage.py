"""Alert triage: collapse repeats, group related streams into incidents, rank by strength of evidence.

An alert from ``MixtureSPRT`` carries an e value, so 1/e is an always valid p value. Severity comes from that p value, not from
an arbitrary score. Alerts for the same stream closer than ``dedup_window`` observations merge into one (keeping the strongest).
Streams are grouped by ``group_of`` (default: the part of the name before the first dot), and alerts of one group whose offsets
fall within ``group_window`` of each other form a single incident ranked by the summed log10 evidence of its members.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .state import Alert


def severity(e_value: float) -> str:
    p = 1.0 / e_value if e_value > 1 else 1.0
    return "critical" if p < 1e-6 else "high" if p < 1e-4 else "medium" if p < 1e-2 else "low"


@dataclass
class Incident:
    group: str
    start: int
    end: int
    alerts: list[Alert] = field(default_factory=list)

    @property
    def streams(self) -> list[str]:
        return sorted({a.stream for a in self.alerts})

    @property
    def score(self) -> float:
        return sum(math.log10(a.e_value) for a in self.alerts)

    @property
    def severity(self) -> str:
        return severity(10 ** self.score) if self.score < 300 else "critical"


def default_group(stream: str) -> str:
    return stream.split(".", 1)[0]


def triage(alerts: Iterable[Alert], dedup_window: int = 100, group_window: int = 200,
           group_of: Callable[[str], str] = default_group) -> list[Incident]:
    merged: dict[str, list[Alert]] = {}
    for a in sorted(alerts, key=lambda a: (a.stream, a.at_offset)):
        lst = merged.setdefault(a.stream, [])
        if lst and a.at_offset - lst[-1].at_offset <= dedup_window:
            if a.e_value > lst[-1].e_value:
                lst[-1] = Alert(a.stream, lst[-1].at_offset, a.e_value)
        else:
            lst.append(a)
    by_group: dict[str, list[Alert]] = {}
    for lst in merged.values():
        for a in lst:
            by_group.setdefault(group_of(a.stream), []).append(a)
    incidents: list[Incident] = []
    for g, lst in by_group.items():
        cur: Incident | None = None
        for a in sorted(lst, key=lambda a: a.at_offset):
            if cur and a.at_offset - cur.end <= group_window:
                cur.alerts.append(a)
                cur.end = a.at_offset
            else:
                cur = Incident(g, a.at_offset, a.at_offset, [a])
                incidents.append(cur)
    return sorted(incidents, key=lambda i: -i.score)
