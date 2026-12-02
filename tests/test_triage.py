import random

from drift_watch.sequential import MixtureSPRT
from drift_watch.state import Alert
from drift_watch.triage import severity, triage


def test_severity_thresholds_follow_p_value():
    assert severity(50) == "low" and severity(150) == "medium" and severity(5e3) == "medium" and severity(2e4) == "high"
    assert severity(2e6) == "critical" and severity(2) == "low" and severity(0.5) == "low"


def test_dedup_and_grouping_rules():
    a = [Alert("api.latency", 100, 200.0), Alert("api.latency", 150, 900.0), Alert("api.errors", 160, 300.0),
         Alert("db.cpu", 160, 100.0), Alert("api.latency", 900, 150.0)]
    inc = triage(a, dedup_window=100, group_window=200)
    api = [i for i in inc if i.group == "api"]
    assert len(api) == 2                        # the 900 alert is far from the first incident
    first = next(i for i in api if i.start == 100)
    assert first.streams == ["api.errors", "api.latency"]
    assert [x.e_value for x in first.alerts if x.stream == "api.latency"] == [900.0]   # duplicates merged, strongest kept
    assert any(i.group == "db" for i in inc)
    assert inc[0].group == "api"                # ranked by summed evidence


def test_simulated_fleet_one_incident_per_real_event():
    """12 streams in 3 groups; only group 'api' really shifts (at 400). Alerts are produced by detectors with no cooldown, so every
    crossing is raised. Triage must report the api event as the top incident and keep false incidents rare."""
    rng = random.Random(9)
    names = [f"{g}.m{i}" for g in ("api", "db", "web") for i in range(4)]
    raw = []
    for n in names:
        det = MixtureSPRT(0, 1, alpha=0.01)
        for t in range(1, 1000):
            x = rng.gauss(1.2 if n.startswith("api") and t > 400 else 0.0, 1.0)
            if det.update(x):
                raw.append(Alert(n, t, 100.0))  # the crossing level, 1/alpha
    incidents = triage(raw, dedup_window=60, group_window=150)
    top = incidents[0]
    assert top.group == "api" and top.start > 400 and len(top.streams) >= 3
    assert len(raw) > len(incidents)            # grouping reduced the page count
    assert sum(1 for i in incidents if i.group != "api") <= 3
