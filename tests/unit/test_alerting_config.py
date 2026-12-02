from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROMETHEUS = ROOT / "deploy" / "prometheus"


def test_every_alert_has_a_runbook_and_a_promtool_firing_case():
    rules = [
        rule
        for path in (PROMETHEUS / "rules").glob("*.yml")
        for group in yaml.safe_load(path.read_text(encoding="utf-8"))["groups"]
        for rule in group["rules"]
        if "alert" in rule
    ]
    firing_cases = {
        case["alertname"]
        for path in (PROMETHEUS / "tests").glob("*.yml")
        for scenario in yaml.safe_load(path.read_text(encoding="utf-8"))["tests"]
        for case in scenario.get("alert_rule_test", [])
        if case.get("exp_alerts")
    }

    names = {rule["alert"] for rule in rules}
    assert names and len(names) == len(rules)
    assert names <= firing_cases
    for rule in rules:
        name = rule["alert"]
        runbook = rule["annotations"]["runbook_url"]
        assert runbook == f"docs/runbooks/{name}.md"
        assert (ROOT / runbook).is_file()
