"""The provisioned Grafana dashboards (design §7.4): their structure, datasource references, and
PromQL that selects only metrics and labels that exist, the way their types allow."""

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client.metrics import MetricWrapperBase

from ragwatch.observability.metrics import Metrics
from ragwatch.observability.push import (
    PUSHED_METRICS,
    answers_push,
    eval_run_pushes,
    index_build_push,
)
from ragwatch.worker.metrics import WorkerMetrics
from tests.unit.test_push import answer_report, retrieval_report

ROOT = Path(__file__).parents[2]
DASHBOARDS = ROOT / "deploy" / "grafana" / "dashboards"
DATASOURCES = ROOT / "deploy" / "grafana" / "provisioning" / "datasources" / "datasources.yaml"
RECORDING_RULES = ROOT / "deploy" / "prometheus" / "rules" / "slos.yml"
UIDS = {
    "ragwatch-service",
    "ragwatch-pipeline",
    "ragwatch-llm",
    "ragwatch-quality",
    "ragwatch-canary",
}
SCHEMA_VERSION = 42  # the latest dashboard schema of Grafana 13.2 (its dashboard migrator)
STANDARD = re.compile(r"up|pg_\w+")  # Prometheus's own `up` and postgres-exporter's metrics
TARGET_LABELS = frozenset({"job", "instance"})  # added by Prometheus when it scrapes
QUERYLESS = {"text", "row"}
# The histograms whose observations carry a trace exemplar (observability/metrics.py).
EXEMPLAR_HISTOGRAMS = (
    "http_request_duration_seconds",
    "rag_stage_duration_seconds",
    "llm_time_to_first_token_seconds",
    "llm_generation_duration_seconds",
)
WINDOW_FUNCTIONS = frozenset({"rate", "irate", "increase"})
AGGREGATIONS = frozenset(
    {"sum", "avg", "min", "max", "count", "group", "stddev", "stdvar", "topk", "bottomk"}
    | {"quantile", "count_values", "limitk", "limit_ratio"}
)
# Series that only make sense as a rate: counters and the parts of a histogram.
RATE_ONLY_SUFFIXES = ("_total", "_bucket", "_sum", "_count")
# Each panel type's allowed rate windows: a heatmap counts each observation once per 1 m cell.
WINDOWS = {"heatmap": {"$__interval"}}
DEFAULT_WINDOWS = {"$__rate_interval", "$__range"}

_STRINGS = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|`[^`]*`')
_MATCHERS = re.compile(r"\{[^{}]*\}")
_RANGES = re.compile(r"\[[^\[\]]*\]")
_GROUPING = re.compile(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^()]*\)")
_NAME = re.compile(r"(?<![\w:$.])[A-Za-z_:][\w:]*(?![\w:])(?!\s*\()")
_TOKEN = re.compile(r"(?<![\w:$.])[A-Za-z_:][\w:]*(?![\w:])|[()]")
_KEYWORDS = {"and", "or", "unless", "bool", "offset", "inf", "nan"}
_LABEL_VALUES = re.compile(r"label_values\((?:(?P<metric>.+),)?\s*(?P<label>\w+)\s*\)")
_SELECTOR = re.compile(r"(?<![\w:$.])(?P<name>[A-Za-z_:][\w:]*)\s*\{(?P<matchers>[^{}]*)\}")
_MATCHER_LABEL = re.compile(r"(\w+)\s*(?:=~|!~|!=|=)")
_AGGREGATION_BY = re.compile(r"\b(?P<op>[a-z_]+)\s+by\s*\((?P<labels>[^()]*)\)\s*\(")
_ON = re.compile(r"\b(?:on|ignoring)\s*\((?P<labels>[^()]*)\)")
_POSTFIX_GROUPING = re.compile(r"\)\s*(?:by|without)\s*\(")
_RANGE_FUNCTION = re.compile(r"\b(?:\w*rate|increase|\w+_over_time)\(")
_RANGE_ARGUMENT = re.compile(
    r"\b(?:\w*rate|increase|\w+_over_time)\(\s*[A-Za-z_:][\w:]*(?:\{[^{}]*\})?"
    r"\s*\[(?P<window>[^\[\]]*)\]\s*\)"
)
# histogram_quantile(q, sum by (le, ...) (rate(<name>_bucket{...}[$__rate_interval])))
_QUANTILE = re.compile(
    r"histogram_quantile\(0?\.\d+, sum by \(le(?:, \w+)*\) "
    r"\(rate\((?P<name>\w+)_bucket(?:\{[^{}]*\})?\[\$__rate_interval\]\)\)\)"
)


def _blank_strings(expr: str) -> str:
    """The expression with every string literal emptied, so that no quoted text (a regex with
    parentheses or braces, say) can be read as PromQL."""
    return _STRINGS.sub('""', expr)


def metric_names(expr: str) -> set[str]:
    """The metric names a PromQL expression selects: what remains once strings, label matchers,
    ranges, grouping clauses, function names and keywords are taken out."""
    text = _STRINGS.sub(" ", expr)
    for pattern in (_MATCHERS, _RANGES, _GROUPING):
        text = pattern.sub(" ", text)
    return {name for name in _NAME.findall(text) if name not in _KEYWORDS}


def variable_metric_names(query: str | dict) -> set[str]:
    """The metric names of a Prometheus template variable's query, e.g. label_values(m, label)."""
    text = (query if isinstance(query, str) else query["query"]).strip()
    match = _LABEL_VALUES.fullmatch(text)
    if match is None:
        return metric_names(text)
    return metric_names(match["metric"]) if match["metric"] else set()


def _labels(text: str) -> list[str]:
    return [label.strip() for label in text.split(",") if label.strip()]


def _parenthesised(text: str, start: int) -> str:
    """What the parenthesis at `start` encloses."""
    depth = 0
    for index in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        if depth == 0:
            return text[start + 1 : index]
    raise AssertionError(f"unbalanced parentheses in {text!r}")


def label_problems(expr: str, series: dict[str, frozenset[str]]) -> list[str]:
    """Labels that a matcher, a `by` or an `on` clause names but a selected metric lacks.
    Metrics without a known label set (postgres-exporter's) are not checked."""
    text = _blank_strings(expr)
    assert not _POSTFIX_GROUPING.search(text), f"write `sum by (...) (...)`: {expr}"
    problems = []

    def check(names, labels):
        for name in sorted(names):
            for label in labels:
                if name in series and label not in series[name]:
                    problems.append(f"{name} has no label {label}")

    for match in _SELECTOR.finditer(text):
        check({match["name"]}, _MATCHER_LABEL.findall(match["matchers"]))
    for match in _AGGREGATION_BY.finditer(text):
        check(metric_names(_parenthesised(text, match.end() - 1)), _labels(match["labels"]))
    for match in _ON.finditer(text):
        check(metric_names(text), _labels(match["labels"]))
    return problems


def placement_problems(expr: str, gauges: set[str]) -> list[str]:
    """Counters and histogram series read without a rate, gauges read through one, and
    histogram_quantile inside an aggregation (a quantile of quantiles means nothing)."""
    text = _blank_strings(expr)
    for pattern in (_MATCHERS, _RANGES, _GROUPING):
        text = pattern.sub(" ", text)
    problems, stack, function = [], [], None
    for match in _TOKEN.finditer(text):
        token = match.group()
        if token == "(":
            stack.append(function or "")
            function = None
        elif token == ")":
            stack.pop()
        elif re.match(r"\s*\(", text[match.end() :]):
            function = token
            if token == "histogram_quantile":
                problems += [
                    f"histogram_quantile inside {op}" for op in stack if op in AGGREGATIONS
                ]
        elif token not in _KEYWORDS:
            function = None
            inside = stack[-1] if stack else ""
            if token.endswith(RATE_ONLY_SUFFIXES) and inside not in WINDOW_FUNCTIONS:
                problems.append(f"{token} outside a rate")
            if token in gauges and inside in WINDOW_FUNCTIONS:
                problems.append(f"gauge {token} inside {inside}")
    return problems


def windows(expr: str) -> set[str]:
    """The windows of the range functions (rate, irate, increase, *_over_time); each must take a
    plain range selector, so that none escapes the check."""
    text = _blank_strings(expr)
    arguments = list(_RANGE_ARGUMENT.finditer(text))
    assert len(arguments) == len(_RANGE_FUNCTION.findall(text)), f"unread range in {expr}"
    return {match["window"] for match in arguments}


def _series() -> tuple[dict[str, frozenset[str]], set[str]]:
    """Every series name the dashboards may select, as Prometheus stores it, with its labels;
    and which of them are gauges. From the API and worker registries, pushed groups, `up`
    and the SLO recording rules."""
    metrics = []
    for exported in (Metrics(), WorkerMetrics(("judge", "drift", "retention"))):
        instruments = [m for m in vars(exported).values() if isinstance(m, MetricWrapperBase)]
        assert {m._name for m in instruments} == {f.name for f in exported.registry.collect()}
        metrics.extend(instruments)
    series, gauges = {"up": TARGET_LABELS}, {"up"}
    for metric in metrics:
        labels = frozenset(metric._labelnames) | TARGET_LABELS  # prometheus_client's record
        if metric._type == "counter":
            series[f"{metric._name}_total"] = labels
        elif metric._type == "histogram":
            series[f"{metric._name}_bucket"] = labels | {"le"}
            series[f"{metric._name}_sum"] = series[f"{metric._name}_count"] = labels
        else:
            series[metric._name] = labels
            gauges.add(metric._name)
    pushes = [
        index_build_push(success=True, seconds=1.0, now=0.0, version="v1", n_chunks=1),
        *eval_run_pushes([retrieval_report("bm25", mlflow_run_id="r1")], now=0.0),
        answers_push(answer_report(), now=0.0),
    ]
    pushed: dict[str, set[str]] = {}
    for push in pushes:
        for family in push.registry.collect():
            assert family.type == "gauge", family.name
            for sample in family.samples:
                pushed.setdefault(sample.name, set(TARGET_LABELS)).update(sample.labels)
    assert set(pushed) == PUSHED_METRICS
    series.update({name: frozenset(labels) for name, labels in pushed.items()})
    gauges |= PUSHED_METRICS
    rules = yaml.safe_load(RECORDING_RULES.read_text(encoding="utf-8"))
    for group in rules["groups"]:
        for rule in group["rules"]:
            # The Service & SLOs panels use the globally aggregated recordings.
            name = rule["record"]
            series[name] = frozenset(rule.get("labels", ()))
            gauges.add(name)
    return series, gauges


def _dashboards() -> dict[str, dict]:
    paths = sorted(DASHBOARDS.glob("*.json"))
    assert len(paths) == len(UIDS), f"expected {len(UIDS)} dashboards in {DASHBOARDS}"
    return {path.name: json.loads(path.read_text(encoding="utf-8")) for path in paths}


def _by_uid(uid: str) -> dict:
    (dashboard,) = [d for d in _dashboards().values() if d["uid"] == uid]
    return dashboard


def _panels(dashboard: dict):
    for panel in dashboard["panels"]:
        yield panel
        yield from panel.get("panels", [])  # a collapsed row holds its panels


def _variables(dashboard: dict) -> list[dict]:
    return dashboard.get("templating", {}).get("list", [])


def _datasource_refs(node):
    """Every value under a `datasource` key, anywhere in the JSON."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "datasource":
                yield value
            else:
                yield from _datasource_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _datasource_refs(item)


def _targets(dashboard: dict):
    """(panel, where, expression) for every Prometheus query of a panel."""
    for panel in _panels(dashboard):
        for target in panel.get("targets", []):
            if target["datasource"]["type"] == "prometheus":
                yield panel, f"{panel['title']} / {target['refId']}", target["expr"]


def _promql(dashboard: dict):
    for _, where, expr in _targets(dashboard):
        yield where, expr


def test_the_metric_name_extractor_keeps_selectors_and_drops_everything_else():
    expr = (
        "histogram_quantile(0.95, sum by (le, provider) (rate("
        'llm_time_to_first_token_seconds_bucket{provider=~"$provider", model="a:b"}'
        "[$__rate_interval])))"
        ' / on (provider) group_left () max by (provider) (up{job="api"}) or vector(0)'
        " + sum(increase(rag_degraded_total[$__range] offset 1h)) * 1e3"
    )
    assert metric_names(expr) == {
        "llm_time_to_first_token_seconds_bucket",
        "up",
        "rag_degraded_total",
    }
    assert variable_metric_names(
        {"query": 'label_values(llm_requests_total{provider=~"$provider"}, model)'}
    ) == {"llm_requests_total"}
    assert variable_metric_names("label_values(provider)") == set()


def test_the_promql_checks_catch_wrong_labels_nesting_windows_and_series_types():
    series = {
        "llm_skipped_total": frozenset({"provider", "reason"}),
        "x_bucket": frozenset({"le", "stage"}),
        "llm_circuit_state": frozenset({"provider"}),
    }
    good = 'sum by (provider) (rate(llm_skipped_total{reason=~"(quota)"}[$__rate_interval]))'
    assert label_problems(good, series) == [] and placement_problems(good, set()) == []
    assert label_problems('rate(llm_skipped_total{providr="nim"}[5m])', series) == [
        "llm_skipped_total has no label providr"
    ]
    assert label_problems("sum by (provider, model) (rate(llm_skipped_total[5m]))", series) == [
        "llm_skipped_total has no label model"
    ]
    assert label_problems("llm_circuit_state * on (stage) group_left () x_bucket", series) == [
        "llm_circuit_state has no label stage"
    ]
    nested = "max(histogram_quantile(0.95, sum by (le) (rate(x_bucket[$__rate_interval]))))"
    assert placement_problems(nested, set()) == ["histogram_quantile inside max"]
    assert placement_problems("sum(llm_skipped_total) + x_bucket", set()) == [
        "llm_skipped_total outside a rate",
        "x_bucket outside a rate",
    ]
    gauge = "rate(llm_circuit_state[5m])"
    assert placement_problems(gauge, {"llm_circuit_state"}) == [
        "gauge llm_circuit_state inside rate"
    ]
    two = 'irate(x_bucket{stage=~"(a|b)"}[5m]) + max_over_time(llm_circuit_state[1h])'
    assert windows(two) == {"5m", "1h"}
    with pytest.raises(AssertionError, match="unread range"):
        windows("rate(sum(x_bucket)[5m:1m])")  # a subquery is no plain range selector


def test_the_dashboards_have_stable_uids_and_the_current_schema():
    dashboards = _dashboards()
    assert sorted(d["uid"] for d in dashboards.values()) == sorted(UIDS)  # so also unique
    assert len({d["title"] for d in dashboards.values()}) == len(UIDS)
    for name, dashboard in dashboards.items():
        assert dashboard["schemaVersion"] == SCHEMA_VERSION, name
        assert dashboard.get("id") is None, name  # provisioning assigns the database id
        assert dashboard["panels"], name


def test_panels_have_unique_ids_titles_grid_positions_and_queries():
    for name, dashboard in _dashboards().items():
        ids = []
        for panel in _panels(dashboard):
            where = (name, panel.get("title"))
            ids.append(panel["id"])
            assert panel["type"] and panel["title"], where
            grid = panel["gridPos"]
            assert grid["h"] > 0 and grid["w"] > 0 and grid["y"] >= 0, where
            assert 0 <= grid["x"] and grid["x"] + grid["w"] <= 24, where
            if panel["type"] in QUERYLESS:
                assert not panel.get("targets"), where
                continue
            refs = [target["refId"] for target in panel["targets"]]
            assert refs and len(set(refs)) == len(refs), where
            assert all(target["expr"].strip() for target in panel["targets"]), where
        assert len(set(ids)) == len(ids), name


def test_datasources_are_referenced_by_their_provisioned_uids_only():
    config = yaml.safe_load(DATASOURCES.read_text(encoding="utf-8"))
    provisioned = {source["uid"]: source["type"] for source in config["datasources"]}
    assert provisioned == {"prometheus": "prometheus", "tempo": "tempo", "loki": "loki"}
    for name, dashboard in _dashboards().items():
        refs = list(_datasource_refs(dashboard))
        assert refs, name
        for ref in refs:
            assert isinstance(ref, dict), (name, ref)  # a string would be a datasource name
            assert provisioned.get(ref.get("uid")) == ref.get("type"), (name, ref)
        for panel in _panels(dashboard):
            if panel["type"] not in QUERYLESS:
                for target in panel["targets"]:
                    assert target["datasource"] == panel["datasource"], (name, panel["title"])
        for variable in _variables(dashboard):
            if variable["type"] == "query":
                assert variable["datasource"]["uid"] in provisioned, (name, variable["name"])


def test_promql_selects_only_metrics_that_exist():
    known, _ = _series()
    referenced = set()
    for name, dashboard in _dashboards().items():
        queries = list(_promql(dashboard))
        queries += [
            (f"variable {variable['name']}", variable["query"])
            for variable in _variables(dashboard)
            if variable["type"] == "query"
        ]
        for where, query in queries:
            names = (
                variable_metric_names(query)
                if where.startswith("variable")
                else metric_names(query)
            )
            assert names, (name, where)
            unknown = {n for n in names if n not in known and not STANDARD.fullmatch(n)}
            assert not unknown, (name, where, unknown)
            referenced |= names
    assert PUSHED_METRICS <= referenced  # every batch result that is pushed is also shown


def test_promql_labels_exist_on_the_metrics_they_select():
    series, _ = _series()
    for name, dashboard in _dashboards().items():
        for where, expr in _promql(dashboard):
            assert label_problems(expr, series) == [], (name, where)
        for variable in _variables(dashboard):
            if variable["type"] == "query":
                query = variable["query"]
                match = _LABEL_VALUES.fullmatch((query.get("query", "")).strip())
                assert match is not None, (name, variable["name"])
                for metric in variable_metric_names(query):
                    assert match["label"] in series[metric], (name, variable["name"])
                assert label_problems(match["metric"], series) == [], (name, variable["name"])


def test_counters_and_histograms_are_read_through_rates_and_gauges_never_are():
    _, gauges = _series()
    for name, dashboard in _dashboards().items():
        for where, expr in _promql(dashboard):
            assert placement_problems(expr, gauges) == [], (name, where)


def test_quantiles_are_taken_over_bucket_rates_summed_by_le():
    for name, dashboard in _dashboards().items():
        for where, expr in _promql(dashboard):
            quantiles = expr.count("histogram_quantile(")
            assert len(_QUANTILE.findall(expr)) == quantiles, (name, where, expr)


def test_range_functions_use_grafanas_intervals():
    heatmaps = 0
    for name, dashboard in _dashboards().items():
        for panel, where, expr in _targets(dashboard):
            allowed = WINDOWS.get(panel["type"], DEFAULT_WINDOWS)
            assert windows(expr) <= allowed, (name, where, windows(expr))
            if panel["type"] == "heatmap":
                # A 1 m minimum step: consecutive cells cover disjoint windows.
                assert panel["interval"] == "1m" and windows(expr), (name, where)
                heatmaps += 1
    assert heatmaps == 3


def test_counts_over_the_range_are_rounded():
    """increase() extrapolates to the window's edges, so a count over the range reads e.g.
    1.004; a ratio of two such counts, or an amount of money, is left as it is."""
    for name, dashboard in _dashboards().items():
        for panel, where, expr in _targets(dashboard):
            unit = panel["fieldConfig"]["defaults"].get("unit", "")
            if "[$__range]" in expr and "/" not in expr and not unit.startswith("currency"):
                assert expr.startswith("round("), (name, where)
                assert panel["fieldConfig"]["defaults"].get("decimals") == 0, (name, where)


def test_latency_quantiles_show_their_exemplars():
    shown = set()
    for dashboard in _dashboards().values():
        for panel in _panels(dashboard):
            histograms = {
                match["name"]
                for target in panel.get("targets", [])
                for match in _QUANTILE.finditer(target.get("expr", ""))
            }
            if histograms & set(EXEMPLAR_HISTOGRAMS):
                assert any(target.get("exemplar") for target in panel["targets"]), panel["title"]
                shown |= histograms
    assert set(EXEMPLAR_HISTOGRAMS) <= shown


def test_the_service_dashboard_shows_the_api_logs_from_loki():
    logs = [panel for panel in _panels(_by_uid("ragwatch-service")) if panel["type"] == "logs"]
    assert [panel["datasource"]["uid"] for panel in logs] == ["loki"]
    assert [target["expr"] for target in logs[0]["targets"]] == ['{service_name="ragwatch-api"}']


def test_the_absent_gpu_panel_is_labelled():
    texts = [
        panel
        for panel in _panels(_by_uid("ragwatch-llm"))
        if panel["type"] == "text" and "GPU" in panel["title"]
    ]
    assert texts and all("GPU" in panel["options"]["content"] for panel in texts)


def test_service_slo_panels_use_the_recorded_slos_and_show_alert_boundaries():
    panels = {panel["id"]: panel for panel in _panels(_by_uid("ragwatch-service"))}
    expected = {
        8: ("stat", {"rag:ask_availability:ratio28d"}, [0.995]),
        14: ("stat", {"rag:ask_error_budget_remaining:ratio28d"}, [0]),
        15: (
            "timeseries",
            {f"rag:ask_error_budget_burn:rate{window}" for window in ("5m", "30m", "1h", "6h")},
            [6, 14.4],
        ),
        16: ("timeseries", {"rag:ask_latency_p95_seconds:rate5m"}, [12]),
        17: ("timeseries", {"rag:ask_ttft_p95_seconds:rate5m"}, [3]),
    }
    for panel_id, (kind, expressions, boundaries) in expected.items():
        panel = panels[panel_id]
        steps = panel["fieldConfig"]["defaults"]["thresholds"]["steps"]
        assert panel["type"] == kind
        assert {target["expr"] for target in panel["targets"]} == expressions
        assert [step["value"] for step in steps if step["value"] is not None] == boundaries


def test_canary_dashboard_compares_target_metrics_and_original_answer_variants():
    panels = {panel["id"]: panel for panel in _panels(_by_uid("ragwatch-canary"))}
    target_metrics = {
        2: "http_requests_total",
        5: "http_requests_total",
        6: "http_request_duration_seconds_bucket",
        8: "rag_answer_checks_total",
        13: "llm_cost_usd_total",
        14: "llm_cost_usd_total",
    }
    for panel_id, metric in target_metrics.items():
        for target, job in zip(panels[panel_id]["targets"], ("api", "api-canary"), strict=True):
            expr = target["expr"]
            assert metric in metric_names(expr)
            assert f'{metric}{{job="{job}"' in expr
    for panel_id in (9, 10, 11):
        (target,) = panels[panel_id]["targets"]
        assert 'variant=~"stable|canary"' in target["expr"]
        assert "sum by (variant" in target["expr"]
    assert 'job=~"api|api-canary"' in panels[10]["targets"][0]["expr"]


def test_quality_dashboard_means_use_the_answer_provider_and_exclude_empty_score_intervals():
    panels = {panel["id"]: panel for panel in _panels(_by_uid("ragwatch-quality"))}
    (score,) = panels[15]["targets"]
    assert score["expr"].count("sum by (metric, provider, variant)") == 2
    assert metric_names(score["expr"]) == {"rag_judge_score_sum", "rag_judge_score_count"}
    assert 'rag_judge_score_count{job="worker"}[$__rate_interval])) > 0' in score["expr"]
    assert {name for target in panels[16]["targets"] for name in metric_names(target["expr"])} == {
        "rag_judge_results_total",
        "rag_judge_dropped_total",
    }
    assert metric_names(panels[17]["targets"][0]["expr"]) == {"rag_judge_backlog"}


def test_drift_dashboard_distinguishes_informative_topic_drift_and_hides_stale_windows():
    panels = {panel["id"]: panel for panel in _panels(_by_uid("ragwatch-quality"))}
    assert "informative" in panels[20]["title"].lower()
    cutoff = 'time() - rag_drift_report_timestamp_seconds{job="worker"} < 600'
    valid_report = 'rag_drift_report_timestamp_seconds{job="worker"} > 0'
    for panel_id, methods in [(19, 'method=~"ood_rate|lang_es_share"'), (20, 'method="js_topic"')]:
        measured, threshold = panels[panel_id]["targets"]
        for target, metric in zip((measured, threshold), ("score", "threshold"), strict=True):
            query = target["expr"]
            assert query.startswith(f'rag_drift_{metric}{{job="worker",{methods}}}')
            assert valid_report in query and cutoff in query
    assert cutoff in panels[22]["targets"][0]["expr"]
    age = panels[21]["targets"][0]["expr"]
    assert metric_names(age) == {"rag_drift_report_timestamp_seconds"}
    assert "time()" in age and "or vector(-1)" in age
    assert panels[21]["fieldConfig"]["defaults"]["thresholds"]["steps"][-1]["value"] == 600
    (passes,) = panels[23]["targets"]
    assert "sum by (outcome)" in passes["expr"]
    assert metric_names(passes["expr"]) == {"rag_drift_passes_total"}
