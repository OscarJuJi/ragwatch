"""A fake MLflow tracking server shared by the tracking tests."""

import json
from itertools import count

import httpx


class FakeMlflow:
    """An in-memory MLflow tracking server for httpx.MockTransport."""

    def __init__(self, fail=None):
        self.fail = fail  # request -> bool: answer that request with HTTP 500
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict] = {}
        self.ids = count(1)

    def __call__(self, request):
        if self.fail is not None and self.fail(request):
            return httpx.Response(500, json={"error_code": "INTERNAL_ERROR", "message": "boom"})
        path = request.url.path
        if path == "/api/2.0/mlflow/experiments/get-by-name":
            name = request.url.params["experiment_name"]
            if name not in self.experiments:
                return httpx.Response(
                    404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": name}
                )
            experiment = {"experiment_id": self.experiments[name], "name": name}
            return httpx.Response(200, json={"experiment": experiment})
        if path.startswith("/api/2.0/mlflow-artifacts/artifacts/"):
            experiment, run_id, root, name = path.split("/")[-4:]
            assert root == "artifacts"
            self.runs[run_id]["artifacts"][name] = request.content
            return httpx.Response(200)
        assert request.headers["content-type"] == "application/json"
        body = json.loads(request.content)
        if path == "/api/2.0/mlflow/experiments/create":
            self.experiments[body["name"]] = str(len(self.experiments) + 1)
            return httpx.Response(200, json={"experiment_id": self.experiments[body["name"]]})
        if path == "/api/2.0/mlflow/runs/create":
            run_id = f"run{next(self.ids)}"
            info = {
                "run_id": run_id,
                "experiment_id": body["experiment_id"],
                "run_name": body["run_name"],
                "start_time": body["start_time"],
                "status": "RUNNING",
                "artifact_uri": f"mlflow-artifacts:/{body['experiment_id']}/{run_id}/artifacts",
            }
            tags = {tag["key"]: tag["value"] for tag in body["tags"]}
            self.runs[run_id] = {
                "info": info,
                "tags": tags,
                "params": {},
                "metrics": {},
                "artifacts": {},
            }
            return httpx.Response(200, json={"run": {"info": info, "data": {}}})
        if path == "/api/2.0/mlflow/runs/log-batch":
            run = self.runs[body["run_id"]]
            run["params"].update({item["key"]: item["value"] for item in body.get("params", [])})
            run["metrics"].update({item["key"]: item["value"] for item in body.get("metrics", [])})
            return httpx.Response(200, json={})
        if path == "/api/2.0/mlflow/runs/update":
            info = self.runs[body["run_id"]]["info"]
            info.update(status=body["status"], end_time=body["end_time"])
            return httpx.Response(200, json={"run_info": info})
        return httpx.Response(404, json={"error_code": "ENDPOINT_NOT_FOUND", "message": path})
