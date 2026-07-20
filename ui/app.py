import csv
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def load_overall_metrics() -> List[Dict[str, Any]]:
    csv_path = RESULTS_DIR / "overall_comparison.csv"
    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    data: List[Dict[str, Any]] = []
    for row in rows:
        dataset = str(row.get("Dataset", "")).strip() or "Unknown"
        data.append(
            {
                "dataset": dataset,
                "accuracy": _safe_float(row.get("Accuracy")),
                "precision": _safe_float(row.get("Precision")),
                "recall": _safe_float(row.get("Recall")),
                "f1": _safe_float(row.get("F1") or row.get("F1 Score")),
                "trainingTime": _safe_float(row.get("Training_Time") or row.get("Training Time")),
                "predictionTime": _safe_float(row.get("Prediction_Time") or row.get("Prediction Time")),
            }
        )

    return data


def load_attack_metrics() -> Dict[str, List[Dict[str, Any]]]:
    csv_path = RESULTS_DIR / "final_attack_comparison.csv"
    if not csv_path.exists():
        return {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        dataset = str(row.get("Dataset", "")).strip() or "Unknown"
        grouped.setdefault(dataset, []).append(
            {
                "attack": str(row.get("Attack", "")).strip() or "Unknown",
                "precision": _safe_float(row.get("Precision")),
                "recall": _safe_float(row.get("Recall")),
                "f1": _safe_float(row.get("F1 Score") or row.get("F1")),
                "support": _safe_int(row.get("Support")),
            }
        )

    return grouped


def load_attack_insights() -> List[Dict[str, Any]]:
    csv_path = RESULTS_DIR / "final_attack_comparison.csv"
    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        attack = str(row.get("Attack", "")).strip() or "Unknown"
        grouped.setdefault(attack, []).append(
            {
                "dataset": str(row.get("Dataset", "")).strip() or "Unknown",
                "attack": attack,
                "precision": _safe_float(row.get("Precision")),
                "recall": _safe_float(row.get("Recall")),
                "f1": _safe_float(row.get("F1 Score") or row.get("F1")),
                "support": _safe_int(row.get("Support")),
                "accuracy": _safe_float(row.get("Accuracy")),
                "trainingTime": _safe_float(row.get("Training Time") or row.get("Training_Time")),
                "predictionTime": _safe_float(row.get("Prediction Time") or row.get("Prediction_Time")),
            }
        )

    insights: List[Dict[str, Any]] = []
    for attack, entries in sorted(grouped.items()):
        valid_entries = [
            entry for entry in entries if entry.get("f1") is not None]
        if not valid_entries:
            continue

        ranked = sorted(valid_entries, key=lambda item: (
            item.get("f1") or 0, item.get("support") or 0), reverse=True)
        best = ranked[0]
        avg_f1 = sum(entry.get("f1")
                     or 0.0 for entry in valid_entries) / len(valid_entries)
        total_support = sum(entry.get("support")
                            or 0 for entry in valid_entries)

        if (best.get("f1") or 0.0) >= 0.95:
            interpretation = (
                f"XGBoost recognized {attack} very strongly, likely because the attack produced stable and repeated patterns that the tree ensemble could separate easily."
            )
        elif (best.get("f1") or 0.0) >= 0.8:
            interpretation = (
                f"XGBoost recognized {attack} with good confidence, but performance still shifts across datasets, suggesting some overlap with benign traffic or class imbalance."
            )
        elif (best.get("f1") or 0.0) >= 0.5:
            interpretation = (
                f"XGBoost partially identified {attack}; it learned discriminative structure but still struggled with ambiguity, sparse examples, or dataset-specific variation."
            )
        else:
            interpretation = (
                f"XGBoost struggled to identify {attack}, which usually points to weak separability, limited support, or a mismatch between training and test distributions."
            )

        insights.append(
            {
                "attack": attack,
                "datasets": [
                    {
                        "dataset": entry["dataset"],
                        "precision": entry.get("precision"),
                        "recall": entry.get("recall"),
                        "f1": entry.get("f1"),
                        "support": entry.get("support"),
                        "accuracy": entry.get("accuracy"),
                        "trainingTime": entry.get("trainingTime"),
                        "predictionTime": entry.get("predictionTime"),
                    }
                    for entry in ranked
                ],
                "bestDataset": best.get("dataset"),
                "bestF1": best.get("f1"),
                "averageF1": avg_f1,
                "totalSupport": total_support,
                "interpretation": interpretation,
            }
        )

    return insights


def load_report_text() -> str:
    report_path = REPORTS_DIR / "research_summary.md"
    if report_path.exists():
        return report_path.read_text(encoding="utf-8")
    return "No report found."


def build_payload() -> Dict[str, Any]:
    return {
        "overallData": load_overall_metrics(),
        "attackData": load_attack_metrics(),
        "attackInsights": load_attack_insights(),
        "reportText": load_report_text(),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/data":
            self._send_json(build_payload())
            return

        if parsed.path == "/api/report":
            self._send_json({"reportText": load_report_text()})
            return

        target_path = parsed.path.lstrip("/") or "index.html"
        file_path = (UI_DIR / target_path).resolve()

        if not str(file_path).startswith(str(UI_DIR)):
            self._send_status(403, "Forbidden")
            return

        if file_path.exists() and file_path.is_file():
            self._serve_file(file_path)
            return

        self._send_status(404, "Not Found")

    def _serve_file(self, file_path: Path) -> None:
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type is None:
            mime_type = "application/octet-stream"

        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: Dict[str, Any]) -> None:
        content = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_status(self, status_code: int, message: str) -> None:
        body = message.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def main() -> None:
    port = 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Dashboard server running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
