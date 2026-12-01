import pandas as pd

from config.settings import REPORT_OUTPUT_DIR, THREAT_THRESHOLD
from utils.helpers import ensure_folder, get_timestamp_string


def classify_heuristic_risk(threat_score: int) -> str:
    """Classify experimental heuristic score into LOW / MEDIUM / HIGH."""
    if threat_score >= THREAT_THRESHOLD:
        return "HIGH"
    if threat_score >= 35:
        return "MEDIUM"
    return "LOW"


def summarize_events(events):
    summary = {}
    for event in events:
        label = event.get("label") or event.get("object_name") or "unknown"
        threat = int(event.get("threat", event.get("confidence", 0)))
        if label not in summary:
            summary[label] = {
                "count": 1,
                "max_threat": threat,
                "risk": classify_heuristic_risk(threat),
            }
        else:
            summary[label]["count"] += 1
            summary[label]["max_threat"] = max(summary[label]["max_threat"], threat)
            summary[label]["risk"] = classify_heuristic_risk(summary[label]["max_threat"])
    return summary


def export_csv_report(summary, alert_count, screenshot_count):
    rows = []
    for label, data in summary.items():
        rows.append(
            {
                "Event": label,
                "Count": data["count"],
                "Max Heuristic Threat %": data["max_threat"],
                "Heuristic Risk": data["risk"],
            }
        )
    df = pd.DataFrame(rows)
    header = {
        "Report generated": [get_timestamp_string()],
        "Total alerts": [alert_count],
        "Screenshots": [screenshot_count],
        "Disclaimer": ["Experimental demonstration heuristic only - not a validated security assessment"],
    }
    header_df = pd.DataFrame(header)
    result = header_df.to_csv(index=False) + "\n" + df.to_csv(index=False)
    return result.encode("utf-8")


def export_txt_report(summary, alert_count, screenshot_count):
    lines = [
        "AI SURVEILLANCE REPORT (EXPERIMENTAL HEURISTIC)",
        "=" * 48,
        f"Generated: {get_timestamp_string()}",
        "Note: Scores reflect an experimental demonstration heuristic, not a validated security assessment.",
        "",
        f"Total alerts: {alert_count}",
        f"Screenshots: {screenshot_count}",
        "",
        "DETECTED EVENTS:",
        "-",
    ]
    for label, data in summary.items():
        lines.append(f"{label.upper()}")
        lines.append(f"  Count: {data['count']}")
        lines.append(f"  Max Heuristic Threat: {data['max_threat']}%")
        lines.append(f"  Heuristic Risk: {data['risk']}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def save_report_files(summary, alert_count, screenshot_count):
    report_dir = ensure_folder(REPORT_OUTPUT_DIR)
    timestamp = get_timestamp_string()
    csv_path = report_dir / f"surveillance_report_{timestamp}.csv"
    txt_path = report_dir / f"surveillance_report_{timestamp}.txt"
    csv_path.write_bytes(export_csv_report(summary, alert_count, screenshot_count))
    txt_path.write_bytes(export_txt_report(summary, alert_count, screenshot_count))
    return csv_path, txt_path
