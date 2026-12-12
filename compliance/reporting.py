"""Human-review incident report drafts, never submission or legal determinations."""
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Incident:
    title: str
    observed_at: datetime
    summary: str
    evidence: tuple[str, ...]
    affected_systems: tuple[str, ...] = ()


def draft_incident_report(incident: Incident) -> dict:
    if not incident.title.strip() or not incident.summary.strip():
        raise ValueError("title and summary required")
    if incident.observed_at.tzinfo is None:
        raise ValueError("observed_at must include timezone information")
    if len(incident.evidence) > 50 or any(len(v) > 2000 for v in incident.evidence):
        raise ValueError("evidence must contain <=50 concise entries")
    return {
        "title": incident.title.strip(),
        "observed_at": incident.observed_at.isoformat(),
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "summary": incident.summary.strip(),
        "affected_systems": list(incident.affected_systems),
        "evidence": list(incident.evidence),
        "status": "DRAFT_REQUIRES_HUMAN_REVIEW",
        "reportability_assessment": "NOT_DETERMINED",
        "source_to_check": "https://www.cert-in.org.in/Directions70B.jsp",
        "notice": (
            "This is not a CERT-In filing, legal advice, or a determination of whether "
            "the incident is reportable. Verify applicable current requirements, "
            "protect personal data, and have an authorized person review before submission."
        ),
    }
