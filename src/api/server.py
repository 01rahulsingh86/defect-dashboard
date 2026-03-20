"""
ProdOps Command Center — FastAPI REST API
==========================================
Start: uvicorn src.api.server:app --reload --port 8000

Endpoints:
  GET  /health                 Health check
  GET  /api/stats              Index + system statistics
  GET  /api/issues             List active Jira issues (live JQL)
  GET  /api/issues/{key}       Get single issue with full detail
  POST /api/issues             Create / accept a new issue
  PATCH /api/issues/{key}      Update analysis notes or status
  POST /api/issues/{key}/redirect  Redirect issue to another team
  GET  /api/team               List team members with stats
  POST /api/search             AI-powered defect knowledge base search
  POST /api/feedback           Submit search result feedback
  POST /api/ingest             Trigger Jira ingest pipeline (background)
  POST /api/webhook/jira       Jira webhook for real-time sync
"""

import logging
import asyncio
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import os

from src.search.query_engine import QueryEngine, QueryResult
from src.config import settings

log = logging.getLogger(__name__)

app = FastAPI(
    title="ProdOps Command Center API",
    version=settings.APP_VERSION,
    description="Production Support Intelligence Platform"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

_engine: Optional[QueryEngine] = None

def get_engine() -> QueryEngine:
    global _engine
    if _engine is None:
        _engine = QueryEngine()
    return _engine


# ─── REQUEST / RESPONSE MODELS ────────────────────────────────────────────────

class SearchRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    project_filter: Optional[str] = None
    component_filter: Optional[str] = None

class SearchResponse(BaseModel):
    found: bool
    confidence: int
    confidence_label: str
    title: str
    answer: str
    bug_key: Optional[str]
    release: Optional[str]
    severity: Optional[str]
    component: Optional[str]
    root_cause: Optional[str]
    fix_summary: Optional[str]
    related_bugs: list[dict]
    recurrence: list[dict]
    source: str
    latency_ms: int

class IssueUpdateRequest(BaseModel):
    analysis: Optional[str] = None
    status: Optional[str] = None
    assignee_id: Optional[int] = None

class RedirectRequest(BaseModel):
    target_team: str = Field(..., description="engineering | platform | security | infrastructure")
    reason: str = ""

class IngestRequest(BaseModel):
    project: str = Field(..., description="Jira project key e.g. PROD")
    limit: int = Field(300, ge=1, le=2000)
    since: Optional[str] = None
    jql_override: Optional[str] = None

class FeedbackRequest(BaseModel):
    question: str
    bug_key: Optional[str]
    helpful: bool
    notes: Optional[str] = None

class CreateIssueRequest(BaseModel):
    summary: str
    severity: str = "Medium"
    component: str = ""
    description: str = ""
    assignee_id: Optional[int] = None
    accept: bool = True
    redirect_to: Optional[str] = None


# ─── DUMMY DATA FOR ISSUES / TEAM ─────────────────────────────────────────────
# In production, replace these with live Jira API calls.

DUMMY_TEAM = [
    {"id":1,"name":"Priya Sharma","initials":"PS","role":"Senior SRE","tz":"IST","flag":"🇮🇳","color":"#7c3aed","bg":"rgba(124,58,237,.2)","resolved":47,"avg_time":"2.8h","csat":4.8,"redirected":3,"status":"online","active_tickets":3},
    {"id":2,"name":"Rahul Verma","initials":"RV","role":"Support Engineer","tz":"IST","flag":"🇮🇳","color":"#2563eb","bg":"rgba(37,99,235,.2)","resolved":38,"avg_time":"3.4h","csat":4.6,"redirected":5,"status":"online","active_tickets":2},
    {"id":3,"name":"Anjali Singh","initials":"AS","role":"L3 Engineer","tz":"IST","flag":"🇮🇳","color":"#059669","bg":"rgba(5,150,105,.2)","resolved":52,"avg_time":"2.1h","csat":4.9,"redirected":2,"status":"online","active_tickets":1},
    {"id":4,"name":"Marcus Johnson","initials":"MJ","role":"Staff SRE","tz":"EST","flag":"🇺🇸","color":"#d97706","bg":"rgba(217,119,6,.2)","resolved":61,"avg_time":"1.9h","csat":4.9,"redirected":4,"status":"online","active_tickets":2},
    {"id":5,"name":"Sarah Chen","initials":"SC","role":"Support Lead","tz":"PST","flag":"🇺🇸","color":"#db2777","bg":"rgba(219,39,119,.2)","resolved":44,"avg_time":"2.5h","csat":4.7,"redirected":6,"status":"offline","active_tickets":2},
    {"id":6,"name":"David Park","initials":"DP","role":"SRE","tz":"EST","flag":"🇺🇸","color":"#0891b2","bg":"rgba(8,145,178,.2)","resolved":33,"avg_time":"3.8h","csat":4.5,"redirected":8,"status":"online","active_tickets":2},
    {"id":7,"name":"Aisha Patel","initials":"AP","role":"Support Engineer","tz":"IST","flag":"🇮🇳","color":"#7c3aed","bg":"rgba(124,58,237,.2)","resolved":29,"avg_time":"4.1h","csat":4.4,"redirected":7,"status":"online","active_tickets":0},
    {"id":8,"name":"Tom Williams","initials":"TW","role":"SRE","tz":"EST","flag":"🇺🇸","color":"#065f46","bg":"rgba(6,95,70,.2)","resolved":41,"avg_time":"2.7h","csat":4.7,"redirected":3,"status":"offline","active_tickets":0},
    {"id":9,"name":"Neha Gupta","initials":"NG","role":"L2 Support","tz":"IST","flag":"🇮🇳","color":"#92400e","bg":"rgba(146,64,14,.2)","resolved":25,"avg_time":"4.8h","csat":4.3,"redirected":9,"status":"online","active_tickets":0},
    {"id":10,"name":"James Carter","initials":"JC","role":"Support Engineer","tz":"CST","flag":"🇺🇸","color":"#1d4ed8","bg":"rgba(29,78,216,.2)","resolved":36,"avg_time":"3.1h","csat":4.6,"redirected":5,"status":"online","active_tickets":0},
    {"id":11,"name":"Sanjay Kumar","initials":"SK","role":"On-Call Lead","tz":"IST","flag":"🇮🇳","color":"#be185d","bg":"rgba(190,24,93,.2)","resolved":55,"avg_time":"1.8h","csat":5.0,"redirected":1,"status":"online","active_tickets":0},
    {"id":12,"name":"Emily Rodriguez","initials":"ER","role":"SRE","tz":"PST","flag":"🇺🇸","color":"#047857","bg":"rgba(4,120,87,.2)","resolved":39,"avg_time":"2.9h","csat":4.7,"redirected":4,"status":"online","active_tickets":0},
]

DUMMY_ISSUES = [
    {"id":1,"key":"PROD-4821","summary":"Payment gateway returning 503 during checkout for EU customers","severity":"Critical","status":"escalated","assignee_id":4,"region":"US","age":"2h 14m","analysis":"EU payment gateway cluster showing elevated error rate. Possible certificate expiry on lb-eu-prod-3. Marcus escalating to Payments team.","component":"Payments"},
    {"id":2,"key":"PROD-4818","summary":"SSO login fails intermittently for SAML-based enterprise accounts","severity":"Critical","status":"investigating","assignee_id":2,"region":"IN","age":"3h 41m","analysis":"Rahul: SAML assertion timestamp validation failing on IDP-B. Checking NTP configuration on auth servers.","component":"Auth"},
    {"id":3,"key":"PROD-4815","summary":"Webhook delivery queue backed up — 14k undelivered events","severity":"Critical","status":"in-progress","assignee_id":1,"region":"IN","age":"5h 02m","analysis":"Priya: Consumer lag due to retry storms. Scaling webhook workers from 10 to 40. Backpressure enabled. ETA 45min.","component":"Platform"},
    {"id":4,"key":"PROD-4812","summary":"Mobile app crash on iOS 17.4 when accessing notifications tab","severity":"High","status":"in-progress","assignee_id":5,"region":"US","age":"6h 18m","analysis":"Crash trace: UINotificationCenterDelegate nil pointer. iOS team preparing fix. RC build expected in 2h.","component":"Mobile"},
    {"id":5,"key":"PROD-4809","summary":"Report export CSV truncated at 10,000 rows for enterprise tier","severity":"High","status":"investigating","assignee_id":3,"region":"IN","age":"8h 35m","analysis":"Anjali: Streaming export timeout at 30s. Missing pagination in export service. Workaround available.","component":"Reports"},
    {"id":6,"key":"PROD-4806","summary":"Search indexer lag causing stale results — up to 8min delay","severity":"High","status":"in-progress","assignee_id":6,"region":"US","age":"11h 07m","analysis":"David: Elasticsearch shard rebalancing after node restart. 72% complete. Normal latency in 30min.","component":"Search"},
    {"id":7,"key":"PROD-4803","summary":"Dashboard charts showing null for accounts created before 2023","severity":"Medium","status":"investigating","assignee_id":1,"region":"IN","age":"14h 22m","analysis":"Schema migration missed legacy date format. DB migration script being tested in staging.","component":"Frontend"},
    {"id":8,"key":"PROD-4799","summary":"Email digest not sending to users with + in email address","severity":"Medium","status":"pending","assignee_id":5,"region":"US","age":"1d 2h","analysis":"Known regex issue with email validation. Awaiting fix from comms platform team.","component":"Email"},
    {"id":9,"key":"PROD-4795","summary":"API rate limit headers missing from 429 responses","severity":"Medium","status":"in-progress","assignee_id":2,"region":"IN","age":"1d 6h","analysis":"Rahul: Middleware stripping headers. PR #4892 open for review. Deploy tonight.","component":"API"},
    {"id":10,"key":"PROD-4791","summary":"Audit log export button unresponsive for admin users in Firefox","severity":"Low","status":"pending","assignee_id":6,"region":"US","age":"2d 3h","analysis":"Frontend event listener not attaching on Firefox due to CSP violation. Logged with FE team.","component":"Admin"},
    {"id":11,"key":"PROD-4788","summary":"Slack notifications delayed by 15-20min during peak hours","severity":"High","status":"resolved","assignee_id":4,"region":"US","age":"resolved","analysis":"Fixed: Slack webhook rate limiting. Added token bucket rate limiter. Deployed v4.8.1.","component":"Integrations"},
    {"id":12,"key":"PROD-4784","summary":"2FA backup codes not invalidated after use","severity":"Critical","status":"resolved","assignee_id":1,"region":"IN","age":"resolved","analysis":"Priya: Redis TTL not set on used codes. Hotfix v4.7.9 deployed. All used codes manually invalidated.","component":"Auth"},
]


# ─── ENDPOINTS ────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the frontend dashboard."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"message": "ProdOps Command Center API", "version": settings.APP_VERSION, "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok", "version": settings.APP_VERSION, "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/stats")
async def stats():
    """Return system statistics."""
    engine = get_engine()
    try:
        all_v = engine.store.get_all_vectors()
        clusters = len(set(v["metadata"].get("cluster_id") for v in all_v if v["metadata"].get("cluster_id")))
        return {
            "bugs_indexed": len(all_v),
            "recurrence_clusters": clusters,
            "active_issues": len([i for i in DUMMY_ISSUES if i["status"] not in ["resolved"]]),
            "critical_issues": len([i for i in DUMMY_ISSUES if i["severity"] == "Critical" and i["status"] != "resolved"]),
            "resolved_today": 7,
            "total_served_30d": 347,
            "vector_backend": settings.VECTOR_STORE_BACKEND,
            "team_online": len([t for t in DUMMY_TEAM if t["status"] == "online"]),
        }
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/issues")
async def list_issues(status: Optional[str] = None, severity: Optional[str] = None, assignee_id: Optional[int] = None):
    """List issues with optional filters."""
    issues = DUMMY_ISSUES.copy()
    if status:
        issues = [i for i in issues if i["status"] == status]
    if severity:
        issues = [i for i in issues if i["severity"] == severity]
    if assignee_id:
        issues = [i for i in issues if i["assignee_id"] == assignee_id]
    # Enrich with assignee info
    for issue in issues:
        assignee = next((t for t in DUMMY_TEAM if t["id"] == issue.get("assignee_id")), None)
        issue["assignee"] = assignee
    return {"issues": issues, "total": len(issues)}


@app.get("/api/issues/{key}")
async def get_issue(key: str):
    """Get a single issue by Jira key."""
    issue = next((i for i in DUMMY_ISSUES if i["key"] == key), None)
    if not issue:
        raise HTTPException(404, f"Issue {key} not found")
    issue = dict(issue)
    issue["assignee"] = next((t for t in DUMMY_TEAM if t["id"] == issue.get("assignee_id")), None)
    return issue


@app.post("/api/issues")
async def create_issue(req: CreateIssueRequest):
    """Accept or create a new support issue."""
    new_id = max(i["id"] for i in DUMMY_ISSUES) + 1
    new_key = f"PROD-{4821 + new_id}"
    issue = {
        "id": new_id, "key": new_key, "summary": req.summary,
        "severity": req.severity, "status": "investigating",
        "assignee_id": req.assignee_id, "region": "US",
        "age": "0m", "analysis": req.description,
        "component": req.component,
    }
    DUMMY_ISSUES.append(issue)
    action = "accepted" if req.accept else f"redirected to {req.redirect_to}"
    return {"status": "created", "key": new_key, "action": action, "issue": issue}


@app.patch("/api/issues/{key}")
async def update_issue(key: str, req: IssueUpdateRequest):
    """Update issue analysis, status, or assignee."""
    issue = next((i for i in DUMMY_ISSUES if i["key"] == key), None)
    if not issue:
        raise HTTPException(404, f"Issue {key} not found")
    if req.analysis:
        issue["analysis"] = req.analysis
    if req.status:
        issue["status"] = req.status
    if req.assignee_id:
        issue["assignee_id"] = req.assignee_id
    return {"status": "updated", "key": key, "issue": issue}


@app.post("/api/issues/{key}/redirect")
async def redirect_issue(key: str, req: RedirectRequest):
    """Redirect an issue to another team."""
    issue = next((i for i in DUMMY_ISSUES if i["key"] == key), None)
    if not issue:
        raise HTTPException(404, f"Issue {key} not found")
    issue["status"] = "redirected"
    log.info(f"Issue {key} redirected to {req.target_team}: {req.reason}")
    return {"status": "redirected", "key": key, "target_team": req.target_team, "reason": req.reason}


@app.get("/api/team")
async def list_team():
    """List all team members with their stats."""
    return {"team": DUMMY_TEAM, "total": len(DUMMY_TEAM)}


@app.post("/api/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    """
    AI-powered defect knowledge base search.
    Embeds the question, searches vector DB, returns structured answer.
    """
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    try:
        engine = get_engine()
        result: QueryResult = engine.query(req.question)
        return SearchResponse(**result.__dict__)
    except Exception as e:
        log.exception(f"Search failed: {e}")
        raise HTTPException(500, f"Search failed: {str(e)}")


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest):
    """Record thumbs up/down on a search result."""
    log.info(f"Feedback: {'✓' if req.helpful else '✗'} q='{req.question[:60]}' key={req.bug_key}")
    return {"status": "recorded", "helpful": req.helpful}


@app.post("/api/ingest")
async def ingest(req: IngestRequest, background_tasks: BackgroundTasks):
    """Trigger Jira ingest pipeline (runs in background)."""
    if settings.VECTOR_STORE_BACKEND == "memory":
        return {"status": "skipped", "reason": "Running in memory/demo mode. Set VECTOR_STORE_BACKEND=pinecone or pgvector to enable real ingest."}
    jql = req.jql_override or (
        f'project = {req.project} AND status = Done AND issuetype = Bug'
        + (f' AND resolved >= "{req.since}"' if req.since else "")
        + " ORDER BY resolved DESC"
    )
    from src.ingest.pipeline import run_pipeline
    background_tasks.add_task(run_pipeline, jql, req.limit)
    return {"status": "ingestion_started", "jql": jql}


@app.post("/api/webhook/jira")
async def jira_webhook(request: Request, background_tasks: BackgroundTasks):
    """Receive Jira webhooks for real-time issue sync."""
    try:
        payload = await request.json()
        event_type = payload.get("webhookEvent", "")
        issue_key = payload.get("issue", {}).get("key", "")
        log.info(f"Jira webhook: {event_type} for {issue_key}")
        if event_type in ("jira:issue_resolved", "jira:issue_updated") and issue_key:
            if settings.VECTOR_STORE_BACKEND != "memory":
                from src.ingest.pipeline import run_pipeline
                jql = f'project = {settings.JIRA_PROJECT} AND key = {issue_key}'
                background_tasks.add_task(run_pipeline, jql, 1)
        return {"status": "received", "event": event_type, "key": issue_key}
    except Exception as e:
        log.error(f"Webhook error: {e}")
        raise HTTPException(500, str(e))
