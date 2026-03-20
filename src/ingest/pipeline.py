"""
Jira Client + Ingest Pipeline
===============================
Pulls bugs from Jira, enriches them (image OCR, comment scoring, RCA synthesis),
embeds them, detects recurrence clusters, and stores in the vector DB.

Usage:
    python -m src.ingest.pipeline --project PROD --limit 300
    python -m src.ingest.pipeline --project PROD --since 2024-01-01
"""
import os
import logging
import argparse
from dataclasses import dataclass, field
from typing import Optional

import requests

from src.ingest.comment_scorer import score_comment, filter_comments
from src.ingest.image_extractor import extract_text_from_image
from src.ingest.enricher import synthesize_rca, needs_synthesis
from src.ingest.cluster_detector import find_recurrence_cluster
from src.search.vector_store import VectorStore
from src.config import settings

log = logging.getLogger(__name__)


@dataclass
class JiraBug:
    key: str
    summary: str
    description: str
    severity: str
    status: str
    component: str
    labels: list[str]
    fix_versions: list[str]
    rca_field: Optional[str]
    comments: list[dict]
    attachments: list[dict]
    linked_issues: list[str]
    created: str
    resolved: Optional[str]
    # Enriched fields
    image_extracted_text: str = ""
    top_comments: list[str] = field(default_factory=list)
    synthesized_rca: str = ""
    embed_text: str = ""
    cluster_id: Optional[str] = None
    embedding: list[float] = field(default_factory=list)


class JiraClient:
    def __init__(self):
        self.base = settings.JIRA_BASE_URL.rstrip("/")
        self.auth = (settings.JIRA_USER, settings.JIRA_API_TOKEN)
        self.headers = {"Accept": "application/json"}

    def search(self, jql: str, max_results: int = 300) -> list[dict]:
        issues, start = [], 0
        fields = f"summary,description,priority,status,components,labels,fixVersions,comment,attachment,issuelinks,created,resolutiondate,{settings.JIRA_RCA_FIELD}"
        while True:
            resp = requests.get(
                f"{self.base}/rest/api/3/search",
                auth=self.auth, headers=self.headers,
                params={"jql": jql, "fields": fields, "maxResults": 100, "startAt": start},
            )
            resp.raise_for_status()
            data = resp.json()
            issues.extend(data["issues"])
            start += len(data["issues"])
            if start >= data["total"] or start >= max_results:
                break
        return issues[:max_results]

    def get_attachment_bytes(self, url: str) -> bytes:
        resp = requests.get(url, auth=self.auth)
        resp.raise_for_status()
        return resp.content

    def parse_issue(self, raw: dict) -> JiraBug:
        f = raw["fields"]
        comments = [
            {"author": c["author"]["displayName"],
             "body": c["body"] if isinstance(c["body"], str) else _adf_to_text(c["body"]),
             "created": c["created"]}
            for c in (f.get("comment", {}).get("comments") or [])
        ]
        attachments = [
            {"filename": a["filename"], "content_url": a["content"], "mime_type": a["mimeType"]}
            for a in (f.get("attachment") or [])
        ]
        linked = [
            link["outwardIssue"]["key"]
            for link in (f.get("issuelinks") or [])
            if "outwardIssue" in link
        ]
        return JiraBug(
            key=raw["key"],
            summary=f.get("summary", ""),
            description=_adf_to_text(f.get("description") or ""),
            severity=(f.get("priority") or {}).get("name", "Unknown"),
            status=(f.get("status") or {}).get("name", "Unknown"),
            component=", ".join(c["name"] for c in (f.get("components") or [])),
            labels=f.get("labels") or [],
            fix_versions=[v["name"] for v in (f.get("fixVersions") or [])],
            rca_field=f.get(settings.JIRA_RCA_FIELD),
            comments=comments,
            attachments=attachments,
            linked_issues=linked,
            created=f.get("created", ""),
            resolved=f.get("resolutiondate"),
        )


def _adf_to_text(node) -> str:
    """Recursively flatten Atlassian Document Format to plain text."""
    if node is None: return ""
    if isinstance(node, str): return node
    if isinstance(node, dict):
        if node.get("type") == "text": return node.get("text", "")
        return " ".join(_adf_to_text(c) for c in node.get("content") or [])
    if isinstance(node, list): return " ".join(_adf_to_text(c) for c in node)
    return ""


def build_embed_document(bug: JiraBug) -> str:
    """Weighted embed document — title repeated 2× for emphasis."""
    rca = bug.synthesized_rca or bug.rca_field or ""
    comments_text = " | ".join(bug.top_comments)
    fix_version = ", ".join(bug.fix_versions) if bug.fix_versions else "Unknown"
    return f"""TITLE: {bug.summary}
TITLE: {bug.summary}
RCA: {rca}
DESCRIPTION: {bug.description[:600]}
KEY COMMENTS: {comments_text}
IMAGE TEXT: {bug.image_extracted_text}
COMPONENT: {bug.component}
LABELS: {', '.join(bug.labels)}
RELEASE: {fix_version}
SEVERITY: {bug.severity}""".strip()


def _embed_texts(texts: list[str]) -> list[list[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def run_pipeline(jql: str, max_results: int = 300):
    jira = JiraClient()
    store = VectorStore()

    log.info(f"Fetching: {jql}")
    raw_issues = jira.search(jql, max_results)
    log.info(f"Found {len(raw_issues)} issues")

    bugs: list[JiraBug] = []
    for raw in raw_issues:
        bug = jira.parse_issue(raw)

        # Step 1: Extract text from image attachments
        for att in bug.attachments:
            if att["mime_type"] in ("image/png", "image/jpeg", "image/jpg"):
                try:
                    img_bytes = jira.get_attachment_bytes(att["content_url"])
                    extracted = extract_text_from_image(img_bytes, att["mime_type"])
                    if extracted:
                        bug.image_extracted_text += f"\n{extracted}"
                except Exception as e:
                    log.warning(f"[{bug.key}] Image extract failed: {e}")

        # Step 2: Score and filter comments
        scored = [(score_comment(c["body"]), c["body"]) for c in bug.comments]
        bug.top_comments = filter_comments(scored, top_n=3)

        # Step 3: Synthesize RCA if missing/vague
        if needs_synthesis(bug.rca_field):
            try:
                bug.synthesized_rca = synthesize_rca(
                    summary=bug.summary, description=bug.description,
                    top_comments=bug.top_comments, image_text=bug.image_extracted_text,
                )
            except Exception as e:
                log.warning(f"[{bug.key}] RCA synthesis failed: {e}")

        # Step 4: Build embed document
        bug.embed_text = build_embed_document(bug)
        bugs.append(bug)

    # Step 5: Batch embed
    log.info("Embedding...")
    texts = [b.embed_text for b in bugs]
    all_embeddings = []
    for i in range(0, len(texts), 50):
        all_embeddings.extend(_embed_texts(texts[i:i+50]))
        log.info(f"  Embedded {min(i+50, len(texts))}/{len(texts)}")
    for bug, emb in zip(bugs, all_embeddings):
        bug.embedding = emb

    # Step 6: Detect recurrence clusters
    existing = store.get_all_vectors()
    for bug in bugs:
        bug.cluster_id = find_recurrence_cluster(bug.embedding, existing, settings.CLUSTER_THRESHOLD)

    # Step 7: Upsert into vector store
    for bug in bugs:
        store.upsert(id=bug.key, vector=bug.embedding, metadata={
            "key": bug.key, "summary": bug.summary, "severity": bug.severity,
            "component": bug.component, "fix_versions": bug.fix_versions,
            "rca": bug.synthesized_rca or bug.rca_field or "",
            "fix_summary": bug.top_comments[0] if bug.top_comments else "",
            "cluster_id": bug.cluster_id, "labels": bug.labels,
            "created": bug.created, "resolved": bug.resolved, "embed_text": bug.embed_text,
        })

    log.info(f"Pipeline complete. {len(bugs)} bugs indexed.")
    return bugs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--since", help="ISO date e.g. 2024-01-01")
    args = parser.parse_args()
    jql = f'project = {args.project} AND status = Done AND issuetype = Bug'
    if args.since:
        jql += f' AND resolved >= "{args.since}"'
    jql += " ORDER BY resolved DESC"
    logging.basicConfig(level=logging.INFO)
    run_pipeline(jql, args.limit)
