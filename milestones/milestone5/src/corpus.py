from __future__ import annotations

import json
from pathlib import Path

from milestones.milestone5.src.knowledge import KnowledgeBase
from milestones.milestone5.src.types import Document

DEFAULT_CORPUS_PATH = (
    Path(__file__).resolve().parents[1] / "corpus" / "security_playbooks.json"
)


def load_corpus(path: Path = DEFAULT_CORPUS_PATH) -> tuple[str, tuple[Document, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload["corpus_version"]
    documents = tuple(
        Document(
            document_id=item["document_id"],
            tenant_id=item["tenant_id"],
            title=item["title"],
            source=item["source"],
            version=item["version"],
            content=item["content"],
            allowed_roles=tuple(item["allowed_roles"]),
            updated_at=item["updated_at"],
            expires_at=item["expires_at"],
        )
        for item in payload["documents"]
    )
    return version, documents


def seed_corpus(knowledge_base: KnowledgeBase, path: Path = DEFAULT_CORPUS_PATH) -> str:
    version, documents = load_corpus(path)
    for document in documents:
        knowledge_base.ingest(document)
    return version
