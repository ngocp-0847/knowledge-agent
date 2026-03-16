from __future__ import annotations

import base64
from typing import Any

from github import Github
from github.GithubException import GithubException
from github.Repository import Repository

from src.config import settings
from src.ingestion.chunker import TextChunker
from src.logging import get_logger
from src.storage.pgvector import VectorStore

logger = get_logger(__name__)


class GitHubIngester:
    """Fetches and ingests GitHub content (issues, PRs, README, code comments)."""

    def __init__(self) -> None:
        self._github = Github(settings.github_token)
        self._chunker = TextChunker()
        self._store = VectorStore()

    def close(self) -> None:
        self._github.close()
        self._store.close()

    def _ingest_readme(self, repo: Repository) -> int:
        """Ingest repository README."""
        try:
            readme = repo.get_readme()
            content = base64.b64decode(readme.content).decode("utf-8")
            chunks = self._chunker.chunk_text(content)
            texts = [c.text for c in chunks]
            embeddings = self._chunker.embed_batch(texts)

            for chunk, embedding in zip(chunks, embeddings):
                self._store.upsert_document(
                    source="github",
                    source_id=f"github:{repo.full_name}:readme:chunk_{chunk.index}",
                    title=f"{repo.full_name} - README",
                    content=chunk.text,
                    embedding=embedding,
                    metadata={
                        "repo": repo.full_name,
                        "type": "readme",
                        "chunk_index": chunk.index,
                    },
                )
            return len(chunks)
        except GithubException as e:
            logger.warning("github_readme_error", repo=repo.full_name, error=str(e))
            return 0

    def _ingest_issues(self, repo: Repository, limit: int = 100) -> int:
        """Ingest repository issues."""
        doc_count = 0
        try:
            issues = repo.get_issues(state="all", sort="updated", direction="desc")
            for issue in issues[:limit]:
                text = f"# {issue.title}\n\n"
                text += f"State: {issue.state} | Author: {issue.user.login}\n"
                if issue.labels:
                    text += f"Labels: {', '.join(l.name for l in issue.labels)}\n"
                text += f"\n{issue.body or ''}"

                # Include top comments
                comments = issue.get_comments()
                for comment in comments[:5]:
                    text += f"\n\n---\n**{comment.user.login}**:\n{comment.body}"

                chunks = self._chunker.chunk_text(text)
                texts = [c.text for c in chunks]
                embeddings = self._chunker.embed_batch(texts)

                issue_type = "pr" if issue.pull_request else "issue"
                for chunk, embedding in zip(chunks, embeddings):
                    self._store.upsert_document(
                        source="github",
                        source_id=f"github:{repo.full_name}:{issue_type}:{issue.number}:chunk_{chunk.index}",
                        title=f"{repo.full_name} - {issue_type.upper()} #{issue.number}: {issue.title}",
                        content=chunk.text,
                        embedding=embedding,
                        metadata={
                            "repo": repo.full_name,
                            "type": issue_type,
                            "number": issue.number,
                            "state": issue.state,
                            "author": issue.user.login,
                            "chunk_index": chunk.index,
                        },
                    )
                    doc_count += 1
        except GithubException as e:
            logger.error("github_issues_error", repo=repo.full_name, error=str(e))
        return doc_count

    def _ingest_markdown_files(self, repo: Repository) -> int:
        """Ingest markdown documentation files from the repo."""
        doc_count = 0
        try:
            contents = repo.get_contents("")
            md_files: list[Any] = []

            # BFS to find markdown files (max 2 levels deep)
            queue = list(contents) if isinstance(contents, list) else [contents]
            depth_map: dict[str, int] = {c.path: 0 for c in queue}

            while queue:
                item = queue.pop(0)
                current_depth = depth_map.get(item.path, 0)

                if item.type == "dir" and current_depth < 2:
                    sub_contents = repo.get_contents(item.path)
                    if isinstance(sub_contents, list):
                        for sc in sub_contents:
                            depth_map[sc.path] = current_depth + 1
                            queue.append(sc)
                elif item.path.endswith(".md") and item.path.lower() != "readme.md":
                    md_files.append(item)

            for md_file in md_files[:50]:  # Limit to 50 docs
                content = base64.b64decode(md_file.content).decode("utf-8")
                chunks = self._chunker.chunk_text(content)
                texts = [c.text for c in chunks]
                embeddings = self._chunker.embed_batch(texts)

                for chunk, embedding in zip(chunks, embeddings):
                    self._store.upsert_document(
                        source="github",
                        source_id=f"github:{repo.full_name}:doc:{md_file.path}:chunk_{chunk.index}",
                        title=f"{repo.full_name} - {md_file.path}",
                        content=chunk.text,
                        embedding=embedding,
                        metadata={
                            "repo": repo.full_name,
                            "type": "documentation",
                            "path": md_file.path,
                            "chunk_index": chunk.index,
                        },
                    )
                    doc_count += 1
        except GithubException as e:
            logger.error("github_docs_error", repo=repo.full_name, error=str(e))
        return doc_count

    def ingest_repo(self, repo_full_name: str) -> dict[str, Any]:
        """Ingest all content from a single repository."""
        try:
            repo = self._github.get_repo(repo_full_name)
        except GithubException as e:
            logger.error("github_repo_error", repo=repo_full_name, error=str(e))
            return {"repo": repo_full_name, "status": "error", "error": str(e)}

        readme_count = self._ingest_readme(repo)
        issue_count = self._ingest_issues(repo)
        docs_count = self._ingest_markdown_files(repo)
        total = readme_count + issue_count + docs_count

        logger.info(
            "github_repo_ingested",
            repo=repo_full_name,
            readme=readme_count,
            issues=issue_count,
            docs=docs_count,
            total=total,
        )
        return {
            "repo": repo_full_name,
            "status": "success",
            "documents": {
                "readme": readme_count,
                "issues": issue_count,
                "docs": docs_count,
                "total": total,
            },
        }

    def ingest_all(self, repos: list[str] | None = None) -> list[dict[str, Any]]:
        """Ingest content from all configured repositories."""
        target_repos = repos or settings.github_repo_list
        results = []
        for repo_name in target_repos:
            result = self.ingest_repo(repo_name)
            results.append(result)
        return results
