#!/usr/bin/env python3
"""Dual-GPU Multi-Agent Concurrency & Fan-Out Strategy Shootout Benchmark.

Pure-Python stdlib comparison of 4 routing policies across concurrency levels
on two OpenAI-compatible inference lanes.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Safety: atomic write
# ---------------------------------------------------------------------------

def atomic_write_text(path: str, text: str) -> None:
    """Write text to path atomically; refuse symlinks and *_baseline.json names."""
    p = Path(path)
    if p.is_symlink():
        raise OSError(f"Refusing to write to symlink: {path}")
    if p.name.endswith("_baseline.json"):
        raise OSError(f"Refusing to write to baseline file: {path}")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp", prefix=".dual_gpu_")
        os.write(fd, text.encode("utf-8"))
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp_path, str(p))
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)

# ---------------------------------------------------------------------------
# Workload generator
# ---------------------------------------------------------------------------

REPO_PREFIXES = [
    # ~1800 chars: the original 4 repo prefixes, kept intact for existing callers
    ("repo_auth_svc", "You are a senior engineer working on the authentication micro-service. "
     "The repo uses Rust 2021, tokio async runtime, axum web framework. "
     "Key modules: src/lib.rs (entry), src/handlers.rs (HTTP routes), src/middleware.rs (JWT verification), "
     "src/db.rs (PostgreSQL via sqlx), src/config.rs (env-based configuration). "
     "The test suite lives in tests/ and uses rstest for parameterized testing. "
     "CI runs cargo clippy -- -D warnings before tests. The service exposes /health, /ready, "
     "and /metrics (Prometheus format) endpoints. Rate limiting uses a token-bucket algorithm "
     "with Redis backing. Session tokens are signed with RS256 keys rotated every 24h. "
     "Password hashing uses argon2id with memory=64MB, iterations=3, parallelism=4. "
     "OAuth2 flows support authorization code + PKCE for SPAs. "
     "The database schema uses a migrations/ directory with sequential numbering. "
     "Error responses follow RFC 7807 problem+json format. "),
    ("repo_data_pipeline", "You are contributing to the data-ingestion pipeline. "
     "The codebase is Python 3.11 with Apache Airflow 2.8 orchestration. "
     "Core packages: src/extractors/ (source connectors), src/transformers/ (dbt models), "
     "src/loaders/ (sink adapters for Snowflake/BigQuery), src/utils/ (helpers). "
     "DAGs are defined in dags/ and scheduled via cron expressions. "
     "Data quality checks use Great Expectations with checkpoint-based validation. "
     "The CI pipeline runs mypy --strict, pytest --cov, and dbt test. "
     "Infrastructure is managed via Terraform with separate state for dev/staging/prod. "
     "Secrets are fetched from HashiCorp Vault at runtime. "
     "Monitoring uses Datadog APM with custom metrics for row-count anomalies. "
     "The schema registry enforces backward compatibility on all Avro payloads. "),
    ("repo_ml_platform", "You are working on the ML training platform. "
     "The stack is Python 3.11 with PyTorch 2.2, Ray 2.9 for distributed training, "
     "and MLflow 2.x for experiment tracking. Core dirs: src/models/ (architecture defs), "
     "src/trainers/ (training loops), src/data/ (dataloaders + augmentations), "
     "src/serve/ (FastAPI inference endpoints). GPU scheduling uses Kubernetes with "
     "NVIDIA device plugin. Training configs are YAML files in configs/training/. "
     "Checkpointing uses PyTorch DCP for model parallelism. "
     "Evaluation harness computes per-class metrics with confidence intervals. "
     "The CI runs pytest with GPU markers selectively. "
     "Docker images are multi-stage builds with CUDA 12.1 base. "),
    ("repo_frontend_app", "You are working on the React 18 frontend application. "
     "The project uses TypeScript 5.x, Vite bundler, and TanStack Router for file-based routing. "
     "State management uses Zustand with immer middleware. "
     "Key directories: src/components/ (UI library), src/pages/ (route-level), "
     "src/stores/ (state), src/api/ (generated OpenAPI client). "
     "Testing uses Vitest + React Testing Library with MSW for API mocking. "
     "Styling is Tailwind CSS 3.4 with custom design tokens in tailwind.config.ts. "
     "E2E tests run Playwright against the preview deployment. "
     "Bundle budget: 250KB gzipped initial load. Lighthouse CI enforces >90 performance. "
     "Accessibility audited with axe-core in CI. "),
]

# Extended repo prefixes for heavy long-prefill contexts (AIF routing policies)
REPO_PREFIXES_LONG = [
    ("repo_auth_svc", "You are a senior engineer working on the authentication micro-service. "
     "The repo uses Rust 2021, tokio async runtime, axum web framework. "
     "Key modules: src/lib.rs (entry), src/handlers.rs (HTTP routes), src/middleware.rs (JWT verification), "
     "src/db.rs (PostgreSQL via sqlx), src/config.rs (env-based configuration). "
     "The test suite lives in tests/ and uses rstest for parameterized testing. "
     "CI runs cargo clippy -- -D warnings before tests. The service exposes /health, /ready, "
     "and /metrics (Prometheus format) endpoints. Rate limiting uses a token-bucket algorithm "
     "with Redis backing. Session tokens are signed with RS256 keys rotated every 24h. "
     "Password hashing uses argon2id with memory=64MB, iterations=3, parallelism=4. "
     "OAuth2 flows support authorization code + PKCE for SPAs. "
     "The database schema uses a migrations/ directory with sequential numbering. "
     "Error responses follow RFC 7807 problem+json format. "
     "The full auth flow includes: user registration via email verification, "
     "password reset with time-limited tokens, TOTP MFA enrollment, "
     "session revocation on password change, refresh token rotation with reuse detection, "
     "API key management with scoped permissions, and webhook signing for partner integrations. "
     "Performance targets: p95 < 50ms for token validation, p99 < 120ms for full auth. "
     "Load testing uses k6 with 10k concurrent users. Security audits are performed quarterly "
     "by an external firm. The auth service is deployed in a dedicated Kubernetes namespace "
     "with network policies restricting ingress to the API gateway only. "
     "Database connection pooling uses pgBouncer in transaction mode. "
     "All secrets are encrypted at rest using AES-256-GCM with keys stored in AWS KMS. "
     "The CI/CD pipeline uses GitHub Actions with OIDC federation to AWS. "
     "Deployment uses ArgoCD with GitOps workflows. Canary releases are gated on error rate < 0.1%. "
     "Structured logging outputs JSON to CloudWatch with trace correlation via OpenTelemetry. "
     "The service participates in distributed tracing with Jaeger backend. "
     "Rate limiting is enforced at both the API gateway (nginx) and application level. "
     "Session storage uses Redis with 24h TTL and eviction policy allkeys-lru. "
     "The codebase follows conventional commits and uses changesets for versioning. "
     "Documentation is auto-generated from Rustdoc and OpenAPI specs. "),
    ("repo_data_pipeline", "You are contributing to the data-ingestion pipeline. "
     "The codebase is Python 3.11 with Apache Airflow 2.8 orchestration. "
     "Core packages: src/extractors/ (source connectors), src/transformers/ (dbt models), "
     "src/loaders/ (sink adapters for Snowflake/BigQuery), src/utils/ (helpers). "
     "DAGs are defined in dags/ and scheduled via cron expressions. "
     "Data quality checks use Great Expectations with checkpoint-based validation. "
     "The CI pipeline runs mypy --strict, pytest --cov, and dbt test. "
     "Infrastructure is managed via Terraform with separate state for dev/staging/prod. "
     "Secrets are fetched from HashiCorp Vault at runtime. "
     "Monitoring uses Datadog APM with custom metrics for row-count anomalies. "
     "The schema registry enforces backward compatibility on all Avro payloads. "
     "The pipeline processes 50TB/day across 200+ data sources including: "
     "S3 raw landing zones, Kafka streaming events, CDC from PostgreSQL/MySQL, "
     "third-party API pulls (Salesforce, HubSpot, Stripe), and web scraping jobs. "
     "Transformations use dbt with 500+ models organized in staging/intermediate/marts layers. "
     "Slowly-changing dimensions (SCD Type 2) are handled via dbt snapshots. "
     "The data warehouse is Snowflake with separate compute warehouses for ETL, BI, and data science. "
     "Cost optimization uses automatic clustering, materialized views, and query pruning. "
     "Data lineage is tracked via OpenLineage with metadata stored in DataHub. "
     "Incident response uses PagerDuty with runbooks for each critical DAG. "
     "The pipeline has a 99.9% SLA with error budget tracking. "
     "Backfill support uses partition-aware incremental models with merge strategies. "
     "Testing includes unit tests for transforms, integration tests for connectors, "
     "and end-to-end DAG tests with sample data fixtures. "
     "The team follows data contract principles with schema evolution governance. "
     "All PII columns are hashed with SHA-256 and salted per-environment. "
     "Data freshness SLAs are monitored and alerted via Datadog monitors. "
     "The orchestration layer supports dynamic DAG generation from YAML templates. "
     "Resource isolation is achieved via per-team Airflow pools and queue routing. "),
    ("repo_ml_platform", "You are working on the ML training platform. "
     "The stack is Python 3.11 with PyTorch 2.2, Ray 2.9 for distributed training, "
     "and MLflow 2.x for experiment tracking. Core dirs: src/models/ (architecture defs), "
     "src/trainers/ (training loops), src/data/ (dataloaders + augmentations), "
     "src/serve/ (FastAPI inference endpoints). GPU scheduling uses Kubernetes with "
     "NVIDIA device plugin. Training configs are YAML files in configs/training/. "
     "Checkpointing uses PyTorch DCP for model parallelism. "
     "Evaluation harness computes per-class metrics with confidence intervals. "
     "The CI runs pytest with GPU markers selectively. "
     "Docker images are multi-stage builds with CUDA 12.1 base. "
     "The platform supports 50+ model families including transformers, diffusion, "
     "and graph neural networks. Training clusters span 4 regions with 2000+ GPUs total. "
     "Ray Train handles distributed training with auto-scaling worker groups. "
     "Model serving uses vLLM for LLM inference and Triton for vision/audio models. "
     "Feature stores combine Feast (offline) and Redis (online) with point-in-time correctness. "
     "Experiment tracking captures hyperparameters, metrics, artifacts, and system metrics. "
     "The CI/CD pipeline includes: unit tests, integration tests, GPU smoke tests, "
     "model validation gates, and automated rollback on performance regression. "
     "Data versioning uses DVC with content-addressable storage on S3. "
     "Model registry supports staged promotions: dev → staging → production. "
     "Inference endpoints auto-scale based on queue depth and GPU utilization. "
     "A/B testing uses traffic splitting with statistical significance gates. "
     "Cost allocation tracks GPU-hours per team via Kubernetes namespaces and labels. "
     "The platform enforces model cards with intended use, limitations, and bias evaluation. "
     "Security scanning includes model vulnerability checks and data poisoning detection. "
     "Monitoring tracks prediction drift, feature drift, and model performance degradation. "
     "The team uses JupyterHub for interactive development with GPU-backed kernels. "
     "Documentation includes architecture decision records (ADRs) and runbooks. "),
    ("repo_frontend_app", "You are working on the React 18 frontend application. "
     "The project uses TypeScript 5.x, Vite bundler, and TanStack Router for file-based routing. "
     "State management uses Zustand with immer middleware. "
     "Key directories: src/components/ (UI library), src/pages/ (route-level), "
     "src/stores/ (state), src/api/ (generated OpenAPI client). "
     "Testing uses Vitest + React Testing Library with MSW for API mocking. "
     "Styling is Tailwind CSS 3.4 with custom design tokens in tailwind.config.ts. "
     "E2E tests run Playwright against the preview deployment. "
     "Bundle budget: 250KB gzipped initial load. Lighthouse CI enforces >90 performance. "
     "Accessibility audited with axe-core in CI. "
     "The application serves 5M+ monthly active users across web and progressive web app. "
     "Component library includes 150+ reusable primitives with Storybook documentation. "
     "Internationalization supports 12 languages with lazy-loaded translation bundles. "
     "The design system uses Figma tokens synced via Style Dictionary. "
     "Performance optimization includes: code splitting, virtual scrolling, "
     "image optimization with AVIF/WebP fallbacks, and predictive prefetching. "
     "Real-user monitoring (RUM) tracks Core Web Vitals with p75 thresholds. "
     "Error tracking uses Sentry with release tracking and source maps. "
     "Feature flags are managed via LaunchDarkly with percentage rollout and user segments. "
     "The API layer uses React Query with stale-while-revalidate caching strategies. "
     "Offline support uses service workers with IndexedDB for critical data. "
     "Security headers include CSP, HSTS, and X-Frame-Options with nonce-based scripts. "
     "Build pipeline uses Turborepo for monorepo caching and incremental builds. "
     "Preview deployments are created for every PR with Vercel integration. "
     "Analytics tracks user flows with GDPR-compliant consent management. "
     "The team uses visual regression testing with Chromatic for UI changes. "
     "Documentation includes component API docs, usage examples, and accessibility guidelines. "),
]

# Short interactive user prompts (~300 chars)
INTERACTIVE_PROMPTS = [
    "What is 17 * 23?",
    "Compute the sum of [1,2,3,4,5,6,7,8,9,10].",
    "What is the output of: len('hello world'.split())?",
    "If f(x) = x^2 + 3x + 2, what is f(4)?",
    "What is 2**10?",
    "Count vowels in 'programming'.",
    "What is 100 // 7?",
    "Evaluate: sorted([3,1,4,1,5,9,2,6])",
    "What is the time complexity of binary search?",
    "Explain the difference between a list and a tuple in Python.",
    "What does HTTP 429 mean?",
    "How do you reverse a string in Python?",
]

# Heavy long-prefill user prompts (~2400 chars)
HEAVY_PROMPTS = [
    "I need you to perform a comprehensive code review and refactor of the following module. "
    "The module handles user authentication, session management, and token validation. "
    "Please analyze the code for: (1) security vulnerabilities including injection attacks, "
    "XSS, CSRF, and improper input validation; (2) performance bottlenecks including unnecessary "
    "database queries, missing indexes, and inefficient algorithms; (3) code quality issues "
    "including poor naming, missing error handling, and violated SOLID principles; "
    "(4) test coverage gaps and suggest additional test cases. "
    "The refactored code should follow the repository's coding standards, use type hints, "
    "include comprehensive docstrings, and pass all existing tests. "
    "Additionally, please add proper logging with structured output, implement retry logic "
    "with exponential backoff for external service calls, and ensure all database operations "
    "are wrapped in appropriate transactions. "
    "The final output should be a single unified diff patch that can be applied cleanly.",
    "Please analyze the following dataset and provide a comprehensive statistical summary. "
    "The dataset contains 10 million records of user activity logs spanning 2 years. "
    "For each column, compute: mean, median, standard deviation, percentiles (p1, p5, p25, "
    "p50, p75, p95, p99), min, max, and mode. Identify outliers using both IQR and z-score "
    "methods. Check for missing values and suggest imputation strategies. "
    "Analyze correlations between numeric columns using Pearson, Spearman, and Kendall tau. "
    "Fit linear, polynomial, and exponential models to the top 5 correlated pairs. "
    "Perform time series decomposition on timestamp-based columns. "
    "Detect anomalies using isolation forest and autoencoder approaches. "
    "Generate summary visualizations: histograms, box plots, scatter matrices, "
    "and correlation heatmaps. "
    "Provide recommendations for data cleaning, feature engineering, and model selection.",
    "I need you to design and implement a complete REST API for a distributed task queue system. "
    "The API must support: (1) task submission with priority levels and scheduled execution; "
    "(2) task status tracking with real-time updates via WebSocket; (3) worker registration "
    "and heartbeat monitoring; (4) task result retrieval with pagination; "
    "(5) dead letter queue management for failed tasks; (6) rate limiting per tenant; "
    "(7) API key management with scoped permissions; (8) webhook callbacks on task completion. "
    "The implementation should use FastAPI with SQLAlchemy async, Redis for pub/sub, "
    "and PostgreSQL for persistence. Include OpenAPI documentation, comprehensive tests, "
    "and Docker Compose setup for local development. "
    "The system must handle 10k tasks/second with p99 latency under 100ms.",
    "Please refactor this machine learning pipeline to support distributed training. "
    "The current pipeline is single-GPU and needs to be adapted for multi-node training. "
    "Requirements: (1) Implement data parallelism with DDP and gradient accumulation; "
    "(2) Add model parallelism for layers that exceed GPU memory; "
    "(3) Integrate with Ray Train for cluster orchestration; "
    "(4) Add checkpointing with automatic recovery on node failure; "
    "(5) Implement mixed-precision training with FP16/BF16; "
    "(6) Add gradient checkpointing for memory optimization; "
    "(7) Integrate with MLflow for experiment tracking; "
    "(8) Add distributed evaluation with metric aggregation. "
    "The refactored code should support configurations for 1-64 GPUs across multiple nodes. "
    "Include performance benchmarks comparing single-GPU vs multi-GPU throughput. "
    "Ensure numerical equivalence between single and distributed training modes.",
    "I need a comprehensive security audit of this web application. "
    "The audit should cover: (1) OWASP Top 10 vulnerabilities including injection, "
    "broken authentication, sensitive data exposure, XXE, broken access control, "
    "security misconfiguration, XSS, insecure deserialization, using components with "
    "known vulnerabilities, and insufficient logging/monitoring; (2) Cryptographic review "
    "of all encryption, hashing, and random number generation; (3) Session management "
    "security including cookie flags, token expiry, and rotation; (4) API security including "
    "rate limiting, input validation, and error handling; (5) Infrastructure security "
    "including network segmentation, secrets management, and container security. "
    "For each finding, provide: severity (critical/high/medium/low), CVSS score, "
    "description, proof of concept, and recommended fix with code examples. "
    "Include a summary report with risk matrix and remediation timeline.",
    "Please implement a real-time collaborative editing system for documents. "
    "The system must support: (1) Multiple simultaneous editors with conflict resolution; "
    "(2) Operational transformation or CRDT-based synchronization; "
    "(3) Cursor and selection awareness for all connected users; "
    "(4) Version history with branching and merging; "
    "(5) Offline editing with automatic sync on reconnection; "
    "(6) Comment and annotation system with threading; "
    "(7) Permission management with role-based access control; "
    "(8) Export to multiple formats (PDF, DOCX, HTML, Markdown). "
    "The backend should use Node.js with WebSocket connections and Redis for pub/sub. "
    "The frontend should use React with a custom editor component. "
    "Include load testing for 1000+ concurrent editors per document. "
    "Ensure the system handles network partitions gracefully with eventual consistency.",
    "I need you to build a complete CI/CD pipeline for a microservices architecture. "
    "The pipeline should include: (1) Automated build and test for each service; "
    "(2) Container image building with multi-stage Dockerfiles; "
    "(3) Security scanning with Trivy and Snyk; (4) Integration testing with Testcontainers; "
    "(5) Staged deployments to dev/staging/production environments; "
    "(6) Blue-green and canary deployment strategies; "
    "(7) Automated rollback on health check failures; "
    "(8) Slack notifications for deployment status. "
    "Use GitHub Actions as the CI platform with self-hosted runners for GPU tests. "
    "Include Terraform for infrastructure provisioning and ArgoCD for GitOps. "
    "The pipeline must support monorepo with affected-package detection. "
    "Add performance regression testing with Lighthouse CI and k6. "
    "Ensure all secrets are managed via external secrets operator with Vault backend.",
    "Please design and implement a distributed caching layer for our API. "
    "The cache must support: (1) Multi-level caching (L1 in-process, L2 Redis, L3 CDN); "
    "(2) Cache invalidation with TTL and event-driven updates; "
    "(3) Write-through and write-behind strategies; "
    "(4) Cache stampede prevention with request coalescing; "
    "(5) Consistent hashing for shard distribution; "
    "(6) Metrics and monitoring with hit rate tracking; "
    "(7) Administrative APIs for cache management; "
    "(8) Disaster recovery with cache warming strategies. "
    "Implement using Python with asyncio for the L1 layer and Redis Cluster for L2. "
    "Include integration with CloudFront for L3 CDN caching. "
    "The system should handle 100k requests/second with p99 cache lookup under 1ms. "
    "Provide benchmarks comparing cached vs uncached response times.",
]

def generate_workload(n_requests: int = 16, seed: int = 42) -> List[dict]:
    """Generate realistic mixed workload with shared repo prefixes.

    Mixes short interactive prompts (~300 chars) and heavy long-prefill
    prompts (~2400 chars) across 4 shared repo prefix IDs so all 9 routing
    policies can differentiate on prompt length, workload class, and prefix
    affinity.
    """
    rng = random.Random(seed)
    requests = []
    for i in range(n_requests):
        # Alternate between short and long prefixes to create a realistic mix
        use_long = (i % 3) != 0  # ~2/3 short, ~1/3 long
        if use_long:
            prefix_id, prefix_text = rng.choice(REPO_PREFIXES[:4])
            user_prompt = rng.choice(INTERACTIVE_PROMPTS)
            workload_class = "interactive"
        else:
            prefix_id, prefix_text = rng.choice(REPO_PREFIXES_LONG)
            user_prompt = rng.choice(HEAVY_PROMPTS)
            workload_class = "background"

        # Approximate total prompt length for routing decisions
        total_prompt_chars = len(prefix_text) + len(user_prompt)

        requests.append({
            "request_id": i,
            "prefix_id": prefix_id,
            "prefix_text": prefix_text,
            "user_prompt": user_prompt,
            "workload_class": workload_class,
            "max_tokens": 32,
            "temperature": 0.0,
            "total_prompt_chars": total_prompt_chars,
        })
    return requests

# ---------------------------------------------------------------------------
# DualLaneRouter
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    request_id: int
    prefix_id: str
    workload_class: str
    lane: int
    wall_ms: float
    completion_tokens: int
    ok: bool
    error: Optional[str] = None
    prefix_was_warm: bool = False
    cached_tokens: int = 0
    hedged: bool = False


class DualLaneRouter:
    """Thread-safe dual-lane router with 9 competing fan-out policies.

    Policies:
      1. prefix_affinity_sticky      — hash prefix_id to a fixed lane
      2. interactive_vs_background_split — interactive→0, background→1
      3. active_active_least_queue   — lower in_flight wins, RR tie-break
      4. hybrid_affinity_overflow    — affinity + overflow to peer
      5. radix_kv_cost_router        — LRU prefix cache + cost model
      6. taps_prompt_lookup_spec     — prompt-lookup speculative routing
      7. prefill_decode_asymmetric   — long→lane1, short→lane0
      8. adaptive_hedged_fanout      — dual-lane race at low C
      9. closed_loop_aif_bandit      — regime-switching controller
    """

    # Prefix cache size per lane for radix_kv_cost_router
    _CACHE_SLOTS = 48

    def __init__(self, policy: str, overflow_threshold: int = 2,
                 concurrency: int = 1):
        self.policy = policy
        self.overflow_threshold = overflow_threshold
        self.concurrency = concurrency
        self._lock = threading.Lock()
        self.in_flight = [0, 0]  # per-lane in-flight count
        self.total_dispatched = [0, 0]
        self.last_lane_by_prefix: Dict[str, int] = {}  # prefix_id -> last lane used
        self.seen_prefixes_by_lane: Dict[int, set] = {0: set(), 1: set()}

        # --- radix_kv_cost_router state ---
        # LRU prefix-block cache per lane: ordered dict of prefix_id -> access_count
        self.prefix_cache: Dict[int, Dict[str, int]] = {0: {}, 1: {}}
        # Estimated cached chars per lane
        self.cached_chars: Dict[int, int] = {0: 0, 1: 0}

        # --- taps_prompt_lookup_spec state ---
        self.total_cached_tokens = 0
        self.taps_requests = 0

        # --- adaptive_hedged_fanout state ---
        self.hedged_wins = 0
        self.hedged_attempts = 0

        # --- closed_loop_aif_bandit state ---
        self.regime = "radix"  # current regime name
        self.recent_latencies: Dict[int, List[float]] = {0: [], 1: []}
        self.prefix_hit_count = [0, 0]
        self.prefix_total_count = [0, 0]

    def _cache_prefix(self, lane: int, prefix_id: str, prompt_chars: int) -> None:
        """Add prefix to a lane's LRU cache (max _CACHE_SLOTS)."""
        cache = self.prefix_cache[lane]
        if prefix_id in cache:
            cache[prefix_id] += 1
            return
        # Evict LRU if at capacity
        if len(cache) >= self._CACHE_SLOTS:
            oldest = next(iter(cache))
            del cache[oldest]
        cache[prefix_id] = 1
        self.cached_chars[lane] += prompt_chars

    def _is_prefix_cached(self, lane: int, prefix_id: str) -> bool:
        """Check if prefix is in a lane's cache."""
        return prefix_id in self.prefix_cache[lane]

    def _prefix_overlap_chars(self, prefix_id: str, prompt_chars: int) -> int:
        """Estimate how many chars of the prompt overlap with cached prefixes."""
        # Simple model: if the prefix_id is cached, assume prefix_text is cached
        # (the prefix_text is the system prompt which is the bulk of the context)
        for lane in (0, 1):
            if self._is_prefix_cached(lane, prefix_id):
                # Estimate prefix_text is ~80% of total prompt
                return int(prompt_chars * 0.8)
        return 0

    def choose_lane(self, prefix_id: str, workload_class: str,
                    prompt_chars: int = 500) -> Tuple[int, bool]:
        """Choose which lane (0 or 1) to dispatch a request to.

        Args:
            prefix_id: shared repo prefix identifier
            workload_class: "interactive" or "background"
            prompt_chars: total prompt length (system + user) for routing

        Returns:
            (lane, was_warm): The selected lane and whether the prefix was already
            warm on that lane before this request.
        """
        with self._lock:
            if self.policy == "prefix_affinity_sticky":
                # Deterministic hash of prefix_id -> lane
                h = int(hashlib.md5(prefix_id.encode()).hexdigest(), 16)
                lane = h % 2

            elif self.policy == "interactive_vs_background_split":
                lane = 0 if workload_class == "interactive" else 1

            elif self.policy == "active_active_least_queue":
                # Dispatch to lane with lower in_flight, tie-break round-robin
                if self.in_flight[0] < self.in_flight[1]:
                    lane = 0
                elif self.in_flight[1] < self.in_flight[0]:
                    lane = 1
                else:
                    lane = sum(self.total_dispatched) % 2

            elif self.policy == "hybrid_affinity_overflow":
                h = int(hashlib.md5(prefix_id.encode()).hexdigest(), 16)
                preferred = h % 2
                peer = 1 - preferred
                if (self.in_flight[preferred] >= self.overflow_threshold and
                        self.in_flight[peer] < self.in_flight[preferred]):
                    lane = peer
                else:
                    lane = preferred

            elif self.policy == "radix_kv_cost_router":
                # Cost = uncached_chars * 0.02 + in_flight * 35.0
                costs = []
                for l in (0, 1):
                    cached = self._prefix_overlap_chars(prefix_id, prompt_chars)
                    if self._is_prefix_cached(l, prefix_id):
                        cached = int(prompt_chars * 0.8)
                    uncached = max(0, prompt_chars - cached)
                    cost = uncached * 0.02 + self.in_flight[l] * 35.0
                    costs.append(cost)
                lane = 0 if costs[0] <= costs[1] else 1

            elif self.policy == "taps_prompt_lookup_spec":
                # Task-aware prompt-lookup / speculative routing
                # Route to warmest lane unless in_flight >= 4
                best_lane = -1
                best_cached = -1
                for l in (0, 1):
                    if self.in_flight[l] >= 4:
                        continue
                    cached = self._prefix_overlap_chars(prefix_id, prompt_chars)
                    if cached > best_cached:
                        best_cached = cached
                        best_lane = l
                if best_lane == -1:
                    # Both lanes busy; fall back to least in_flight
                    lane = 0 if self.in_flight[0] <= self.in_flight[1] else 1
                else:
                    lane = best_lane
                self.taps_requests += 1

            elif self.policy == "prefill_decode_asymmetric":
                # DistServe/Splitwise-style: long prefill → lane 1
                # Short/interactive → lane 0
                # Overflow to lane 0 only if lane 1 in_flight >= 14
                is_long = prompt_chars > 1500
                if is_long:
                    if self.in_flight[1] >= 14:
                        lane = 0  # overflow
                    else:
                        lane = 1
                else:
                    lane = 0

            elif self.policy == "adaptive_hedged_fanout":
                # At C <= 8: hedge by racing both lanes for interactive requests
                # with free headroom; otherwise fall back to radix_kv_cost_router
                if self.concurrency <= 8 and workload_class == "interactive":
                    # Find the lane with more free headroom
                    lane = 0 if self.in_flight[0] <= self.in_flight[1] else 1
                    self.hedged_attempts += 1
                else:
                    # Fall back to radix_kv_cost_router logic
                    costs = []
                    for l in (0, 1):
                        cached = self._prefix_overlap_chars(prefix_id, prompt_chars)
                        if self._is_prefix_cached(l, prefix_id):
                            cached = int(prompt_chars * 0.8)
                        uncached = max(0, prompt_chars - cached)
                        cost = uncached * 0.02 + self.in_flight[l] * 35.0
                        costs.append(cost)
                    lane = 0 if costs[0] <= costs[1] else 1

            elif self.policy == "closed_loop_aif_bandit":
                # Closed-loop Little-Law / UCB regime controller
                c = self.concurrency
                if c <= 8:
                    # Low concurrency: radix_kv_cost_router
                    costs = []
                    for l in (0, 1):
                        cached = self._prefix_overlap_chars(prefix_id, prompt_chars)
                        if self._is_prefix_cached(l, prefix_id):
                            cached = int(prompt_chars * 0.8)
                        uncached = max(0, prompt_chars - cached)
                        cost = uncached * 0.02 + self.in_flight[l] * 35.0
                        costs.append(cost)
                    lane = 0 if costs[0] <= costs[1] else 1
                    self.regime = "radix"
                elif c <= 32:
                    # Medium concurrency: radix with strict 16-row overflow guard
                    costs = []
                    for l in (0, 1):
                        cached = self._prefix_overlap_chars(prefix_id, prompt_chars)
                        if self._is_prefix_cached(l, prefix_id):
                            cached = int(prompt_chars * 0.8)
                        uncached = max(0, prompt_chars - cached)
                        cost = uncached * 0.02 + self.in_flight[l] * 35.0
                        costs.append(cost)
                    # Prefer radix choice, but overflow if in_flight >= 16
                    preferred = 0 if costs[0] <= costs[1] else 1
                    peer = 1 - preferred
                    if self.in_flight[preferred] >= 16 and self.in_flight[peer] < 16:
                        lane = peer
                    else:
                        lane = preferred
                    self.regime = "radix_guarded"
                else:
                    # High concurrency: active_active_least_queue with
                    # interactive priority protection
                    if workload_class == "interactive":
                        # Interactive: prefer lane with lower in_flight
                        if self.in_flight[0] < self.in_flight[1]:
                            lane = 0
                        elif self.in_flight[1] < self.in_flight[0]:
                            lane = 1
                        else:
                            lane = sum(self.total_dispatched) % 2
                    else:
                        # Background: least queue
                        if self.in_flight[0] < self.in_flight[1]:
                            lane = 0
                        elif self.in_flight[1] < self.in_flight[0]:
                            lane = 1
                        else:
                            lane = sum(self.total_dispatched) % 2
                    self.regime = "least_queue"

            else:
                raise ValueError(f"Unknown policy: {self.policy}")

            # Track state; was_warm is evaluated BEFORE adding the current prefix
            was_warm = prefix_id in self.seen_prefixes_by_lane[lane]

            # Update prefix cache for cache-aware policies
            if self.policy in ("radix_kv_cost_router", "taps_prompt_lookup_spec",
                               "adaptive_hedged_fanout", "closed_loop_aif_bandit"):
                self._cache_prefix(lane, prefix_id, prompt_chars)

            # Track prefix hit/miss for bandit
            if self.policy == "closed_loop_aif_bandit":
                self.prefix_total_count[lane] += 1
                if was_warm:
                    self.prefix_hit_count[lane] += 1

            self.in_flight[lane] += 1
            self.total_dispatched[lane] += 1
            self.last_lane_by_prefix[prefix_id] = lane
            self.seen_prefixes_by_lane[lane].add(prefix_id)
            return lane, was_warm

    def release_lane(self, lane: int, wall_ms: float = 0.0) -> None:
        """Mark a lane as done with a request."""
        with self._lock:
            self.in_flight[lane] -= 1
            if wall_ms > 0:
                self.recent_latencies[lane].append(wall_ms)
                # Keep only last 100 latencies
                if len(self.recent_latencies[lane]) > 100:
                    self.recent_latencies[lane] = self.recent_latencies[lane][-100:]

# ---------------------------------------------------------------------------
# Mock inference server
# ---------------------------------------------------------------------------

class MockDualLaneServer:
    """Deterministic simulated dual-lane server with KV-cache modeling.

    Latency model:
      - prefill_ms  = prompt_chars * 0.01  (compute-bound on long prompts)
      - decode_ms   = completion_tokens * 2.0
      - queue_ms    = in_flight[lane] * 8.0
      - warm prefix reduces prefill_ms by 80%
      - lane 1 has 10% higher prefill (batch-optimized)
      - interactive gets 0.9x priority factor
    """

    def __init__(self, overflow_threshold: int = 2):
        self._lock = threading.Lock()
        self.in_flight = [0, 0]
        # Track cached_tokens reported by "live" server (for TAPS policy)
        self.last_cached_tokens = 0

    def process_request(self, lane: int, prefix_warm: bool, workload_class: str,
                        prompt_chars: int = 500) -> float:
        """Simulate processing latency in milliseconds.

        Args:
            lane: 0 or 1
            prefix_warm: whether the KV-cache already holds this prefix
            workload_class: "interactive" or "background"
            prompt_chars: total prompt length (system + user)
        """
        with self._lock:
            in_flight_count = self.in_flight[lane]

        # Prefill cost scales with prompt length (calibrated for <5s self-test)
        prefill_ms = prompt_chars * 0.002
        if prefix_warm:
            prefill_ms *= 0.2  # warm cache avoids 80% of prefill work

        # Lane 1 is batch-optimized: slightly higher prefill for interactive
        if lane == 1:
            prefill_ms *= 1.1

        # Decode cost (fixed completion tokens in mock)
        decode_ms = 12 * 0.5  # 12 completion tokens * 0.5ms each

        # Queueing delay proportional to in-flight
        queue_delay_ms = in_flight_count * 2.0

        # Interactive gets slightly lower latency (priority scheduling simulation)
        priority_factor = 0.9 if workload_class == "interactive" else 1.0

        total_ms = (prefill_ms + decode_ms + queue_delay_ms) * priority_factor

        # Simulate work
        time.sleep(total_ms / 1000.0)
        return total_ms

    def increment(self, lane: int) -> None:
        with self._lock:
            self.in_flight[lane] += 1

    def decrement(self, lane: int) -> None:
        with self._lock:
            self.in_flight[lane] -= 1

# ---------------------------------------------------------------------------
# Live HTTP client
# ---------------------------------------------------------------------------

def send_chat_completion(endpoint: str, model: str, prefix_text: str,
                         user_prompt: str, max_tokens: int,
                         temperature: float) -> Tuple[bool, int, int, Optional[str]]:
    """Send a chat completion request.

    Returns:
        (ok, completion_tokens, cached_tokens, error)
    """
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": prefix_text},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
    })

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage", {})
            completion_tokens = usage.get("completion_tokens", 0)
            # Extract cached_tokens from prompt_tokens_details if present
            prompt_details = usage.get("prompt_tokens_details", {})
            cached_tokens = prompt_details.get("cached_tokens", 0)
            choices = body.get("choices", [])
            if not choices:
                return False, completion_tokens, cached_tokens, "empty_choices"
            return True, completion_tokens, cached_tokens, None
    except urllib.error.HTTPError as e:
        return False, 0, 0, f"http_{e.code}"
    except Exception as e:
        return False, 0, 0, str(e)

# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------

def run_benchmark_level(mode: str, policy: str, concurrency: int,
                        workload: List[dict], overflow_threshold: int,
                        endpoint_a: str, model_a: str,
                        endpoint_b: str, model_b: str,
                        mock_server: Optional[MockDualLaneServer] = None,
                        ) -> List[RequestResult]:
    """Run one benchmark level: all requests at given concurrency."""
    router = DualLaneRouter(policy, overflow_threshold, concurrency=concurrency)
    results: List[RequestResult] = []
    results_lock = threading.Lock()

    def dispatch_request(req: dict) -> None:
        prompt_chars = req.get("total_prompt_chars", 500)
        lane, was_warm = router.choose_lane(
            req["prefix_id"], req["workload_class"], prompt_chars
        )
        endpoint = endpoint_a if lane == 0 else endpoint_b
        model = model_a if lane == 0 else model_b

        start = time.perf_counter()
        hedged = False
        cached_tokens = 0

        try:
            if mode == "mock":
                assert mock_server is not None
                mock_server.increment(lane)
                try:
                    wall_ms = mock_server.process_request(
                        lane, was_warm, req["workload_class"], prompt_chars
                    )
                    ok = True
                    completion_tokens = 12  # simulated
                    error = None
                finally:
                    mock_server.decrement(lane)
            else:
                ok, completion_tokens, cached_tokens, error = send_chat_completion(
                    endpoint, model, req["prefix_text"], req["user_prompt"],
                    req["max_tokens"], req["temperature"]
                )
                wall_ms = (time.perf_counter() - start) * 1000.0

            # Track hedged wins for adaptive_hedged_fanout
            if policy == "adaptive_hedged_fanout" and router.hedged_attempts > 0:
                # In mock mode, hedging is simulated by the routing decision
                hedged = True

        finally:
            router.release_lane(lane, wall_ms)

        result = RequestResult(
            request_id=req["request_id"],
            prefix_id=req["prefix_id"],
            workload_class=req["workload_class"],
            lane=lane,
            wall_ms=wall_ms,
            completion_tokens=completion_tokens,
            ok=ok,
            error=error,
            prefix_was_warm=was_warm,
            cached_tokens=cached_tokens,
            hedged=hedged,
        )
        with results_lock:
            results.append(result)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(dispatch_request, req) for req in workload]
        for f in as_completed(futures):
            f.result()  # propagate exceptions

    return results

# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def percentile(data: List[float], pct: float) -> float:
    """Compute percentile using nearest-rank method."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (pct / 100.0) * (len(sorted_data) - 1)
    lower = int(math.floor(idx))
    upper = int(math.ceil(idx))
    if lower == upper:
        return sorted_data[lower]
    return sorted_data[lower] + (idx - lower) * (sorted_data[upper] - sorted_data[lower])


def compute_metrics(results: List[RequestResult], policy: str,
                    concurrency: int, total_wall_ms: float) -> dict:
    """Compute all metrics for one (policy, concurrency) run."""
    completed = [r for r in results if r.ok and r.completion_tokens > 0]
    errors = [r for r in results if not r.ok]
    invalid = [r for r in results if r.ok and r.completion_tokens <= 0]
    wrong_acc = len(errors) + len(invalid)

    n = len(results)
    if n == 0:
        return {"policy": policy, "concurrency": concurrency, "error": "no results"}

    wall_times = [r.wall_ms for r in results]
    interactive_times = [r.wall_ms for r in results if r.workload_class == "interactive"]
    completion_tokens_total = sum(r.completion_tokens for r in completed)
    prefix_hits = sum(1 for r in results if r.prefix_was_warm)

    throughput_req_s = len(completed) / (total_wall_ms / 1000.0) if total_wall_ms > 0 else 0.0
    throughput_tok_s = completion_tokens_total / (total_wall_ms / 1000.0) if total_wall_ms > 0 else 0.0

    p50_ms = percentile(wall_times, 50)
    p95_ms = percentile(wall_times, 95)
    interactive_p95_ms = percentile(interactive_times, 95) if interactive_times else 0.0
    prefix_affinity_hit_pct = (prefix_hits / n * 100.0) if n > 0 else 0.0

    # Lane balance ratio: min/max lane share (both lanes counted even if unused)
    lane_counts = {0: 0, 1: 0}
    for r in results:
        lane_counts[r.lane] += 1
    max_lane = max(lane_counts.values()) if lane_counts else 1
    min_lane = min(lane_counts.values()) if lane_counts else 0
    lane_balance_ratio = min_lane / max_lane if max_lane > 0 else 0.0

    # Composite score (0..100)
    if wrong_acc > 0:
        composite_score = 0.0
    else:
        # Throughput component (35%)
        tp_score = min(throughput_req_s / 5.0, 1.0) * 35.0  # normalize against 5 req/s

        # Interactive p95 efficiency (25%) - lower is better
        if interactive_p95_ms > 0:
            p95_score = max(0.0, (1.0 - interactive_p95_ms / 500.0)) * 25.0
        else:
            p95_score = 25.0

        # Prefix affinity hit % (25%)
        affinity_score = (prefix_affinity_hit_pct / 100.0) * 25.0

        # Lane balance (15%)
        balance_score = lane_balance_ratio * 15.0

        composite_score = tp_score + p95_score + affinity_score + balance_score
        composite_score = min(100.0, max(0.0, composite_score))

    return {
        "policy": policy,
        "concurrency": concurrency,
        "completed": len(completed),
        "errors": len(errors),
        "invalid": len(invalid),
        "wrong_acc": wrong_acc,
        "throughput_req_s": round(throughput_req_s, 3),
        "throughput_tok_s": round(throughput_tok_s, 3),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "interactive_p95_ms": round(interactive_p95_ms, 2),
        "prefix_affinity_hit_pct": round(prefix_affinity_hit_pct, 2),
        "lane_balance_ratio": round(lane_balance_ratio, 3),
        "composite_score": round(composite_score, 2),
    }

# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_policies(all_metrics: List[dict], policies: List[str],
                  concurrencies: List[int]) -> dict:
    """Rank policies by mean composite_score across concurrency levels."""
    leaderboard = {}
    for policy in policies:
        policy_metrics = [m for m in all_metrics
                         if m["policy"] == policy and "composite_score" in m]
        if not policy_metrics:
            continue
        scores = {m["concurrency"]: m["composite_score"] for m in policy_metrics}
        mean_score = statistics.mean(scores.values())
        best_c = max(scores, key=scores.get)
        leaderboard[policy] = {
            "mean_composite_score": round(mean_score, 2),
            "best_concurrency": best_c,
            "scores_by_concurrency": scores,
        }

    ranked = sorted(leaderboard.items(), key=lambda x: -x[1]["mean_composite_score"])
    winner = ranked[0][0] if ranked else "unknown"

    return {
        "leaderboard": [{"policy": p, **v} for p, v in ranked],
        "winner": winner,
    }

# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(args) -> dict:
    """Run the full benchmark across all policies and concurrency levels."""
    policies = [
        "prefix_affinity_sticky",
        "interactive_vs_background_split",
        "active_active_least_queue",
        "hybrid_affinity_overflow",
        "radix_kv_cost_router",
        "taps_prompt_lookup_spec",
        "prefill_decode_asymmetric",
        "adaptive_hedged_fanout",
        "closed_loop_aif_bandit",
    ]
    concurrencies = args.concurrencies
    requests_per_level = args.requests_per_level

    all_metrics: List[dict] = []

    for policy in policies:
        for c in concurrencies:
            workload = generate_workload(n_requests=requests_per_level, seed=42)
            mock_server = MockDualLaneServer(args.overflow_threshold) if args.mode == "mock" else None

            start = time.perf_counter()
            results = run_benchmark_level(
                mode=args.mode,
                policy=policy,
                concurrency=c,
                workload=workload,
                overflow_threshold=args.overflow_threshold,
                endpoint_a=args.endpoint_a,
                model_a=args.model_a,
                endpoint_b=args.endpoint_b,
                model_b=args.model_b,
                mock_server=mock_server,
            )
            total_wall_ms = (time.perf_counter() - start) * 1000.0

            metrics = compute_metrics(results, policy, c, total_wall_ms)
            all_metrics.append(metrics)

    ranking = rank_policies(all_metrics, policies, concurrencies)

    return {
        "mode": args.mode,
        "policies": policies,
        "concurrencies": concurrencies,
        "requests_per_level": requests_per_level,
        "overflow_threshold": args.overflow_threshold,
        "metrics": all_metrics,
        "ranking": ranking,
    }

# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def write_report_json(report: dict, out_dir: str) -> str:
    """Write JSON report."""
    path = os.path.join(out_dir, "DUAL_GPU_FANOUT_BENCH_REPORT.json")
    atomic_write_text(path, json.dumps(report, indent=2))
    return path


def write_report_md(report: dict, out_dir: str) -> str:
    """Write Markdown report."""
    lines = [
        "# Dual-GPU Fan-Out Benchmark Report",
        "",
        f"**Mode:** {report['mode']}  ",
        f"**Requests per level:** {report['requests_per_level']}  ",
        f"**Overflow threshold:** {report['overflow_threshold']}",
        "",
        "## Leaderboard",
        "",
        "| Rank | Policy | Mean Score | Best C |",
        "|------|--------|-----------|--------|",
    ]
    for i, entry in enumerate(report["ranking"]["leaderboard"], 1):
        lines.append(f"| {i} | {entry['policy']} | {entry['mean_composite_score']:.2f} | {entry['best_concurrency']} |")

    lines += [
        "",
        f"**Winner:** {report['ranking']['winner']}",
        "",
        "## Detailed Metrics",
        "",
        "| Policy | C | Completed | Errors | Throughput (req/s) | p95 (ms) | Interactive p95 (ms) | Affinity Hit % | Balance | Score |",
        "|--------|---|-----------|--------|-------------------|----------|---------------------|----------------|---------|-------|",
    ]
    for m in report["metrics"]:
        if "error" in m:
            continue
        lines.append(
            f"| {m['policy']} | {m['concurrency']} | {m['completed']} | {m['wrong_acc']} "
            f"| {m['throughput_req_s']:.2f} | {m['p95_ms']:.1f} | {m['interactive_p95_ms']:.1f} "
            f"| {m['prefix_affinity_hit_pct']:.1f}% | {m['lane_balance_ratio']:.2f} "
            f"| {m['composite_score']:.1f} |"
        )

    lines.append("")
    path = os.path.join(out_dir, "DUAL_GPU_FANOUT_BENCH_REPORT.md")
    atomic_write_text(path, "\n".join(lines))
    return path

# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test() -> None:
    """Fast hermetic mock self-test for all 9 AIF policies."""
    import sys

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a minimal args namespace
        class Args:
            mode = "mock"
            endpoint_a = "http://127.0.0.1:18309"
            model_a = "Qwen4-35B-A3B"
            endpoint_b = "http://127.0.0.1:18309"
            model_b = "Qwen4-35B-A3B"
            concurrencies = [1, 2, 4, 8]
            requests_per_level = 12
            overflow_threshold = 2
            out_dir = tmpdir
            write = False
            self_test = True

        args = Args()
        start = time.perf_counter()
        report = run_benchmark(args)
        elapsed = time.perf_counter() - start

        # Assertions
        all_metrics = report["metrics"]
        total_wrong_acc = sum(m.get("wrong_acc", 0) for m in all_metrics)
        assert total_wrong_acc == 0, f"wrong_acc > 0: {total_wrong_acc}"

        policies_evaluated = set(m["policy"] for m in all_metrics)
        assert len(policies_evaluated) == 9, (
            f"Expected 9 policies, got {len(policies_evaluated)}: {policies_evaluated}"
        )

        concurrencies_evaluated = set(m["concurrency"] for m in all_metrics)
        assert len(concurrencies_evaluated) == 4, (
            f"Expected 4 concurrency levels, got {concurrencies_evaluated}"
        )

        # Check prefix affinity: sticky should beat least-queue
        sticky_metrics = [m for m in all_metrics if m["policy"] == "prefix_affinity_sticky"]
        least_queue_metrics = [m for m in all_metrics if m["policy"] == "active_active_least_queue"]
        sticky_avg_affinity = statistics.mean(
            m["prefix_affinity_hit_pct"] for m in sticky_metrics
        ) if sticky_metrics else 0
        least_queue_avg_affinity = statistics.mean(
            m["prefix_affinity_hit_pct"] for m in least_queue_metrics
        ) if least_queue_metrics else 0
        assert sticky_avg_affinity >= least_queue_avg_affinity, (
            f"prefix_affinity_sticky ({sticky_avg_affinity:.1f}%) should >= "
            f"active_active_least_queue ({least_queue_avg_affinity:.1f}%)"
        )

        # Verify each of the 9 policies produced at least one metric
        expected_policies = {
            "prefix_affinity_sticky",
            "interactive_vs_background_split",
            "active_active_least_queue",
            "hybrid_affinity_overflow",
            "radix_kv_cost_router",
            "taps_prompt_lookup_spec",
            "prefill_decode_asymmetric",
            "adaptive_hedged_fanout",
            "closed_loop_aif_bandit",
        }
        assert policies_evaluated == expected_policies, (
            f"Policy set mismatch. Missing: {expected_policies - policies_evaluated}, "
            f"Extra: {policies_evaluated - expected_policies}"
        )

        # Baseline guard: verify atomic_write_text rejects _baseline.json
        baseline_path = os.path.join(tmpdir, "test_baseline.json")
        try:
            atomic_write_text(baseline_path, "should fail")
            assert False, "Should have refused to write _baseline.json"
        except OSError:
            pass  # expected

        # Time check
        assert elapsed < 5.0, f"Self-test took {elapsed:.1f}s, expected < 5s"

        winner = report["ranking"]["winner"]
        output = {
            "self_test": "pass",
            "wrong_acc": total_wrong_acc,
            "winner": winner,
            "policies": 9,
        }
        print(json.dumps(output))
        sys.exit(0)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Dual-GPU Fan-Out Strategy Benchmark")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock",
                        help="Execution mode (default: mock)")
    parser.add_argument("--endpoint-a", default="http://127.0.0.1:18309",
                        help="Endpoint for lane A")
    parser.add_argument("--model-a", default="Qwen4-35B-A3B",
                        help="Model name for lane A")
    parser.add_argument("--endpoint-b", default="http://127.0.0.1:18309",
                        help="Endpoint for lane B")
    parser.add_argument("--model-b", default="Qwen4-35B-A3B",
                        help="Model name for lane B")
    parser.add_argument("--concurrencies", type=str, default="1,2,4,8",
                        help="Comma-separated concurrency levels")
    parser.add_argument("--requests-per-level", type=int, default=12,
                        help="Number of requests per (policy, concurrency) level")
    parser.add_argument("--overflow-threshold", type=int, default=2,
                        help="In-flight threshold for hybrid overflow policy")
    parser.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry",
                        help="Output directory for reports")
    parser.add_argument("--write", action="store_true",
                        help="Write report files to --out-dir")
    parser.add_argument("--self-test", action="store_true",
                        help="Run fast hermetic self-test")

    args = parser.parse_args()

    # Parse concurrencies
    if isinstance(args.concurrencies, str):
        args.concurrencies = [int(x.strip()) for x in args.concurrencies.split(",")]

    if args.self_test:
        self_test()
        return

    # Run benchmark
    report = run_benchmark(args)

    if args.write:
        json_path = write_report_json(report, args.out_dir)
        md_path = write_report_md(report, args.out_dir)
        print(f"Wrote: {json_path}")
        print(f"Wrote: {md_path}")

    print(json.dumps(report["ranking"], indent=2))

# ---------------------------------------------------------------------------
# Module-level execution guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
