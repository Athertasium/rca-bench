# RCA-Bench

A root-cause-analysis agent over OpenTelemetry traces, plus a small, reproducible benchmark of seeded AI-agent failures.

- **Collector** — OTLP/HTTP receiver for spans + logs (incl. GenAI semantic conventions) from any language or framework.
- **RCA agent** — walks a failed trace, pulls source / git blame / recent commits, tests hypotheses, and drafts a GitHub issue. Every claim cites span IDs.
- **Benchmark** — 30–40 seeded faults across 3 in-repo target apps; reports top-1 / top-3 accuracy, cost and time per investigation vs. baselines.

> Status: early scaffolding. Setup and results will be documented here as phases land.

## Quick start

_Coming soon._ Copy `.env.example` to `.env` to configure providers.
