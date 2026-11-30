"""Run the collector:  uv run rca-collector   (env: REDIS_URL, COLLECTOR_HOST/PORT, ...)."""

from __future__ import annotations

import logging

import uvicorn

from rca_collector.api import create_app
from rca_collector.queue import RedisStreamQueue
from rca_collector.settings import CollectorSettings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = CollectorSettings.from_env()
    queue = RedisStreamQueue(
        settings.redis_url, stream=settings.stream, max_backlog=settings.max_backlog
    )
    uvicorn.run(
        create_app(settings, queue),
        host=settings.host,
        port=settings.port,
        limit_concurrency=settings.limit_concurrency,
    )


if __name__ == "__main__":
    main()
