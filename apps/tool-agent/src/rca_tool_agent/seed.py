"""Demo rows for ``tool-agent seed`` (fictional; the mock replies depend on them)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

CUSTOMERS: list[dict[str, Any]] = [
    {"customer_id": "C-100", "name": "Mara Ilves", "email": "mara@example.com", "country": "NL"},
    {"customer_id": "C-101", "name": "Tomas Reyes", "email": "tomas@example.com", "country": "ES"},
    {"customer_id": "C-102", "name": "Jun Park", "email": "jun.park@example.com", "country": "DE"},
]

ORDERS: list[dict[str, Any]] = [
    {
        "order_id": "A-1001",
        "customer_id": "C-100",
        "product": "Lumen Home S2",
        "total_eur": Decimal("1299.00"),
        "status": "shipped",
        "ordered_on": date(2026, 11, 2),
        "delivered_on": None,
    },
    {
        "order_id": "A-1002",
        "customer_id": "C-101",
        "product": "Lumen Mop Dock",
        "total_eur": Decimal("349.00"),
        "status": "delivered",
        "ordered_on": date(2026, 11, 14),
        "delivered_on": date(2026, 11, 20),
    },
    {
        "order_id": "A-1003",
        "customer_id": "C-102",
        "product": "Lumen Home S2 Pro",
        "total_eur": Decimal("1749.00"),
        "status": "processing",
        "ordered_on": date(2026, 11, 27),
        "delivered_on": None,
    },
]
