"""
Typed HTTP client for the business API (orders, products, policies).

The agent reaches business data only through this client, never by importing the Flask
service modules, so the business API can be swapped for a real e-commerce platform.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx


class BusinessAPIError(RuntimeError):
    """The business API is unreachable or returned an unexpected response."""


@dataclass(frozen=True)
class OrderStatus:
    order_id: str
    found: bool
    status: str | None = None
    eta: str | None = None
    product_id: str | None = None


@dataclass(frozen=True)
class StockInfo:
    query: str
    found: bool
    product_name: str | None = None
    stock: int | None = None
    restock_date: str | None = None


@dataclass(frozen=True)
class ReturnPolicy:
    days: int
    condition: str | None
    form_url: str | None


class BusinessAPI:
    def __init__(self, base_url: str, timeout: float = 5.0, transport: httpx.BaseTransport | None = None):
        self._client = httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=timeout, transport=transport)

    def _get(self, path: str, headers: dict[str, str] | None = None, **params: Any) -> dict[str, Any]:
        try:
            response = self._client.get(path, params=params or None, headers=headers)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise BusinessAPIError(f"GET {path} failed: {type(exc).__name__}: {exc}") from exc

    def get_order(self, order_id: str, customer_email: str) -> OrderStatus:
        """Only the customer's own orders are found; others look exactly like missing orders."""
        body = self._get(f"orders/{quote(order_id, safe='')}", headers={"X-Customer-Email": customer_email})
        status = body.get("status") or {}
        if not isinstance(status, dict) or status.get("status") in (None, "Not found"):
            return OrderStatus(order_id=order_id, found=False)
        return OrderStatus(order_id=order_id, found=True, status=status["status"], eta=status.get("eta"),
                           product_id=status.get("product_id"))

    def get_stock(self, product_query: str) -> StockInfo:
        body = self._get(f"products/{quote(product_query, safe='')}/stock")
        info = body.get("stock") or {}
        stock = info.get("stock") if isinstance(info, dict) else None
        if not isinstance(stock, int):
            return StockInfo(query=product_query, found=False)
        restock = info.get("restock_date")
        return StockInfo(query=product_query, found=True, product_name=info.get("product_name") or product_query,
                         stock=stock, restock_date=restock if restock not in (None, "N/A") else None)

    def get_return_policy(self) -> ReturnPolicy:
        body = self._get("returns/policy")
        return ReturnPolicy(days=int(body.get("days", 30)), condition=body.get("condition"),
                            form_url=body.get("form_url"))

    def close(self) -> None:
        self._client.close()
