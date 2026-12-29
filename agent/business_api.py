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


@dataclass(frozen=True)
class OrderSummary:
    order_id: str
    status: str
    product_name: str | None
    eta: str | None


@dataclass(frozen=True)
class ReturnEligibility:
    order_id: str
    found: bool
    eligible: bool
    reason: str | None = None          # not_found | not_delivered | window_expired | already_returned
    product_name: str | None = None
    status: str | None = None
    days: int | None = None
    condition: str | None = None
    delivered_on: str | None = None
    return_by: str | None = None
    return_id: str | None = None


@dataclass(frozen=True)
class WriteResult:
    """Outcome of a write. status: created | replayed | rejected | not_found."""
    status: str
    data: dict[str, Any]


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

    def list_orders(self, customer_email: str) -> list[OrderSummary]:
        body = self._get("customers/me/orders", headers={"X-Customer-Email": customer_email})
        return [OrderSummary(o["order_id"], o["status"], o.get("product_name"), o.get("eta"))
                for o in body.get("orders", [])]

    def check_return_eligibility(self, order_id: str, customer_email: str) -> ReturnEligibility:
        body = self._get(f"returns/eligibility/{quote(order_id, safe='')}",
                         headers={"X-Customer-Email": customer_email})
        fields = ReturnEligibility.__dataclass_fields__
        return ReturnEligibility(**{k: v for k, v in body.items() if k in fields})

    def _post(self, path: str, body: dict[str, Any], customer_email: str | None) -> WriteResult:
        headers = {"X-Customer-Email": customer_email} if customer_email else None
        try:
            response = self._client.post(path, json=body, headers=headers)
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise BusinessAPIError(f"POST {path} failed: {type(exc).__name__}: {exc}") from exc
        if response.status_code == 201:
            return WriteResult("created", data)
        if response.status_code == 200:
            return WriteResult("replayed", data)
        if response.status_code == 404:
            return WriteResult("not_found", data)
        if response.status_code == 409:
            return WriteResult("rejected", data)
        raise BusinessAPIError(f"POST {path} returned HTTP {response.status_code}: {data}")

    def create_return(self, order_id: str, customer_email: str, idempotency_key: str,
                      reason: str | None = None) -> WriteResult:
        return self._post("returns", {"order_id": order_id, "idempotency_key": idempotency_key, "reason": reason},
                          customer_email)

    def subscribe_restock(self, product_name: str, customer_email: str, idempotency_key: str) -> WriteResult:
        return self._post("restock-subscriptions", {"product_name": product_name, "idempotency_key": idempotency_key},
                          customer_email)

    def create_ticket(self, summary: str, transcript: list[dict[str, str]], reason: str, idempotency_key: str,
                      customer_email: str | None) -> WriteResult:
        return self._post("support-tickets", {"summary": summary, "transcript": transcript, "reason": reason,
                                              "idempotency_key": idempotency_key}, customer_email)

    def get_refund_policy(self, product_id: str | None = None) -> dict[str, Any]:
        return self._get("refunds/policy", **({"product_id": product_id} if product_id else {}))

    def close(self) -> None:
        self._client.close()
