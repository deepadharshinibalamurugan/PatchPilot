from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def average(numbers: Sequence[float]) -> float:
    """Return the arithmetic mean of ``numbers``.

    An empty sequence has an average of 0.0 (it must not raise).
    """
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)


def nth_largest(values: Sequence[float], n: int) -> float:
    """Return the n-th largest value, 1-indexed.

    ``n=1`` is the maximum and ``n=len(values)`` is the minimum.
    """
    ordered = sorted(values, reverse=True)
    return ordered[n - 1]


@dataclass(frozen=True)
class OrderItem:
    name: str
    unit_price: float
    quantity: int


def calculate_order_total(
    items: Sequence[OrderItem],
    discount_percent: float = 0.0,
    tax_rate: float = 0.0,
) -> float:
    """Return the order total rounded to 2 decimals.

    Pricing rules:
      1. subtotal = sum(unit_price * quantity)
      2. discount = subtotal * discount_percent / 100   (0 <= discount_percent <= 100)
      3. tax is charged on the *discounted* amount; ``tax_rate`` is a fraction (0.08 = 8%)
      total = (subtotal - discount) + tax
    """
    if not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent must be between 0 and 100")

    subtotal = sum(item.unit_price * item.quantity for item in items)
    discount = subtotal * discount_percent / 100
    tax = (subtotal - discount) * tax_rate
    return round(subtotal - discount + tax, 2)
