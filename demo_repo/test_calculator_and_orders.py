
import pytest

from calculator_and_orders import (
    OrderItem,
    average,
    calculate_order_total,
    nth_largest,
)


# --- average -----------------------------------------------------------------
def test_average_of_numbers():
    assert average([2, 4, 6]) == 4


def test_average_of_empty_list_is_zero():
    assert average([]) == 0.0


# --- nth_largest -------------------------------------------------------------
def test_nth_largest_first_is_maximum():
    assert nth_largest([5, 1, 9, 7], 1) == 9


def test_nth_largest_last_is_minimum():
    assert nth_largest([5, 1, 9, 7], 4) == 1


# --- calculate_order_total ---------------------------------------------------
ITEMS = [OrderItem("pen", 10.0, 2), OrderItem("notebook", 5.0, 1)]  # subtotal 25.00


def test_order_total_without_discount_or_tax():
    assert calculate_order_total(ITEMS) == 25.00


def test_order_total_empty_order_is_zero():
    assert calculate_order_total([], discount_percent=10, tax_rate=0.08) == 0.0


def test_order_total_applies_tax_after_discount():
    # 25.00 - 10% = 22.50; tax 8% of 22.50 = 1.80 -> 24.30
    assert calculate_order_total(ITEMS, discount_percent=10, tax_rate=0.08) == 24.30


def test_invalid_discount_is_rejected():
    with pytest.raises(ValueError):
        calculate_order_total(ITEMS, discount_percent=150)
