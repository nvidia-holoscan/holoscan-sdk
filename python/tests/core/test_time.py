# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact duration conversion boundaries without runtime or test-operator fixtures."""

from datetime import timedelta

import pytest

import holoscan as hs


# REQ: PY-API-038
@pytest.mark.parametrize(("unit", "scale"), [("us", 1_000), ("ms", 1_000_000)])
@pytest.mark.parametrize("value", [0, -1, 1, -(1 << 63), (1 << 63) - 1])
def test_scaled_duration_checks_signed_nanosecond_bounds(unit, scale, value):
    # Key setup: Include both signed extremes and ordinary exact unit conversions.
    convert = getattr(hs.time, unit)
    product = value * scale

    # Key assertion: Only mathematically representable nanoseconds are accepted.
    if -(1 << 63) <= product < (1 << 63):
        assert convert(value).nanoseconds == product
    else:
        with pytest.raises(hs.errors.InvalidArgumentError) as caught:
            convert(value)
        assert caught.value.token == "PARAM_VALIDATION_FAILED"
        assert "category=out_of_range" in str(caught.value)


@pytest.mark.parametrize(("unit", "scale"), [("us", 1_000), ("ms", 1_000_000)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_scaled_duration_accepts_last_value_and_rejects_next(unit, scale, sign):
    # Key setup: Pick adjacent unit values straddling each int64 nanosecond boundary.
    boundary = ((1 << 63) - (sign > 0)) // scale
    value = sign * boundary
    convert = getattr(hs.time, unit)

    # Key assertion: The endpoint is exact and the next unit fails before multiplication.
    assert convert(value).nanoseconds == value * scale
    with pytest.raises(hs.errors.InvalidArgumentError, match="category=out_of_range"):
        convert(value + sign)


@pytest.mark.parametrize(
    "microseconds", [0, -1, 1, -((1 << 63) // 1_000), ((1 << 63) - 1) // 1_000]
)
def test_timedelta_conversion_preserves_exact_signed_boundaries(microseconds):
    # Key setup: Negative timedeltas normalize to a day plus a positive subday remainder.
    value = timedelta(microseconds=microseconds)

    # Key assertion: Even an overflowing day product can cancel into the valid final range.
    assert hs.LatestWithin(max_age=value).max_age.nanoseconds == microseconds * 1_000


@pytest.mark.parametrize("microseconds", [-((1 << 63) // 1_000) - 1, ((1 << 63) - 1) // 1_000 + 1])
def test_timedelta_overflow_preserves_range_token_and_field(microseconds):
    # Key setup: One microsecond beyond either representable nanosecond boundary.
    value = timedelta(microseconds=microseconds)

    # Key assertion: Default and caller-specific diagnostics retain their original field.
    with pytest.raises(hs.errors.InvalidArgumentError) as caught:
        hs.LatestWithin(max_age=value)
    assert caught.value.token == "PARAM_VALIDATION_FAILED"
    assert "category=out_of_range" in str(caught.value)
    assert "field_name=max_age" in str(caught.value)
    with pytest.raises(hs.errors.InvalidArgumentError) as caught:
        hs.execution.RegionConstraint.latency_budget(value)
    assert caught.value.token == "GRAPH_REGION_LATENCY_INVALID"
    assert "field_name=budget" in str(caught.value)


@pytest.mark.parametrize("sign", [-1, 1])
def test_timedelta_subclass_fields_retain_exact_cancellation(sign):
    # Key setup: The existing attribute-based contract also accepts timedelta subclasses.
    class CancellingDuration(timedelta):
        @property
        def days(self):
            return sign * 200_000

        @property
        def seconds(self):
            return -sign * 17_280_000_000

        @property
        def microseconds(self):
            return 1

    # Key assertion: Do not reject individually overflowing terms whose exact sum fits.
    assert hs.LatestWithin(max_age=CancellingDuration()).max_age.nanoseconds == 1_000
