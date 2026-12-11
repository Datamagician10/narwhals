from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
from narwhals.dependencies import is_narwhals_lazyframe
from narwhals.testing import assert_frame_equal

if TYPE_CHECKING:
    from tests.utils import Constructor, ConstructorEager


def test_any_all(constructor: Constructor) -> None:
    df = nw.from_native(
        constructor(
            {
                "a": [True, False, True],
                "b": [True, True, True],
                "c": [False, False, False],
            }
        )
    )
    result = df.select(nw.col("a", "b", "c").all())
    expected = {"a": [False], "b": [True], "c": [False]}
    if is_narwhals_lazyframe(result):
        result = result.collect()
    assert_frame_equal(
        result, nw.from_dict(expected, backend=result.implementation), check_dtypes=False
    )
    result = df.select(nw.col("a", "b", "c").any())
    expected = {"a": [True], "b": [True], "c": [False]}
    if is_narwhals_lazyframe(result):
        result = result.collect()
    assert_frame_equal(
        result, nw.from_dict(expected, backend=result.implementation), check_dtypes=False
    )


def test_any_all_series(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(
        constructor_eager(
            {
                "a": [True, False, True],
                "b": [True, True, True],
                "c": [False, False, False],
            }
        ),
        eager_only=True,
    )
    result = nw.from_dict(
        {"a": [df["a"].all()], "b": [df["b"].all()], "c": [df["c"].all()]},
        backend=df.implementation,
    )
    expected = {"a": [False], "b": [True], "c": [False]}
    if is_narwhals_lazyframe(result):
        result = result.collect()
    assert_frame_equal(
        result, nw.from_dict(expected, backend=result.implementation), check_dtypes=False
    )
    result = nw.from_dict(
        {"a": [df["a"].any()], "b": [df["b"].any()], "c": [df["c"].any()]},
        backend=df.implementation,
    )
    expected = {"a": [True], "b": [True], "c": [False]}
    if is_narwhals_lazyframe(result):
        result = result.collect()
    assert_frame_equal(
        result, nw.from_dict(expected, backend=result.implementation), check_dtypes=False
    )
