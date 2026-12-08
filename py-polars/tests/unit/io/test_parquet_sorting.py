from __future__ import annotations

import io
from datetime import date, datetime
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("input_lf", "expected_sorting_columns"),
    [
        pytest.param(
            pl.LazyFrame({"a": [1, 2, 3]}).set_sorted("a"),
            [(0, False, True)],
            id="ascending_defaults",
        ),
        pytest.param(
            pl.LazyFrame({"a": [3, 2, None]}).set_sorted(
                "a", descending=True, nulls_last=True
            ),
            [(0, True, False)],
            id="descending_nulls_last",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]}).set_sorted(
                ["a", "b"], descending=[False, True], nulls_last=[False, True]
            ),
            [(0, False, True), (1, True, False)],
            id="lexicographic_mixed_directions",
        ),
        pytest.param(
            pl.LazyFrame({"a": [2, 1, 2, 1], "b": [1, 2, 2, 1]}).sort(
                ["a", "b"], descending=[False, True], nulls_last=[True, False]
            ),
            [(0, False, False), (1, True, True)],
            id="sort_supplies_ordering",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .filter(pl.col("b") == 1)
            .slice(0, 2),
            [(0, False, True), (1, True, True)],
            id="filter_and_slice_preserve_ordering",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .select("b", "a"),
            [(1, False, True), (0, True, True)],
            id="projection_remaps_column_indices",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .select("a"),
            [(0, False, True)],
            id="projection_keeps_valid_prefix",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .select("b"),
            [],
            id="projection_drops_leading_key",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .with_columns(pl.col("b").alias("a")),
            [],
            id="overwritten_leading_key_invalidates_ordering",
        ),
        pytest.param(
            pl.LazyFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]})
            .set_sorted(["a", "b"], descending=[False, True])
            .with_columns(pl.col("a").alias("b")),
            [(0, False, True)],
            id="overwritten_secondary_key_keeps_prefix",
        ),
        pytest.param(
            pl.LazyFrame({"nested": [{"x": 1, "y": 2}] * 3, "a": [1, 2, 3]}).set_sorted(
                "a"
            ),
            [(2, False, True)],
            id="indices_count_nested_leaves",
        ),
        pytest.param(
            pl.LazyFrame({"a": ["a", "b", "c"]}).set_sorted("a"),
            [(0, False, True)],
            id="string_sort_key",
        ),
        pytest.param(
            pl.LazyFrame({"a": [False, True, None]}).set_sorted("a", nulls_last=True),
            [(0, False, False)],
            id="boolean_sort_key",
        ),
        pytest.param(
            pl.LazyFrame({"a": [None, -1.0, 2.0]}).set_sorted("a"),
            [(0, False, True)],
            id="float_sort_key",
        ),
        pytest.param(
            pl.LazyFrame({"a": [date(2026, 1, 1), date(2026, 1, 2)]}).set_sorted("a"),
            [(0, False, True)],
            id="date_sort_key",
        ),
        pytest.param(
            pl.LazyFrame(
                {"a": [datetime(2026, 1, 1), datetime(2026, 1, 2)]}
            ).set_sorted("a"),
            [(0, False, True)],
            id="datetime_sort_key",
        ),
        pytest.param(
            pl.LazyFrame({"a": [2, 1, 3]}),
            [],
            id="unknown_ordering_omits_metadata",
        ),
        pytest.param(
            pl.LazyFrame({"a": [{"x": 1}, {"x": 2}]}).set_sorted("a"),
            [],
            id="nested_sort_key_omits_metadata",
        ),
        pytest.param(
            pl.LazyFrame(
                {"a": pl.Series(["z", "a"], dtype=pl.Enum(["z", "a"]))}
            ).set_sorted("a"),
            [],
            id="enum_order_is_not_parquet_string_order",
        ),
    ],
)
def test_sink_parquet_sorting_columns(
    input_lf: pl.LazyFrame,
    expected_sorting_columns: list[tuple[int, bool, bool]],
) -> None:
    output = io.BytesIO()
    input_lf.sink_parquet(output, row_group_size=2)

    metadata = pq.ParquetFile(output).metadata
    assert metadata.num_row_groups > 0
    for i in range(metadata.num_row_groups):
        assert metadata.row_group(i).sorting_columns == tuple(
            pq.SortingColumn(index, descending=descending, nulls_first=nulls_first)
            for index, descending, nulls_first in expected_sorting_columns
        )

    expected_df = input_lf.collect()
    output.seek(0)
    actual_df = pl.read_parquet(output)
    assert_frame_equal(actual_df, expected_df)


@pytest.mark.parametrize(
    "maintain_order",
    [
        pytest.param(True, id="maintains_order"),
        pytest.param(False, id="does_not_guarantee_order"),
    ],
)
def test_sink_parquet_sorting_columns_maintain_order(maintain_order: bool) -> None:
    output = io.BytesIO()
    pl.LazyFrame({"a": [1, 2, 3]}).set_sorted("a").sink_parquet(
        output, maintain_order=maintain_order
    )
    assert pq.ParquetFile(output).metadata.row_group(0).sorting_columns == (
        (pq.SortingColumn(0, nulls_first=True),) if maintain_order else ()
    )


@pytest.mark.parametrize(
    "input_df",
    [
        pytest.param(
            pl.DataFrame({"a": [1, 2, 3]}).set_sorted("a"), id="sorted_dataframe"
        )
    ],
)
def test_write_parquet_sorting_columns(input_df: pl.DataFrame) -> None:
    output = io.BytesIO()
    input_df.write_parquet(output)
    assert pq.ParquetFile(output).metadata.row_group(0).sorting_columns == (
        pq.SortingColumn(0, nulls_first=True),
    )
    output.seek(0)
    actual_df = pl.read_parquet(output)
    assert_frame_equal(actual_df, input_df)


@pytest.mark.parametrize(
    "input_df",
    [pytest.param(pl.DataFrame({"a": [3, 1, 2]}), id="unchecked_assertion")],
)
def test_sink_parquet_trusts_sorted_hint(input_df: pl.DataFrame) -> None:
    output = io.BytesIO()
    input_df.lazy().set_sorted("a").sink_parquet(output)
    assert pq.ParquetFile(output).metadata.row_group(0).sorting_columns == (
        pq.SortingColumn(0, nulls_first=True),
    )
    actual_df = pl.from_arrow(pq.ParquetFile(output).read())
    assert_frame_equal(actual_df, input_df)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("partition_key", "include_key", "expected_sorting_columns"),
    [
        pytest.param(
            "country", False, [(0, False, True), (1, True, True)], id="unrelated_key"
        ),
        pytest.param("a", False, [(1, True, True)], id="omitted_leading_key"),
        pytest.param("a", True, [(2, True, True)], id="included_leading_key"),
        pytest.param(
            ["country", "a"], False, [(0, True, True)], id="multiple_partition_keys"
        ),
        pytest.param(
            pl.col("a").alias("partition"),
            False,
            [(2, True, True)],
            id="aliased_partition_key",
        ),
        pytest.param(
            (pl.col("a") % 2).alias("a"),
            False,
            [],
            id="transformed_partition_key_overwrites_sort_key",
        ),
    ],
)
def test_sink_parquet_partitioned_sorting_columns(
    tmp_path: Path,
    partition_key: str | list[str] | pl.Expr,
    include_key: bool,
    expected_sorting_columns: list[tuple[int, bool, bool]],
) -> None:
    input_df = pl.DataFrame(
        {
            "country": ["US", "UK", "US", "UK", "US", "UK", "US", "UK"],
            "a": [1, 1, 1, 1, 2, 2, 2, 2],
            "b": [4, 3, 2, 1, 4, 3, 2, 1],
        }
    )
    input_df.lazy().set_sorted(["a", "b"], descending=[False, True]).sink_parquet(
        pl.PartitionBy(
            tmp_path, key=partition_key, include_key=include_key, max_rows_per_file=3
        ),
        mkdir=True,
        row_group_size=2,
    )

    paths = list(tmp_path.rglob("*.parquet"))
    assert len(paths) == 4
    assert (
        sum(pq.ParquetFile(path).metadata.num_rows for path in paths) == input_df.height
    )
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for i in range(parquet_file.metadata.num_row_groups):
            assert parquet_file.metadata.row_group(i).sorting_columns == tuple(
                pq.SortingColumn(index, descending=descending, nulls_first=nulls_first)
                for index, descending, nulls_first in expected_sorting_columns
            )
        if expected_sorting_columns:
            actual_df = pl.from_arrow(parquet_file.read())
            expected_df = actual_df.sort(
                [actual_df.columns[index] for index, _, _ in expected_sorting_columns],
                descending=[
                    descending for _, descending, _ in expected_sorting_columns
                ],
            )
            assert_frame_equal(actual_df, expected_df)


@pytest.mark.parametrize(
    "input_df",
    [
        pytest.param(
            pl.DataFrame({"a": [1, 1, 2, 2], "b": [2, 1, 2, 1]}),
            id="secondary_key_is_not_independently_sorted",
        )
    ],
)
def test_read_parquet_written_sorting_columns(input_df: pl.DataFrame) -> None:
    output = io.BytesIO()
    input_df.lazy().set_sorted(["a", "b"], descending=[False, True]).sink_parquet(
        output
    )
    expected_df = pl.DataFrame({"a": [1, 2], "b": [1, 1]})
    output.seek(0)
    actual_df = pl.read_parquet(output).filter(pl.col("b") == 1)
    assert_frame_equal(actual_df, expected_df)
