from __future__ import annotations

import math
from typing import Any, assert_type

import numpy as np
import pytest
from numpy.typing import NDArray

import quadtree
from quadtree import QuadTree


def _box_mask(
    points: NDArray[np.float64],
    center: tuple[float, float] | NDArray[np.float64],
    half_dim: float,
) -> NDArray[np.bool_]:
    """Exact oracle for C AABB_contains: (center - hd < p) & (p <= center + hd)."""
    c = np.asarray(center, dtype=np.float64)
    lower = points > (c - half_dim)
    upper = points <= (c + half_dim)
    return np.asarray((lower & upper).all(axis=1), dtype=np.bool_)


def _point_set(arr: NDArray[np.float64]) -> set[tuple[float, float]]:
    return {(float(p[0]), float(p[1])) for p in arr}


class TestPackageAndConstruction:
    def test_package_exports(self) -> None:
        assert quadtree.__all__ == ["QuadTree"]
        assert isinstance(quadtree.__version__, str)
        assert quadtree.QuadTree is QuadTree

    @pytest.mark.parametrize(
        "center",
        [
            (0.5, 0.5),
            [0.5, 0.5],
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([1, 2], dtype=np.int64),
        ],
    )
    def test_init_accepts_array_like_center(self, center: Any) -> None:
        qt = QuadTree(center, 0.5)
        assert len(qt) == 0
        text = repr(qt)
        assert text.startswith("QuadTree(")
        assert "size=0" in text

    @pytest.mark.parametrize(
        "bad_center",
        [
            (0.5,),
            (0.5, 0.5, 0.5),
            [[0.5, 0.5]],
            (math.nan, 0.5),
            (0.5, math.inf),
            (-math.inf, 0.5),
        ],
    )
    def test_init_invalid_center_raises_and_deallocates_safely(self, bad_center: Any) -> None:
        with pytest.raises(ValueError):
            QuadTree(bad_center, 0.5)

    @pytest.mark.parametrize("bad_halfdim", [0.0, -0.5, math.nan, math.inf, -math.inf])
    def test_init_invalid_halfdim_raises(self, bad_halfdim: float) -> None:
        with pytest.raises(ValueError):
            QuadTree((0.5, 0.5), bad_halfdim)


class TestInsert:
    def test_insert_various_point_types(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        qt.insert(np.array([0.1, 0.2], dtype=np.float64), 1)
        qt.insert(np.array([0.2, 0.99, 0.3], dtype=np.float64)[::2], 2)  # strided float64
        qt.insert(np.array([0.3, 0.4], dtype=">f8"), 3)  # big-endian float64
        qt.insert(np.array([0.4, 0.5], dtype=np.float32), 4)
        qt.insert(np.array([1, 1], dtype=np.int64), 5)  # upper inclusive edge
        qt.insert((0.6, 0.7), 6)
        qt.insert([0.7, 0.8], np.int64(7))
        qt.insert((1, 1), np.uint64(8))

        assert len(qt) == 8
        pts, ids = qt.query((0.5, 0.5), 0.5, return_ids=True)
        assert pts.shape == (8, 2)
        assert set(ids) == {1, 2, 3, 4, 5, 6, 7, 8}

    def test_insert_out_of_bounds_raises_and_preserves_len(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        qt.insert((0.5, 0.5))
        assert len(qt) == 1

        # Outside domain and on exclusive lower boundary (0.0)
        for bad_pt in [(1.5, 0.5), (-0.1, 0.5), (0.0, 0.5), (0.5, 0.0)]:
            with pytest.raises(ValueError):
                qt.insert(bad_pt)
            assert len(qt) == 1

    @pytest.mark.parametrize(
        "bad_pt",
        [
            [0.5],
            [0.5, 0.5, 0.5],
            [[0.5, 0.5]],
            (math.nan, 0.5),
            (0.5, math.inf),
        ],
    )
    def test_insert_malformed_or_nonfinite_raises(self, bad_pt: Any) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        with pytest.raises(ValueError):
            qt.insert(bad_pt)
        assert len(qt) == 0

    def test_insert_invalid_ids(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        with pytest.raises(OverflowError):
            qt.insert((0.5, 0.5), -1)
        with pytest.raises(TypeError):
            qt.insert((0.5, 0.5), 1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            qt.insert((0.5, 0.5), "1")  # type: ignore[arg-type]
        assert len(qt) == 0

    def test_insert_points_empty_and_large_realloc(self) -> None:
        rng = np.random.default_rng(123)
        qt = QuadTree((0.5, 0.5), 0.5001)

        qt.insert_points(np.empty((0, 2), dtype=np.float64))
        assert len(qt) == 0

        # > 64 points triggers multiple C realloc capacity doublings
        pts = rng.uniform(0.0, 1.0, size=(500, 2))
        qt.insert_points(pts)
        assert len(qt) == 500
        assert "size=500" in repr(qt)

    def test_insert_points_clustered_subdivision(self) -> None:
        rng = np.random.default_rng(456)
        qt = QuadTree((0.5, 0.5), 0.5)
        # 50 distinct points tightly clustered in a tiny box to force deep subdivision
        pts = 0.25 + rng.uniform(0.0, 1e-4, size=(50, 2))
        qt.insert_points(pts)
        assert len(qt) == 50
        res = qt.query((0.25, 0.25), 1e-3)
        assert res.shape == (50, 2)
        assert _point_set(res) == _point_set(pts)

    def test_insert_points_noncontiguous_and_converted(self) -> None:
        rng = np.random.default_rng(789)
        pts = rng.uniform(0.01, 0.99, size=(40, 2))

        qt_f = QuadTree((0.5, 0.5), 0.5)
        qt_f.insert_points(np.asfortranarray(pts))
        assert len(qt_f) == 40

        qt_s = QuadTree((0.5, 0.5), 0.5)
        qt_s.insert_points(pts[::2])
        assert len(qt_s) == 20

        qt_l = QuadTree((0.5, 0.5), 0.5)
        qt_l.insert_points(pts[:10].tolist())
        assert len(qt_l) == 10

    def test_insert_points_validation_errors(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        with pytest.raises(ValueError):
            qt.insert_points(np.zeros((10,)))
        with pytest.raises(ValueError):
            qt.insert_points(np.zeros((10, 3)))

        # Non-finite point anywhere in batch must fail before inserting earlier points
        bad_batch = np.array([[0.2, 0.2], [0.3, math.nan], [0.4, 0.4]])
        with pytest.raises(ValueError):
            qt.insert_points(bad_batch)
        assert len(qt) == 0

        # Out-of-bounds mid-batch raises ValueError (earlier points stay inserted)
        oob_batch = np.array([[0.2, 0.2], [2.0, 2.0], [0.4, 0.4]])
        with pytest.raises(ValueError):
            qt.insert_points(oob_batch)
        assert len(qt) == 1

    @pytest.mark.parametrize(
        "id_factory",
        [
            lambda n: list(range(100, 100 + n)),
            lambda n: tuple(range(200, 200 + n)),
            lambda n: range(300, 300 + n),
            lambda n: np.arange(400, 400 + n, dtype=np.uint64),
            lambda n: np.arange(500, 500 + n, dtype=np.int64),
            lambda n: np.arange(600, 600 + 2 * n, 2, dtype=np.int32),
        ],
    )
    def test_insert_points_with_ids_containers(self, id_factory: Any) -> None:
        rng = np.random.default_rng(101)
        pts = rng.uniform(0.01, 0.99, size=(80, 2))
        ids = id_factory(len(pts))

        qt = QuadTree((0.5, 0.5), 0.5)
        qt.insert_points_with_ids(pts, ids)
        assert len(qt) == 80

        qres, qids = qt.query((0.5, 0.5), 0.5, return_ids=True)
        expected = {int(i): (float(p[0]), float(p[1])) for i, p in zip(ids, pts, strict=True)}
        actual = {i: (float(p[0]), float(p[1])) for i, p in zip(qids, qres, strict=True)}
        assert actual == expected

    def test_insert_points_with_ids_errors_do_not_mutate_tree(self) -> None:
        pts = np.array([[0.2, 0.2], [0.3, 0.3], [0.4, 0.4]])
        qt = QuadTree((0.5, 0.5), 0.5)

        qt.insert_points_with_ids(np.empty((0, 2)), [])
        assert len(qt) == 0

        with pytest.raises(ValueError):
            qt.insert_points_with_ids(pts, [1, 2])
        with pytest.raises(ValueError):
            qt.insert_points_with_ids(pts, np.zeros((3, 1), dtype=np.int64))
        with pytest.raises(OverflowError):
            qt.insert_points_with_ids(pts, [1, -2, 3])
        with pytest.raises(OverflowError):
            qt.insert_points_with_ids(pts, np.array([1, -2, 3], dtype=np.int64))
        with pytest.raises(TypeError):
            qt.insert_points_with_ids(pts, [1, 2.5, 3])  # type: ignore[list-item]
        float_ids: NDArray[np.float64] = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        with pytest.raises(TypeError):
            qt.insert_points_with_ids(pts, float_ids)  # type: ignore[arg-type]
        assert len(qt) == 0


class TestQuery:
    @pytest.mark.parametrize("distance", [0.01, 0.05, 0.1, 0.25, 0.6])
    def test_query_matches_oracle(self, distance: float) -> None:
        rng = np.random.default_rng(2024)
        pos = rng.uniform(0.0, 1.0, size=(300, 2))

        qt = QuadTree((0.5, 0.5), 0.5001)
        for i in range(50):
            qt.insert(pos[i])
        qt.insert_points(pos[50:])

        center = (0.45, 0.55)
        qres = qt.query(center, distance)
        assert qres.dtype == np.float64
        assert qres.ndim == 2
        assert qres.shape[1] == 2

        expected = pos[_box_mask(pos, center, distance)]
        proc = _point_set(qres)
        assert len(proc) == qres.shape[0]
        assert proc == _point_set(expected)

    def test_query_with_ids_verifies_mapping(self) -> None:
        rng = np.random.default_rng(2025)
        pos = rng.uniform(0.0, 1.0, size=(200, 2))
        id_vals = [1000 + 7 * i for i in range(len(pos))]

        qt = QuadTree((0.5, 0.5), 0.5001)
        for i in range(50):
            qt.insert(pos[i], id_vals[i])
        qt.insert_points_with_ids(pos[50:], id_vals[50:])

        center = np.array([0.5, 0.5])
        distance = 0.15
        qres, qids = qt.query(center, distance, return_ids=True)

        assert isinstance(qids, list)
        assert len(qids) == qres.shape[0]

        mask = _box_mask(pos, center, distance)
        expected_map = {
            id_vals[i]: (float(pos[i, 0]), float(pos[i, 1]))
            for i in np.flatnonzero(mask)
        }
        actual_map = {
            qids[i]: (float(qres[i, 0]), float(qres[i, 1]))
            for i in range(len(qids))
        }
        assert actual_map == expected_map

    def test_query_empty_zero_distance_and_no_matches(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        empty = qt.query((0.5, 0.5), 0.2)
        assert empty.shape == (0, 2)
        assert empty.dtype == np.float64

        empty2, empty_ids = qt.query((0.5, 0.5), 0.2, return_ids=True)
        assert empty2.shape == (0, 2)
        assert empty_ids == []

        qt.insert((0.2, 0.2), 42)
        zero_res = qt.query((0.2, 0.2), 0.0)
        assert zero_res.shape == (0, 2)

        zero_res2, zero_ids = qt.query((0.2, 0.2), 0.0, return_ids=True)
        assert zero_res2.shape == (0, 2)
        assert zero_ids == []

        miss = qt.query((0.8, 0.8), 0.1)
        assert miss.shape == (0, 2)

    def test_query_half_open_boundary_semantics(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        # Use exact dyadic values (0.25 / 0.75) so IEEE 754 arithmetic has no rounding error.
        # All 4 points stay inside root node (<= 4 points, no subdivision).
        qt.insert((0.25, 0.5), 1)  # on lower x edge: 0.5 - 0.25 = 0.25 (excluded)
        qt.insert((0.75, 0.5), 2)  # on upper x edge: 0.5 + 0.25 = 0.75 (included)
        qt.insert((0.5, 0.25), 3)  # on lower y edge: 0.5 - 0.25 = 0.25 (excluded)
        qt.insert((0.5, 0.75), 4)  # on upper y edge: 0.5 + 0.25 = 0.75 (included)

        _, ids = qt.query((0.5, 0.5), 0.25, return_ids=True)
        assert set(ids) == {2, 4}

    @pytest.mark.parametrize("bad_distance", [-0.1, math.nan, math.inf, -math.inf])
    def test_query_invalid_distance_raises(self, bad_distance: float) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        with pytest.raises(ValueError):
            qt.query((0.5, 0.5), bad_distance)

    def test_query_invalid_point_raises(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        with pytest.raises(ValueError):
            qt.query((0.5,), 0.1)
        with pytest.raises(ValueError):
            qt.query((math.nan, 0.5), 0.1)


class TestQuerySelf:
    @pytest.mark.parametrize("cutoff", [0.01, 0.05, 0.1, 0.5, 1.0])
    def test_query_self_preserves_order_and_excludes_self(self, cutoff: float) -> None:
        rng = np.random.default_rng(3030)
        pos = rng.uniform(0.0, 1.0, size=(120, 2))

        qt = QuadTree((0.5, 0.5), 0.5001)
        qt.insert_points(pos)

        qres = qt.query_self(cutoff)
        assert len(qres) == len(pos)

        for idx, neighbors in enumerate(qres):
            assert neighbors.dtype == np.float64
            assert neighbors.ndim == 2
            assert neighbors.shape[1] == 2

            mask = _box_mask(pos, pos[idx], cutoff)
            mask[idx] = False
            expected = _point_set(pos[mask])
            actual = _point_set(neighbors)
            assert len(actual) == neighbors.shape[0]
            assert actual == expected

    def test_query_self_empty_and_single_point(self) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        assert qt.query_self(0.1) == []

        qt.insert((0.5, 0.5))
        res = qt.query_self(0.1)
        assert len(res) == 1
        assert res[0].shape == (0, 2)
        assert res[0].dtype == np.float64

    @pytest.mark.parametrize("bad_distance", [0.0, -0.1, math.nan, math.inf, -math.inf])
    def test_query_self_nonpositive_or_nonfinite_raises(self, bad_distance: float) -> None:
        qt = QuadTree((0.5, 0.5), 0.5)
        qt.insert((0.5, 0.5))
        with pytest.raises(ValueError):
            qt.query_self(bad_distance)


def test_static_typing_overloads() -> None:
    """Verified both at runtime by pytest and statically by mypy."""
    qt = QuadTree((0.5, 0.5), 0.5)
    qt.insert_points(np.array([[0.25, 0.25], [0.75, 0.75]], dtype=np.float64))

    res_default = qt.query((0.5, 0.5), 0.5)
    assert_type(res_default, NDArray[np.float64])

    res_false = qt.query((0.5, 0.5), 0.5, return_ids=False)
    assert_type(res_false, NDArray[np.float64])

    res_true = qt.query((0.5, 0.5), 0.5, return_ids=True)
    assert_type(res_true, tuple[NDArray[np.float64], list[int]])

    res_self = qt.query_self(0.5)
    assert_type(res_self, list[NDArray[np.float64]])
