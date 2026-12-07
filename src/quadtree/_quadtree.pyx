# cython: language_level=3
# cython: embedsignature=True
# cython: embedsignature.format=python
# cython: boundscheck=False
# cython: wraparound=False

from cpython.buffer cimport (
    PyBUF_FORMAT,
    PyBUF_STRIDES,
    PyBuffer_Release,
    PyObject_CheckBuffer,
    PyObject_GetBuffer,
    Py_buffer,
)
from cpython.exc cimport PyErr_Clear
from cpython.float cimport PyFloat_AS_DOUBLE, PyFloat_CheckExact
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE
from cpython.long cimport PyLong_AsDouble, PyLong_AsUnsignedLong, PyLong_CheckExact
from cpython.number cimport PyNumber_Index
from cpython.tuple cimport PyTuple_CheckExact, PyTuple_GET_SIZE
from libc.limits cimport ULONG_MAX
from libc.math cimport isfinite
from libc.stdlib cimport free
from libc.string cimport memcpy

import numpy as np

cdef extern from "cQuadTree.h":
    ctypedef struct AABB:
        double center[2]
        double half_dim

    ctypedef struct cQuadTree:
        size_t count

    cQuadTree* cQuadTree_new(const AABB boundary)
    void cQuadTree_free(cQuadTree* qt)
    int cQuadTree_insert(cQuadTree* qt, const double* p, unsigned long id_val)
    double* cQuadTree_query(
        const cQuadTree* qt,
        const AABB* range,
        size_t* res_size,
        unsigned long** ids,
    )
    double** cQuadTree_query_self(
        const cQuadTree* qt,
        const double half_dim,
        size_t* N,
        size_t** M,
    )


cdef inline unsigned long _as_ulong(object val) except? <unsigned long>-1:
    if PyLong_CheckExact(val):
        return PyLong_AsUnsignedLong(val)
    return PyLong_AsUnsignedLong(PyNumber_Index(val))


cdef inline bint _try_extract_scalar(object item, double* out) except -1:
    if PyFloat_CheckExact(item):
        out[0] = PyFloat_AS_DOUBLE(item)
        return True
    if PyLong_CheckExact(item):
        out[0] = PyLong_AsDouble(item)
        return True
    return False


cdef int _extract_point(object point, double[2] out) except -1:
    cdef Py_buffer view
    cdef const char* buf
    cdef const double[::1] mv
    cdef double x = 0.0, y = 0.0
    cdef bint extracted = False

    if PyObject_CheckBuffer(point):
        if PyObject_GetBuffer(point, &view, PyBUF_FORMAT | PyBUF_STRIDES) == 0:
            try:
                if (
                    view.ndim == 1
                    and view.shape[0] == 2
                    and view.format != NULL
                    and (
                        (view.format[0] == b'd' and view.format[1] == 0)
                        or (
                            (view.format[0] == b'@' or view.format[0] == b'=')
                            and view.format[1] == b'd'
                            and view.format[2] == 0
                        )
                    )
                ):
                    buf = <const char*>view.buf
                    x = (<const double*>buf)[0]
                    y = (<const double*>(buf + view.strides[0]))[0]
                    extracted = True
            finally:
                PyBuffer_Release(&view)
        else:
            PyErr_Clear()
    elif PyTuple_CheckExact(point):
        if PyTuple_GET_SIZE(point) == 2:
            if _try_extract_scalar((<tuple>point)[0], &x) and _try_extract_scalar(
                (<tuple>point)[1], &y
            ):
                extracted = True
    elif PyList_CheckExact(point):
        if PyList_GET_SIZE(point) == 2:
            if _try_extract_scalar((<list>point)[0], &x) and _try_extract_scalar(
                (<list>point)[1], &y
            ):
                extracted = True

    if not extracted:
        arr = np.asarray(point, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != 2:
            raise ValueError(f"Expected point of shape (2,), got shape {arr.shape}.")
        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        mv = arr_c
        x = mv[0]
        y = mv[1]

    if not (isfinite(x) and isfinite(y)):
        raise ValueError(f"Point coordinates must be finite, got ({x}, {y}).")

    out[0] = x
    out[1] = y
    return 0


cdef object _as_points_array(object points):
    arr = np.ascontiguousarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected points array of shape (N, 2), got shape {arr.shape}.")
    return arr


cdef int _check_points_finite(const double[:, ::1] p_arr) except -1:
    cdef Py_ssize_t i, n = p_arr.shape[0]
    for i in range(n):
        if not (isfinite(p_arr[i, 0]) and isfinite(p_arr[i, 1])):
            raise ValueError(
                f"Point coordinates must be finite, got ({p_arr[i, 0]}, {p_arr[i, 1]}) at index {i}."
            )
    return 0


cdef class QuadTree:
    """Efficient implementation of a 2D quadtree.
    
    This implements a quadtree - a data structure that allows fast neighborhood search in two dimensions.
    It successively creates nodes by halving the domain. A search consists of gathering all points stored
    in the tree that are within a square of given size centered on the given point.

    """

    cdef cQuadTree* qt
    cdef double _center_x
    cdef double _center_y
    cdef double _half_dim

    def __cinit__(self, domain_center, double domain_halfdim):
        """Initialize a QuadTree covering a square 2D domain.

        The domain covers ``(cx - h, cx + h] x (cy - h, cy + h]``, where
        ``(cx, cy)`` is ``domain_center`` and ``h`` is ``domain_halfdim``.

        Args:
            domain_center: 1D array-like of length 2 giving the ``(x, y)``
                center of the domain.
            domain_halfdim: Positive finite float giving half the domain width
                in both x and y directions.

        Raises:
            ValueError: If ``domain_center`` does not have shape ``(2,)``,
                contains non-finite values, or ``domain_halfdim <= 0``.
            MemoryError: If the underlying C structure cannot be allocated.
        """
        cdef double center[2]
        cdef AABB boundary

        self.qt = NULL
        _extract_point(domain_center, center)
        if not isfinite(domain_halfdim) or domain_halfdim <= 0.0:
            raise ValueError(
                f"domain_halfdim must be a positive finite number, got {domain_halfdim}."
            )

        self._center_x = center[0]
        self._center_y = center[1]
        self._half_dim = domain_halfdim

        boundary.center[0] = center[0]
        boundary.center[1] = center[1]
        boundary.half_dim = domain_halfdim

        self.qt = cQuadTree_new(boundary)
        if self.qt == NULL:
            raise MemoryError("Failed to allocate cQuadTree.")

    def __dealloc__(self):
        if self.qt != NULL:
            cQuadTree_free(self.qt)
            self.qt = NULL

    def __len__(self):
        """Return the number of points currently stored in the quadtree."""
        return self.qt.count

    def __repr__(self):
        return (
            f"QuadTree(domain_center=({self._center_x!r}, {self._center_y!r}), "
            f"domain_halfdim={self._half_dim!r}, size={self.qt.count})"
        )

    def insert(self, point, id_val=0):
        """Insert a single 2D point into the quadtree.

        Args:
            point: 1D array-like of length 2 giving the ``(x, y)`` coordinates.
            id_val: Optional non-negative integer ID (C ``unsigned long``)
                associated with the point.

        Raises:
            ValueError: If ``point`` is malformed, non-finite, or outside the
                quadtree domain.
            TypeError: If ``id_val`` is not an integer.
            OverflowError: If ``id_val`` is negative or exceeds C
                ``unsigned long`` range.
        """
        cdef double pt[2]
        cdef unsigned long c_id = _as_ulong(id_val)
        _extract_point(point, pt)

        if cQuadTree_insert(self.qt, pt, c_id) == 0:
            raise ValueError(f"Point could not be inserted at ({pt[0]:f}, {pt[1]:f}).")

    def insert_points(self, points):
        """Insert multiple 2D points into the quadtree.

        Args:
            points: 2D array-like of shape ``(N, 2)`` containing ``(x, y)``
                coordinates.

        Raises:
            ValueError: If ``points`` does not have shape ``(N, 2)``, contains
                non-finite values, or any point falls outside the domain. Note
                that if an out-of-bounds point fails mid-batch, all earlier
                points in the batch remain inserted in the tree.
        """
        cdef const double[:, ::1] p_arr
        cdef Py_ssize_t i, n

        arr = _as_points_array(points)
        n = arr.shape[0]
        if n == 0:
            return

        p_arr = arr
        _check_points_finite(p_arr)

        for i in range(n):
            if cQuadTree_insert(self.qt, &p_arr[i, 0], 0) == 0:
                raise ValueError(
                    f"Point could not be inserted at ({p_arr[i, 0]:f}, {p_arr[i, 1]:f})."
                )

    def insert_points_with_ids(self, points, id_vals):
        """Insert multiple 2D points together with their integer IDs.

        Args:
            points: 2D array-like of shape ``(N, 2)`` containing ``(x, y)``
                coordinates.
            id_vals: 1D sequence or integer NumPy array of length ``N``
                containing non-negative integer IDs (C ``unsigned long``).

        Raises:
            ValueError: If ``points`` does not have shape ``(N, 2)``,
                ``id_vals`` does not have length ``N``, any point is
                non-finite, or any point falls outside the domain. Note that if
                an out-of-bounds point fails mid-batch, earlier points remain
                inserted.
            TypeError: If ``id_vals`` contains non-integer values.
            OverflowError: If any ID is negative or exceeds C ``unsigned long``
                range.
        """
        cdef const double[:, ::1] p_arr
        cdef const unsigned long[::1] id_mv
        cdef unsigned long[::1] id_buf
        cdef Py_ssize_t i, n

        arr = _as_points_array(points)
        n = arr.shape[0]

        if isinstance(id_vals, np.ndarray):
            if id_vals.ndim != 1:
                raise ValueError(f"Expected 1D id_vals array, got shape {id_vals.shape}.")
            if id_vals.shape[0] != n:
                raise ValueError(
                    f"Length mismatch: got {n} points and {id_vals.shape[0]} id_vals."
                )
            if not np.issubdtype(id_vals.dtype, np.integer):
                raise TypeError(f"id_vals must have an integer dtype, got {id_vals.dtype}.")
            if n == 0:
                return
            if np.issubdtype(id_vals.dtype, np.signedinteger):
                if bool(np.any(id_vals < 0)):
                    raise OverflowError("id_vals must be non-negative integers.")
                if id_vals.itemsize >= sizeof(unsigned long) and bool(
                    np.any(id_vals > ULONG_MAX)
                ):
                    raise OverflowError("id_vals contains values exceeding unsigned long range.")
            elif id_vals.itemsize > sizeof(unsigned long) and bool(np.any(id_vals > ULONG_MAX)):
                raise OverflowError("id_vals contains values exceeding unsigned long range.")

            p_arr = arr
            _check_points_finite(p_arr)
            id_arr = np.ascontiguousarray(id_vals, dtype=np.dtype("L"))
            id_mv = id_arr
        else:
            if len(id_vals) != n:
                raise ValueError(
                    f"Length mismatch: got {n} points and {len(id_vals)} id_vals."
                )
            if n == 0:
                return
            p_arr = arr
            _check_points_finite(p_arr)
            id_arr = np.empty(n, dtype=np.dtype("L"))
            id_buf = id_arr
            for i in range(n):
                id_buf[i] = _as_ulong(id_vals[i])
            id_mv = id_buf

        for i in range(n):
            if cQuadTree_insert(self.qt, &p_arr[i, 0], id_mv[i]) == 0:
                raise ValueError(
                    f"Point could not be inserted at ({p_arr[i, 0]:f}, {p_arr[i, 1]:f})."
                )

    def query(self, point, double distance, bint return_ids=False):
        """Find all stored points within a square neighborhood of ``point``.

        Returns all points ``(x, y)`` satisfying
        ``point[0] - distance < x <= point[0] + distance`` and
        ``point[1] - distance < y <= point[1] + distance``.

        Args:
            point: 1D array-like of length 2 giving the query center.
            distance: Non-negative finite float giving half the query box size.
            return_ids: If ``True``, also return a list of the corresponding
                integer IDs.

        Returns:
            An ``(M, 2)`` ``float64`` NumPy array of matching points, or
            ``(points, ids)`` where ``ids`` is a ``list[int]`` if
            ``return_ids=True``.

        Raises:
            ValueError: If ``point`` is malformed/non-finite or ``distance < 0``
                or non-finite.
        """
        cdef double pt[2]
        cdef AABB search_domain
        cdef double* results = NULL
        cdef unsigned long* ids = NULL
        cdef unsigned long** out_ids = NULL
        cdef size_t i, size = 0
        cdef double[:, ::1] res_mv

        _extract_point(point, pt)
        if not isfinite(distance) or distance < 0.0:
            raise ValueError(
                f"distance must be a non-negative finite number, got {distance}."
            )

        if distance == 0.0 or self.qt.count == 0:
            empty = np.empty((0, 2), dtype=np.float64)
            if return_ids:
                return empty, []
            return empty

        search_domain.center[0] = pt[0]
        search_domain.center[1] = pt[1]
        search_domain.half_dim = distance

        if return_ids:
            out_ids = &ids

        results = cQuadTree_query(self.qt, &search_domain, &size, out_ids)
        try:
            res_arr = np.empty((size, 2), dtype=np.float64)
            if size > 0:
                res_mv = res_arr
                memcpy(&res_mv[0, 0], results, 2 * size * sizeof(double))

            if return_ids:
                id_list = [ids[i] for i in range(size)]
                return res_arr, id_list
            return res_arr
        finally:
            free(results)
            if return_ids:
                free(ids)

    def query_self(self, double distance):
        """Find neighbors within ``distance`` for every point in the tree.

        For each point stored in the tree (in insertion order), returns all
        other points satisfying the half-open square neighborhood
        ``(p - distance, p + distance]``. Each point is excluded from its own
        neighbor array.

        Args:
            distance: Positive finite float giving half the query box size.

        Returns:
            A list of ``(M_i, 2)`` ``float64`` NumPy arrays in insertion order,
            one per stored point.

        Raises:
            ValueError: If ``distance <= 0`` or non-finite.
        """
        cdef size_t i, n_points = 0, count_i
        cdef size_t* neighbor_counts = NULL
        cdef double** results = NULL
        cdef double[:, ::1] res_mv
        cdef list retlist

        if not isfinite(distance) or distance <= 0.0:
            raise ValueError(
                f"distance must be a positive finite number, got {distance}."
            )

        if self.qt.count == 0:
            return []

        results = cQuadTree_query_self(self.qt, distance, &n_points, &neighbor_counts)
        retlist = []
        try:
            for i in range(n_points):
                count_i = neighbor_counts[i]
                res_arr = np.empty((count_i, 2), dtype=np.float64)
                if count_i > 0:
                    res_mv = res_arr
                    memcpy(&res_mv[0, 0], results[i], 2 * count_i * sizeof(double))
                free(results[i])
                results[i] = NULL
                retlist.append(res_arr)
            return retlist
        finally:
            if results != NULL:
                for i in range(n_points):
                    if results[i] != NULL:
                        free(results[i])
                free(results)
            free(neighbor_counts)
