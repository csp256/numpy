import numpy as np
import pytest

from numpy._core import multiarray as mu
from numpy._core._multiarray_umath import _get_sfloat_dtype
from numpy.dtypes import StringDType
from numpy.testing import assert_array_equal, assert_equal


SF = _get_sfloat_dtype()


def _split_initial(initial):
    if initial is np._NoValue:
        return np._NoValue, np._NoValue
    if isinstance(initial, tuple):
        return initial
    return initial, initial


def _assert_minmax_matches_separate_reductions(
    arr, *, axis=None, keepdims=False, where=True, initial=np._NoValue,
    check_out=False, label="",
):
    min_initial, max_initial = _split_initial(initial)
    kwargs = {"axis": axis, "keepdims": keepdims}
    if where is not True:
        kwargs["where"] = where

    min_kwargs = dict(kwargs)
    max_kwargs = dict(kwargs)
    if min_initial is not np._NoValue:
        min_kwargs["initial"] = min_initial
    if max_initial is not np._NoValue:
        max_kwargs["initial"] = max_initial

    expected_min = np.min(arr, **min_kwargs)
    expected_max = np.max(arr, **max_kwargs)

    if initial is not np._NoValue:
        kwargs["initial"] = initial
    res_min, res_max = np.minmax(arr, **kwargs)
    assert_array_equal(res_min, expected_min, err_msg=f"min mismatch: {label}")
    assert_array_equal(res_max, expected_max, err_msg=f"max mismatch: {label}")

    if not check_out:
        return

    out_min = np.empty(np.shape(expected_min), dtype=arr.dtype)
    out_max = np.empty(np.shape(expected_max), dtype=arr.dtype)
    out_res_min, out_res_max = np.minmax(arr, out=(out_min, out_max), **kwargs)

    assert out_res_min is out_min, label
    assert out_res_max is out_max, label
    assert_array_equal(out_min, expected_min, err_msg=f"min out mismatch: {label}")
    assert_array_equal(out_max, expected_max, err_msg=f"max out mismatch: {label}")


def _iter_reduction_axes(ndim, *, allow_tuple):
    axes = []
    seen = set()

    def add(axis):
        if axis is None:
            key = None
        elif isinstance(axis, tuple):
            key = tuple(sorted(ax % ndim for ax in axis))
            if len(set(key)) != len(key):
                return
        else:
            key = (axis % ndim,)
        if key in seen:
            return
        seen.add(key)
        axes.append(axis)

    add(None)
    if ndim == 0:
        return axes

    add(0)
    add(-1)
    if ndim >= 2:
        add(1)
    if allow_tuple and ndim >= 2:
        add((0, ndim - 1))
    if allow_tuple and ndim >= 3:
        add((1, ndim - 1))
    return axes


def _iter_nonreorderable_axes(ndim):
    axes = []
    seen = set()

    def add(axis):
        if axis is None:
            key = None
        else:
            key = axis % ndim
        if key in seen:
            return
        seen.add(key)
        axes.append(axis)

    if ndim <= 1:
        add(None)
    if ndim == 0:
        return axes

    add(0)
    add(-1)
    if ndim >= 2:
        add(1)
    return axes


def _iter_views(arr):
    yield "base", arr
    if arr.ndim == 0:
        return
    if arr.shape[-1] > 1:
        yield "reverse-last", arr[..., ::-1]
    if arr.shape[0] > 1:
        yield "reverse-first", arr[::-1, ...]
    if arr.ndim >= 2:
        yield "transpose", arr.transpose(tuple(reversed(range(arr.ndim))))
    if arr.shape[-1] > 2:
        yield "step2-last", arr[..., ::2]
    if arr.shape[0] > 2:
        yield "step2-first", arr[::2, ...]


def _make_random_numeric_array(rng, shape, dtype):
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return rng.integers(0, 2, size=shape, dtype=np.uint8).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        return rng.integers(0, 251, size=shape, dtype=dtype)
    if np.issubdtype(dtype, np.signedinteger):
        return rng.integers(-125, 126, size=shape, dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        arr = rng.standard_normal(np.prod(shape)).reshape(shape).astype(dtype)
        if arr.size >= 5:
            arr = arr.copy()
            flat = arr.reshape(-1)
            flat[1] = dtype.type(np.nan)
            flat[-2] = dtype.type(-0.0)
        return arr
    raise TypeError(f"unsupported numeric dtype {dtype}")


def _make_random_temporal_array(rng, shape, dtype):
    values = rng.integers(-250, 251, size=shape, dtype=np.int64)
    return values.astype(dtype)


def _make_random_stringdtype_array(rng, shape):
    values = rng.integers(0, 100_000, size=np.prod(shape), dtype=np.int64)
    strings = np.array([f"s{value:05d}" for value in values], dtype=StringDType())
    return strings.reshape(shape)


def _initial_values_for_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return True, (True, False)
    if np.issubdtype(dtype, np.unsignedinteger):
        high = dtype.type(250)
        low = dtype.type(0)
        return high, (high, low)
    if np.issubdtype(dtype, np.signedinteger):
        high = dtype.type(125)
        low = dtype.type(-125)
        return high, (high, low)
    if np.issubdtype(dtype, np.floating):
        one = dtype.type(1.5)
        return one, (dtype.type(np.inf), dtype.type(-np.inf))
    raise TypeError(f"unsupported dtype for initial generation {dtype}")


def _assert_sfloat_values_equal(actual, expected):
    assert_array_equal(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
    )


def test_private_minmax_uses_fused_hook_for_numeric():
    arr = np.array([3, 1, 4, 2])

    res = mu._minmax(arr)

    assert res is not NotImplemented
    assert_equal(res, (1, 4))


def test_private_minmax_returns_notimplemented_for_fallback_dtype():
    arr = np.array(["c", "a", "b"], dtype=StringDType())

    assert mu._minmax(arr) is NotImplemented
    assert_equal(np.minmax(arr), ("a", "c"))


def test_minmax_axis_keepdims_and_method():
    arr = np.array([[3, 1, 4], [2, 5, 0]])

    mn, mx = np.minmax(arr, axis=0, keepdims=True)
    assert_array_equal(mn, [[2, 1, 0]])
    assert_array_equal(mx, [[3, 5, 4]])

    mn_m, mx_m = arr.minmax(axis=1)
    assert_array_equal(mn_m, [1, 0])
    assert_array_equal(mx_m, [4, 5])


@pytest.mark.parametrize(
    ("dtype", "seed"),
    [
        pytest.param(np.bool_, 4101, id="bool"),
        pytest.param(np.int8, 4102, id="int8"),
        pytest.param(np.uint8, 4103, id="uint8"),
        pytest.param(np.int32, 4104, id="int32"),
        pytest.param(np.uint64, 4105, id="uint64"),
        pytest.param(np.float16, 4106, id="float16"),
        pytest.param(np.float32, 4107, id="float32"),
        pytest.param(np.float64, 4108, id="float64"),
        pytest.param(np.longdouble, 4109, id="longdouble"),
    ],
)
def test_minmax_randomized_numeric_parity(dtype, seed):
    rng = np.random.default_rng(seed)

    for shape in [(9,), (4, 5), (3, 4, 5), (2, 3, 4, 5)]:
        base = _make_random_numeric_array(rng, shape, dtype)
        for view_name, view in _iter_views(base):
            for axis in _iter_reduction_axes(view.ndim, allow_tuple=True):
                for keepdims in (False, True):
                    label = (
                        f"dtype={np.dtype(dtype).name}, shape={view.shape}, "
                        f"view={view_name}, axis={axis}, keepdims={keepdims}"
                    )
                    _assert_minmax_matches_separate_reductions(
                        view,
                        axis=axis,
                        keepdims=keepdims,
                        check_out=True,
                        label=label,
                    )


@pytest.mark.parametrize(
    ("dtype", "seed"),
    [
        pytest.param(np.int64, 5101, id="int64"),
        pytest.param(np.float64, 5102, id="float64"),
    ],
)
def test_minmax_randomized_initial_where_parity(dtype, seed):
    rng = np.random.default_rng(seed)
    scalar_initial, tuple_initial = _initial_values_for_dtype(dtype)

    for shape in [(11,), (4, 5), (3, 4, 5)]:
        base = _make_random_numeric_array(rng, shape, dtype)
        for view_name, view in _iter_views(base):
            mask = rng.random(view.shape) > 0.35
            for axis in _iter_reduction_axes(view.ndim, allow_tuple=True):
                for keepdims in (False, True):
                    for initial in (scalar_initial, tuple_initial):
                        label = (
                            f"dtype={np.dtype(dtype).name}, shape={view.shape}, "
                            f"view={view_name}, axis={axis}, keepdims={keepdims}, "
                            f"initial={initial!r}"
                        )
                        _assert_minmax_matches_separate_reductions(
                            view,
                            axis=axis,
                            keepdims=keepdims,
                            where=mask,
                            initial=initial,
                            check_out=True,
                            label=label,
                        )


@pytest.mark.parametrize(
    ("dtype", "seed"),
    [
        pytest.param(np.dtype("datetime64[D]"), 6101, id="datetime64[D]"),
        pytest.param(np.dtype("timedelta64[m]"), 6102, id="timedelta64[m]"),
    ],
)
def test_minmax_randomized_temporal_parity(dtype, seed):
    rng = np.random.default_rng(seed)

    for shape in [(7,), (4, 5), (3, 4, 5)]:
        base = _make_random_temporal_array(rng, shape, dtype)
        for view_name, view in _iter_views(base):
            for axis in _iter_reduction_axes(view.ndim, allow_tuple=True):
                for keepdims in (False, True):
                    label = (
                        f"dtype={dtype}, shape={view.shape}, "
                        f"view={view_name}, axis={axis}, keepdims={keepdims}"
                    )
                    _assert_minmax_matches_separate_reductions(
                        view,
                        axis=axis,
                        keepdims=keepdims,
                        check_out=True,
                        label=label,
                    )


def test_minmax_randomized_stringdtype_parity():
    rng = np.random.default_rng(7101)

    for shape in [(11,), (4, 5), (3, 4, 5)]:
        base = _make_random_stringdtype_array(rng, shape)
        for view_name, view in _iter_views(base):
            for axis in _iter_nonreorderable_axes(view.ndim):
                for keepdims in (False, True):
                    label = (
                        f"shape={view.shape}, view={view_name}, "
                        f"axis={axis}, keepdims={keepdims}"
                    )
                    _assert_minmax_matches_separate_reductions(
                        view,
                        axis=axis,
                        keepdims=keepdims,
                        check_out=True,
                        label=label,
                    )


@pytest.mark.parametrize(
    ("arr", "axis", "keepdims"),
    [
        pytest.param(np.array(7), None, False, id="scalar"),
        pytest.param(np.array([3]), 0, False, id="1d-singleton"),
        pytest.param(np.arange(9)[::-2], 0, False, id="1d-strided"),
        pytest.param(np.arange(12).reshape(3, 4), 0, False, id="2d-axis0"),
        pytest.param(np.arange(12).reshape(3, 4), 1, True, id="2d-axis1-keepdims"),
        pytest.param(
            np.arange(24).reshape(2, 3, 4),
            -1,
            False,
            id="3d-negative-axis",
        ),
        pytest.param(
            np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1),
            (1, 2),
            False,
            id="3d-tuple-axis-transposed",
        ),
        pytest.param(
            np.arange(24).reshape(2, 3, 4)[:, :, ::-1],
            (0, 2),
            True,
            id="3d-tuple-axis-strided-keepdims",
        ),
        pytest.param(
            np.arange(16).reshape(2, 2, 4)[:, :1, :],
            1,
            False,
            id="singleton-reduction-axis",
        ),
    ],
)
def test_minmax_matches_separate_reductions_for_numeric_shapes(
    arr, axis, keepdims,
):
    _assert_minmax_matches_separate_reductions(
        arr, axis=axis, keepdims=keepdims, check_out=True,
    )


@pytest.mark.parametrize(
    ("arr", "axis", "keepdims"),
    [
        pytest.param(
            np.array(["c", "a", "b"], dtype=StringDType()),
            None,
            False,
            id="string-1d",
        ),
        pytest.param(
            np.array([["c", "a", "b"], ["d", "f", "e"]], dtype=StringDType()),
            0,
            False,
            id="string-2d-axis0",
        ),
        pytest.param(
            np.array(
                [[["h", "g"], ["f", "e"]], [["d", "c"], ["b", "a"]]],
                dtype=StringDType(),
            )[:, :, ::-1],
            2,
            True,
            id="string-3d-axis2-strided-keepdims",
        ),
    ],
)
def test_minmax_matches_separate_reductions_for_stringdtype_shapes(
    arr, axis, keepdims,
):
    assert mu._minmax(arr) is NotImplemented
    _assert_minmax_matches_separate_reductions(
        arr, axis=axis, keepdims=keepdims, check_out=True,
    )


def test_minmax_fallback_nonreorderable_dtype_rejects_tuple_axes():
    arr = np.array(
        [[["h", "g"], ["f", "e"]], [["d", "c"], ["b", "a"]]],
        dtype=StringDType(),
    )[:, :, ::-1]

    with pytest.raises(ValueError, match="not reorderable"):
        np.minmax(arr, axis=(0, 2))


def test_minmax_fallback_nonreorderable_dtype_rejects_axis_none_for_multid():
    arr = np.array([["c", "a", "b"], ["d", "f", "e"]], dtype=StringDType())

    with pytest.raises(ValueError, match="not reorderable"):
        np.minmax(arr)


def test_minmax_initial_scalar_and_tuple():
    arr = np.array([2, 5, 3])

    assert_equal(np.minmax(arr, initial=4), (2, 5))
    assert_equal(np.minmax(arr, initial=(4, 10)), (2, 10))
    assert_equal(np.minmax([], initial=(7, -7)), (7, -7))


@pytest.mark.parametrize(
    ("arr", "axis", "initial", "keepdims"),
    [
        pytest.param(
            np.empty((0,), dtype=np.int64),
            None,
            (7, -7),
            False,
            id="empty-1d",
        ),
        pytest.param(
            np.empty((0, 3), dtype=np.int64),
            0,
            (9, -9),
            False,
            id="empty-axis0",
        ),
        pytest.param(
            np.empty((2, 0, 4), dtype=np.float64),
            1,
            (np.inf, -np.inf),
            True,
            id="empty-axis1-keepdims",
        ),
    ],
)
def test_minmax_empty_reductions_with_initial(arr, axis, initial, keepdims):
    _assert_minmax_matches_separate_reductions(
        arr, axis=axis, keepdims=keepdims, initial=initial, check_out=True,
    )


def test_minmax_where():
    arr = np.array([9, 2, 5, 7])

    assert_equal(
        np.minmax(arr, where=[False, True, True, False], initial=(10, -10)),
        (2, 5),
    )

    with pytest.raises(ValueError, match="does not have an identity"):
        np.minmax(arr, where=[True, False, True, False])


@pytest.mark.parametrize(
    ("arr", "axis", "where", "initial", "keepdims"),
    [
        pytest.param(
            np.arange(12).reshape(3, 4),
            1,
            np.array([[True, False, True, False]]),
            (20, -20),
            False,
            id="broadcast-mask-axis1",
        ),
        pytest.param(
            np.arange(24).reshape(2, 3, 4),
            (0, 2),
            np.array([[[True], [False], [True]]]),
            (-1, 99),
            True,
            id="broadcast-mask-tuple-axis-keepdims",
        ),
    ],
)
def test_minmax_where_matches_separate_reductions(
    arr, axis, where, initial, keepdims,
):
    _assert_minmax_matches_separate_reductions(
        arr,
        axis=axis,
        keepdims=keepdims,
        where=where,
        initial=initial,
        check_out=True,
    )


def test_minmax_out_tuple():
    arr = np.array([[3, 1, 4], [2, 5, 0]])
    out_min = np.empty(3, dtype=arr.dtype)
    out_max = np.empty(3, dtype=arr.dtype)

    res_min, res_max = np.minmax(arr, axis=0, out=(out_min, out_max))

    assert res_min is out_min
    assert res_max is out_max
    assert_array_equal(out_min, [2, 1, 0])
    assert_array_equal(out_max, [3, 5, 4])


def test_minmax_overlapping_out_fallback():
    arr = np.array([["c", "a", "b"], ["d", "f", "e"]], dtype=StringDType())
    buf = np.empty(4, dtype=arr.dtype)
    out_min = buf[:-1]
    out_max = buf[1:]

    res_min, res_max = np.minmax(arr, axis=0, out=(out_min, out_max))

    assert res_min is out_min
    assert res_max is out_max
    # Match existing multi-output ufunc semantics: overlapping outputs are
    # allowed, and earlier outputs win when writes alias.
    assert_array_equal(out_min, np.array(["c", "a", "b"], dtype=arr.dtype))
    assert_array_equal(out_max, np.array(["a", "b", "e"], dtype=arr.dtype))


def test_minmax_nan_propagates():
    arr = np.array([1.0, np.nan, 2.0])

    mn, mx = np.minmax(arr)

    assert np.isnan(mn)
    assert np.isnan(mx)


def test_minmax_custom_dtype_hook():
    arr = np.array([1.0, 3.0, 2.0], dtype=SF(2.0))

    res = mu._minmax(arr)

    assert res is not NotImplemented
    assert_equal(np.minmax(arr), (1.0, 3.0))


def test_minmax_custom_dtype_hook_axis_where_out():
    arr = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]], dtype=SF(2.0))
    where = np.array([[True, False, True], [True, True, False]])
    out_min = np.empty(2, dtype=SF(1.0))
    out_max = np.empty(2, dtype=SF(4.0))

    res_min, res_max = np.minmax(
        arr, axis=1, where=where, out=(out_min, out_max))

    assert res_min is out_min
    assert res_max is out_max
    assert out_min.dtype == SF(1.0)
    assert out_max.dtype == SF(4.0)
    _assert_sfloat_values_equal(out_min, [1.0, 0.0])
    _assert_sfloat_values_equal(out_max, [2.0, 4.0])


def test_minmax_custom_dtype_hook_initial_keepdims():
    arr = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]], dtype=SF(2.0))

    res_min, res_max = np.minmax(
        arr, axis=1, keepdims=True, initial=(10.0, -10.0))

    assert res_min.shape == (2, 1)
    assert res_max.shape == (2, 1)
    _assert_sfloat_values_equal(res_min, [[1.0], [0.0]])
    _assert_sfloat_values_equal(res_max, [[3.0], [5.0]])
