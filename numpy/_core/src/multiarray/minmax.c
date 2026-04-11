#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#include <Python.h>

#include "numpy/arrayobject.h"

#include "common.h"
#include "conversion_utils.h"
#include "npy_argparse.h"
#include "npy_static_data.h"
#include "reduction.h"


static int
minmax_set_out_array(PyObject *obj, PyArrayObject **store)
{
    if (obj == Py_None) {
        return 0;
    }
    if (PyArray_Check(obj)) {
        if (PyArray_FailUnlessWriteable((PyArrayObject *)obj,
                                        "output array") < 0) {
            return -1;
        }
        Py_INCREF(obj);
        *store = (PyArrayObject *)obj;
        return 0;
    }

    PyErr_SetString(PyExc_TypeError, "return arrays must be of ArrayType");
    return -1;
}


static int
minmax_keepdims_converter(PyObject *obj, int *keepdims)
{
    if (PyBool_Check(obj)) {
        *keepdims = (obj == Py_True);
        return NPY_SUCCEED;
    }

    PyErr_SetString(PyExc_TypeError, "'keepdims' must be a boolean");
    return NPY_FAIL;
}


static int
minmax_wheremask_converter(PyObject *obj, PyArrayObject **wheremask)
{
    if (obj == Py_True) {
        return NPY_SUCCEED;
    }

    PyArray_Descr *dtype = PyArray_DescrFromType(NPY_BOOL);
    if (dtype == NULL) {
        return NPY_FAIL;
    }
    *wheremask = (PyArrayObject *)PyArray_FromAny(obj, dtype, 0, 0, 0, NULL);
    if (*wheremask == NULL) {
        return NPY_FAIL;
    }
    return NPY_SUCCEED;
}


static int
minmax_parse_axis(PyObject *axes_obj, int ndim, int *axes)
{
    int naxes = 0;
    if (axes_obj == Py_None) {
        naxes = ndim;
        for (int i = 0; i < naxes; ++i) {
            axes[i] = i;
        }
    }
    else if (PyTuple_Check(axes_obj)) {
        naxes = PyTuple_GET_SIZE(axes_obj);
        if (naxes < 0 || naxes > NPY_MAXDIMS) {
            PyErr_SetString(PyExc_ValueError,
                    "too many values for 'axis'");
            return -1;
        }
        for (int i = 0; i < naxes; ++i) {
            int axis = PyArray_PyIntAsInt(PyTuple_GET_ITEM(axes_obj, i));
            if (error_converting(axis)) {
                return -1;
            }
            if (check_and_adjust_axis(&axis, ndim) < 0) {
                return -1;
            }
            axes[i] = axis;
        }
    }
    else {
        int axis = PyArray_PyIntAsInt(axes_obj);
        if (error_converting(axis)) {
            return -1;
        }
        if (ndim == 0 && (axis == 0 || axis == -1)) {
            naxes = 0;
        }
        else if (check_and_adjust_axis(&axis, ndim) < 0) {
            return -1;
        }
        else {
            axes[0] = axis;
            naxes = 1;
        }
    }
    return naxes;
}


NPY_NO_EXPORT PyObject *
array_minmax(PyObject *NPY_UNUSED(module),
        PyObject *const *args, Py_ssize_t len_args, PyObject *kwnames)
{
    PyObject *a_obj;
    PyObject *axis_obj = Py_None;
    PyObject *out_min_obj = Py_None;
    PyObject *out_max_obj = Py_None;
    PyObject *initial_min = npy_static_pydata._NoValue;
    PyObject *initial_max = npy_static_pydata._NoValue;
    PyArrayObject *a = NULL;
    PyArrayObject *out_min = NULL;
    PyArrayObject *out_max = NULL;
    PyArrayObject *wheremask = NULL;
    PyArrayObject *result_min = NULL;
    PyArrayObject *result_max = NULL;
    PyObject *min_obj = NULL;
    PyObject *max_obj = NULL;
    int keepdims = 0;
    int axes[NPY_MAXDIMS];
    int naxes;
    NPY_PREPARE_ARGPARSER;

    if (npy_parse_arguments("_minmax", args, len_args, kwnames,
            {"a", NULL, &a_obj},
            {"|axis", NULL, &axis_obj},
            {"|out_min", NULL, &out_min_obj},
            {"|out_max", NULL, &out_max_obj},
            {"$keepdims", &minmax_keepdims_converter, &keepdims},
            {"$initial_min", NULL, &initial_min},
            {"$initial_max", NULL, &initial_max},
            {"$where", &minmax_wheremask_converter, &wheremask}) < 0) {
        goto fail;
    }

    a = (PyArrayObject *)PyArray_FromAny(a_obj, NULL, 0, 0, 0, NULL);
    if (a == NULL) {
        goto fail;
    }
    if (minmax_set_out_array(out_min_obj, &out_min) < 0) {
        goto fail;
    }
    if (minmax_set_out_array(out_max_obj, &out_max) < 0) {
        goto fail;
    }

    if (initial_min == npy_static_pydata._NoValue) {
        initial_min = NULL;
    }
    if (initial_max == npy_static_pydata._NoValue) {
        initial_max = NULL;
    }

    naxes = minmax_parse_axis(axis_obj, PyArray_NDIM(a), axes);
    if (naxes < 0) {
        goto fail;
    }

    int ret = PyArray_MinMaxReduction(a, out_min, out_max, wheremask,
            naxes, axes, keepdims, initial_min, initial_max, "minmax",
            &result_min, &result_max);
    if (ret < 0) {
        goto fail;
    }
    if (ret == 0) {
        Py_DECREF(a);
        Py_XDECREF(out_min);
        Py_XDECREF(out_max);
        Py_XDECREF(wheremask);
        Py_RETURN_NOTIMPLEMENTED;
    }

    if (out_min == NULL) {
        min_obj = PyArray_Return(result_min);
        result_min = NULL;
    }
    else {
        min_obj = (PyObject *)result_min;
        result_min = NULL;
    }
    if (min_obj == NULL) {
        goto fail;
    }

    if (out_max == NULL) {
        max_obj = PyArray_Return(result_max);
        result_max = NULL;
    }
    else {
        max_obj = (PyObject *)result_max;
        result_max = NULL;
    }
    if (max_obj == NULL) {
        goto fail;
    }

    PyObject *res = PyTuple_Pack(2, min_obj, max_obj);
    Py_DECREF(a);
    Py_XDECREF(out_min);
    Py_XDECREF(out_max);
    Py_XDECREF(wheremask);
    Py_DECREF(min_obj);
    Py_DECREF(max_obj);
    return res;

fail:
    Py_XDECREF(a);
    Py_XDECREF(out_min);
    Py_XDECREF(out_max);
    Py_XDECREF(wheremask);
    Py_XDECREF(result_min);
    Py_XDECREF(result_max);
    Py_XDECREF(min_obj);
    Py_XDECREF(max_obj);
    return NULL;
}
