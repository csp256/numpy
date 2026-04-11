#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include <Python.h>

#include "numpy/arrayobject.h"
#include "numpy/npy_math.h"

#include "array_method.h"
#include "dispatching.h"
#include "dtypemeta.h"

#include "minmax_strided.dispatch.h"


NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int BOOL_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int BYTE_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int UBYTE_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int SHORT_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int USHORT_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int INT_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int UINT_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int LONGLONG_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int ULONGLONG_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int FLOAT_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))
NPY_CPU_DISPATCH_DECLARE(NPY_NO_EXPORT int DOUBLE_minmax_strided, (
        PyArrayMethod_Context *, char *const *, npy_intp const *,
        npy_intp const *, NpyAuxData *))


#define MINMAX_METHOD_FLAGS (  \
        NPY_METH_NO_FLOATINGPOINT_ERRORS |  \
        NPY_METH_SUPPORTS_UNALIGNED |  \
        NPY_METH_IS_REORDERABLE)


static int
longdouble_minmax_loop(PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions,
        const npy_intp *strides, NpyAuxData *NPY_UNUSED(auxdata))
{
    char *in = data[0];
    char *min_out = data[1];
    char *max_out = data[2];
    npy_intp len = dimensions[0];
    npy_intp is = strides[0];
    npy_intp min_stride = strides[1];
    npy_intp max_stride = strides[2];

    if (min_stride == 0 && max_stride == 0) {
        npy_longdouble current_min = *(npy_longdouble *)min_out;
        npy_longdouble current_max = *(npy_longdouble *)max_out;
        npy_intp i = 0;

        for (; i + 3 < len; i += 4) {
            npy_longdouble v0 = *(npy_longdouble *)(in + (i + 0) * is);
            npy_longdouble v1 = *(npy_longdouble *)(in + (i + 1) * is);
            npy_longdouble v2 = *(npy_longdouble *)(in + (i + 2) * is);
            npy_longdouble v3 = *(npy_longdouble *)(in + (i + 3) * is);

            current_min = (current_min <= v0 || npy_isnan(current_min))
                    ? current_min : v0;
            current_min = (current_min <= v1 || npy_isnan(current_min))
                    ? current_min : v1;
            current_min = (current_min <= v2 || npy_isnan(current_min))
                    ? current_min : v2;
            current_min = (current_min <= v3 || npy_isnan(current_min))
                    ? current_min : v3;

            current_max = (current_max >= v0 || npy_isnan(current_max))
                    ? current_max : v0;
            current_max = (current_max >= v1 || npy_isnan(current_max))
                    ? current_max : v1;
            current_max = (current_max >= v2 || npy_isnan(current_max))
                    ? current_max : v2;
            current_max = (current_max >= v3 || npy_isnan(current_max))
                    ? current_max : v3;
        }
        in += is * i;
        for (; i < len; ++i, in += is) {
            npy_longdouble value = *(npy_longdouble *)in;
            current_min = (current_min <= value || npy_isnan(current_min))
                    ? current_min : value;
            current_max = (current_max >= value || npy_isnan(current_max))
                    ? current_max : value;
        }
        *(npy_longdouble *)min_out = current_min;
        *(npy_longdouble *)max_out = current_max;
    }
    else {
        for (npy_intp i = 0; i < len; ++i,
                in += is, min_out += min_stride, max_out += max_stride) {
            npy_longdouble value = *(npy_longdouble *)in;
            npy_longdouble current_min = *(npy_longdouble *)min_out;
            npy_longdouble current_max = *(npy_longdouble *)max_out;
            *(npy_longdouble *)min_out =
                    (current_min <= value || npy_isnan(current_min))
                    ? current_min : value;
            *(npy_longdouble *)max_out =
                    (current_max >= value || npy_isnan(current_max))
                    ? current_max : value;
        }
    }

    npy_clear_floatstatus_barrier((char *)dimensions);
    return 0;
}


static PyArrayMethod_StridedLoop *
get_minmax_loop(int typenum)
{
    PyArrayMethod_StridedLoop *loop = NULL;

    switch (typenum) {
        case NPY_BOOL:
            NPY_CPU_DISPATCH_CALL(loop = BOOL_minmax_strided);
            break;
        case NPY_BYTE:
            NPY_CPU_DISPATCH_CALL(loop = BYTE_minmax_strided);
            break;
        case NPY_UBYTE:
            NPY_CPU_DISPATCH_CALL(loop = UBYTE_minmax_strided);
            break;
        case NPY_SHORT:
            NPY_CPU_DISPATCH_CALL(loop = SHORT_minmax_strided);
            break;
        case NPY_USHORT:
            NPY_CPU_DISPATCH_CALL(loop = USHORT_minmax_strided);
            break;
        case NPY_INT:
            NPY_CPU_DISPATCH_CALL(loop = INT_minmax_strided);
            break;
        case NPY_UINT:
            NPY_CPU_DISPATCH_CALL(loop = UINT_minmax_strided);
            break;
        case NPY_LONG:
#if NPY_BITSOF_LONG == 32
            NPY_CPU_DISPATCH_CALL(loop = INT_minmax_strided);
#elif NPY_BITSOF_LONG == 64
            NPY_CPU_DISPATCH_CALL(loop = LONGLONG_minmax_strided);
#else
            PyErr_SetString(PyExc_RuntimeError,
                    "unsupported long width for minmax");
            return NULL;
#endif
            break;
        case NPY_ULONG:
#if NPY_BITSOF_LONG == 32
            NPY_CPU_DISPATCH_CALL(loop = UINT_minmax_strided);
#elif NPY_BITSOF_LONG == 64
            NPY_CPU_DISPATCH_CALL(loop = ULONGLONG_minmax_strided);
#else
            PyErr_SetString(PyExc_RuntimeError,
                    "unsupported unsigned long width for minmax");
            return NULL;
#endif
            break;
        case NPY_LONGLONG:
            NPY_CPU_DISPATCH_CALL(loop = LONGLONG_minmax_strided);
            break;
        case NPY_ULONGLONG:
            NPY_CPU_DISPATCH_CALL(loop = ULONGLONG_minmax_strided);
            break;
        case NPY_FLOAT:
            NPY_CPU_DISPATCH_CALL(loop = FLOAT_minmax_strided);
            break;
        case NPY_DOUBLE:
            NPY_CPU_DISPATCH_CALL(loop = DOUBLE_minmax_strided);
            break;
        case NPY_LONGDOUBLE:
            loop = &longdouble_minmax_loop;
            break;
        default:
            PyErr_SetString(PyExc_RuntimeError,
                    "missing built-in minmax loop");
            return NULL;
    }
    return loop;
}


static int
register_minmax_loop_for_dtype(
        PyArray_DTypeMeta *dtype, PyArrayMethod_StridedLoop *loop,
        const char *name)
{
    PyArray_DTypeMeta *dtypes[3] = {dtype, dtype, dtype};
    PyType_Slot slots[2] = {
        {NPY_METH_unaligned_strided_loop, loop},
        {0, NULL},
    };
    PyArrayMethod_Spec spec = {
        .name = name,
        .nin = 1,
        .nout = 2,
        .casting = NPY_NO_CASTING,
        .flags = MINMAX_METHOD_FLAGS,
        .dtypes = dtypes,
        .slots = slots,
    };
    PyUFunc_LoopSlot minmax_slot[] = {
        {"minmax", &spec},
        {NULL, NULL},
    };
    return PyUFunc_AddLoopsFromSpecs(minmax_slot);
}


NPY_NO_EXPORT int
init_minmax_ufuncs(void)
{
    enum { N_REGISTRATIONS = 14 };
    struct {
        int typenum;
        const char *name;
    } registrations[N_REGISTRATIONS] = {
        {NPY_BOOL, "bool_minmax"},
        {NPY_BYTE, "byte_minmax"},
        {NPY_UBYTE, "ubyte_minmax"},
        {NPY_SHORT, "short_minmax"},
        {NPY_USHORT, "ushort_minmax"},
        {NPY_INT, "int_minmax"},
        {NPY_UINT, "uint_minmax"},
        {NPY_LONG, "long_minmax"},
        {NPY_ULONG, "ulong_minmax"},
        {NPY_LONGLONG, "longlong_minmax"},
        {NPY_ULONGLONG, "ulonglong_minmax"},
        {NPY_FLOAT, "float_minmax"},
        {NPY_DOUBLE, "double_minmax"},
        {NPY_LONGDOUBLE, "longdouble_minmax"},
    };
    PyArray_DTypeMeta *seen[N_REGISTRATIONS];
    npy_intp seen_count = 0;

    for (npy_intp i = 0; i < N_REGISTRATIONS; i++) {
        PyArrayMethod_StridedLoop *loop =
                get_minmax_loop(registrations[i].typenum);
        PyArray_DTypeMeta *dtype;
        npy_bool duplicate = NPY_FALSE;

        if (loop == NULL) {
            return -1;
        }
        dtype = PyArray_DTypeFromTypeNum(registrations[i].typenum);
        if (dtype == NULL) {
            return -1;
        }
        for (npy_intp j = 0; j < seen_count; j++) {
            if (seen[j] == dtype) {
                duplicate = NPY_TRUE;
                break;
            }
        }
        if (!duplicate) {
            if (register_minmax_loop_for_dtype(
                    dtype, loop, registrations[i].name) < 0) {
                Py_DECREF(dtype);
                return -1;
            }
            seen[seen_count++] = dtype;
        }
        Py_DECREF(dtype);
    }
    return 0;
}
