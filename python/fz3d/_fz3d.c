/* Python binding: encode(buffer, edge) -> bytes, decode(buffer, edge) -> bytearray, kernels() -> str */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "fz3d.h"

static int cube(int edge) { return edge == 64 || edge == 128; }

static PyObject *py_encode(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer in;
    int edge;
    if (!PyArg_ParseTuple(args, "y*i", &in, &edge)) return NULL;
    PyObject *result = NULL;
    if (!cube(edge) || in.len != (Py_ssize_t)edge * edge * edge) {
        PyErr_SetString(PyExc_ValueError, "fz3d stores uint8 chunks of 64^3 or 128^3");
    } else {
        const size_t cap = fz3d_bound(edge);
        uint8_t *out = PyMem_Malloc(cap);
        size_t size = 0;
        int rc = -1;
        if (!out) {
            PyErr_NoMemory();
        } else {
            Py_BEGIN_ALLOW_THREADS rc = fz3d_encode(in.buf, edge, out, cap, &size);
            Py_END_ALLOW_THREADS if (rc) PyErr_SetString(PyExc_RuntimeError, "fz3d encode failed");
            else result = PyBytes_FromStringAndSize((const char *)out, (Py_ssize_t)size);
            PyMem_Free(out);
        }
    }
    PyBuffer_Release(&in);
    return result;
}

static PyObject *py_decode(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer in;
    int edge;
    if (!PyArg_ParseTuple(args, "y*i", &in, &edge)) return NULL;
    PyObject *out = NULL;
    if (!cube(edge)) {
        PyErr_SetString(PyExc_ValueError, "fz3d stores uint8 chunks of 64^3 or 128^3");
    } else if ((out = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)edge * edge * edge))) {
        uint8_t *dst = (uint8_t *)PyByteArray_AS_STRING(out);
        int rc;
        Py_BEGIN_ALLOW_THREADS rc = fz3d_decode(in.buf, (size_t)in.len, dst, edge);
        Py_END_ALLOW_THREADS if (rc) {
            Py_CLEAR(out);
            PyErr_SetString(PyExc_ValueError, "not a valid fz3d chunk");
        }
    }
    PyBuffer_Release(&in);
    return out;
}

static PyObject *py_kernels(PyObject *self, PyObject *unused) {
    (void)self;
    (void)unused;
    return PyUnicode_FromString(fz3d_kernels());
}

static PyMethodDef methods[] = {{"encode", py_encode, METH_VARARGS, "encode(data, edge) -> bytes"},
                                {"decode", py_decode, METH_VARARGS, "decode(data, edge) -> bytearray"},
                                {"kernels", py_kernels, METH_NOARGS, "the instruction set in use"},
                                {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fz3d", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__fz3d(void) { return PyModule_Create(&module); }
