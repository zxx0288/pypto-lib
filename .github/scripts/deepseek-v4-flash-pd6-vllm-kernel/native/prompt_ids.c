#define PY_SSIZE_T_CLEAN
#include <Python.h>

/* Caller retains this independent list. No conversion of bool or __index__ objects. */
static PyObject *checked(PyObject *self, PyObject *args) {
    PyObject *input;
    long vocab;
    if (!PyArg_ParseTuple(args, "Ol", &input, &vocab))
        return NULL;
    if (!PyList_CheckExact(input) && !PyTuple_CheckExact(input)) {
        PyErr_SetString(PyExc_TypeError, "Expected a built-in list or tuple");
        return NULL;
    }
    PyObject *items = PySequence_List(input);
    if (!items)
        return NULL;
    const Py_ssize_t n = PyList_GET_SIZE(items);
    if (n == 0)
        goto invalid;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *token = PyList_GET_ITEM(items, i);
        if (!PyLong_CheckExact(token))
            goto invalid;
        int overflow = 0;
        const long value = PyLong_AsLongAndOverflow(token, &overflow);
        if (overflow || value < 0 || value >= vocab)
            goto invalid;
    }
    return items;
invalid:
    Py_DECREF(items);
    PyErr_SetString(PyExc_ValueError, "Empty or invalid V4.1 token IDs");
    return NULL;
}
static PyMethodDef methods[] = {
    {"checked", checked, METH_VARARGS, "Snapshot and validate exact integer IDs."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "pypto_v41_prompt_ids", NULL, -1, methods
};
PyMODINIT_FUNC PyInit_pypto_v41_prompt_ids(void) { return PyModule_Create(&module); }
