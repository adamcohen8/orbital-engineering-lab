/* One isolated CPython 3.11 interpreter on the host main thread. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdio.h>
#include <locale.h>

static int emit(PyObject *encode, PyObject *frame) {
    if (!frame) return -1;
    PyObject *bytes = PyObject_CallOneArg(encode, frame);
    Py_DECREF(frame);
    if (!bytes) return -1;
    size_t size = (size_t)PyBytes_Size(bytes);
    int ok = fwrite(PyBytes_AsString(bytes), 1, size, stdout) == size;
    Py_DECREF(bytes);
    return ok ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2; /* absolute path to a Python environment with OEL installed */
    /* The host locale may still be C. Resolve non-ASCII runtime and site paths. */
    /* CPython 3.11 reads .pth files with LC_CTYPE even in UTF-8 mode. */
    if (!setlocale(LC_CTYPE, "UTF-8") && !setlocale(LC_CTYPE, "en_US.UTF-8")
        && !setlocale(LC_CTYPE, "")) return 2;
    PyPreConfig pre;
    PyPreConfig_InitIsolatedConfig(&pre);
    pre.utf8_mode = 1;
    PyStatus status = Py_PreInitialize(&pre);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
    PyConfig cfg;
    PyConfig_InitIsolatedConfig(&cfg);
    cfg.write_bytecode = 0;
    cfg.install_signal_handlers = 0;
    status = PyConfig_SetBytesString(&cfg, &cfg.program_name, argv[1]);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&cfg);
    PyConfig_Clear(&cfg);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);

    int rc = 1;
    PyObject *module = PyImport_ImportModule("examples.ril.docking_sdk");
    PyObject *game = NULL, *encode = NULL;
    if (!module) goto done;
    encode = PyObject_GetAttrString(module, "_line");
    if (!encode) goto done;
    game = PyObject_CallMethod(module, "Docking", NULL);
    if (!game) goto done;
    /* A bad tick must raise, leave the owner at zero and permit a reset. */
    PyObject *ril = PyObject_GetAttrString(module, "ril");
    if (!ril) goto done;
    PyObject *error = PyObject_GetAttrString(ril, "Error");
    Py_DECREF(ril);
    if (!error) goto done;
    PyObject *bad = PyObject_CallMethod(game, "advance", "({})");
    if (bad) { Py_DECREF(error); Py_DECREF(bad); goto done; }
    if (!error || !PyErr_ExceptionMatches(error)) { Py_XDECREF(error); goto done; }
    PyErr_Clear();
    Py_DECREF(error);
    if (emit(encode, PyObject_CallMethod(game,"reset",NULL))) goto done;
    for (int t=1; t<=160; ++t) {
        PyObject *action = PyObject_CallMethod(module, "action", "i", t);
        if (!action) goto done;
        PyObject *request = PyObject_CallMethod(module, "request", "iO", t, action);
        Py_DECREF(action);
        if (!request) goto done;
        PyObject *frame = PyObject_CallMethod(game, "advance", "O", request);
        Py_DECREF(request);
        if (emit(encode, frame)) goto done;
    }
    rc = 0;
done:
    if (PyErr_Occurred()) PyErr_Print();
    if (game) {
        PyObject *closed = PyObject_CallMethod(game,"close",NULL);
        if (!closed) { PyErr_Print(); rc=1; }
        Py_XDECREF(closed);
        Py_DECREF(game);
    }
    Py_XDECREF(encode);
    Py_XDECREF(module);
    if (Py_FinalizeEx()<0) return 3;
    return rc;
}
