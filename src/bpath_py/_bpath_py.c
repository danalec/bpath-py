#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "bpath.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// =============================================================================
// Buffer extraction & argument validation helpers
// =============================================================================

static int is_little_endian(void) {
  const uint16_t v = 1u;
  return (*(const unsigned char *)&v) == 1u;
}

static int parse_native_fmt(const char *fmt, char *out_code) {
  if (!fmt || !fmt[0]) {
    return 0;
  }
  size_t idx = 0;
  char p = fmt[0];
  if (p == '@' || p == '=') {
    idx = 1;
  } else if (p == '<') {
    if (!is_little_endian()) return 0;
    idx = 1;
  } else if (p == '>' || p == '!') {
    if (is_little_endian()) return 0;
    idx = 1;
  }
  if (!fmt[idx] || fmt[idx + 1] != '\0') {
    return 0;
  }
  *out_code = fmt[idx];
  return 1;
}

static int parse_u32_arg(PyObject *obj, node_t *out, uint64_t max_val,
                         const char *name, PyObject *overflow_exc) {
  PyObject *idx = PyNumber_Index(obj);
  if (!idx) {
    return -1;
  }
  int overflow = 0;
  long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
  Py_DECREF(idx);
  if (v == -1 && PyErr_Occurred()) {
    return -1;
  }
  if (overflow < 0 || (overflow == 0 && v < 0)) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s must be non-negative", name);
    return -1;
  }
  if (overflow > 0 || (uint64_t)v > max_val) {
    PyErr_Format(overflow_exc, "bpath_py: %s exceeds uint32 range", name);
    return -1;
  }
  *out = (node_t)v;
  return 0;
}

static int check_writable_f64_buf(const Py_buffer *view, const char *name) {
  const char *fmt = view->format ? view->format : "B";
  char code = '\0';
  if (parse_native_fmt(fmt, &code)) {
    if ((code == 'd' && view->itemsize == 8) ||
        (code == 'B' && view->itemsize == 1)) {
      return 0;
    }
  }
  PyErr_Format(PyExc_TypeError,
               "bpath_py: %s must be a native float64 or byte buffer, got format '%s' (itemsize=%zd)",
               name, fmt, view->itemsize);
  return -1;
}

static int check_writable_f32_buf(const Py_buffer *view, const char *name) {
  const char *fmt = view->format ? view->format : "B";
  char code = '\0';
  if (parse_native_fmt(fmt, &code)) {
    if ((code == 'f' && view->itemsize == 4) ||
        (code == 'B' && view->itemsize == 1)) {
      return 0;
    }
  }
  PyErr_Format(PyExc_TypeError,
               "bpath_py: %s must be a native float32 or byte buffer, got format '%s' (itemsize=%zd)",
               name, fmt, view->itemsize);
  return -1;
}

static int check_writable_u32_buf(const Py_buffer *view, const char *name) {
  const char *fmt = view->format ? view->format : "B";
  char code = '\0';
  if (parse_native_fmt(fmt, &code)) {
    if (((code == 'I' || code == 'L' || code == 'i' || code == 'l') &&
         view->itemsize == 4) ||
        (code == 'B' && view->itemsize == 1)) {
      return 0;
    }
  }
  PyErr_Format(PyExc_TypeError,
               "bpath_py: %s must be a native uint32/int32 or byte buffer, got format '%s' (itemsize=%zd)",
               name, fmt, view->itemsize);
  return -1;
}

static int read_u32_buffer(PyObject *obj, node_t **out_arr, size_t *out_len) {
  *out_arr = NULL;
  *out_len = 0;

  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
    size_t count = (view.itemsize > 0) ? (size_t)(view.len / view.itemsize) : 0;
    node_t *arr = count > 0 ? (node_t *)malloc(count * sizeof(node_t)) : NULL;
    if (count > 0 && !arr) {
      PyBuffer_Release(&view);
      PyErr_NoMemory();
      return -1;
    }
    const char *fmt = view.format ? view.format : "B";
    char code = '\0';
    int native = parse_native_fmt(fmt, &code);

    int ok = 1;
    if (native && (code == 'I' || code == 'L') && view.itemsize == 4) {
      if (count > 0) {
        memcpy(arr, view.buf, count * sizeof(uint32_t));
      }
    } else if (native && (code == 'i' || code == 'l') && view.itemsize == 4) {
      const int32_t *src = (const int32_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        if (src[i] < 0) {
          ok = 0;
          break;
        }
        arr[i] = (node_t)src[i];
      }
    } else if (native && (code == 'q' || code == 'l') && view.itemsize == 8) {
      const int64_t *src = (const int64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        if (src[i] < 0 || src[i] >= (int64_t)NODE_MAX) {
          ok = 0;
          break;
        }
        arr[i] = (node_t)src[i];
      }
    } else if (native && (code == 'Q' || code == 'L') && view.itemsize == 8) {
      const uint64_t *src = (const uint64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        if (src[i] >= (uint64_t)NODE_MAX) {
          ok = 0;
          break;
        }
        arr[i] = (node_t)src[i];
      }
    } else {
      PyBuffer_Release(&view);
      free(arr);
      PyErr_Format(PyExc_TypeError,
                   "bpath_py: expected native int32/uint32/int64/uint64 C-contiguous buffer, got format '%s' (itemsize=%zd)",
                   fmt, view.itemsize);
      return -1;
    }

    PyBuffer_Release(&view);
    if (!ok) {
      free(arr);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: integer vertex index negative or exceeds uint32");
      return -1;
    }
    *out_arr = arr;
    *out_len = count;
    return 0;
  }

  PyErr_Clear();
  PyObject *fast = PySequence_Fast(obj, "bpath_py: expected integer buffer or sequence");
  if (!fast) {
    return -1;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  node_t *arr = len > 0 ? (node_t *)malloc((size_t)len * sizeof(node_t)) : NULL;
  if (len > 0 && !arr) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    long long v = PyLong_AsLongLong(items[i]);
    if ((v == -1 && PyErr_Occurred()) || v < 0 || v >= (long long)NODE_MAX) {
      free(arr);
      Py_DECREF(fast);
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: vertex index negative or exceeds uint32");
      }
      return -1;
    }
    arr[i] = (node_t)v;
  }
  Py_DECREF(fast);
  *out_arr = arr;
  *out_len = (size_t)len;
  return 0;
}

static int read_f64_buffer(PyObject *obj, weight_t **out_arr, size_t *out_len) {
  *out_arr = NULL;
  *out_len = 0;

  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
    size_t count = (view.itemsize > 0) ? (size_t)(view.len / view.itemsize) : 0;
    weight_t *arr =
        count > 0 ? (weight_t *)malloc(count * sizeof(weight_t)) : NULL;
    if (count > 0 && !arr) {
      PyBuffer_Release(&view);
      PyErr_NoMemory();
      return -1;
    }
    const char *fmt = view.format ? view.format : "B";
    char code = '\0';
    int native = parse_native_fmt(fmt, &code);

    if (native && code == 'd' && view.itemsize == 8) {
      if (count > 0) {
        memcpy(arr, view.buf, count * sizeof(double));
      }
    } else if (native && code == 'f' && view.itemsize == 4) {
      const float *src = (const float *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (weight_t)src[i];
      }
    } else if (native && (code == 'q' || code == 'l') && view.itemsize == 8) {
      const int64_t *src = (const int64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (weight_t)src[i];
      }
    } else if (native && (code == 'Q' || code == 'L') && view.itemsize == 8) {
      const uint64_t *src = (const uint64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (weight_t)src[i];
      }
    } else if (native && (code == 'i' || code == 'l') && view.itemsize == 4) {
      const int32_t *src = (const int32_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (weight_t)src[i];
      }
    } else if (native && (code == 'I' || code == 'L') && view.itemsize == 4) {
      const uint32_t *src = (const uint32_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (weight_t)src[i];
      }
    } else {
      PyBuffer_Release(&view);
      free(arr);
      PyErr_Format(PyExc_TypeError,
                   "bpath_py: expected native float64/float32/int buffer, got format '%s'",
                   fmt);
      return -1;
    }

    PyBuffer_Release(&view);
    *out_arr = arr;
    *out_len = count;
    return 0;
  }

  PyErr_Clear();
  PyObject *fast = PySequence_Fast(obj, "bpath_py: expected float buffer or sequence");
  if (!fast) {
    return -1;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  weight_t *arr =
      len > 0 ? (weight_t *)malloc((size_t)len * sizeof(weight_t)) : NULL;
  if (len > 0 && !arr) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    double v = PyFloat_AsDouble(items[i]);
    if (v == -1.0 && PyErr_Occurred()) {
      free(arr);
      Py_DECREF(fast);
      return -1;
    }
    arr[i] = (weight_t)v;
  }
  Py_DECREF(fast);
  *out_arr = arr;
  *out_len = (size_t)len;
  return 0;
}

static int read_f32_buffer(PyObject *obj, float **out_arr, size_t *out_len) {
  *out_arr = NULL;
  *out_len = 0;

  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
    size_t count = (view.itemsize > 0) ? (size_t)(view.len / view.itemsize) : 0;
    float *arr = count > 0 ? (float *)malloc(count * sizeof(float)) : NULL;
    if (count > 0 && !arr) {
      PyBuffer_Release(&view);
      PyErr_NoMemory();
      return -1;
    }
    const char *fmt = view.format ? view.format : "B";
    char code = '\0';
    int native = parse_native_fmt(fmt, &code);

    if (native && code == 'f' && view.itemsize == 4) {
      if (count > 0) {
        memcpy(arr, view.buf, count * sizeof(float));
      }
    } else if (native && code == 'd' && view.itemsize == 8) {
      const double *src = (const double *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (float)src[i];
      }
    } else if (native && (code == 'q' || code == 'l') && view.itemsize == 8) {
      const int64_t *src = (const int64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (float)src[i];
      }
    } else if (native && (code == 'Q' || code == 'L') && view.itemsize == 8) {
      const uint64_t *src = (const uint64_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (float)src[i];
      }
    } else if (native && (code == 'i' || code == 'l') && view.itemsize == 4) {
      const int32_t *src = (const int32_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (float)src[i];
      }
    } else if (native && (code == 'I' || code == 'L') && view.itemsize == 4) {
      const uint32_t *src = (const uint32_t *)view.buf;
      for (size_t i = 0; i < count; ++i) {
        arr[i] = (float)src[i];
      }
    } else {
      PyBuffer_Release(&view);
      free(arr);
      PyErr_Format(PyExc_TypeError,
                   "bpath_py: expected native float32/float64/int buffer, got format '%s'",
                   fmt);
      return -1;
    }

    PyBuffer_Release(&view);
    *out_arr = arr;
    *out_len = count;
    return 0;
  }

  PyErr_Clear();
  PyObject *fast = PySequence_Fast(obj, "bpath_py: expected float buffer or sequence");
  if (!fast) {
    return -1;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  float *arr = len > 0 ? (float *)malloc((size_t)len * sizeof(float)) : NULL;
  if (len > 0 && !arr) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    double v = PyFloat_AsDouble(items[i]);
    if (v == -1.0 && PyErr_Occurred()) {
      free(arr);
      Py_DECREF(fast);
      return -1;
    }
    arr[i] = (float)v;
  }
  Py_DECREF(fast);
  *out_arr = arr;
  *out_len = (size_t)len;
  return 0;
}

static uint32_t exec_flag_from_int(int exec_code) {
  switch (exec_code) {
  case 1:
    return BPATH_FORCE_HEAP;
  case 2:
    return BPATH_FORCE_DIAL;
  case 3:
    return BPATH_FORCE_RADIX16;
  case 4:
    return BPATH_FORCE_RADIX2;
  default:
    return 0u;
  }
}

static uint32_t kernel_flag_from_int(int kernel_code) {
  switch (kernel_code) {
  case 1:
    return BPATH_KERNEL_SCALAR;
  case 2:
    return BPATH_KERNEL_SWAR;
  case 3:
    return BPATH_KERNEL_SWAR_PIPE;
  case 4:
    return BPATH_KERNEL_SIMD128;
  case 5:
    return BPATH_KERNEL_AVX2;
  case 6:
    return BPATH_KERNEL_AVX512;
  default:
    return 0u;
  }
}

static PyObject *build_path_tuple(double dist, const node_t *path_buf,
                                  node_t path_len) {
  PyObject *ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)path_len * 4);
  if (!ba) {
    return NULL;
  }
  if (path_len > 0 && path_buf) {
    memcpy(PyByteArray_AS_STRING(ba), path_buf,
           (size_t)path_len * sizeof(uint32_t));
  }
  return Py_BuildValue("(dN)", dist, ba);
}

// =============================================================================
// Workspace Type (thread-safe per-thread reusable workspace)
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_workspace *ws;
  bpath_entry *sp_buf;
  size_t sp_cap;
  node_t *path_buf;
  size_t path_cap;
} WorkspaceObject;

static int Workspace_ensure_sp_buf(WorkspaceObject *w, size_t need) {
  if (need <= w->sp_cap) {
    return 0;
  }
  bpath_entry *nb =
      (bpath_entry *)realloc(w->sp_buf, need * sizeof(bpath_entry));
  if (!nb) {
    PyErr_NoMemory();
    return -1;
  }
  w->sp_buf = nb;
  w->sp_cap = need;
  return 0;
}

static int Workspace_ensure_path_buf(WorkspaceObject *w, size_t need) {
  if (need <= w->path_cap) {
    return 0;
  }
  node_t *nb = (node_t *)realloc(w->path_buf, need * sizeof(node_t));
  if (!nb) {
    PyErr_NoMemory();
    return -1;
  }
  w->path_buf = nb;
  w->path_cap = need;
  return 0;
}

static PyObject *Workspace_new(PyTypeObject *type, PyObject *args,
                               PyObject *kwds) {
  (void)args;
  (void)kwds;
  WorkspaceObject *self = (WorkspaceObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  self->ws = bpath_workspace_create();
  self->sp_buf = NULL;
  self->sp_cap = 0;
  self->path_buf = NULL;
  self->path_cap = 0;
  if (!self->ws) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

static void Workspace_dealloc(WorkspaceObject *self) {
  if (self->ws) {
    bpath_workspace_destroy(self->ws);
    self->ws = NULL;
  }
  free(self->sp_buf);
  self->sp_buf = NULL;
  self->sp_cap = 0;
  free(self->path_buf);
  self->path_buf = NULL;
  self->path_cap = 0;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *Workspace_reset(WorkspaceObject *self,
                                 PyObject *Py_UNUSED(ignored)) {
  bpath_workspace_reset(self->ws);
  Py_RETURN_NONE;
}

static PyObject *Workspace_sparse_node(WorkspaceObject *self, PyObject *arg) {
  node_t v = 0;
  if (parse_u32_arg(arg, &v, (uint64_t)(NODE_MAX - 1), "vertex",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  weight_t d = 0.0;
  node_t pr = NODE_MAX;
  node_t rt = NODE_MAX;
  if (!bpath_sparse_node_ws(self->ws, v, &d, &pr, &rt)) {
    Py_RETURN_NONE;
  }
  return Py_BuildValue("(dkk)", (double)d, (unsigned long)pr,
                       (unsigned long)rt);
}

static PyMethodDef Workspace_methods[] = {
    {"reset", (PyCFunction)Workspace_reset, METH_NOARGS,
     "Reset internal workspace caches."},
    {"sparse_node", (PyCFunction)Workspace_sparse_node, METH_O,
     "Inspect (distance, predecessor, root) for vertex v from the latest sparse query, or None."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject WorkspaceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.Workspace",
    .tp_basicsize = sizeof(WorkspaceObject),
    .tp_dealloc = (destructor)Workspace_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Reusable thread-local C99 bpath workspace (zero-alloc repeated queries).",
    .tp_methods = Workspace_methods,
    .tp_new = Workspace_new,
};

// =============================================================================
// PiecewiseLinearProfile Type (v0.2 FIFO Time-Dependent Routing)
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_profile prof;
} ProfileObject;

static void Profile_dealloc(ProfileObject *self) {
  bpath_profile_free(&self->prof);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *Profile_new(PyTypeObject *type, PyObject *args,
                             PyObject *kwds) {
  static char *kwlist[] = {"points", "period", NULL};
  PyObject *pts_obj = NULL;
  PyObject *period_obj = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &pts_obj,
                                   &period_obj)) {
    return NULL;
  }

  double period = 0.0;
  if (period_obj != Py_None) {
    period = PyFloat_AsDouble(period_obj);
    if (period == -1.0 && PyErr_Occurred()) {
      return NULL;
    }
    if (!isfinite(period) || period <= 0.0) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: period must be finite and positive (or None)");
      return NULL;
    }
  }

  PyObject *fast =
      PySequence_Fast(pts_obj, "bpath_py: points must be a sequence of (t, w) pairs");
  if (!fast) {
    return NULL;
  }
  Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  bpath_profile_point *pts =
      len > 0 ? (bpath_profile_point *)malloc((size_t)len *
                                              sizeof(bpath_profile_point))
              : NULL;
  if (len > 0 && !pts) {
    Py_DECREF(fast);
    return PyErr_NoMemory();
  }

  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < len; ++i) {
    PyObject *pair =
        PySequence_Fast(items[i], "bpath_py: each breakpoint must be a (t, w) pair");
    if (!pair) {
      free(pts);
      Py_DECREF(fast);
      return NULL;
    }
    if (PySequence_Fast_GET_SIZE(pair) != 2) {
      Py_DECREF(pair);
      free(pts);
      Py_DECREF(fast);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: each breakpoint must have length 2 (t, w)");
      return NULL;
    }
    double t = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(pair, 0));
    double w = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(pair, 1));
    Py_DECREF(pair);
    if ((t == -1.0 || w == -1.0) && PyErr_Occurred()) {
      free(pts);
      Py_DECREF(fast);
      return NULL;
    }
    pts[i].t = t;
    pts[i].w = w;
  }
  Py_DECREF(fast);

  ProfileObject *self = (ProfileObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(pts);
    return NULL;
  }
  memset(&self->prof, 0, sizeof(self->prof));
  bpath_status st = bpath_profile_create(pts, (size_t)len, period, &self->prof);
  free(pts);
  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static PyObject *Profile_eval(ProfileObject *self, PyObject *arg) {
  double depart_t = PyFloat_AsDouble(arg);
  if (depart_t == -1.0 && PyErr_Occurred()) {
    return NULL;
  }
  return PyFloat_FromDouble(bpath_profile_eval(&self->prof, depart_t));
}

static PyObject *Profile_call(PyObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {"depart_t", NULL};
  double depart_t = 0.0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "d", kwlist, &depart_t)) {
    return NULL;
  }
  return PyFloat_FromDouble(
      bpath_profile_eval(&((ProfileObject *)self)->prof, depart_t));
}

static PyObject *Profile_get_breakpoints(ProfileObject *self,
                                         void *Py_UNUSED(closure)) {
  PyObject *lst = PyList_New((Py_ssize_t)self->prof.len);
  if (!lst) {
    return NULL;
  }
  for (size_t i = 0; i < self->prof.len; ++i) {
    PyObject *tup = Py_BuildValue("(dd)", self->prof.pts[i].t,
                                  self->prof.pts[i].w);
    if (!tup) {
      Py_DECREF(lst);
      return NULL;
    }
    PyList_SET_ITEM(lst, (Py_ssize_t)i, tup);
  }
  return lst;
}

static PyObject *Profile_get_period(ProfileObject *self,
                                    void *Py_UNUSED(closure)) {
  if (self->prof.period <= 0.0) {
    Py_RETURN_NONE;
  }
  return PyFloat_FromDouble(self->prof.period);
}

static PyMethodDef Profile_methods[] = {
    {"eval", (PyCFunction)Profile_eval, METH_O,
     "Evaluate FIFO travel time tau(depart_t) at departure timestamp depart_t."},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef Profile_getset[] = {
    {"breakpoints", (getter)Profile_get_breakpoints, NULL,
     "Sorted list of (timestamp, travel_time) breakpoints.", NULL},
    {"period", (getter)Profile_get_period, NULL,
     "Periodic wrap-around duration, or None for non-periodic profiles.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject ProfileType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.PiecewiseLinearProfile",
    .tp_basicsize = sizeof(ProfileObject),
    .tp_dealloc = (destructor)Profile_dealloc,
    .tp_call = Profile_call,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Validated FIFO (non-overtaking) piecewise-linear travel-time profile.",
    .tp_methods = Profile_methods,
    .tp_getset = Profile_getset,
    .tp_new = Profile_new,
};

// =============================================================================
// TurnTable Type (v0.2 Edge-Based Turn Restrictions & Penalties)
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_turn_table table;
} TurnTableObject;

static void TurnTable_dealloc(TurnTableObject *self) {
  bpath_turn_table_free(&self->table);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *TurnTable_new(PyTypeObject *type, PyObject *args,
                               PyObject *kwds) {
  static char *kwlist[] = {"rules", "u_turn_penalty", NULL};
  PyObject *rules_obj = NULL;
  double u_turn_penalty = 0.0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "|Od", kwlist, &rules_obj,
                                   &u_turn_penalty)) {
    return NULL;
  }

  bpath_turn_rule *rules = NULL;
  size_t len = 0;
  if (rules_obj && rules_obj != Py_None) {
    PyObject *fast = PySequence_Fast(
        rules_obj,
        "bpath_py: rules must be a sequence of TurnRule or (u, v, w, penalty) tuples");
    if (!fast) {
      return NULL;
    }
    Py_ssize_t slen = PySequence_Fast_GET_SIZE(fast);
    len = (size_t)slen;
    if (len > 0) {
      rules = (bpath_turn_rule *)malloc(len * sizeof(bpath_turn_rule));
      if (!rules) {
        Py_DECREF(fast);
        return PyErr_NoMemory();
      }
      PyObject **items = PySequence_Fast_ITEMS(fast);
      for (size_t i = 0; i < len; ++i) {
        PyObject *item = items[i];
        PyObject *u_o = NULL, *v_o = NULL, *w_o = NULL, *p_o = NULL;
        int owned = 0;
        if (PyObject_HasAttrString(item, "u") &&
            PyObject_HasAttrString(item, "v") &&
            PyObject_HasAttrString(item, "w") &&
            PyObject_HasAttrString(item, "penalty")) {
          u_o = PyObject_GetAttrString(item, "u");
          v_o = PyObject_GetAttrString(item, "v");
          w_o = PyObject_GetAttrString(item, "w");
          p_o = PyObject_GetAttrString(item, "penalty");
          owned = 1;
        } else {
          PyObject *seq = PySequence_Fast(
              item, "bpath_py: each rule must be TurnRule or (u, v, w, penalty)");
          if (!seq) {
            free(rules);
            Py_DECREF(fast);
            return NULL;
          }
          if (PySequence_Fast_GET_SIZE(seq) != 4) {
            Py_DECREF(seq);
            free(rules);
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError,
                            "bpath_py: each turn rule tuple must have 4 elements (u, v, w, penalty)");
            return NULL;
          }
          u_o = PySequence_Fast_GET_ITEM(seq, 0);
          v_o = PySequence_Fast_GET_ITEM(seq, 1);
          w_o = PySequence_Fast_GET_ITEM(seq, 2);
          p_o = PySequence_Fast_GET_ITEM(seq, 3);
          Py_INCREF(u_o);
          Py_INCREF(v_o);
          Py_INCREF(w_o);
          Py_INCREF(p_o);
          Py_DECREF(seq);
          owned = 1;
        }
        if (!u_o || !v_o || !w_o || !p_o) {
          Py_XDECREF(u_o);
          Py_XDECREF(v_o);
          Py_XDECREF(w_o);
          Py_XDECREF(p_o);
          free(rules);
          Py_DECREF(fast);
          return NULL;
        }
        node_t u = 0, v = 0, w = 0;
        double pen = PyFloat_AsDouble(p_o);
        int ok =
            !(pen == -1.0 && PyErr_Occurred()) &&
            parse_u32_arg(u_o, &u, (uint64_t)(NODE_MAX - 1), "u",
                          PyExc_ValueError) == 0 &&
            parse_u32_arg(v_o, &v, (uint64_t)(NODE_MAX - 1), "v",
                          PyExc_ValueError) == 0 &&
            parse_u32_arg(w_o, &w, (uint64_t)(NODE_MAX - 1), "w",
                          PyExc_ValueError) == 0;
        if (owned) {
          Py_DECREF(u_o);
          Py_DECREF(v_o);
          Py_DECREF(w_o);
          Py_DECREF(p_o);
        }
        if (!ok) {
          free(rules);
          Py_DECREF(fast);
          return NULL;
        }
        rules[i].u = u;
        rules[i].v = v;
        rules[i].w = w;
        rules[i].penalty =
            (isinf(pen) && pen > 0.0) ? WEIGHT_MAX : (weight_t)pen;
      }
    }
    Py_DECREF(fast);
  }

  TurnTableObject *self = (TurnTableObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(rules);
    return NULL;
  }
  memset(&self->table, 0, sizeof(self->table));
  weight_t utp = (isinf(u_turn_penalty) && u_turn_penalty > 0.0)
                     ? WEIGHT_MAX
                     : (weight_t)u_turn_penalty;
  bpath_status st = bpath_turn_table_create(rules, len, utp, &self->table);
  free(rules);
  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static Py_ssize_t TurnTable_len(TurnTableObject *self) {
  return (Py_ssize_t)self->table.len;
}

static PyObject *TurnTable_get_u_turn_penalty(TurnTableObject *self,
                                              void *Py_UNUSED(closure)) {
  return PyFloat_FromDouble((double)self->table.u_turn_penalty);
}

static PyObject *TurnTable_penalty(TurnTableObject *self, PyObject *args) {
  PyObject *u_obj = NULL, *v_obj = NULL, *w_obj = NULL;
  if (!PyArg_ParseTuple(args, "OOO", &u_obj, &v_obj, &w_obj)) {
    return NULL;
  }
  node_t u = 0, v = 0, w = 0;
  if (parse_u32_arg(u_obj, &u, (uint64_t)(NODE_MAX - 1), "u",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(v_obj, &v, (uint64_t)(NODE_MAX - 1), "v",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(w_obj, &w, (uint64_t)(NODE_MAX - 1), "w",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  return PyFloat_FromDouble((double)bpath_turn_table_penalty(&self->table, u, v, w));
}

static PySequenceMethods TurnTable_as_sequence = {
    .sq_length = (lenfunc)TurnTable_len,
};

static PyMethodDef TurnTable_methods[] = {
    {"penalty", (PyCFunction)TurnTable_penalty, METH_VARARGS,
     "Look up the turn penalty for transitioning (u -> v) -> (v -> w)."},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef TurnTable_getset[] = {
    {"u_turn_penalty", (getter)TurnTable_get_u_turn_penalty, NULL,
     "Global U-turn (u -> v -> u) penalty.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject TurnTableType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.TurnTable",
    .tp_basicsize = sizeof(TurnTableObject),
    .tp_dealloc = (destructor)TurnTable_dealloc,
    .tp_as_sequence = &TurnTable_as_sequence,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Sorted intersection turn-restriction & penalty table with L1 (u, v) filter.",
    .tp_methods = TurnTable_methods,
    .tp_getset = TurnTable_getset,
    .tp_new = TurnTable_new,
};

// =============================================================================
// Forward declarations for CsrGraph / BiCsrGraph / Landmarks
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  bpath_workspace *default_ws;
  bpath_entry *default_buf;
  node_t *default_path_buf;
  size_t default_path_cap;
} CsrGraphObject;

typedef struct {
  PyObject_HEAD
  bpath_bi_graph bg;
  CsrGraphObject *fwd_owner;
} BiCsrGraphObject;

typedef struct {
  PyObject_HEAD
  bpath_landmarks lm;
} LandmarksObject;

static PyTypeObject CsrGraphType;
static PyTypeObject BiCsrGraphType;
static PyTypeObject LandmarksType;

static int CsrGraph_ensure_default_path_buf(CsrGraphObject *self, size_t need) {
  if (need <= self->default_path_cap) {
    return 0;
  }
  node_t *nb =
      (node_t *)realloc(self->default_path_buf, need * sizeof(node_t));
  if (!nb) {
    PyErr_NoMemory();
    return -1;
  }
  self->default_path_buf = nb;
  self->default_path_cap = need;
  return 0;
}

static int resolve_workspace_full(CsrGraphObject *self, PyObject *ws_obj,
                                  bpath_workspace **out_ws,
                                  bpath_entry **out_sp_buf,
                                  node_t **out_path_buf, size_t path_need) {
  if (ws_obj == NULL || ws_obj == Py_None) {
    *out_ws = self->default_ws;
    if (out_sp_buf) {
      *out_sp_buf = self->default_buf;
    }
    if (out_path_buf) {
      if (path_need > 0) {
        if (CsrGraph_ensure_default_path_buf(self, path_need) < 0) {
          return -1;
        }
        *out_path_buf = self->default_path_buf;
      } else {
        *out_path_buf = NULL;
      }
    }
    return 0;
  }
  if (!PyObject_TypeCheck(ws_obj, &WorkspaceType)) {
    PyErr_SetString(PyExc_TypeError,
                    "bpath_py: workspace must be a bpath_py.Workspace instance or None");
    return -1;
  }
  WorkspaceObject *w = (WorkspaceObject *)ws_obj;
  if (out_sp_buf && self->g.n > 0) {
    if (Workspace_ensure_sp_buf(w, (size_t)self->g.n) < 0) {
      return -1;
    }
    *out_sp_buf = w->sp_buf;
  } else if (out_sp_buf) {
    *out_sp_buf = NULL;
  }
  if (out_path_buf && path_need > 0) {
    if (Workspace_ensure_path_buf(w, path_need) < 0) {
      return -1;
    }
    *out_path_buf = w->path_buf;
  } else if (out_path_buf) {
    *out_path_buf = NULL;
  }
  *out_ws = w->ws;
  return 0;
}

// =============================================================================
// Landmarks Type (v0.2 ALT Precomputation)
// =============================================================================

static void Landmarks_dealloc(LandmarksObject *self) {
  bpath_landmarks_free(&self->lm);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *Landmarks_build(PyTypeObject *type, PyObject *args) {
  PyObject *bi_obj = NULL, *k_obj = NULL, *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &bi_obj, &k_obj, &ws_obj)) {
    return NULL;
  }
  if (!PyObject_TypeCheck(bi_obj, &BiCsrGraphType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected BiCsrGraph");
    return NULL;
  }
  BiCsrGraphObject *bi = (BiCsrGraphObject *)bi_obj;
  node_t k = 0;
  if (parse_u32_arg(k_obj, &k, (uint64_t)(NODE_MAX - 1), "k",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }
  bpath_workspace *ws = NULL;
  if (resolve_workspace_full(bi->fwd_owner, ws_obj, &ws, NULL, NULL, 0) < 0) {
    return NULL;
  }

  LandmarksObject *self = (LandmarksObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  memset(&self->lm, 0, sizeof(self->lm));

  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_landmarks_build_ws(ws, &bi->bg, k, &self->lm);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static PyObject *Landmarks_num_nodes(LandmarksObject *self,
                                     PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->lm.n);
}

static PyObject *Landmarks_num_landmarks(LandmarksObject *self,
                                         PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->lm.k);
}

static PyObject *Landmarks_selected_bytes(LandmarksObject *self,
                                          PyObject *Py_UNUSED(ignored)) {
  PyObject *ba =
      PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)self->lm.k * 4);
  if (!ba) {
    return NULL;
  }
  if (self->lm.k > 0 && self->lm.selected) {
    memcpy(PyByteArray_AS_STRING(ba), self->lm.selected,
           (size_t)self->lm.k * sizeof(uint32_t));
  }
  return ba;
}

static PyObject *Landmarks_heuristic_forward(LandmarksObject *self,
                                             PyObject *args) {
  PyObject *u_obj = NULL, *g_obj = NULL;
  if (!PyArg_ParseTuple(args, "OO", &u_obj, &g_obj)) {
    return NULL;
  }
  node_t u = 0, goal = 0;
  if (parse_u32_arg(u_obj, &u, (uint64_t)(NODE_MAX - 1), "u",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(g_obj, &goal, (uint64_t)(NODE_MAX - 1), "goal",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  return PyFloat_FromDouble(
      bpath_landmarks_heuristic_forward(&self->lm, u, goal));
}

static PyObject *Landmarks_heuristic_backward(LandmarksObject *self,
                                              PyObject *args) {
  PyObject *s_obj = NULL, *u_obj = NULL;
  if (!PyArg_ParseTuple(args, "OO", &s_obj, &u_obj)) {
    return NULL;
  }
  node_t start = 0, u = 0;
  if (parse_u32_arg(s_obj, &start, (uint64_t)(NODE_MAX - 1), "start",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(u_obj, &u, (uint64_t)(NODE_MAX - 1), "u",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  return PyFloat_FromDouble(
      bpath_landmarks_heuristic_backward(&self->lm, start, u));
}

static PyMethodDef Landmarks_methods[] = {
    {"build", (PyCFunction)Landmarks_build, METH_VARARGS | METH_CLASS,
     "Build ALT peripheral landmarks from a BiCsrGraph (GIL released)."},
    {"num_nodes", (PyCFunction)Landmarks_num_nodes, METH_NOARGS,
     "Graph vertex count."},
    {"num_landmarks", (PyCFunction)Landmarks_num_landmarks, METH_NOARGS,
     "Number of precomputed landmarks."},
    {"selected_bytes", (PyCFunction)Landmarks_selected_bytes, METH_NOARGS,
     "Raw uint32 bytearray of selected landmark vertex IDs."},
    {"heuristic_forward", (PyCFunction)Landmarks_heuristic_forward,
     METH_VARARGS, "Consistent forward lower bound h_f(u) <= dist(u, goal)."},
    {"heuristic_backward", (PyCFunction)Landmarks_heuristic_backward,
     METH_VARARGS, "Consistent backward lower bound h_b(u) <= dist(start, u)."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject LandmarksType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.Landmarks",
    .tp_basicsize = sizeof(LandmarksObject),
    .tp_dealloc = (destructor)Landmarks_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Precomputed ALT (A*, Landmarks, Triangle inequality) tables.",
    .tp_methods = Landmarks_methods,
};

// =============================================================================
// Callbacks for A* and Time-Dependent Routing
// =============================================================================

typedef struct {
  const weight_t *arr;
  node_t n;
} AstarArrayCtx;

static weight_t astar_array_cb(node_t u, void *user_ctx) {
  const AstarArrayCtx *ctx = (const AstarArrayCtx *)user_ctx;
  return (u < ctx->n) ? ctx->arr[u] : (weight_t)0.0;
}

typedef struct {
  PyObject *fn;
  int py_err;
} AstarPyCtx;

static weight_t astar_py_cb(node_t u, void *user_ctx) {
  AstarPyCtx *ctx = (AstarPyCtx *)user_ctx;
  if (ctx->py_err) {
    return (weight_t)0.0;
  }
  PyObject *arg = PyLong_FromUnsignedLong((unsigned long)u);
  if (!arg) {
    ctx->py_err = 1;
    return (weight_t)0.0;
  }
  PyObject *res = PyObject_CallOneArg(ctx->fn, arg);
  Py_DECREF(arg);
  if (!res) {
    ctx->py_err = 1;
    return (weight_t)0.0;
  }
  double val = PyFloat_AsDouble(res);
  Py_DECREF(res);
  if (val == -1.0 && PyErr_Occurred()) {
    ctx->py_err = 1;
    return (weight_t)0.0;
  }
  return (weight_t)val;
}

typedef struct {
  const bpath_graph *g;
  const bpath_profile *uniform_prof;
  const bpath_profile **per_arc;
  PyObject **owned_refs;
  size_t n_owned;
} TdProfilesCtx;

static weight_t td_profiles_cb(node_t arc_idx, weight_t depart_t,
                               void *user_ctx) {
  const TdProfilesCtx *ctx = (const TdProfilesCtx *)user_ctx;
  if (ctx->uniform_prof) {
    return (weight_t)bpath_profile_eval(ctx->uniform_prof, (double)depart_t);
  }
  const bpath_profile *p = ctx->per_arc[arc_idx];
  if (p) {
    return (weight_t)bpath_profile_eval(p, (double)depart_t);
  }
  return ctx->g->edges[arc_idx].w;
}

static void td_profiles_ctx_cleanup(TdProfilesCtx *ctx) {
  if (ctx->owned_refs) {
    for (size_t i = 0; i < ctx->n_owned; ++i) {
      Py_XDECREF(ctx->owned_refs[i]);
    }
    free(ctx->owned_refs);
    ctx->owned_refs = NULL;
    ctx->n_owned = 0;
  }
  free(ctx->per_arc);
  ctx->per_arc = NULL;
  ctx->uniform_prof = NULL;
}

static int prepare_td_profiles(const bpath_graph *g, PyObject *tt_obj,
                               TdProfilesCtx *ctx) {
  memset(ctx, 0, sizeof(*ctx));
  ctx->g = g;

  if (PyObject_TypeCheck(tt_obj, &ProfileType)) {
    ctx->owned_refs = (PyObject **)malloc(sizeof(PyObject *));
    if (!ctx->owned_refs) {
      PyErr_NoMemory();
      return -1;
    }
    Py_INCREF(tt_obj);
    ctx->owned_refs[0] = tt_obj;
    ctx->n_owned = 1;
    ctx->uniform_prof = &((ProfileObject *)tt_obj)->prof;
    return 0;
  }

  size_t m = (size_t)g->m;
  if (PyDict_Check(tt_obj)) {
    ctx->per_arc =
        m > 0 ? (const bpath_profile **)calloc(m, sizeof(const bpath_profile *))
              : NULL;
    if (m > 0 && !ctx->per_arc) {
      PyErr_NoMemory();
      return -1;
    }
    Py_ssize_t dict_len = PyDict_Size(tt_obj);
    if (dict_len == 0) {
      return 0;
    }
    ctx->owned_refs =
        (PyObject **)calloc((size_t)dict_len, sizeof(PyObject *));
    if (!ctx->owned_refs) {
      td_profiles_ctx_cleanup(ctx);
      PyErr_NoMemory();
      return -1;
    }
    PyObject *key = NULL, *val = NULL;
    Py_ssize_t pos = 0;
    while (PyDict_Next(tt_obj, &pos, &key, &val)) {
      node_t arc_idx = 0;
      if (parse_u32_arg(key, &arc_idx, (uint64_t)(NODE_MAX - 1), "arc_idx",
                        PyExc_ValueError) < 0) {
        td_profiles_ctx_cleanup(ctx);
        return -1;
      }
      if ((size_t)arc_idx >= m) {
        td_profiles_ctx_cleanup(ctx);
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: profile arc_idx out of bounds [0, num_arcs)");
        return -1;
      }
      if (val == Py_None) {
        continue;
      }
      if (!PyObject_TypeCheck(val, &ProfileType)) {
        td_profiles_ctx_cleanup(ctx);
        PyErr_SetString(
            PyExc_TypeError,
            "bpath_py: profile mapping values must be PiecewiseLinearProfile or None");
        return -1;
      }
      Py_INCREF(val);
      ctx->owned_refs[ctx->n_owned++] = val;
      ctx->per_arc[arc_idx] = &((ProfileObject *)val)->prof;
    }
    return 0;
  }

  PyObject *fast = PySequence_Fast(
      tt_obj,
      "bpath_py: travel_time must be a callable, PiecewiseLinearProfile, dict, or sequence");
  if (!fast) {
    return -1;
  }
  Py_ssize_t slen = PySequence_Fast_GET_SIZE(fast);
  if ((size_t)slen != m) {
    Py_DECREF(fast);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: travel_time profile sequence length must equal num_arcs");
    return -1;
  }
  if (m > 0) {
    ctx->per_arc =
        (const bpath_profile **)calloc(m, sizeof(const bpath_profile *));
    ctx->owned_refs = (PyObject **)calloc(m, sizeof(PyObject *));
    if (!ctx->per_arc || !ctx->owned_refs) {
      Py_DECREF(fast);
      td_profiles_ctx_cleanup(ctx);
      PyErr_NoMemory();
      return -1;
    }
    PyObject **items = PySequence_Fast_ITEMS(fast);
    for (size_t i = 0; i < m; ++i) {
      PyObject *item = items[i];
      if (item == Py_None) {
        continue;
      }
      if (!PyObject_TypeCheck(item, &ProfileType)) {
        Py_DECREF(fast);
        td_profiles_ctx_cleanup(ctx);
        PyErr_SetString(
            PyExc_TypeError,
            "bpath_py: travel_time sequence elements must be PiecewiseLinearProfile or None");
        return -1;
      }
      Py_INCREF(item);
      ctx->owned_refs[ctx->n_owned++] = item;
      ctx->per_arc[i] = &((ProfileObject *)item)->prof;
    }
  }
  Py_DECREF(fast);
  return 0;
}

typedef struct {
  PyObject *fn;
  int py_err;
} TdPyCtx;

static weight_t td_py_cb(node_t arc_idx, weight_t depart_t, void *user_ctx) {
  TdPyCtx *ctx = (TdPyCtx *)user_ctx;
  if (ctx->py_err) {
    return (weight_t)NAN;
  }
  PyObject *args[2];
  args[0] = PyLong_FromUnsignedLong((unsigned long)arc_idx);
  args[1] = PyFloat_FromDouble((double)depart_t);
  if (!args[0] || !args[1]) {
    Py_XDECREF(args[0]);
    Py_XDECREF(args[1]);
    ctx->py_err = 1;
    return (weight_t)NAN;
  }
  PyObject *res = PyObject_Vectorcall(ctx->fn, args, 2, NULL);
  Py_DECREF(args[0]);
  Py_DECREF(args[1]);
  if (!res) {
    ctx->py_err = 1;
    return (weight_t)NAN;
  }
  double val = PyFloat_AsDouble(res);
  Py_DECREF(res);
  if (val == -1.0 && PyErr_Occurred()) {
    ctx->py_err = 1;
    return (weight_t)NAN;
  }
  return (weight_t)val;
}

// =============================================================================
// CsrGraph Type
// =============================================================================

static void CsrGraph_dealloc(CsrGraphObject *self) {
  free(self->g.offset);
  free(self->g.edges);
  self->g.offset = NULL;
  self->g.edges = NULL;
  if (self->default_ws) {
    bpath_workspace_destroy(self->default_ws);
    self->default_ws = NULL;
  }
  free(self->default_buf);
  self->default_buf = NULL;
  free(self->default_path_buf);
  self->default_path_buf = NULL;
  self->default_path_cap = 0;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// CsrGraph.from_csr_buffers(n, offset_buf, targets_buf, weights_buf)
static PyObject *CsrGraph_from_csr_buffers(PyTypeObject *type, PyObject *args) {
  PyObject *n_obj = NULL, *off_obj = NULL, *tgt_obj = NULL, *w_obj = NULL;
  if (!PyArg_ParseTuple(args, "OOOO", &n_obj, &off_obj, &tgt_obj, &w_obj)) {
    return NULL;
  }
  node_t n = 0;
  if (parse_u32_arg(n_obj, &n, (uint64_t)(NODE_MAX - 2), "n",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }

  node_t *offset = NULL, *targets = NULL;
  weight_t *weights = NULL;
  size_t off_len = 0, tgt_len = 0, w_len = 0;

  if (read_u32_buffer(off_obj, &offset, &off_len) < 0) {
    return NULL;
  }
  if (off_len != (size_t)n + 1 || offset[0] != 0) {
    free(offset);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: offset buffer must have length n + 1 with offset[0] == 0");
    return NULL;
  }
  for (size_t i = 0; i < (size_t)n; ++i) {
    if (offset[i] > offset[i + 1]) {
      free(offset);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: offset buffer must be non-decreasing");
      return NULL;
    }
  }
  node_t m = offset[n];

  if (read_u32_buffer(tgt_obj, &targets, &tgt_len) < 0) {
    free(offset);
    return NULL;
  }
  if (read_f64_buffer(w_obj, &weights, &w_len) < 0) {
    free(offset);
    free(targets);
    return NULL;
  }
  if (tgt_len != (size_t)m || w_len != (size_t)m) {
    free(offset);
    free(targets);
    free(weights);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: targets and weights lengths must equal offset[n]");
    return NULL;
  }

  Edge *edges = m > 0 ? (Edge *)malloc((size_t)m * sizeof(Edge)) : NULL;
  if (m > 0 && !edges) {
    free(offset);
    free(targets);
    free(weights);
    return PyErr_NoMemory();
  }

  double sum_w = 0.0;
  for (node_t i = 0; i < m; ++i) {
    node_t v = targets[i];
    weight_t w = weights[i];
    if (v >= n) {
      free(edges);
      free(offset);
      free(targets);
      free(weights);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: edge target out of bounds [0, n)");
      return NULL;
    }
    if (isnan(w) || isinf(w) || w < 0.0) {
      free(edges);
      free(offset);
      free(targets);
      free(weights);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: edge weights must be finite and non-negative");
      return NULL;
    }
    edges[i].v = v;
    edges[i].w = w;
    sum_w += (double)w;
  }
  free(targets);
  free(weights);

  CsrGraphObject *self = (CsrGraphObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(edges);
    free(offset);
    return NULL;
  }
  self->g.n = n;
  self->g.m = m;
  self->g.offset = offset;
  self->g.edges = edges;
  self->g.mean_weight = m > 0 ? (weight_t)(sum_w / (double)m) : 0.0;
  self->default_ws = bpath_workspace_create();
  self->default_buf =
      n > 0 ? (bpath_entry *)malloc((size_t)n * sizeof(bpath_entry)) : NULL;
  self->default_path_buf = NULL;
  self->default_path_cap = 0;
  if (!self->default_ws || (n > 0 && !self->default_buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

// CsrGraph.from_edge_buffers(n, u_buf, v_buf, w_buf, directed=True)
static PyObject *CsrGraph_from_edge_buffers(PyTypeObject *type, PyObject *args) {
  PyObject *n_obj = NULL, *u_obj = NULL, *v_obj = NULL, *w_obj = NULL;
  int directed = 1;
  if (!PyArg_ParseTuple(args, "OOOO|p", &n_obj, &u_obj, &v_obj, &w_obj,
                        &directed)) {
    return NULL;
  }
  node_t n = 0;
  if (parse_u32_arg(n_obj, &n, (uint64_t)(NODE_MAX - 2), "n",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }

  node_t *us = NULL, *vs = NULL;
  weight_t *ws = NULL;
  size_t nu = 0, nv = 0, nw = 0;
  if (read_u32_buffer(u_obj, &us, &nu) < 0) {
    return NULL;
  }
  if (read_u32_buffer(v_obj, &vs, &nv) < 0) {
    free(us);
    return NULL;
  }
  if (read_f64_buffer(w_obj, &ws, &nw) < 0) {
    free(us);
    free(vs);
    return NULL;
  }
  if (nu != nv || nu != nw) {
    free(us);
    free(vs);
    free(ws);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: u, v, w buffers must have equal length");
    return NULL;
  }

  if ((!directed && nu > (size_t)(NODE_MAX - 2) / 2u) ||
      (directed && nu >= (size_t)(NODE_MAX - 1))) {
    free(us);
    free(vs);
    free(ws);
    PyErr_SetString(PyExc_OverflowError,
                    "bpath_py: directed arc count exceeds uint32");
    return NULL;
  }
  size_t total_m = directed ? nu : nu * 2u;

  node_t *offset = (node_t *)calloc((size_t)n + 1, sizeof(node_t));
  node_t *cursor = n > 0 ? (node_t *)malloc((size_t)n * sizeof(node_t)) : NULL;
  Edge *edges = total_m > 0 ? (Edge *)malloc(total_m * sizeof(Edge)) : NULL;
  if (!offset || (n > 0 && !cursor) || (total_m > 0 && !edges)) {
    free(us);
    free(vs);
    free(ws);
    free(offset);
    free(cursor);
    free(edges);
    return PyErr_NoMemory();
  }

  double sum_w = 0.0;
  for (size_t i = 0; i < nu; ++i) {
    node_t u = us[i], v = vs[i];
    weight_t w = ws[i];
    if (u >= n || v >= n) {
      free(us);
      free(vs);
      free(ws);
      free(offset);
      free(cursor);
      free(edges);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: edge vertex out of bounds [0, n)");
      return NULL;
    }
    if (isnan(w) || isinf(w) || w < 0.0) {
      free(us);
      free(vs);
      free(ws);
      free(offset);
      free(cursor);
      free(edges);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: edge weights must be finite and non-negative");
      return NULL;
    }
    offset[u + 1]++;
    sum_w += (double)w;
    if (!directed) {
      offset[v + 1]++;
      sum_w += (double)w;
    }
  }

  for (node_t u = 0; u < n; ++u) {
    offset[u + 1] += offset[u];
    cursor[u] = offset[u];
  }

  for (size_t i = 0; i < nu; ++i) {
    node_t u = us[i], v = vs[i];
    weight_t w = ws[i];
    node_t pu = cursor[u]++;
    edges[pu].v = v;
    edges[pu].w = w;
    if (!directed) {
      node_t pv = cursor[v]++;
      edges[pv].v = u;
      edges[pv].w = w;
    }
  }

  free(us);
  free(vs);
  free(ws);
  free(cursor);

  CsrGraphObject *self = (CsrGraphObject *)type->tp_alloc(type, 0);
  if (!self) {
    free(offset);
    free(edges);
    return NULL;
  }
  self->g.n = n;
  self->g.m = (node_t)total_m;
  self->g.offset = offset;
  self->g.edges = edges;
  self->g.mean_weight = total_m > 0 ? (weight_t)(sum_w / (double)total_m) : 0.0;
  self->default_ws = bpath_workspace_create();
  self->default_buf =
      n > 0 ? (bpath_entry *)malloc((size_t)n * sizeof(bpath_entry)) : NULL;
  self->default_path_buf = NULL;
  self->default_path_cap = 0;
  if (!self->default_ws || (n > 0 && !self->default_buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

// g.solve_into(seeds, seed_d_or_none, budget, exclusive, max_settled,
//              targets_or_none, stop_any, stop_all, exec_code,
//              d_out_buf, pr_out_or_none, root_out_or_none,
//              workspace_or_none=None, kernel_code=0)
static PyObject *CsrGraph_solve_into(CsrGraphObject *self, PyObject *args) {
  PyObject *seeds_obj = NULL, *seed_d_obj = Py_None, *targets_obj = Py_None;
  PyObject *max_settled_obj = NULL;
  PyObject *d_out_obj = NULL, *pr_out_obj = Py_None, *root_out_obj = Py_None;
  PyObject *ws_obj = Py_None;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, stop_any = 0, stop_all = 0, exec_code = 0, kernel_code = 0;

  if (!PyArg_ParseTuple(args, "OOdpOOppiOOO|Oi", &seeds_obj, &seed_d_obj,
                        &budget, &exclusive, &max_settled_obj, &targets_obj,
                        &stop_any, &stop_all, &exec_code, &d_out_obj,
                        &pr_out_obj, &root_out_obj, &ws_obj, &kernel_code)) {
    return NULL;
  }

  node_t max_settled = 0;
  if (parse_u32_arg(max_settled_obj, &max_settled, (uint64_t)NODE_MAX,
                    "max_settled", PyExc_OverflowError) < 0) {
    return NULL;
  }
  if (stop_any && stop_all) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: stop_any and stop_all are mutually exclusive");
    return NULL;
  }

  bpath_workspace *ws = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, NULL, 0) < 0) {
    return NULL;
  }

  node_t *seeds = NULL, *targets = NULL;
  weight_t *seed_d = NULL;
  size_t n_seeds = 0, n_sd = 0, n_targets = 0;

  if (read_u32_buffer(seeds_obj, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds >= (size_t)NODE_MAX) {
    free(seeds);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: seeds length exceeds uint32");
    return NULL;
  }
  if (seed_d_obj != Py_None) {
    if (read_f64_buffer(seed_d_obj, &seed_d, &n_sd) < 0) {
      free(seeds);
      return NULL;
    }
    if (n_sd != n_seeds) {
      free(seeds);
      free(seed_d);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: seed_d length must match seeds length");
      return NULL;
    }
  }
  if (targets_obj != Py_None) {
    if (read_u32_buffer(targets_obj, &targets, &n_targets) < 0) {
      free(seeds);
      free(seed_d);
      return NULL;
    }
    if (n_targets >= (size_t)NODE_MAX) {
      free(seeds);
      free(seed_d);
      free(targets);
      PyErr_SetString(PyExc_OverflowError,
                      "bpath_py: targets length exceeds uint32");
      return NULL;
    }
  }

  Py_buffer d_view, pr_view, root_view;
  memset(&d_view, 0, sizeof(d_view));
  memset(&pr_view, 0, sizeof(pr_view));
  memset(&root_view, 0, sizeof(root_view));
  int has_pr = (pr_out_obj != Py_None);
  int has_root = (root_out_obj != Py_None);

  if (PyObject_GetBuffer(d_out_obj, &d_view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    free(seeds);
    free(seed_d);
    free(targets);
    return NULL;
  }
  if (check_writable_f64_buf(&d_view, "d_out") < 0) {
    PyBuffer_Release(&d_view);
    free(seeds);
    free(seed_d);
    free(targets);
    return NULL;
  }
  if ((size_t)d_view.len < (size_t)self->g.n * sizeof(weight_t)) {
    PyBuffer_Release(&d_view);
    free(seeds);
    free(seed_d);
    free(targets);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: d_out buffer too small (need n * 8 bytes)");
    return NULL;
  }

  if (has_pr) {
    if (PyObject_GetBuffer(pr_out_obj, &pr_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      return NULL;
    }
    if (check_writable_u32_buf(&pr_view, "pr_out") < 0) {
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      return NULL;
    }
    if ((size_t)pr_view.len < (size_t)self->g.n * sizeof(node_t)) {
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: pr_out buffer too small (need n * 4 bytes)");
      return NULL;
    }
  }

  if (has_root) {
    if (PyObject_GetBuffer(root_out_obj, &root_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      if (has_pr) PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      return NULL;
    }
    if (check_writable_u32_buf(&root_view, "root_out") < 0) {
      PyBuffer_Release(&root_view);
      if (has_pr) PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      return NULL;
    }
    if ((size_t)root_view.len < (size_t)self->g.n * sizeof(node_t)) {
      PyBuffer_Release(&root_view);
      if (has_pr) PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      free(seed_d);
      free(targets);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: root_out buffer too small (need n * 4 bytes)");
      return NULL;
    }
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  opts.max_settled = max_settled;
  opts.targets = targets;
  opts.len_targets = (node_t)n_targets;
  opts.flags = exec_flag_from_int(exec_code) | kernel_flag_from_int(kernel_code);
  if (exclusive) opts.flags |= BPATH_BOUND_EXCLUSIVE;
  if (n_targets > 0) {
    if (stop_any) opts.flags |= BPATH_STOP_ANY_TARGET;
    else if (stop_all) opts.flags |= BPATH_STOP_ALL_TARGETS;
  }

  weight_t *d_ptr = (weight_t *)d_view.buf;
  node_t *pr_ptr = has_pr ? (node_t *)pr_view.buf : NULL;
  node_t *rt_ptr = has_root ? (node_t *)root_view.buf : NULL;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_solve_ws(ws, &self->g, seeds, seed_d, (node_t)n_seeds, &opts,
                      d_ptr, pr_ptr, rt_ptr, &res);
  Py_END_ALLOW_THREADS

  if (has_root) PyBuffer_Release(&root_view);
  if (has_pr) PyBuffer_Release(&pr_view);
  PyBuffer_Release(&d_view);
  free(seeds);
  free(seed_d);
  free(targets);

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }

  return Py_BuildValue("(kdsO)", (unsigned long)res.settled_count,
                       (double)res.boundary,
                       bpath_executor_str(res.executor_used),
                       res.early_stopped ? Py_True : Py_False);
}

// g.query_sparse_raw(seeds, seed_d_or_none, budget, exclusive, max_settled,
//                    targets_or_none, stop_any, stop_all, exec_code,
//                    workspace_or_none=None, kernel_code=0)
static PyObject *CsrGraph_query_sparse_raw(CsrGraphObject *self, PyObject *args) {
  PyObject *seeds_obj = NULL, *seed_d_obj = Py_None, *targets_obj = Py_None;
  PyObject *max_settled_obj = NULL;
  PyObject *ws_obj = Py_None;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, stop_any = 0, stop_all = 0, exec_code = 0, kernel_code = 0;

  if (!PyArg_ParseTuple(args, "OOdpOOppi|Oi", &seeds_obj, &seed_d_obj, &budget,
                        &exclusive, &max_settled_obj, &targets_obj, &stop_any,
                        &stop_all, &exec_code, &ws_obj, &kernel_code)) {
    return NULL;
  }

  node_t max_settled = 0;
  if (parse_u32_arg(max_settled_obj, &max_settled, (uint64_t)NODE_MAX,
                    "max_settled", PyExc_OverflowError) < 0) {
    return NULL;
  }
  if (stop_any && stop_all) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: stop_any and stop_all are mutually exclusive");
    return NULL;
  }

  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, &buf, NULL, 0) < 0) {
    return NULL;
  }

  node_t *seeds = NULL, *targets = NULL;
  weight_t *seed_d = NULL;
  size_t n_seeds = 0, n_sd = 0, n_targets = 0;

  if (read_u32_buffer(seeds_obj, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds >= (size_t)NODE_MAX) {
    free(seeds);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: seeds length exceeds uint32");
    return NULL;
  }
  if (seed_d_obj != Py_None) {
    if (read_f64_buffer(seed_d_obj, &seed_d, &n_sd) < 0) {
      free(seeds);
      return NULL;
    }
    if (n_sd != n_seeds) {
      free(seeds);
      free(seed_d);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: seed_d length must match seeds length");
      return NULL;
    }
  }
  if (targets_obj != Py_None) {
    if (read_u32_buffer(targets_obj, &targets, &n_targets) < 0) {
      free(seeds);
      free(seed_d);
      return NULL;
    }
    if (n_targets >= (size_t)NODE_MAX) {
      free(seeds);
      free(seed_d);
      free(targets);
      PyErr_SetString(PyExc_OverflowError,
                      "bpath_py: targets length exceeds uint32");
      return NULL;
    }
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  opts.max_settled = max_settled;
  opts.targets = targets;
  opts.len_targets = (node_t)n_targets;
  opts.flags = exec_flag_from_int(exec_code) | kernel_flag_from_int(kernel_code);
  if (exclusive) opts.flags |= BPATH_BOUND_EXCLUSIVE;
  if (n_targets > 0) {
    if (stop_any) opts.flags |= BPATH_STOP_ANY_TARGET;
    else if (stop_all) opts.flags |= BPATH_STOP_ALL_TARGETS;
  }

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, seeds, seed_d, (node_t)n_seeds, &opts,
                             buf, self->g.n, &n_settled, &res);
  Py_END_ALLOW_THREADS

  free(seeds);
  free(seed_d);
  free(targets);

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }

  PyObject *v_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *pr_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *rt_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *d_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 8);
  if (!v_ba || !pr_ba || !rt_ba || !d_ba) {
    Py_XDECREF(v_ba);
    Py_XDECREF(pr_ba);
    Py_XDECREF(rt_ba);
    Py_XDECREF(d_ba);
    return NULL;
  }

  uint32_t *vp = (uint32_t *)PyByteArray_AS_STRING(v_ba);
  uint32_t *pp = (uint32_t *)PyByteArray_AS_STRING(pr_ba);
  uint32_t *rp = (uint32_t *)PyByteArray_AS_STRING(rt_ba);
  double *dp = (double *)PyByteArray_AS_STRING(d_ba);

  if (buf && n_settled > 0) {
    for (node_t i = 0; i < n_settled; ++i) {
      vp[i] = (uint32_t)buf[i].v;
      pp[i] = (uint32_t)buf[i].pr;
      rp[i] = (uint32_t)buf[i].root;
      dp[i] = (double)buf[i].d;
    }
  }

  return Py_BuildValue("(NNNNkdsO)", v_ba, pr_ba, rt_ba, d_ba,
                       (unsigned long)res.settled_count, (double)res.boundary,
                       bpath_executor_str(res.executor_used),
                       res.early_stopped ? Py_True : Py_False);
}

// g.shortest_path_p2p(src, tgt, workspace_or_none=None) -> (cost, path_u32_ba) or None
static PyObject *CsrGraph_shortest_path_p2p(CsrGraphObject *self,
                                            PyObject *args) {
  PyObject *src_obj = NULL, *tgt_obj = NULL;
  PyObject *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &src_obj, &tgt_obj, &ws_obj)) {
    return NULL;
  }
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->g.n || tgt >= self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->g.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_ws(ws, &self->g, src, tgt, path_buf, self->g.n,
                              &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

// g.shortest_path_astar_raw(src, tgt, heuristic_or_buf, workspace_or_none=None)
static PyObject *CsrGraph_shortest_path_astar_raw(CsrGraphObject *self,
                                                  PyObject *args) {
  PyObject *src_obj = NULL, *tgt_obj = NULL, *h_obj = NULL;
  PyObject *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &src_obj, &tgt_obj, &h_obj, &ws_obj)) {
    return NULL;
  }
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->g.n || tgt >= self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->g.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;

  if (PyCallable_Check(h_obj)) {
    AstarPyCtx ctx = {h_obj, 0};
    st = bpath_shortest_path_astar_ws(ws, &self->g, src, tgt, astar_py_cb, &ctx,
                                      path_buf, self->g.n, &pres);
    if (ctx.py_err) {
      return NULL;
    }
  } else {
    weight_t *h_arr = NULL;
    size_t h_len = 0;
    if (read_f64_buffer(h_obj, &h_arr, &h_len) < 0) {
      return NULL;
    }
    if (h_len != (size_t)self->g.n) {
      free(h_arr);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: heuristic array length must equal num_nodes");
      return NULL;
    }
    AstarArrayCtx ctx = {h_arr, self->g.n};
    Py_BEGIN_ALLOW_THREADS
    st = bpath_shortest_path_astar_ws(ws, &self->g, src, tgt, astar_array_cb,
                                      &ctx, path_buf, self->g.n, &pres);
    Py_END_ALLOW_THREADS
    free(h_arr);
  }

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

// g.shortest_path_alt_raw(landmarks, src, tgt, workspace_or_none=None)
static PyObject *CsrGraph_shortest_path_alt_raw(CsrGraphObject *self,
                                                PyObject *args) {
  PyObject *lm_obj = NULL, *src_obj = NULL, *tgt_obj = NULL;
  PyObject *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &lm_obj, &src_obj, &tgt_obj, &ws_obj)) {
    return NULL;
  }
  if (!PyObject_TypeCheck(lm_obj, &LandmarksType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected Landmarks instance");
    return NULL;
  }
  LandmarksObject *lm = (LandmarksObject *)lm_obj;
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->g.n || tgt >= self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->g.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_alt_ws(ws, &self->g, &lm->lm, src, tgt, path_buf,
                                  self->g.n, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

// g.solve_time_dependent_into(seeds, departure_time, travel_time,
//                             d_out, pr_out_or_none, workspace_or_none=None)
static PyObject *CsrGraph_solve_time_dependent_into(CsrGraphObject *self,
                                                    PyObject *args) {
  PyObject *seeds_obj = NULL, *tt_obj = NULL, *d_out_obj = NULL;
  PyObject *pr_out_obj = Py_None, *ws_obj = Py_None;
  double departure_time = 0.0;
  if (!PyArg_ParseTuple(args, "OdOOO|O", &seeds_obj, &departure_time, &tt_obj,
                        &d_out_obj, &pr_out_obj, &ws_obj)) {
    return NULL;
  }

  bpath_workspace *ws = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, NULL, 0) < 0) {
    return NULL;
  }

  node_t *seeds = NULL;
  size_t n_seeds = 0;
  if (read_u32_buffer(seeds_obj, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds >= (size_t)NODE_MAX) {
    free(seeds);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: seeds length exceeds uint32");
    return NULL;
  }

  Py_buffer d_view, pr_view;
  memset(&d_view, 0, sizeof(d_view));
  memset(&pr_view, 0, sizeof(pr_view));
  int has_pr = (pr_out_obj != Py_None);

  if (PyObject_GetBuffer(d_out_obj, &d_view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    free(seeds);
    return NULL;
  }
  if (check_writable_f64_buf(&d_view, "d_out") < 0 ||
      (size_t)d_view.len < (size_t)self->g.n * sizeof(weight_t)) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: d_out buffer too small (need n * 8 bytes)");
    }
    PyBuffer_Release(&d_view);
    free(seeds);
    return NULL;
  }
  if (has_pr) {
    if (PyObject_GetBuffer(pr_out_obj, &pr_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      PyBuffer_Release(&d_view);
      free(seeds);
      return NULL;
    }
    if (check_writable_u32_buf(&pr_view, "pr_out") < 0 ||
        (size_t)pr_view.len < (size_t)self->g.n * sizeof(node_t)) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: pr_out buffer too small (need n * 4 bytes)");
      }
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      return NULL;
    }
  }

  weight_t *d_ptr = (weight_t *)d_view.buf;
  node_t *pr_ptr = has_pr ? (node_t *)pr_view.buf : NULL;
  bpath_result res;
  bpath_status st;
  int py_err = 0;

  if (!PyObject_TypeCheck(tt_obj, &ProfileType) && PyCallable_Check(tt_obj)) {
    TdPyCtx ctx = {tt_obj, 0};
    st = bpath_solve_time_dependent_ws(ws, &self->g, seeds, (node_t)n_seeds,
                                       (weight_t)departure_time, td_py_cb, &ctx,
                                       d_ptr, pr_ptr, &res);
    py_err = ctx.py_err;
  } else {
    TdProfilesCtx ctx;
    if (prepare_td_profiles(&self->g, tt_obj, &ctx) < 0) {
      if (has_pr) PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    st = bpath_solve_time_dependent_ws(ws, &self->g, seeds, (node_t)n_seeds,
                                       (weight_t)departure_time, td_profiles_cb,
                                       &ctx, d_ptr, pr_ptr, &res);
    Py_END_ALLOW_THREADS
    td_profiles_ctx_cleanup(&ctx);
  }

  if (has_pr) PyBuffer_Release(&pr_view);
  PyBuffer_Release(&d_view);
  free(seeds);

  if (py_err) {
    return NULL;
  }
  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return Py_BuildValue("(kdsO)", (unsigned long)res.settled_count,
                       (double)res.boundary,
                       bpath_executor_str(res.executor_used),
                       res.early_stopped ? Py_True : Py_False);
}

// g.shortest_path_time_dependent_raw(src, tgt, departure_time, travel_time,
//                                    workspace_or_none=None)
static PyObject *CsrGraph_shortest_path_time_dependent_raw(CsrGraphObject *self,
                                                           PyObject *args) {
  PyObject *src_obj = NULL, *tgt_obj = NULL, *tt_obj = NULL;
  PyObject *ws_obj = Py_None;
  double departure_time = 0.0;
  if (!PyArg_ParseTuple(args, "OOdO|O", &src_obj, &tgt_obj, &departure_time,
                        &tt_obj, &ws_obj)) {
    return NULL;
  }
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->g.n || tgt >= self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->g.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  int py_err = 0;

  if (!PyObject_TypeCheck(tt_obj, &ProfileType) && PyCallable_Check(tt_obj)) {
    TdPyCtx ctx = {tt_obj, 0};
    st = bpath_shortest_path_time_dependent_ws(
        ws, &self->g, src, tgt, (weight_t)departure_time, td_py_cb, &ctx,
        path_buf, self->g.n, &pres);
    py_err = ctx.py_err;
  } else {
    TdProfilesCtx ctx;
    if (prepare_td_profiles(&self->g, tt_obj, &ctx) < 0) {
      return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    st = bpath_shortest_path_time_dependent_ws(
        ws, &self->g, src, tgt, (weight_t)departure_time, td_profiles_cb, &ctx,
        path_buf, self->g.n, &pres);
    Py_END_ALLOW_THREADS
    td_profiles_ctx_cleanup(&ctx);
  }

  if (py_err) {
    return NULL;
  }
  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

// g.shortest_path_with_turns_raw(turns, src, tgt, workspace_or_none=None)
static PyObject *CsrGraph_shortest_path_with_turns_raw(CsrGraphObject *self,
                                                       PyObject *args) {
  PyObject *turns_obj = NULL, *src_obj = NULL, *tgt_obj = NULL;
  PyObject *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &turns_obj, &src_obj, &tgt_obj,
                        &ws_obj)) {
    return NULL;
  }
  if (!PyObject_TypeCheck(turns_obj, &TurnTableType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected TurnTable instance");
    return NULL;
  }
  TurnTableObject *tt = (TurnTableObject *)turns_obj;
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->g.n || tgt >= self->g.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }

  // Arc-state P-loop paths can visit up to m + 1 vertices.
  size_t path_need = (size_t)self->g.m + 1u;
  if (path_need < (size_t)self->g.n) {
    path_need = (size_t)self->g.n;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self, ws_obj, &ws, NULL, &path_buf, path_need) < 0) {
    return NULL;
  }
  node_t path_cap =
      (path_need > (size_t)NODE_MAX) ? NODE_MAX : (node_t)path_need;

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_with_turns_ws(ws, &self->g, &tt->table, src, tgt,
                                         path_buf, path_cap, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

static PyObject *CsrGraph_arc_range(CsrGraphObject *self, PyObject *arg) {
  node_t u = 0;
  if (parse_u32_arg(arg, &u, (uint64_t)(NODE_MAX - 1), "u", PyExc_ValueError) <
      0) {
    return NULL;
  }
  if (u >= self->g.n) {
    PyErr_SetString(PyExc_IndexError, "bpath_py: vertex out of bounds [0, n)");
    return NULL;
  }
  return Py_BuildValue("(kk)", (unsigned long)self->g.offset[u],
                       (unsigned long)self->g.offset[u + 1]);
}

static PyObject *CsrGraph_edge(CsrGraphObject *self, PyObject *arg) {
  node_t ei = 0;
  if (parse_u32_arg(arg, &ei, (uint64_t)(NODE_MAX - 1), "arc_idx",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (ei >= self->g.m) {
    PyErr_SetString(PyExc_IndexError,
                    "bpath_py: arc_idx out of bounds [0, num_arcs)");
    return NULL;
  }
  return Py_BuildValue("(kd)", (unsigned long)self->g.edges[ei].v,
                       (double)self->g.edges[ei].w);
}

static PyObject *CsrGraph_num_nodes(CsrGraphObject *self,
                                    PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.n);
}

static PyObject *CsrGraph_num_arcs(CsrGraphObject *self,
                                   PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.m);
}

static PyMethodDef CsrGraph_methods[] = {
    {"from_csr_buffers", (PyCFunction)CsrGraph_from_csr_buffers,
     METH_VARARGS | METH_CLASS, "Build CsrGraph directly from CSR buffers."},
    {"from_edge_buffers", (PyCFunction)CsrGraph_from_edge_buffers,
     METH_VARARGS | METH_CLASS,
     "Build CsrGraph in 2 linear C passes from (u, v, w) buffers."},
    {"solve_into", (PyCFunction)CsrGraph_solve_into, METH_VARARGS,
     "Zero-copy dense bounded multi-source solver directly into caller writable buffers (GIL released)."},
    {"query_sparse_raw", (PyCFunction)CsrGraph_query_sparse_raw, METH_VARARGS,
     "Sublinear O(|V_B| + |E_B|) generation-stamped sparse query returning contiguous bytearrays (GIL released)."},
    {"shortest_path_p2p", (PyCFunction)CsrGraph_shortest_path_p2p, METH_VARARGS,
     "Sublinear point-to-point shortest path with Dial2 u32 fast path (GIL released)."},
    {"shortest_path_astar_raw", (PyCFunction)CsrGraph_shortest_path_astar_raw,
     METH_VARARGS, "Consistent A* point-to-point shortest path."},
    {"shortest_path_alt_raw", (PyCFunction)CsrGraph_shortest_path_alt_raw,
     METH_VARARGS, "Unidirectional ALT point-to-point shortest path (GIL released)."},
    {"solve_time_dependent_into",
     (PyCFunction)CsrGraph_solve_time_dependent_into, METH_VARARGS,
     "Multi-source FIFO time-dependent earliest-arrival solver."},
    {"shortest_path_time_dependent_raw",
     (PyCFunction)CsrGraph_shortest_path_time_dependent_raw, METH_VARARGS,
     "Sublinear point-to-point FIFO time-dependent shortest path."},
    {"shortest_path_with_turns_raw",
     (PyCFunction)CsrGraph_shortest_path_with_turns_raw, METH_VARARGS,
     "Arc-state point-to-point shortest path with turn restrictions (GIL released)."},
    {"arc_range", (PyCFunction)CsrGraph_arc_range, METH_O,
     "Return (start_arc, end_arc) CSR index range for vertex u."},
    {"edge", (PyCFunction)CsrGraph_edge, METH_O,
     "Return (target_vertex, weight) for CSR arc index."},
    {"num_nodes", (PyCFunction)CsrGraph_num_nodes, METH_NOARGS, "Vertex count."},
    {"num_arcs", (PyCFunction)CsrGraph_num_arcs, METH_NOARGS,
     "Directed arc count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CsrGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CsrGraph",
    .tp_basicsize = sizeof(CsrGraphObject),
    .tp_dealloc = (destructor)CsrGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable C99 bpath CSR graph with PEP-3118 buffer protocol support.",
    .tp_methods = CsrGraph_methods,
};

// =============================================================================
// BiCsrGraph Type (v0.2 Forward + Transposed Reverse CSR)
// =============================================================================

static void BiCsrGraph_dealloc(BiCsrGraphObject *self) {
  bpath_bi_graph_free(&self->bg);
  Py_XDECREF(self->fwd_owner);
  self->fwd_owner = NULL;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *BiCsrGraph_from_csr_graph(PyTypeObject *type, PyObject *arg) {
  if (!PyObject_TypeCheck(arg, &CsrGraphType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected CsrGraph instance");
    return NULL;
  }
  CsrGraphObject *fwd = (CsrGraphObject *)arg;
  BiCsrGraphObject *self = (BiCsrGraphObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  memset(&self->bg, 0, sizeof(self->bg));
  self->fwd_owner = NULL;

  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_bi_graph_from_csr(&fwd->g, 0, &self->bg);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  Py_INCREF(fwd);
  self->fwd_owner = fwd;
  return (PyObject *)self;
}

static PyObject *BiCsrGraph_shortest_path_bidirectional_raw(
    BiCsrGraphObject *self, PyObject *args) {
  PyObject *src_obj = NULL, *tgt_obj = NULL, *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &src_obj, &tgt_obj, &ws_obj)) {
    return NULL;
  }
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->bg.fwd.n || tgt >= self->bg.fwd.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self->fwd_owner, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->bg.fwd.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_bidirectional_ws(ws, &self->bg, src, tgt, path_buf,
                                            self->bg.fwd.n, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

static PyObject *BiCsrGraph_shortest_path_bidirectional_alt_raw(
    BiCsrGraphObject *self, PyObject *args) {
  PyObject *lm_obj = NULL, *src_obj = NULL, *tgt_obj = NULL;
  PyObject *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &lm_obj, &src_obj, &tgt_obj, &ws_obj)) {
    return NULL;
  }
  if (!PyObject_TypeCheck(lm_obj, &LandmarksType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected Landmarks instance");
    return NULL;
  }
  LandmarksObject *lm = (LandmarksObject *)lm_obj;
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->bg.fwd.n || tgt >= self->bg.fwd.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  node_t *path_buf = NULL;
  if (resolve_workspace_full(self->fwd_owner, ws_obj, &ws, NULL, &path_buf,
                             (size_t)self->bg.fwd.n) < 0) {
    return NULL;
  }

  bpath_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_bidirectional_alt_ws(
      ws, &self->bg, &lm->lm, src, tgt, path_buf, self->bg.fwd.n, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

static PyObject *BiCsrGraph_num_nodes(BiCsrGraphObject *self,
                                      PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->bg.fwd.n);
}

static PyObject *BiCsrGraph_num_arcs(BiCsrGraphObject *self,
                                     PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->bg.fwd.m);
}

static PyMethodDef BiCsrGraph_methods[] = {
    {"from_csr_graph", (PyCFunction)BiCsrGraph_from_csr_graph,
     METH_O | METH_CLASS,
     "Build BiCsrGraph by borrowing forward CsrGraph and transposing reverse CSR in O(n + m)."},
    {"shortest_path_bidirectional_raw",
     (PyCFunction)BiCsrGraph_shortest_path_bidirectional_raw, METH_VARARGS,
     "Sublinear generation-stamped bidirectional Dijkstra (GIL released)."},
    {"shortest_path_bidirectional_alt_raw",
     (PyCFunction)BiCsrGraph_shortest_path_bidirectional_alt_raw, METH_VARARGS,
     "Symmetric Goldberg-Harrelson bidirectional ALT (GIL released)."},
    {"num_nodes", (PyCFunction)BiCsrGraph_num_nodes, METH_NOARGS,
     "Vertex count."},
    {"num_arcs", (PyCFunction)BiCsrGraph_num_arcs, METH_NOARGS,
     "Directed arc count."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BiCsrGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.BiCsrGraph",
    .tp_basicsize = sizeof(BiCsrGraphObject),
    .tp_dealloc = (destructor)BiCsrGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Bidirectional CSR graph pairing forward and transposed reverse adjacency.",
    .tp_methods = BiCsrGraph_methods,
};

// =============================================================================
// CompactWorkspace & CompactGraph Types (v0.2 Continental 8 B/arc f32 Mode)
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_compact_workspace *ws;
  bpath_compact_entry *sp_buf;
  size_t sp_cap;
  uint32_t *path_buf;
  size_t path_cap;
} CompactWorkspaceObject;

static int CompactWorkspace_ensure_sp_buf(CompactWorkspaceObject *w,
                                          size_t need) {
  if (need <= w->sp_cap) {
    return 0;
  }
  bpath_compact_entry *nb = (bpath_compact_entry *)realloc(
      w->sp_buf, need * sizeof(bpath_compact_entry));
  if (!nb) {
    PyErr_NoMemory();
    return -1;
  }
  w->sp_buf = nb;
  w->sp_cap = need;
  return 0;
}

static int CompactWorkspace_ensure_path_buf(CompactWorkspaceObject *w,
                                            size_t need) {
  if (need <= w->path_cap) {
    return 0;
  }
  uint32_t *nb = (uint32_t *)realloc(w->path_buf, need * sizeof(uint32_t));
  if (!nb) {
    PyErr_NoMemory();
    return -1;
  }
  w->path_buf = nb;
  w->path_cap = need;
  return 0;
}

static PyObject *CompactWorkspace_new(PyTypeObject *type, PyObject *args,
                                      PyObject *kwds) {
  (void)args;
  (void)kwds;
  CompactWorkspaceObject *self =
      (CompactWorkspaceObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  self->ws = bpath_compact_workspace_create();
  self->sp_buf = NULL;
  self->sp_cap = 0;
  self->path_buf = NULL;
  self->path_cap = 0;
  if (!self->ws) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

static void CompactWorkspace_dealloc(CompactWorkspaceObject *self) {
  if (self->ws) {
    bpath_compact_workspace_destroy(self->ws);
    self->ws = NULL;
  }
  free(self->sp_buf);
  self->sp_buf = NULL;
  self->sp_cap = 0;
  free(self->path_buf);
  self->path_buf = NULL;
  self->path_cap = 0;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *CompactWorkspace_sparse_node(CompactWorkspaceObject *self,
                                              PyObject *arg) {
  node_t v = 0;
  if (parse_u32_arg(arg, &v, (uint64_t)(NODE_MAX - 1), "vertex",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  float d = 0.0f;
  uint32_t pr = NODE_MAX;
  uint32_t rt = NODE_MAX;
  if (!bpath_compact_sparse_node(self->ws, v, &d, &pr, &rt)) {
    Py_RETURN_NONE;
  }
  return Py_BuildValue("(dkk)", (double)d, (unsigned long)pr,
                       (unsigned long)rt);
}

static PyMethodDef CompactWorkspace_methods[] = {
    {"sparse_node", (PyCFunction)CompactWorkspace_sparse_node, METH_O,
     "Inspect (distance, predecessor, root) for vertex v from the latest compact sparse query, or None."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CompactWorkspaceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CompactWorkspace",
    .tp_basicsize = sizeof(CompactWorkspaceObject),
    .tp_dealloc = (destructor)CompactWorkspace_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Reusable thread-local C99 workspace for 8 B/arc f32 CompactGraph queries.",
    .tp_methods = CompactWorkspace_methods,
    .tp_new = CompactWorkspace_new,
};

typedef struct {
  PyObject_HEAD
  bpath_compact_graph cg;
  bpath_compact_workspace *default_ws;
  bpath_compact_entry *default_sp_buf;
  size_t default_sp_cap;
  uint32_t *default_path_buf;
  size_t default_path_cap;
} CompactGraphObject;

static void CompactGraph_dealloc(CompactGraphObject *self) {
  bpath_compact_graph_free(&self->cg);
  if (self->default_ws) {
    bpath_compact_workspace_destroy(self->default_ws);
    self->default_ws = NULL;
  }
  free(self->default_sp_buf);
  self->default_sp_buf = NULL;
  self->default_sp_cap = 0;
  free(self->default_path_buf);
  self->default_path_buf = NULL;
  self->default_path_cap = 0;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int resolve_compact_ws(CompactGraphObject *self, PyObject *ws_obj,
                              bpath_compact_workspace **out_ws,
                              bpath_compact_entry **out_sp_buf,
                              uint32_t **out_path_buf) {
  size_t n = (size_t)self->cg.n;
  if (ws_obj == NULL || ws_obj == Py_None) {
    *out_ws = self->default_ws;
    if (out_sp_buf) {
      if (n > self->default_sp_cap) {
        bpath_compact_entry *nb = (bpath_compact_entry *)realloc(
            self->default_sp_buf, n * sizeof(bpath_compact_entry));
        if (!nb) {
          PyErr_NoMemory();
          return -1;
        }
        self->default_sp_buf = nb;
        self->default_sp_cap = n;
      }
      *out_sp_buf = n > 0 ? self->default_sp_buf : NULL;
    }
    if (out_path_buf) {
      if (n > self->default_path_cap) {
        uint32_t *nb =
            (uint32_t *)realloc(self->default_path_buf, n * sizeof(uint32_t));
        if (!nb) {
          PyErr_NoMemory();
          return -1;
        }
        self->default_path_buf = nb;
        self->default_path_cap = n;
      }
      *out_path_buf = n > 0 ? self->default_path_buf : NULL;
    }
    return 0;
  }
  if (!PyObject_TypeCheck(ws_obj, &CompactWorkspaceType)) {
    PyErr_SetString(
        PyExc_TypeError,
        "bpath_py: workspace must be a bpath_py.CompactWorkspace instance or None");
    return -1;
  }
  CompactWorkspaceObject *w = (CompactWorkspaceObject *)ws_obj;
  if (out_sp_buf) {
    if (n > 0 && CompactWorkspace_ensure_sp_buf(w, n) < 0) {
      return -1;
    }
    *out_sp_buf = n > 0 ? w->sp_buf : NULL;
  }
  if (out_path_buf) {
    if (n > 0 && CompactWorkspace_ensure_path_buf(w, n) < 0) {
      return -1;
    }
    *out_path_buf = n > 0 ? w->path_buf : NULL;
  }
  *out_ws = w->ws;
  return 0;
}

static CompactGraphObject *CompactGraph_alloc_empty(PyTypeObject *type) {
  CompactGraphObject *self = (CompactGraphObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  memset(&self->cg, 0, sizeof(self->cg));
  self->default_ws = bpath_compact_workspace_create();
  self->default_sp_buf = NULL;
  self->default_sp_cap = 0;
  self->default_path_buf = NULL;
  self->default_path_cap = 0;
  if (!self->default_ws) {
    Py_DECREF(self);
    PyErr_NoMemory();
    return NULL;
  }
  return self;
}

static PyObject *CompactGraph_from_csr_graph(PyTypeObject *type, PyObject *arg) {
  if (!PyObject_TypeCheck(arg, &CsrGraphType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: expected CsrGraph instance");
    return NULL;
  }
  CsrGraphObject *g = (CsrGraphObject *)arg;
  CompactGraphObject *self = CompactGraph_alloc_empty(type);
  if (!self) {
    return NULL;
  }
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_compact_graph_from_csr(&g->g, &self->cg);
  Py_END_ALLOW_THREADS
  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static PyObject *CompactGraph_from_edge_buffers(PyTypeObject *type,
                                                PyObject *args) {
  PyObject *n_obj = NULL, *u_obj = NULL, *v_obj = NULL, *w_obj = NULL;
  int directed = 1;
  if (!PyArg_ParseTuple(args, "OOOO|p", &n_obj, &u_obj, &v_obj, &w_obj,
                        &directed)) {
    return NULL;
  }
  node_t n = 0;
  if (parse_u32_arg(n_obj, &n, (uint64_t)(NODE_MAX - 2), "n",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }

  node_t *us = NULL, *vs = NULL;
  float *ws = NULL;
  size_t nu = 0, nv = 0, nw = 0;
  if (read_u32_buffer(u_obj, &us, &nu) < 0) {
    return NULL;
  }
  if (read_u32_buffer(v_obj, &vs, &nv) < 0) {
    free(us);
    return NULL;
  }
  if (read_f32_buffer(w_obj, &ws, &nw) < 0) {
    free(us);
    free(vs);
    return NULL;
  }
  if (nu != nv || nu != nw) {
    free(us);
    free(vs);
    free(ws);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: u, v, w buffers must have equal length");
    return NULL;
  }
  if ((!directed && nu > (size_t)(NODE_MAX - 2) / 2u) ||
      (directed && nu >= (size_t)(NODE_MAX - 1))) {
    free(us);
    free(vs);
    free(ws);
    PyErr_SetString(PyExc_OverflowError,
                    "bpath_py: directed arc count exceeds uint32");
    return NULL;
  }

  size_t total_m = directed ? nu : nu * 2u;
  uint32_t *src_u = us;
  uint32_t *dst_v = vs;
  float *w_arr = ws;
  uint32_t *exp_u = NULL, *exp_v = NULL;
  float *exp_w = NULL;

  if (!directed && total_m > 0) {
    exp_u = (uint32_t *)malloc(total_m * sizeof(uint32_t));
    exp_v = (uint32_t *)malloc(total_m * sizeof(uint32_t));
    exp_w = (float *)malloc(total_m * sizeof(float));
    if (!exp_u || !exp_v || !exp_w) {
      free(exp_u);
      free(exp_v);
      free(exp_w);
      free(us);
      free(vs);
      free(ws);
      return PyErr_NoMemory();
    }
    for (size_t i = 0; i < nu; ++i) {
      exp_u[2u * i] = us[i];
      exp_v[2u * i] = vs[i];
      exp_w[2u * i] = ws[i];
      exp_u[2u * i + 1u] = vs[i];
      exp_v[2u * i + 1u] = us[i];
      exp_w[2u * i + 1u] = ws[i];
    }
    src_u = exp_u;
    dst_v = exp_v;
    w_arr = exp_w;
  }

  CompactGraphObject *self = CompactGraph_alloc_empty(type);
  if (!self) {
    free(exp_u);
    free(exp_v);
    free(exp_w);
    free(us);
    free(vs);
    free(ws);
    return NULL;
  }

  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_compact_graph_from_arcs(n, src_u, dst_v, w_arr, (uint32_t)total_m,
                                     &self->cg);
  Py_END_ALLOW_THREADS

  free(exp_u);
  free(exp_v);
  free(exp_w);
  free(us);
  free(vs);
  free(ws);

  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static PyObject *CompactGraph_from_csr_buffers(PyTypeObject *type,
                                               PyObject *args) {
  PyObject *n_obj = NULL, *off_obj = NULL, *tgt_obj = NULL, *w_obj = NULL;
  if (!PyArg_ParseTuple(args, "OOOO", &n_obj, &off_obj, &tgt_obj, &w_obj)) {
    return NULL;
  }
  node_t n = 0;
  if (parse_u32_arg(n_obj, &n, (uint64_t)(NODE_MAX - 2), "n",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }

  node_t *offset = NULL, *targets = NULL;
  float *weights = NULL;
  size_t off_len = 0, tgt_len = 0, w_len = 0;

  if (read_u32_buffer(off_obj, &offset, &off_len) < 0) {
    return NULL;
  }
  if (off_len != (size_t)n + 1 || offset[0] != 0) {
    free(offset);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: offset buffer must have length n + 1 with offset[0] == 0");
    return NULL;
  }
  for (size_t i = 0; i < (size_t)n; ++i) {
    if (offset[i] > offset[i + 1]) {
      free(offset);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: offset buffer must be non-decreasing");
      return NULL;
    }
  }
  node_t m = offset[n];

  if (read_u32_buffer(tgt_obj, &targets, &tgt_len) < 0) {
    free(offset);
    return NULL;
  }
  if (read_f32_buffer(w_obj, &weights, &w_len) < 0) {
    free(offset);
    free(targets);
    return NULL;
  }
  if (tgt_len != (size_t)m || w_len != (size_t)m) {
    free(offset);
    free(targets);
    free(weights);
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: targets and weights lengths must equal offset[n]");
    return NULL;
  }

  uint32_t *src_u = m > 0 ? (uint32_t *)malloc((size_t)m * sizeof(uint32_t)) : NULL;
  if (m > 0 && !src_u) {
    free(offset);
    free(targets);
    free(weights);
    return PyErr_NoMemory();
  }
  for (node_t u = 0; u < n; ++u) {
    for (node_t ei = offset[u]; ei < offset[u + 1]; ++ei) {
      src_u[ei] = u;
    }
  }
  free(offset);

  CompactGraphObject *self = CompactGraph_alloc_empty(type);
  if (!self) {
    free(src_u);
    free(targets);
    free(weights);
    return NULL;
  }

  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_compact_graph_from_arcs(n, src_u, targets, weights, m, &self->cg);
  Py_END_ALLOW_THREADS

  free(src_u);
  free(targets);
  free(weights);

  if (st != BPATH_OK) {
    Py_DECREF(self);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return (PyObject *)self;
}

static PyObject *CompactGraph_solve_into(CompactGraphObject *self,
                                         PyObject *args) {
  PyObject *seeds_obj = NULL, *d_out_obj = NULL;
  PyObject *pr_out_obj = Py_None, *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|OO", &seeds_obj, &d_out_obj, &pr_out_obj,
                        &ws_obj)) {
    return NULL;
  }

  bpath_compact_workspace *ws = NULL;
  if (resolve_compact_ws(self, ws_obj, &ws, NULL, NULL) < 0) {
    return NULL;
  }

  node_t *seeds = NULL;
  size_t n_seeds = 0;
  if (read_u32_buffer(seeds_obj, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds >= (size_t)NODE_MAX) {
    free(seeds);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: seeds length exceeds uint32");
    return NULL;
  }

  Py_buffer d_view, pr_view;
  memset(&d_view, 0, sizeof(d_view));
  memset(&pr_view, 0, sizeof(pr_view));
  int has_pr = (pr_out_obj != Py_None);

  if (PyObject_GetBuffer(d_out_obj, &d_view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    free(seeds);
    return NULL;
  }
  if (check_writable_f32_buf(&d_view, "d_out") < 0 ||
      (size_t)d_view.len < (size_t)self->cg.n * sizeof(float)) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: d_out buffer too small (need n * 4 bytes)");
    }
    PyBuffer_Release(&d_view);
    free(seeds);
    return NULL;
  }
  if (has_pr) {
    if (PyObject_GetBuffer(pr_out_obj, &pr_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      PyBuffer_Release(&d_view);
      free(seeds);
      return NULL;
    }
    if (check_writable_u32_buf(&pr_view, "pr_out") < 0 ||
        (size_t)pr_view.len < (size_t)self->cg.n * sizeof(uint32_t)) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: pr_out buffer too small (need n * 4 bytes)");
      }
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(seeds);
      return NULL;
    }
  }

  float *d_ptr = (float *)d_view.buf;
  uint32_t *pr_ptr = has_pr ? (uint32_t *)pr_view.buf : NULL;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  if (n_seeds == 1) {
    st = bpath_sssp_compact(ws, &self->cg, seeds[0], d_ptr, pr_ptr, &res);
  } else {
    st = bpath_solve_compact(ws, &self->cg, seeds, (uint32_t)n_seeds, d_ptr,
                             pr_ptr, &res);
  }
  Py_END_ALLOW_THREADS

  if (has_pr) PyBuffer_Release(&pr_view);
  PyBuffer_Release(&d_view);
  free(seeds);

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  return Py_BuildValue("(kdsO)", (unsigned long)res.settled_count,
                       (double)res.boundary,
                       bpath_executor_str(res.executor_used),
                       res.early_stopped ? Py_True : Py_False);
}

static PyObject *CompactGraph_sparse_query_common(CompactGraphObject *self,
                                                  PyObject *args,
                                                  int is_voronoi) {
  PyObject *seeds_obj = NULL, *ws_obj = Py_None;
  double budget = INFINITY;
  if (!PyArg_ParseTuple(args, "Od|O", &seeds_obj, &budget, &ws_obj)) {
    return NULL;
  }

  bpath_compact_workspace *ws = NULL;
  bpath_compact_entry *buf = NULL;
  if (resolve_compact_ws(self, ws_obj, &ws, &buf, NULL) < 0) {
    return NULL;
  }

  node_t *seeds = NULL;
  size_t n_seeds = 0;
  if (read_u32_buffer(seeds_obj, &seeds, &n_seeds) < 0) {
    return NULL;
  }
  if (n_seeds >= (size_t)NODE_MAX) {
    free(seeds);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: seeds length exceeds uint32");
    return NULL;
  }

  float b32 = (isinf(budget) && budget > 0.0) ? (float)INFINITY : (float)budget;
  uint32_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  if (is_voronoi) {
    st = bpath_voronoi_compact(ws, &self->cg, seeds, (uint32_t)n_seeds, b32,
                               buf, self->cg.n, &n_settled, &res);
  } else {
    st = bpath_driving_distance_compact(ws, &self->cg, seeds, (uint32_t)n_seeds,
                                        b32, buf, self->cg.n, &n_settled, &res);
  }
  Py_END_ALLOW_THREADS

  free(seeds);

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }

  PyObject *v_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *pr_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *rt_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  PyObject *d_ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)n_settled * 4);
  if (!v_ba || !pr_ba || !rt_ba || !d_ba) {
    Py_XDECREF(v_ba);
    Py_XDECREF(pr_ba);
    Py_XDECREF(rt_ba);
    Py_XDECREF(d_ba);
    return NULL;
  }

  uint32_t *vp = (uint32_t *)PyByteArray_AS_STRING(v_ba);
  uint32_t *pp = (uint32_t *)PyByteArray_AS_STRING(pr_ba);
  uint32_t *rp = (uint32_t *)PyByteArray_AS_STRING(rt_ba);
  float *dp = (float *)PyByteArray_AS_STRING(d_ba);

  if (buf && n_settled > 0) {
    for (uint32_t i = 0; i < n_settled; ++i) {
      vp[i] = buf[i].v;
      pp[i] = buf[i].pr;
      rp[i] = buf[i].root;
      dp[i] = buf[i].d;
    }
  }

  return Py_BuildValue("(NNNNkdsO)", v_ba, pr_ba, rt_ba, d_ba,
                       (unsigned long)res.settled_count, (double)res.boundary,
                       bpath_executor_str(res.executor_used),
                       res.early_stopped ? Py_True : Py_False);
}

static PyObject *CompactGraph_driving_distance_raw(CompactGraphObject *self,
                                                   PyObject *args) {
  return CompactGraph_sparse_query_common(self, args, 0);
}

static PyObject *CompactGraph_voronoi_raw(CompactGraphObject *self,
                                          PyObject *args) {
  return CompactGraph_sparse_query_common(self, args, 1);
}

static PyObject *CompactGraph_shortest_path_p2p(CompactGraphObject *self,
                                                PyObject *args) {
  PyObject *src_obj = NULL, *tgt_obj = NULL, *ws_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &src_obj, &tgt_obj, &ws_obj)) {
    return NULL;
  }
  node_t src = 0, tgt = 0;
  if (parse_u32_arg(src_obj, &src, (uint64_t)NODE_MAX, "source",
                    PyExc_ValueError) < 0 ||
      parse_u32_arg(tgt_obj, &tgt, (uint64_t)NODE_MAX, "target",
                    PyExc_ValueError) < 0) {
    return NULL;
  }
  if (src >= self->cg.n || tgt >= self->cg.n) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_compact_workspace *ws = NULL;
  uint32_t *path_buf = NULL;
  if (resolve_compact_ws(self, ws_obj, &ws, NULL, &path_buf) < 0) {
    return NULL;
  }

  bpath_compact_path_result pres;
  bpath_status st;
  Py_BEGIN_ALLOW_THREADS
  st = bpath_shortest_path_compact(ws, &self->cg, src, tgt, path_buf,
                                   self->cg.n, &pres);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (!pres.found) {
    Py_RETURN_NONE;
  }
  return build_path_tuple((double)pres.dist, path_buf, pres.path_len);
}

static PyObject *CompactGraph_num_nodes(CompactGraphObject *self,
                                        PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->cg.n);
}

static PyObject *CompactGraph_num_arcs(CompactGraphObject *self,
                                       PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->cg.m);
}

static PyObject *CompactGraph_max_weight(CompactGraphObject *self,
                                         PyObject *Py_UNUSED(ignored)) {
  return PyFloat_FromDouble((double)self->cg.max_w);
}

static PyObject *CompactGraph_all_integer_weights(CompactGraphObject *self,
                                                  PyObject *Py_UNUSED(ignored)) {
  return PyBool_FromLong(self->cg.all_int ? 1 : 0);
}

static PyObject *CompactGraph_memory_bytes(CompactGraphObject *self,
                                           PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromSize_t(bpath_compact_graph_memory_bytes(&self->cg));
}

static PyMethodDef CompactGraph_methods[] = {
    {"from_csr_graph", (PyCFunction)CompactGraph_from_csr_graph,
     METH_O | METH_CLASS, "Convert CsrGraph to 8 B/arc f32 CompactGraph."},
    {"from_csr_buffers", (PyCFunction)CompactGraph_from_csr_buffers,
     METH_VARARGS | METH_CLASS, "Build CompactGraph from CSR buffers."},
    {"from_edge_buffers", (PyCFunction)CompactGraph_from_edge_buffers,
     METH_VARARGS | METH_CLASS, "Build CompactGraph from (u, v, w) buffers."},
    {"solve_into", (PyCFunction)CompactGraph_solve_into, METH_VARARGS,
     "Zero-copy float32 dense SSSP / multi-source solver (GIL released)."},
    {"driving_distance_raw", (PyCFunction)CompactGraph_driving_distance_raw,
     METH_VARARGS,
     "Sublinear float32 driving-distance isochrone (GIL released)."},
    {"voronoi_raw", (PyCFunction)CompactGraph_voronoi_raw, METH_VARARGS,
     "Single-pass float32 multi-source Voronoi partition (GIL released)."},
    {"shortest_path_p2p", (PyCFunction)CompactGraph_shortest_path_p2p,
     METH_VARARGS,
     "Point-to-point shortest path on CompactGraph (GIL released)."},
    {"num_nodes", (PyCFunction)CompactGraph_num_nodes, METH_NOARGS,
     "Vertex count."},
    {"num_arcs", (PyCFunction)CompactGraph_num_arcs, METH_NOARGS,
     "Directed arc count."},
    {"max_weight", (PyCFunction)CompactGraph_max_weight, METH_NOARGS,
     "Maximum edge weight."},
    {"all_integer_weights", (PyCFunction)CompactGraph_all_integer_weights,
     METH_NOARGS, "Whether all edge weights are exact integers."},
    {"memory_bytes", (PyCFunction)CompactGraph_memory_bytes, METH_NOARGS,
     "Total CSR offset + packed arc storage size in bytes."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CompactGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CompactGraph",
    .tp_basicsize = sizeof(CompactGraphObject),
    .tp_dealloc = (destructor)CompactGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "8-byte-per-arc SWAR-packed float32 CSR graph (50% less arc RAM).",
    .tp_methods = CompactGraph_methods,
};

// =============================================================================
// Module-level functions & initialization
// =============================================================================

static PyObject *mod_detected_kernel(PyObject *Py_UNUSED(self),
                                     PyObject *Py_UNUSED(args)) {
  return PyUnicode_FromString(bpath_kernel_str(bpath_detected_kernel()));
}

static PyObject *mod_kernel_is_supported(PyObject *Py_UNUSED(self),
                                         PyObject *arg) {
  int code = (int)PyLong_AsLong(arg);
  if (code == -1 && PyErr_Occurred()) {
    return NULL;
  }
  if (code == 0) {
    Py_RETURN_TRUE;
  }
  if (code < 1 || code > 6) {
    PyErr_SetString(PyExc_ValueError, "bpath_py: invalid kernel code");
    return NULL;
  }
  return PyBool_FromLong(bpath_kernel_is_supported((uint8_t)(code - 1)) ? 1 : 0);
}

static PyMethodDef bpath_py_methods[] = {
    {"detected_kernel", mod_detected_kernel, METH_NOARGS,
     "Return runtime-detected SIMD kernel tier name."},
    {"kernel_is_supported", mod_kernel_is_supported, METH_O,
     "Return whether the specified kernel code is supported on this CPU."},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef bpath_py_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bpath_py",
    .m_doc = "Zero-dependency, GIL-releasing C99 CPython bindings for bpath v0.2.",
    .m_size = -1,
    .m_methods = bpath_py_methods,
};

PyMODINIT_FUNC PyInit__bpath_py(void);

PyMODINIT_FUNC PyInit__bpath_py(void) {
  PyObject *m = PyModule_Create(&bpath_py_module);
  if (!m) {
    return NULL;
  }
  if (PyModule_AddType(m, &WorkspaceType) < 0 ||
      PyModule_AddType(m, &CsrGraphType) < 0 ||
      PyModule_AddType(m, &BiCsrGraphType) < 0 ||
      PyModule_AddType(m, &LandmarksType) < 0 ||
      PyModule_AddType(m, &ProfileType) < 0 ||
      PyModule_AddType(m, &TurnTableType) < 0 ||
      PyModule_AddType(m, &CompactWorkspaceType) < 0 ||
      PyModule_AddType(m, &CompactGraphType) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
