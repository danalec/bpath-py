#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "bpath.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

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
    {"reset", (PyCFunction)Workspace_reset, METH_NOARGS, NULL},
    {"sparse_node", (PyCFunction)Workspace_sparse_node, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject WorkspaceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.Workspace",
    .tp_basicsize = sizeof(WorkspaceObject),
    .tp_dealloc = (destructor)Workspace_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = Workspace_methods,
    .tp_new = Workspace_new,
};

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
    {"eval", (PyCFunction)Profile_eval, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef Profile_getset[] = {
    {"breakpoints", (getter)Profile_get_breakpoints, NULL, NULL, NULL},
    {"period", (getter)Profile_get_period, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject ProfileType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.PiecewiseLinearProfile",
    .tp_basicsize = sizeof(ProfileObject),
    .tp_dealloc = (destructor)Profile_dealloc,
    .tp_call = Profile_call,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = Profile_methods,
    .tp_getset = Profile_getset,
    .tp_new = Profile_new,
};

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
    {"penalty", (PyCFunction)TurnTable_penalty, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef TurnTable_getset[] = {
    {"u_turn_penalty", (getter)TurnTable_get_u_turn_penalty, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject TurnTableType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.TurnTable",
    .tp_basicsize = sizeof(TurnTableObject),
    .tp_dealloc = (destructor)TurnTable_dealloc,
    .tp_as_sequence = &TurnTable_as_sequence,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = TurnTable_methods,
    .tp_getset = TurnTable_getset,
    .tp_new = TurnTable_new,
};

#define BP_WS_POOL_MAX 32u

typedef struct {
  bpath_workspace *ws;
  bpath_entry *sbuf;
  size_t sbuf_cap;
  void *pairs;
  size_t pairs_cap;
} BatchWorkerSlot;

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  bpath_workspace *default_ws;
  bpath_entry *default_buf;
  node_t *default_path_buf;
  size_t default_path_cap;
#ifdef _WIN32
  SRWLOCK pool_lock;
#else
  pthread_mutex_t pool_lock;
#endif
  int pool_lock_init;
  size_t pool_len;
  BatchWorkerSlot pool[BP_WS_POOL_MAX];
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
    {"build", (PyCFunction)Landmarks_build, METH_VARARGS | METH_CLASS, NULL},
    {"num_nodes", (PyCFunction)Landmarks_num_nodes, METH_NOARGS, NULL},
    {"num_landmarks", (PyCFunction)Landmarks_num_landmarks, METH_NOARGS, NULL},
    {"selected_bytes", (PyCFunction)Landmarks_selected_bytes, METH_NOARGS, NULL},
    {"heuristic_forward", (PyCFunction)Landmarks_heuristic_forward,
     METH_VARARGS, NULL},
    {"heuristic_backward", (PyCFunction)Landmarks_heuristic_backward,
     METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject LandmarksType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.Landmarks",
    .tp_basicsize = sizeof(LandmarksObject),
    .tp_dealloc = (destructor)Landmarks_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = Landmarks_methods,
};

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

static void batch_slot_free(BatchWorkerSlot *s) {
  if (s->ws) {
    bpath_workspace_destroy(s->ws);
    s->ws = NULL;
  }
  free(s->sbuf);
  s->sbuf = NULL;
  s->sbuf_cap = 0;
  free(s->pairs);
  s->pairs = NULL;
  s->pairs_cap = 0;
}

static void csr_init_pool(CsrGraphObject *self) {
#ifdef _WIN32
  InitializeSRWLock(&self->pool_lock);
#else
  pthread_mutex_init(&self->pool_lock, NULL);
#endif
  self->pool_lock_init = 1;
  self->pool_len = 0;
}

static int csr_acquire_slot(CsrGraphObject *self, size_t need_sbuf,
                            BatchWorkerSlot *out) {
  memset(out, 0, sizeof(*out));
  if (self->pool_lock_init) {
#ifdef _WIN32
    AcquireSRWLockExclusive(&self->pool_lock);
    if (self->pool_len > 0) {
      *out = self->pool[--self->pool_len];
    }
    ReleaseSRWLockExclusive(&self->pool_lock);
#else
    pthread_mutex_lock(&self->pool_lock);
    if (self->pool_len > 0) {
      *out = self->pool[--self->pool_len];
    }
    pthread_mutex_unlock(&self->pool_lock);
#endif
  }
  if (!out->ws) {
    out->ws = bpath_workspace_create();
    if (!out->ws) {
      batch_slot_free(out);
      return -1;
    }
  }
  if (need_sbuf > out->sbuf_cap) {
    bpath_entry *nb =
        (bpath_entry *)realloc(out->sbuf, need_sbuf * sizeof(bpath_entry));
    if (!nb) {
      batch_slot_free(out);
      return -1;
    }
    out->sbuf = nb;
    out->sbuf_cap = need_sbuf;
  }
  return 0;
}

static void csr_release_slot(CsrGraphObject *self, BatchWorkerSlot *slot) {
  int stored = 0;
  if (self->pool_lock_init && slot->ws) {
#ifdef _WIN32
    AcquireSRWLockExclusive(&self->pool_lock);
    if (self->pool_len < BP_WS_POOL_MAX) {
      self->pool[self->pool_len++] = *slot;
      stored = 1;
    }
    ReleaseSRWLockExclusive(&self->pool_lock);
#else
    pthread_mutex_lock(&self->pool_lock);
    if (self->pool_len < BP_WS_POOL_MAX) {
      self->pool[self->pool_len++] = *slot;
      stored = 1;
    }
    pthread_mutex_unlock(&self->pool_lock);
#endif
  }
  if (!stored) {
    batch_slot_free(slot);
  }
  memset(slot, 0, sizeof(*slot));
}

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
  for (size_t i = 0; i < self->pool_len; ++i) {
    batch_slot_free(&self->pool[i]);
  }
  self->pool_len = 0;
  if (self->pool_lock_init) {
#ifndef _WIN32
    pthread_mutex_destroy(&self->pool_lock);
#endif
    self->pool_lock_init = 0;
  }
  Py_TYPE(self)->tp_free((PyObject *)self);
}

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
  csr_init_pool(self);
  if (!self->default_ws || (n > 0 && !self->default_buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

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
  csr_init_pool(self);
  if (!self->default_ws || (n > 0 && !self->default_buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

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


typedef struct {
  CsrGraphObject *owner;
  const bpath_graph *g;
  const node_t *sources;
  size_t n_src;
  bpath_opts opts;
  int bounded;
  int has_pr;
  int32_t no_pred_sentinel;
  weight_t *d_out;
  node_t *pr_out;
#ifdef _WIN32
  volatile LONG next_idx;
  volatile LONG err_code;
#else
  size_t next_idx;
  int err_code;
#endif
} DenseBatchCtx;

static size_t batch_claim_dense(DenseBatchCtx *ctx) {
#ifdef _WIN32
  LONG prev = InterlockedIncrement(&ctx->next_idx) - 1;
  return (size_t)prev;
#else
  return __atomic_fetch_add(&ctx->next_idx, (size_t)1, __ATOMIC_RELAXED);
#endif
}

static void batch_set_err_dense(DenseBatchCtx *ctx, int st) {
#ifdef _WIN32
  InterlockedCompareExchange(&ctx->err_code, (LONG)st, 0);
#else
  int expected = 0;
  __atomic_compare_exchange_n(&ctx->err_code, &expected, st, 0,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
}

static int batch_has_err_dense(const DenseBatchCtx *ctx) {
#ifdef _WIN32
  return ctx->err_code != 0;
#else
  return __atomic_load_n(&ctx->err_code, __ATOMIC_RELAXED) != 0;
#endif
}

static void dense_batch_worker_loop(DenseBatchCtx *ctx) {
  node_t n = ctx->g->n;
  BatchWorkerSlot slot;
  if (csr_acquire_slot(ctx->owner, ctx->bounded ? (size_t)n : 0u, &slot) < 0) {
    batch_set_err_dense(ctx, -1);
    return;
  }
  bpath_workspace *ws = slot.ws;
  bpath_entry *sbuf = slot.sbuf;

  for (;;) {
    if (batch_has_err_dense(ctx)) break;
    size_t k = batch_claim_dense(ctx);
    if (k >= ctx->n_src) break;

    node_t src = ctx->sources[k];
    weight_t *d_row = ctx->d_out + k * (size_t)n;
    node_t *pr_row = ctx->has_pr ? (ctx->pr_out + k * (size_t)n) : NULL;
    bpath_result res;
    bpath_status st;

    if (ctx->bounded) {
      node_t n_settled = 0;
      st = bpath_query_sparse_ws(ws, ctx->g, &src, NULL, 1, &ctx->opts, sbuf, n,
                                 &n_settled, &res);
      if (st != BPATH_OK) {
        batch_set_err_dense(ctx, (int)st);
        break;
      }
      for (node_t i = 0; i < n; ++i) {
        d_row[i] = (weight_t)INFINITY;
      }
      if (pr_row) {
        int32_t *pri = (int32_t *)pr_row;
        int32_t sent = ctx->no_pred_sentinel;
        for (node_t i = 0; i < n; ++i) {
          pri[i] = sent;
        }
        for (node_t i = 0; i < n_settled; ++i) {
          node_t v = sbuf[i].v;
          d_row[v] = sbuf[i].d;
          pri[v] = (sbuf[i].pr == NODE_MAX) ? sent : (int32_t)sbuf[i].pr;
        }
      } else {
        for (node_t i = 0; i < n_settled; ++i) {
          d_row[sbuf[i].v] = sbuf[i].d;
        }
      }
    } else {
      st = bpath_solve_ws(ws, ctx->g, &src, NULL, 1, &ctx->opts, d_row, pr_row,
                          NULL, &res);
      if (st != BPATH_OK) {
        batch_set_err_dense(ctx, (int)st);
        break;
      }
      if (pr_row && ctx->no_pred_sentinel != -1) {
        int32_t *pri = (int32_t *)pr_row;
        int32_t sent = ctx->no_pred_sentinel;
        for (node_t i = 0; i < n; ++i) {
          if (pr_row[i] == NODE_MAX) pri[i] = sent;
        }
      }
    }
  }

  csr_release_slot(ctx->owner, &slot);
}

#ifdef _WIN32
static DWORD WINAPI dense_batch_win_thread(LPVOID arg) {
  dense_batch_worker_loop((DenseBatchCtx *)arg);
  return 0;
}
#else
static void *dense_batch_posix_thread(void *arg) {
  dense_batch_worker_loop((DenseBatchCtx *)arg);
  return NULL;
}
#endif

static PyObject *CsrGraph_solve_batch_into(CsrGraphObject *self,
                                           PyObject *args) {
  PyObject *src_obj = NULL, *d_out_obj = NULL, *pr_out_obj = Py_None;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, exec_code = 0, kernel_code = 0, n_threads = 1;
  int no_pred_sentinel = -1;

  if (!PyArg_ParseTuple(args, "OdpiiiiOO", &src_obj, &budget, &exclusive,
                        &exec_code, &kernel_code, &n_threads, &no_pred_sentinel,
                        &d_out_obj, &pr_out_obj)) {
    return NULL;
  }

  node_t *sources = NULL;
  size_t n_src = 0;
  if (read_u32_buffer(src_obj, &sources, &n_src) < 0) {
    return NULL;
  }
  node_t n = self->g.n;
  for (size_t i = 0; i < n_src; ++i) {
    if (sources[i] >= n) {
      free(sources);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: batch source out of bounds [0, n)");
      return NULL;
    }
  }
  if (n_src == 0 || n == 0) {
    free(sources);
    Py_RETURN_NONE;
  }
  if (n_src > (SIZE_MAX / sizeof(weight_t)) / (size_t)n) {
    free(sources);
    return PyErr_NoMemory();
  }

  Py_buffer d_view, pr_view;
  memset(&d_view, 0, sizeof(d_view));
  memset(&pr_view, 0, sizeof(pr_view));
  int has_pr = (pr_out_obj != Py_None);

  if (PyObject_GetBuffer(d_out_obj, &d_view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    free(sources);
    return NULL;
  }
  if (check_writable_f64_buf(&d_view, "d_out") < 0 ||
      (size_t)d_view.len < n_src * (size_t)n * sizeof(weight_t)) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: d_out buffer too small for (len(sources), n)");
    }
    PyBuffer_Release(&d_view);
    free(sources);
    return NULL;
  }

  if (has_pr) {
    if (PyObject_GetBuffer(pr_out_obj, &pr_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      PyBuffer_Release(&d_view);
      free(sources);
      return NULL;
    }
    if (check_writable_u32_buf(&pr_view, "pr_out") < 0 ||
        (size_t)pr_view.len < n_src * (size_t)n * sizeof(node_t)) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: pr_out buffer too small for (len(sources), n)");
      }
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(sources);
      return NULL;
    }
  }

  DenseBatchCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.owner = self;
  ctx.g = &self->g;
  ctx.sources = sources;
  ctx.n_src = n_src;
  ctx.opts = bpath_opts_default();
  ctx.bounded = isfinite(budget) ? 1 : 0;
  ctx.opts.budget = ctx.bounded ? (weight_t)budget : BPATH_UNBOUNDED;
  ctx.opts.flags = exec_flag_from_int(exec_code) | kernel_flag_from_int(kernel_code);
  if (exclusive) ctx.opts.flags |= BPATH_BOUND_EXCLUSIVE;
  ctx.has_pr = has_pr;
  ctx.no_pred_sentinel = (int32_t)no_pred_sentinel;
  ctx.d_out = (weight_t *)d_view.buf;
  ctx.pr_out = has_pr ? (node_t *)pr_view.buf : NULL;

  size_t nt = (n_threads <= 1) ? 1u : (size_t)n_threads;
  if (nt > n_src) nt = n_src;
  if (nt > 128u) nt = 128u;

  Py_BEGIN_ALLOW_THREADS
  if (nt == 1u) {
    dense_batch_worker_loop(&ctx);
  } else {
#ifdef _WIN32
    HANDLE th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      th[t] = CreateThread(NULL, 0, dense_batch_win_thread, &ctx, 0, NULL);
      if (!th[t]) break;
      spawned++;
    }
    dense_batch_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      WaitForSingleObject(th[t], INFINITE);
      CloseHandle(th[t]);
    }
#else
    pthread_t th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      if (pthread_create(&th[t], NULL, dense_batch_posix_thread, &ctx) != 0) {
        break;
      }
      spawned++;
    }
    dense_batch_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      pthread_join(th[t], NULL);
    }
#endif
  }
  Py_END_ALLOW_THREADS

  if (has_pr) PyBuffer_Release(&pr_view);
  PyBuffer_Release(&d_view);
  free(sources);

  int err = (int)ctx.err_code;
  if (err < 0) {
    return PyErr_NoMemory();
  }
  if (err > 0) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s",
                 bpath_status_str((bpath_status)err));
    return NULL;
  }
  Py_RETURN_NONE;
}

typedef struct {
  int32_t col;
  double val;
} SparsePair;

static int cmp_sparse_pair(const void *a, const void *b) {
  int32_t ca = ((const SparsePair *)a)->col;
  int32_t cb = ((const SparsePair *)b)->col;
  return (ca > cb) - (ca < cb);
}

typedef struct {
  CsrGraphObject *owner;
  const bpath_graph *g;
  const node_t *sources;
  size_t n_src;
  bpath_opts opts;
  int include_self;
  node_t keep_k;
  int32_t **row_cols;
  double **row_vals;
  node_t *row_lens;
#ifdef _WIN32
  volatile LONG next_idx;
  volatile LONG err_code;
#else
  size_t next_idx;
  int err_code;
#endif
} SparseCsrBatchCtx;

static size_t batch_claim_sparse(SparseCsrBatchCtx *ctx) {
#ifdef _WIN32
  LONG prev = InterlockedIncrement(&ctx->next_idx) - 1;
  return (size_t)prev;
#else
  return __atomic_fetch_add(&ctx->next_idx, (size_t)1, __ATOMIC_RELAXED);
#endif
}

static void batch_set_err_sparse(SparseCsrBatchCtx *ctx, int st) {
#ifdef _WIN32
  InterlockedCompareExchange(&ctx->err_code, (LONG)st, 0);
#else
  int expected = 0;
  __atomic_compare_exchange_n(&ctx->err_code, &expected, st, 0,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
}

static int batch_has_err_sparse(const SparseCsrBatchCtx *ctx) {
#ifdef _WIN32
  return ctx->err_code != 0;
#else
  return __atomic_load_n(&ctx->err_code, __ATOMIC_RELAXED) != 0;
#endif
}

static void sparse_csr_worker_loop(SparseCsrBatchCtx *ctx) {
  node_t n = ctx->g->n;
  node_t buf_cap =
      (ctx->opts.max_settled > 0 && ctx->opts.max_settled < n)
          ? ctx->opts.max_settled
          : n;
  BatchWorkerSlot slot;
  if (csr_acquire_slot(ctx->owner, (size_t)buf_cap, &slot) < 0) {
    batch_set_err_sparse(ctx, -1);
    return;
  }
  bpath_workspace *ws = slot.ws;
  bpath_entry *sbuf = slot.sbuf;

  for (;;) {
    if (batch_has_err_sparse(ctx)) break;
    size_t k = batch_claim_sparse(ctx);
    if (k >= ctx->n_src) break;

    node_t src = ctx->sources[k];
    node_t n_settled = 0;
    bpath_result res;
    bpath_status st = bpath_query_sparse_ws(
        ws, ctx->g, &src, NULL, 1, &ctx->opts, sbuf, buf_cap, &n_settled, &res);
    if (st != BPATH_OK) {
      batch_set_err_sparse(ctx, (int)st);
      break;
    }

    size_t need_pairs = (size_t)n_settled * sizeof(SparsePair);
    if (need_pairs > slot.pairs_cap) {
      void *np = realloc(slot.pairs, need_pairs);
      if (!np) {
        batch_set_err_sparse(ctx, -1);
        break;
      }
      slot.pairs = np;
      slot.pairs_cap = need_pairs;
    }
    SparsePair *pairs = (SparsePair *)slot.pairs;

    node_t kept = 0;
    for (node_t i = 0; i < n_settled; ++i) {
      if (!ctx->include_self && sbuf[i].v == src) continue;
      pairs[kept].col = (int32_t)sbuf[i].v;
      pairs[kept].val = (double)sbuf[i].d;
      kept++;
      if (ctx->keep_k > 0 && kept >= ctx->keep_k) break;
    }

    if (kept > 1) {
      qsort(pairs, (size_t)kept, sizeof(SparsePair), cmp_sparse_pair);
    }
    if (kept > 0) {
      int32_t *rc = (int32_t *)malloc((size_t)kept * sizeof(int32_t));
      double *rv = (double *)malloc((size_t)kept * sizeof(double));
      if (!rc || !rv) {
        free(rc);
        free(rv);
        batch_set_err_sparse(ctx, -1);
        break;
      }
      for (node_t i = 0; i < kept; ++i) {
        rc[i] = pairs[i].col;
        rv[i] = pairs[i].val;
      }
      ctx->row_cols[k] = rc;
      ctx->row_vals[k] = rv;
    }
    ctx->row_lens[k] = kept;
  }

  csr_release_slot(ctx->owner, &slot);
}

#ifdef _WIN32
static DWORD WINAPI sparse_csr_win_thread(LPVOID arg) {
  sparse_csr_worker_loop((SparseCsrBatchCtx *)arg);
  return 0;
}
#else
static void *sparse_csr_posix_thread(void *arg) {
  sparse_csr_worker_loop((SparseCsrBatchCtx *)arg);
  return NULL;
}
#endif

static PyObject *CsrGraph_sparse_batch_csr_raw(CsrGraphObject *self,
                                               PyObject *args) {
  PyObject *src_obj = NULL, *max_settled_obj = NULL, *keep_k_obj = NULL;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, include_self = 1, exec_code = 0, kernel_code = 0;
  int n_threads = 1;

  if (!PyArg_ParseTuple(args, "OdpOOp" "iii", &src_obj, &budget, &exclusive,
                        &max_settled_obj, &keep_k_obj, &include_self,
                        &exec_code, &kernel_code, &n_threads)) {
    return NULL;
  }

  node_t max_settled = 0, keep_k = 0;
  if (parse_u32_arg(max_settled_obj, &max_settled, (uint64_t)NODE_MAX,
                    "max_settled", PyExc_OverflowError) < 0 ||
      parse_u32_arg(keep_k_obj, &keep_k, (uint64_t)NODE_MAX, "keep_k",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }

  node_t *sources = NULL;
  size_t n_src = 0;
  if (read_u32_buffer(src_obj, &sources, &n_src) < 0) {
    return NULL;
  }
  node_t n = self->g.n;
  for (size_t i = 0; i < n_src; ++i) {
    if (sources[i] >= n) {
      free(sources);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: batch source out of bounds [0, n)");
      return NULL;
    }
  }

  if (n_src == 0) {
    free(sources);
    PyObject *ind_ba = PyByteArray_FromStringAndSize(NULL, sizeof(int64_t));
    PyObject *col_ba = PyByteArray_FromStringAndSize(NULL, 0);
    PyObject *val_ba = PyByteArray_FromStringAndSize(NULL, 0);
    if (!ind_ba || !col_ba || !val_ba) {
      Py_XDECREF(ind_ba);
      Py_XDECREF(col_ba);
      Py_XDECREF(val_ba);
      return NULL;
    }
    *(int64_t *)PyByteArray_AS_STRING(ind_ba) = 0;
    return Py_BuildValue("(NNN)", ind_ba, col_ba, val_ba);
  }
  if (n_src > ((size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) - 1u) {
    free(sources);
    return PyErr_NoMemory();
  }

  int32_t **row_cols = (int32_t **)calloc(n_src, sizeof(int32_t *));
  double **row_vals = (double **)calloc(n_src, sizeof(double *));
  node_t *row_lens = (node_t *)calloc(n_src, sizeof(node_t));
  if (!row_cols || !row_vals || !row_lens) {
    free(sources);
    free(row_cols);
    free(row_vals);
    free(row_lens);
    return PyErr_NoMemory();
  }

  SparseCsrBatchCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.owner = self;
  ctx.g = &self->g;
  ctx.sources = sources;
  ctx.n_src = n_src;
  ctx.opts = bpath_opts_default();
  ctx.opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  ctx.opts.max_settled = max_settled;
  ctx.opts.flags = exec_flag_from_int(exec_code) | kernel_flag_from_int(kernel_code);
  if (exclusive) ctx.opts.flags |= BPATH_BOUND_EXCLUSIVE;
  ctx.include_self = include_self;
  ctx.keep_k = keep_k;
  ctx.row_cols = row_cols;
  ctx.row_vals = row_vals;
  ctx.row_lens = row_lens;

  size_t nt = (n_threads <= 1) ? 1u : (size_t)n_threads;
  if (nt > n_src) nt = n_src;
  if (nt > 128u) nt = 128u;

  Py_BEGIN_ALLOW_THREADS
  if (nt == 1u) {
    sparse_csr_worker_loop(&ctx);
  } else {
#ifdef _WIN32
    HANDLE th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      th[t] = CreateThread(NULL, 0, sparse_csr_win_thread, &ctx, 0, NULL);
      if (!th[t]) break;
      spawned++;
    }
    sparse_csr_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      WaitForSingleObject(th[t], INFINITE);
      CloseHandle(th[t]);
    }
#else
    pthread_t th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      if (pthread_create(&th[t], NULL, sparse_csr_posix_thread, &ctx) != 0) {
        break;
      }
      spawned++;
    }
    sparse_csr_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      pthread_join(th[t], NULL);
    }
#endif
  }
  Py_END_ALLOW_THREADS

  free(sources);
  int err = (int)ctx.err_code;
  if (err != 0) {
    for (size_t i = 0; i < n_src; ++i) {
      free(row_cols[i]);
      free(row_vals[i]);
    }
    free(row_cols);
    free(row_vals);
    free(row_lens);
    if (err < 0) return PyErr_NoMemory();
    PyErr_Format(PyExc_ValueError, "bpath_py: %s",
                 bpath_status_str((bpath_status)err));
    return NULL;
  }

  size_t total_nnz = 0;
  for (size_t i = 0; i < n_src; ++i) {
    if ((size_t)row_lens[i] >
        ((size_t)PY_SSIZE_T_MAX / sizeof(double)) - total_nnz) {
      for (size_t j = 0; j < n_src; ++j) {
        free(row_cols[j]);
        free(row_vals[j]);
      }
      free(row_cols);
      free(row_vals);
      free(row_lens);
      return PyErr_NoMemory();
    }
    total_nnz += (size_t)row_lens[i];
  }

  PyObject *ind_ba = PyByteArray_FromStringAndSize(
      NULL, (Py_ssize_t)((n_src + 1u) * sizeof(int64_t)));
  PyObject *col_ba = PyByteArray_FromStringAndSize(
      NULL, (Py_ssize_t)(total_nnz * sizeof(int32_t)));
  PyObject *val_ba = PyByteArray_FromStringAndSize(
      NULL, (Py_ssize_t)(total_nnz * sizeof(double)));
  if (!ind_ba || !col_ba || !val_ba) {
    Py_XDECREF(ind_ba);
    Py_XDECREF(col_ba);
    Py_XDECREF(val_ba);
    for (size_t i = 0; i < n_src; ++i) {
      free(row_cols[i]);
      free(row_vals[i]);
    }
    free(row_cols);
    free(row_vals);
    free(row_lens);
    return NULL;
  }

  int64_t *indptr = (int64_t *)PyByteArray_AS_STRING(ind_ba);
  int32_t *cols = (int32_t *)PyByteArray_AS_STRING(col_ba);
  double *vals = (double *)PyByteArray_AS_STRING(val_ba);

  size_t cursor = 0;
  indptr[0] = 0;
  for (size_t i = 0; i < n_src; ++i) {
    size_t len_i = (size_t)row_lens[i];
    if (len_i > 0) {
      memcpy(cols + cursor, row_cols[i], len_i * sizeof(int32_t));
      memcpy(vals + cursor, row_vals[i], len_i * sizeof(double));
      free(row_cols[i]);
      free(row_vals[i]);
      cursor += len_i;
    }
    indptr[i + 1] = (int64_t)cursor;
  }

  free(row_cols);
  free(row_vals);
  free(row_lens);
  return Py_BuildValue("(NNN)", ind_ba, col_ba, val_ba);
}

#define BP_BRANDES_TILE_SZ 8u
#define BP_BRANDES_MAX_WIN_BYTES (64u * 1024u * 1024u)
#define BP_BRANDES_MAX_WIN_TILES 64u

typedef struct {
  CsrGraphObject *owner;
  const bpath_graph *g;
  const node_t *sources;
  size_t n_src;
  size_t win_lo;
  size_t win_cnt;
  bpath_opts opts;
  int endpoints;
  double *tile_bufs;
#ifdef _WIN32
  volatile LONG next_tile;
  volatile LONG err_code;
#else
  size_t next_tile;
  int err_code;
#endif
} BrandesBatchCtx;

static size_t brandes_claim_tile(BrandesBatchCtx *ctx) {
#ifdef _WIN32
  LONG prev = InterlockedIncrement(&ctx->next_tile) - 1;
  return (size_t)prev;
#else
  return __atomic_fetch_add(&ctx->next_tile, (size_t)1, __ATOMIC_RELAXED);
#endif
}

static void brandes_set_err(BrandesBatchCtx *ctx, int st) {
#ifdef _WIN32
  InterlockedCompareExchange(&ctx->err_code, (LONG)st, 0);
#else
  int expected = 0;
  __atomic_compare_exchange_n(&ctx->err_code, &expected, st, 0,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
}

static int brandes_has_err(const BrandesBatchCtx *ctx) {
#ifdef _WIN32
  return ctx->err_code != 0;
#else
  return __atomic_load_n(&ctx->err_code, __ATOMIC_RELAXED) != 0;
#endif
}

static void brandes_worker_loop(BrandesBatchCtx *ctx) {
  node_t n = ctx->g->n;
  if (n == 0 || ctx->win_cnt == 0) {
    return;
  }

  BatchWorkerSlot slot;
  if (csr_acquire_slot(ctx->owner, (size_t)n, &slot) < 0) {
    brandes_set_err(ctx, -1);
    return;
  }

  size_t m_cap = (ctx->g->m > 0) ? (size_t)ctx->g->m : 1u;
  double *dist = (double *)malloc((size_t)n * sizeof(double));
  double *sigma = (double *)malloc((size_t)n * sizeof(double));
  double *delta = (double *)malloc((size_t)n * sizeof(double));
  node_t *settle_pos = (node_t *)malloc((size_t)n * sizeof(node_t));
  int32_t *pred_head = (int32_t *)malloc((size_t)n * sizeof(int32_t));
  int32_t *pred_u = (int32_t *)malloc(m_cap * sizeof(int32_t));
  int32_t *pred_next = (int32_t *)malloc(m_cap * sizeof(int32_t));
  if (!dist || !sigma || !delta || !settle_pos || !pred_head || !pred_u ||
      !pred_next) {
    free(dist);
    free(sigma);
    free(delta);
    free(settle_pos);
    free(pred_head);
    free(pred_u);
    free(pred_next);
    csr_release_slot(ctx->owner, &slot);
    brandes_set_err(ctx, -1);
    return;
  }

  for (node_t i = 0; i < n; ++i) {
    dist[i] = INFINITY;
    settle_pos[i] = NODE_MAX;
    pred_head[i] = -1;
  }

  bpath_workspace *ws = slot.ws;
  bpath_entry *sbuf = slot.sbuf;
  const node_t *off = ctx->g->offset;
  const Edge *edges = ctx->g->edges;

  for (;;) {
    if (brandes_has_err(ctx)) break;
    size_t local_tile = brandes_claim_tile(ctx);
    if (local_tile >= ctx->win_cnt) break;

    size_t tile_id = ctx->win_lo + local_tile;
    size_t lo = tile_id * BP_BRANDES_TILE_SZ;
    size_t hi = lo + BP_BRANDES_TILE_SZ;
    if (hi > ctx->n_src) hi = ctx->n_src;
    double *local_bc = ctx->tile_bufs + local_tile * (size_t)n;

    for (size_t idx = lo; idx < hi; ++idx) {
      node_t src = ctx->sources[idx];
      node_t n_settled = 0;
      bpath_result res;
      bpath_status st = bpath_query_sparse_ws(
          ws, ctx->g, &src, NULL, 1, &ctx->opts, sbuf, n, &n_settled, &res);
      if (st != BPATH_OK) {
        brandes_set_err(ctx, (int)st);
        break;
      }
      if (n_settled <= 1) {
        continue;
      }

      for (node_t i = 0; i < n_settled; ++i) {
        node_t v = sbuf[i].v;
        dist[v] = (double)sbuf[i].d;
        settle_pos[v] = i;
        sigma[v] = 0.0;
        delta[v] = 0.0;
        pred_head[v] = -1;
      }
      sigma[src] = 1.0;

      size_t pred_cnt = 0u;
      for (node_t i = 0; i < n_settled; ++i) {
        node_t u = sbuf[i].v;
        double su = sigma[u];
        if (su == 0.0) continue;
        double du = dist[u];
        for (node_t p = off[u]; p < off[u + 1u]; ++p) {
          node_t v = edges[p].v;
          if (v == u) continue;
          node_t vpos = settle_pos[v];
          if (vpos <= i || vpos >= n_settled) continue;
          double dv = dist[v];
          double cand = du + (double)edges[p].w;
          double tol = 1e-12 * ((dv < 1.0) ? 1.0 : dv);
          if (fabs(cand - dv) <= tol && pred_cnt < m_cap) {
            sigma[v] += su;
            pred_u[pred_cnt] = (int32_t)u;
            pred_next[pred_cnt] = pred_head[v];
            pred_head[v] = (int32_t)pred_cnt++;
          }
        }
      }

      if (ctx->endpoints) {
        local_bc[src] += (double)(n_settled - 1u);
      }
      for (node_t rev = n_settled; rev > 0; --rev) {
        node_t w_node = sbuf[rev - 1u].v;
        double sw = sigma[w_node];
        if (sw > 0.0) {
          double coeff = (1.0 + delta[w_node]) / sw;
          for (int32_t e = pred_head[w_node]; e >= 0; e = pred_next[e]) {
            int32_t vp = pred_u[e];
            delta[vp] += sigma[vp] * coeff;
          }
        }
        if (w_node != src) {
          local_bc[w_node] += delta[w_node] + (ctx->endpoints ? 1.0 : 0.0);
        }
      }

      for (node_t i = 0; i < n_settled; ++i) {
        node_t v = sbuf[i].v;
        dist[v] = INFINITY;
        settle_pos[v] = NODE_MAX;
        pred_head[v] = -1;
      }
    }
  }

  free(dist);
  free(sigma);
  free(delta);
  free(settle_pos);
  free(pred_head);
  free(pred_u);
  free(pred_next);
  csr_release_slot(ctx->owner, &slot);
}

#ifdef _WIN32
static DWORD WINAPI brandes_win_thread(LPVOID arg) {
  brandes_worker_loop((BrandesBatchCtx *)arg);
  return 0;
}
#else
static void *brandes_posix_thread(void *arg) {
  brandes_worker_loop((BrandesBatchCtx *)arg);
  return NULL;
}
#endif

static PyObject *CsrGraph_brandes_betweenness_raw(CsrGraphObject *self,
                                                  PyObject *args) {
  PyObject *src_obj = NULL;
  double budget = (double)BPATH_UNBOUNDED;
  int endpoints = 0, n_threads = 1;
  if (!PyArg_ParseTuple(args, "Odpi", &src_obj, &budget, &endpoints,
                        &n_threads)) {
    return NULL;
  }
  if (isnan(budget) || budget < 0.0) {
    PyErr_SetString(PyExc_ValueError,
                    "bpath_py: budget must be non-negative and not NaN");
    return NULL;
  }

  node_t n = self->g.n;
  node_t m = self->g.m;
  if ((uint64_t)n > (uint64_t)INT32_MAX || (uint64_t)m > (uint64_t)INT32_MAX) {
    PyErr_SetString(PyExc_OverflowError,
                    "bpath_py: Brandes supports graphs with at most INT32_MAX nodes and arcs");
    return NULL;
  }
#if SIZE_MAX <= UINT32_MAX
  if ((size_t)n > (size_t)PY_SSIZE_T_MAX / sizeof(double)) {
    return PyErr_NoMemory();
  }
#endif

  node_t *sources = NULL;
  size_t n_src = 0;
  if (read_u32_buffer(src_obj, &sources, &n_src) < 0) return NULL;

  for (size_t i = 0; i < n_src; ++i) {
    if (sources[i] >= n) {
      free(sources);
      PyErr_SetString(PyExc_ValueError, "bpath_py: source out of bounds [0, n)");
      return NULL;
    }
  }
  for (node_t i = 0; i < m; ++i) {
    weight_t ew = self->g.edges[i].w;
    if (!(ew > 0.0) || !isfinite((double)ew)) {
      free(sources);
      PyErr_SetString(
          PyExc_ValueError,
          "bpath_py: Brandes requires strictly positive finite edge weights");
      return NULL;
    }
  }

  PyObject *out_ba =
      PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n * sizeof(double)));
  if (!out_ba) {
    free(sources);
    return NULL;
  }
  double *out_ptr = (double *)PyByteArray_AS_STRING(out_ba);
  if (n > 0) memset(out_ptr, 0, (size_t)n * sizeof(double));
  if (n == 0 || n_src == 0) {
    free(sources);
    return out_ba;
  }

  size_t row_bytes = (size_t)n * sizeof(double);
  size_t n_tiles = (n_src + BP_BRANDES_TILE_SZ - 1u) / BP_BRANDES_TILE_SZ;
  size_t max_win_tiles = BP_BRANDES_MAX_WIN_BYTES / row_bytes;
  if (max_win_tiles == 0u) max_win_tiles = 1u;
  if (max_win_tiles > BP_BRANDES_MAX_WIN_TILES) {
    max_win_tiles = BP_BRANDES_MAX_WIN_TILES;
  }
  size_t win_cap = (n_tiles < max_win_tiles) ? n_tiles : max_win_tiles;
  if (win_cap > (SIZE_MAX / sizeof(double)) / (size_t)n) {
    Py_DECREF(out_ba);
    free(sources);
    return PyErr_NoMemory();
  }
  double *tile_bufs = (double *)calloc(win_cap * (size_t)n, sizeof(double));
  if (!tile_bufs) {
    Py_DECREF(out_ba);
    free(sources);
    return PyErr_NoMemory();
  }

  BrandesBatchCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.owner = self;
  ctx.g = &self->g;
  ctx.sources = sources;
  ctx.n_src = n_src;
  ctx.opts = bpath_opts_default();
  ctx.opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  ctx.endpoints = endpoints;
  ctx.tile_bufs = tile_bufs;

  Py_BEGIN_ALLOW_THREADS
  for (size_t win_lo = 0; win_lo < n_tiles && !ctx.err_code; win_lo += win_cap) {
    size_t win_cnt = n_tiles - win_lo;
    if (win_cnt > win_cap) win_cnt = win_cap;
    if (win_lo > 0) {
      memset(tile_bufs, 0, win_cnt * row_bytes);
    }
    ctx.win_lo = win_lo;
    ctx.win_cnt = win_cnt;
    ctx.next_tile = 0;

    size_t nt = (n_threads <= 1) ? 1u : (size_t)n_threads;
    if (nt > win_cnt) nt = win_cnt;
    if (nt > 64u) nt = 64u;

    if (nt == 1u) {
      brandes_worker_loop(&ctx);
    } else {
#ifdef _WIN32
      HANDLE th[64];
      size_t spawned = 0;
      for (size_t t = 0; t < nt - 1u; ++t) {
        th[t] = CreateThread(NULL, 0, brandes_win_thread, &ctx, 0, NULL);
        if (!th[t]) break;
        spawned++;
      }
      brandes_worker_loop(&ctx);
      for (size_t t = 0; t < spawned; ++t) {
        WaitForSingleObject(th[t], INFINITE);
        CloseHandle(th[t]);
      }
#else
      pthread_t th[64];
      size_t spawned = 0;
      for (size_t t = 0; t < nt - 1u; ++t) {
        if (pthread_create(&th[t], NULL, brandes_posix_thread, &ctx) != 0) {
          break;
        }
        spawned++;
      }
      brandes_worker_loop(&ctx);
      for (size_t t = 0; t < spawned; ++t) {
        pthread_join(th[t], NULL);
      }
#endif
    }
    if (!ctx.err_code) {
      for (size_t t = 0; t < win_cnt; ++t) {
        const double *tb = tile_bufs + t * (size_t)n;
        for (node_t v = 0; v < n; ++v) {
          out_ptr[v] += tb[v];
        }
      }
    }
  }
  Py_END_ALLOW_THREADS

  free(tile_bufs);
  free(sources);

  int err = (int)ctx.err_code;
  if (err < 0) {
    Py_DECREF(out_ba);
    return PyErr_NoMemory();
  }
  if (err > 0) {
    Py_DECREF(out_ba);
    PyErr_Format(PyExc_ValueError, "bpath_py: %s",
                 bpath_status_str((bpath_status)err));
    return NULL;
  }
  return out_ba;
}

static PyMethodDef CsrGraph_methods[] = {
    {"from_csr_buffers", (PyCFunction)CsrGraph_from_csr_buffers,
     METH_VARARGS | METH_CLASS, NULL},
    {"from_edge_buffers", (PyCFunction)CsrGraph_from_edge_buffers,
     METH_VARARGS | METH_CLASS, NULL},
    {"solve_into", (PyCFunction)CsrGraph_solve_into, METH_VARARGS, NULL},
    {"solve_batch_into", (PyCFunction)CsrGraph_solve_batch_into, METH_VARARGS,
     NULL},
    {"query_sparse_raw", (PyCFunction)CsrGraph_query_sparse_raw, METH_VARARGS,
     NULL},
    {"sparse_batch_csr_raw", (PyCFunction)CsrGraph_sparse_batch_csr_raw,
     METH_VARARGS, NULL},
    {"brandes_betweenness_raw", (PyCFunction)CsrGraph_brandes_betweenness_raw,
     METH_VARARGS, NULL},
    {"shortest_path_p2p", (PyCFunction)CsrGraph_shortest_path_p2p, METH_VARARGS,
     NULL},
    {"shortest_path_astar_raw", (PyCFunction)CsrGraph_shortest_path_astar_raw,
     METH_VARARGS, NULL},
    {"shortest_path_alt_raw", (PyCFunction)CsrGraph_shortest_path_alt_raw,
     METH_VARARGS, NULL},
    {"solve_time_dependent_into",
     (PyCFunction)CsrGraph_solve_time_dependent_into, METH_VARARGS, NULL},
    {"shortest_path_time_dependent_raw",
     (PyCFunction)CsrGraph_shortest_path_time_dependent_raw, METH_VARARGS, NULL},
    {"shortest_path_with_turns_raw",
     (PyCFunction)CsrGraph_shortest_path_with_turns_raw, METH_VARARGS, NULL},
    {"arc_range", (PyCFunction)CsrGraph_arc_range, METH_O, NULL},
    {"edge", (PyCFunction)CsrGraph_edge, METH_O, NULL},
    {"num_nodes", (PyCFunction)CsrGraph_num_nodes, METH_NOARGS, NULL},
    {"num_arcs", (PyCFunction)CsrGraph_num_arcs, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CsrGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CsrGraph",
    .tp_basicsize = sizeof(CsrGraphObject),
    .tp_dealloc = (destructor)CsrGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = CsrGraph_methods,
};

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
     METH_O | METH_CLASS, NULL},
    {"shortest_path_bidirectional_raw",
     (PyCFunction)BiCsrGraph_shortest_path_bidirectional_raw, METH_VARARGS,
     NULL},
    {"shortest_path_bidirectional_alt_raw",
     (PyCFunction)BiCsrGraph_shortest_path_bidirectional_alt_raw, METH_VARARGS,
     NULL},
    {"num_nodes", (PyCFunction)BiCsrGraph_num_nodes, METH_NOARGS, NULL},
    {"num_arcs", (PyCFunction)BiCsrGraph_num_arcs, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject BiCsrGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.BiCsrGraph",
    .tp_basicsize = sizeof(BiCsrGraphObject),
    .tp_dealloc = (destructor)BiCsrGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = BiCsrGraph_methods,
};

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
    {"sparse_node", (PyCFunction)CompactWorkspace_sparse_node, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CompactWorkspaceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CompactWorkspace",
    .tp_basicsize = sizeof(CompactWorkspaceObject),
    .tp_dealloc = (destructor)CompactWorkspace_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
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

typedef struct {
  const bpath_compact_graph *cg;
  const node_t *sources;
  size_t n_src;
  int has_pr;
  int32_t no_pred_sentinel;
  float *d_out;
  uint32_t *pr_out;
#ifdef _WIN32
  volatile LONG next_idx;
  volatile LONG err_code;
#else
  size_t next_idx;
  int err_code;
#endif
} CompactBatchCtx;

static size_t compact_batch_claim(CompactBatchCtx *ctx) {
#ifdef _WIN32
  LONG prev = InterlockedIncrement(&ctx->next_idx) - 1;
  return (size_t)prev;
#else
  return __atomic_fetch_add(&ctx->next_idx, (size_t)1, __ATOMIC_RELAXED);
#endif
}

static void compact_batch_set_err(CompactBatchCtx *ctx, int st) {
#ifdef _WIN32
  InterlockedCompareExchange(&ctx->err_code, (LONG)st, 0);
#else
  int expected = 0;
  __atomic_compare_exchange_n(&ctx->err_code, &expected, st, 0,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
}

static int compact_batch_has_err(const CompactBatchCtx *ctx) {
#ifdef _WIN32
  return ctx->err_code != 0;
#else
  return __atomic_load_n(&ctx->err_code, __ATOMIC_RELAXED) != 0;
#endif
}

static void compact_batch_worker_loop(CompactBatchCtx *ctx) {
  bpath_compact_workspace *cws = bpath_compact_workspace_create();
  if (!cws) {
    compact_batch_set_err(ctx, -1);
    return;
  }
  uint32_t n = ctx->cg->n;
  for (;;) {
    if (compact_batch_has_err(ctx)) break;
    size_t k = compact_batch_claim(ctx);
    if (k >= ctx->n_src) break;

    uint32_t src = ctx->sources[k];
    float *d_row = ctx->d_out + k * (size_t)n;
    uint32_t *pr_row = ctx->has_pr ? (ctx->pr_out + k * (size_t)n) : NULL;
    bpath_result res;
    bpath_status st = bpath_sssp_compact(cws, ctx->cg, src, d_row, pr_row, &res);
    if (st != BPATH_OK) {
      compact_batch_set_err(ctx, (int)st);
      break;
    }
    if (pr_row && ctx->no_pred_sentinel != -1) {
      int32_t *pri = (int32_t *)pr_row;
      int32_t sent = ctx->no_pred_sentinel;
      for (uint32_t i = 0; i < n; ++i) {
        if (pr_row[i] == NODE_MAX) pri[i] = sent;
      }
    }
  }
  bpath_compact_workspace_destroy(cws);
}

#ifdef _WIN32
static DWORD WINAPI compact_batch_win_thread(LPVOID arg) {
  compact_batch_worker_loop((CompactBatchCtx *)arg);
  return 0;
}
#else
static void *compact_batch_posix_thread(void *arg) {
  compact_batch_worker_loop((CompactBatchCtx *)arg);
  return NULL;
}
#endif

static PyObject *CompactGraph_solve_batch_into(CompactGraphObject *self,
                                               PyObject *args) {
  PyObject *src_obj = NULL, *d_out_obj = NULL, *pr_out_obj = Py_None;
  int n_threads = 1, no_pred_sentinel = -1;
  if (!PyArg_ParseTuple(args, "OiiOO", &src_obj, &n_threads, &no_pred_sentinel,
                        &d_out_obj, &pr_out_obj)) {
    return NULL;
  }

  node_t *sources = NULL;
  size_t n_src = 0;
  if (read_u32_buffer(src_obj, &sources, &n_src) < 0) return NULL;

  uint32_t n = self->cg.n;
  for (size_t i = 0; i < n_src; ++i) {
    if (sources[i] >= n) {
      free(sources);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: batch source out of bounds [0, n)");
      return NULL;
    }
  }
  if (n_src == 0 || n == 0) {
    free(sources);
    Py_RETURN_NONE;
  }
  if (n_src > (SIZE_MAX / sizeof(float)) / (size_t)n) {
    free(sources);
    return PyErr_NoMemory();
  }

  Py_buffer d_view, pr_view;
  memset(&d_view, 0, sizeof(d_view));
  memset(&pr_view, 0, sizeof(pr_view));
  int has_pr = (pr_out_obj != Py_None);

  if (PyObject_GetBuffer(d_out_obj, &d_view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    free(sources);
    return NULL;
  }
  if (check_writable_f32_buf(&d_view, "d_out") < 0 ||
      (size_t)d_view.len < n_src * (size_t)n * sizeof(float)) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: d_out buffer too small for (len(sources), n)");
    }
    PyBuffer_Release(&d_view);
    free(sources);
    return NULL;
  }
  if (has_pr) {
    if (PyObject_GetBuffer(pr_out_obj, &pr_view,
                           PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
      PyBuffer_Release(&d_view);
      free(sources);
      return NULL;
    }
    if (check_writable_u32_buf(&pr_view, "pr_out") < 0 ||
        (size_t)pr_view.len < n_src * (size_t)n * sizeof(uint32_t)) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError,
                        "bpath_py: pr_out buffer too small for (len(sources), n)");
      }
      PyBuffer_Release(&pr_view);
      PyBuffer_Release(&d_view);
      free(sources);
      return NULL;
    }
  }

  CompactBatchCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.cg = &self->cg;
  ctx.sources = sources;
  ctx.n_src = n_src;
  ctx.has_pr = has_pr;
  ctx.no_pred_sentinel = (int32_t)no_pred_sentinel;
  ctx.d_out = (float *)d_view.buf;
  ctx.pr_out = has_pr ? (uint32_t *)pr_view.buf : NULL;

  size_t nt = (n_threads <= 1) ? 1u : (size_t)n_threads;
  if (nt > n_src) nt = n_src;
  if (nt > 128u) nt = 128u;

  Py_BEGIN_ALLOW_THREADS
  if (nt == 1u) {
    compact_batch_worker_loop(&ctx);
  } else {
#ifdef _WIN32
    HANDLE th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      th[t] = CreateThread(NULL, 0, compact_batch_win_thread, &ctx, 0, NULL);
      if (!th[t]) break;
      spawned++;
    }
    compact_batch_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      WaitForSingleObject(th[t], INFINITE);
      CloseHandle(th[t]);
    }
#else
    pthread_t th[128];
    size_t spawned = 0;
    for (size_t t = 0; t < nt - 1u; ++t) {
      if (pthread_create(&th[t], NULL, compact_batch_posix_thread, &ctx) != 0) {
        break;
      }
      spawned++;
    }
    compact_batch_worker_loop(&ctx);
    for (size_t t = 0; t < spawned; ++t) {
      pthread_join(th[t], NULL);
    }
#endif
  }
  Py_END_ALLOW_THREADS

  if (has_pr) PyBuffer_Release(&pr_view);
  PyBuffer_Release(&d_view);
  free(sources);

  int err = (int)ctx.err_code;
  if (err < 0) return PyErr_NoMemory();
  if (err > 0) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s",
                 bpath_status_str((bpath_status)err));
    return NULL;
  }
  Py_RETURN_NONE;
}

static PyMethodDef CompactGraph_methods[] = {
    {"from_csr_graph", (PyCFunction)CompactGraph_from_csr_graph,
     METH_O | METH_CLASS, NULL},
    {"from_csr_buffers", (PyCFunction)CompactGraph_from_csr_buffers,
     METH_VARARGS | METH_CLASS, NULL},
    {"from_edge_buffers", (PyCFunction)CompactGraph_from_edge_buffers,
     METH_VARARGS | METH_CLASS, NULL},
    {"solve_into", (PyCFunction)CompactGraph_solve_into, METH_VARARGS, NULL},
    {"solve_batch_into", (PyCFunction)CompactGraph_solve_batch_into,
     METH_VARARGS, NULL},
    {"driving_distance_raw", (PyCFunction)CompactGraph_driving_distance_raw,
     METH_VARARGS, NULL},
    {"voronoi_raw", (PyCFunction)CompactGraph_voronoi_raw, METH_VARARGS, NULL},
    {"shortest_path_p2p", (PyCFunction)CompactGraph_shortest_path_p2p,
     METH_VARARGS, NULL},
    {"num_nodes", (PyCFunction)CompactGraph_num_nodes, METH_NOARGS, NULL},
    {"num_arcs", (PyCFunction)CompactGraph_num_arcs, METH_NOARGS, NULL},
    {"max_weight", (PyCFunction)CompactGraph_max_weight, METH_NOARGS, NULL},
    {"all_integer_weights", (PyCFunction)CompactGraph_all_integer_weights,
     METH_NOARGS, NULL},
    {"memory_bytes", (PyCFunction)CompactGraph_memory_bytes, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject CompactGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.CompactGraph",
    .tp_basicsize = sizeof(CompactGraphObject),
    .tp_dealloc = (destructor)CompactGraph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = CompactGraph_methods,
};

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

static int spfa_has_neg_cycle(node_t n, const int32_t *pred,
                              const double *pred_w, uint32_t *vis,
                              uint32_t *epoch_io) {
  uint32_t base_ep = *epoch_io + 1u;
  if (base_ep == 0 || base_ep + n < base_ep) {
    memset(vis, 0, (size_t)n * sizeof(uint32_t));
    base_ep = 1u;
  }
  uint32_t ep = base_ep;
  for (node_t s = 0; s < n; ++s) {
    if (vis[s] >= base_ep || pred[s] < 0) continue;
    uint32_t cur_ep = ep++;
    int32_t cur = (int32_t)s;
    while (cur >= 0 && vis[cur] < base_ep) {
      vis[cur] = cur_ep;
      cur = pred[cur];
    }
    if (cur >= 0 && vis[cur] == cur_ep) {
      double sum = 0.0;
      double scale = 1.0;
      int32_t v = cur;
      for (node_t step = 0; step <= n; ++step) {
        double ew = pred_w[v];
        sum += ew;
        double aew = fabs(ew);
        if (aew > scale) scale = aew;
        v = pred[v];
        if (v == cur || v < 0) break;
      }
      if (v == cur && sum < -1e-13 * scale) {
        *epoch_io = ep;
        return 1;
      }
    }
  }
  *epoch_io = ep;
  return 0;
}

static PyObject *mod_bellman_ford_potentials(PyObject *Py_UNUSED(self),
                                             PyObject *args) {
  PyObject *n_obj = NULL, *u_obj = NULL, *v_obj = NULL, *w_obj = NULL;
  if (!PyArg_ParseTuple(args, "OOOO", &n_obj, &u_obj, &v_obj, &w_obj)) {
    return NULL;
  }
  node_t n = 0;
  if (parse_u32_arg(n_obj, &n, (uint64_t)INT32_MAX, "n",
                    PyExc_OverflowError) < 0) {
    return NULL;
  }
#if SIZE_MAX <= UINT32_MAX
  if ((size_t)n >= (SIZE_MAX >> 2) ||
      (size_t)n > (size_t)PY_SSIZE_T_MAX / sizeof(double)) {
    return PyErr_NoMemory();
  }
#endif

  node_t *us = NULL, *vs = NULL;
  weight_t *ws = NULL;
  size_t nu = 0, nv = 0, nw = 0;
  if (read_u32_buffer(u_obj, &us, &nu) < 0) return NULL;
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
  for (size_t i = 0; i < nu; ++i) {
    if (us[i] >= n || vs[i] >= n || !isfinite((double)ws[i])) {
      free(us);
      free(vs);
      free(ws);
      PyErr_SetString(PyExc_ValueError,
                      "bpath_py: edge endpoints or weight invalid");
      return NULL;
    }
    if (us[i] == vs[i] && (double)ws[i] < 0.0) {
      free(us);
      free(vs);
      free(ws);
      PyErr_SetString(PyExc_ValueError, "Negative cycle detected in graph");
      return NULL;
    }
  }

  PyObject *out_ba =
      PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n * sizeof(double)));
  if (!out_ba) {
    free(us);
    free(vs);
    free(ws);
    return NULL;
  }
  double *h = (double *)PyByteArray_AS_STRING(out_ba);
  if (n > 0) memset(h, 0, (size_t)n * sizeof(double));
  if (n == 0 || nu == 0) {
    free(us);
    free(vs);
    free(ws);
    return out_ba;
  }

  size_t q_cap = 1u;
  while (q_cap <= (size_t)n + 1u) q_cap <<= 1u;
  size_t q_mask = q_cap - 1u;

  size_t *off = (size_t *)calloc((size_t)n + 1u, sizeof(size_t));
  size_t *cur_off = (size_t *)malloc((size_t)n * sizeof(size_t));
  node_t *csr_v = (node_t *)malloc(nu * sizeof(node_t));
  double *csr_w = (double *)malloc(nu * sizeof(double));
  node_t *queue = (node_t *)malloc(q_cap * sizeof(node_t));
  uint8_t *in_q = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
  node_t *cnt = (node_t *)calloc((size_t)n, sizeof(node_t));
  int32_t *pred = (int32_t *)malloc((size_t)n * sizeof(int32_t));
  double *pred_w = (double *)calloc((size_t)n, sizeof(double));
  uint32_t *vis = (uint32_t *)calloc((size_t)n, sizeof(uint32_t));

  if (!off || !cur_off || !csr_v || !csr_w || !queue || !in_q || !cnt || !pred ||
      !pred_w || !vis) {
    Py_DECREF(out_ba);
    free(us);
    free(vs);
    free(ws);
    free(off);
    free(cur_off);
    free(csr_v);
    free(csr_w);
    free(queue);
    free(in_q);
    free(cnt);
    free(pred);
    free(pred_w);
    free(vis);
    return PyErr_NoMemory();
  }

  int neg_cycle = 0;
  Py_BEGIN_ALLOW_THREADS
  for (size_t i = 0; i < nu; ++i) off[us[i] + 1u]++;
  for (node_t u = 0; u < n; ++u) off[u + 1u] += off[u];
  memcpy(cur_off, off, (size_t)n * sizeof(size_t));
  for (size_t i = 0; i < nu; ++i) {
    size_t pos = cur_off[us[i]]++;
    csr_v[pos] = vs[i];
    csr_w[pos] = (double)ws[i];
  }

  size_t head = 0u, tail = (size_t)n;
  for (node_t u = 0; u < n; ++u) {
    queue[u] = u;
    in_q[u] = 1u;
    pred[u] = -1;
  }

  size_t relax_ops = 0u;
  size_t check_period = (size_t)n * 2u;
  uint32_t epoch = 0u;

  while (head != tail) {
    node_t u = queue[head];
    head = (head + 1u) & q_mask;
    in_q[u] = 0u;
    double hu = h[u];

    for (size_t ei = off[u]; ei < off[u + 1u]; ++ei) {
      node_t v = csr_v[ei];
      double wt = csr_w[ei];
      double hv = h[v];
      double cand = hu + wt;
      double abs_hv = fabs(hv);
      double tol = 1e-13 * ((abs_hv > 1.0) ? abs_hv : 1.0);
      if (cand < hv - tol) {
        h[v] = cand;
        pred[v] = (int32_t)u;
        pred_w[v] = wt;
        if (!in_q[v]) {
          if (++cnt[v] >= n) {
            neg_cycle = 1;
            break;
          }
          if (head != tail && cand < h[queue[head]]) {
            head = (head - 1u) & q_mask;
            queue[head] = v;
          } else {
            queue[tail] = v;
            tail = (tail + 1u) & q_mask;
          }
          in_q[v] = 1u;
        }
        if (++relax_ops >= check_period) {
          relax_ops = 0u;
          if (spfa_has_neg_cycle(n, pred, pred_w, vis, &epoch)) {
            neg_cycle = 1;
            break;
          }
        }
      }
    }
    if (neg_cycle) break;
  }
  if (!neg_cycle && spfa_has_neg_cycle(n, pred, pred_w, vis, &epoch)) {
    neg_cycle = 1;
  }
  Py_END_ALLOW_THREADS

  free(us);
  free(vs);
  free(ws);
  free(off);
  free(cur_off);
  free(csr_v);
  free(csr_w);
  free(queue);
  free(in_q);
  free(cnt);
  free(pred);
  free(pred_w);
  free(vis);

  if (neg_cycle) {
    Py_DECREF(out_ba);
    PyErr_SetString(PyExc_ValueError, "Negative cycle detected in graph");
    return NULL;
  }
  return out_ba;
}

static PyMethodDef bpath_py_methods[] = {
    {"detected_kernel", mod_detected_kernel, METH_NOARGS, NULL},
    {"kernel_is_supported", mod_kernel_is_supported, METH_O, NULL},
    {"bellman_ford_potentials", mod_bellman_ford_potentials, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef bpath_py_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bpath_py",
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
