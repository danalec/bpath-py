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

  // Clear buffer error and fall back to general Python sequence of ints.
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

// =============================================================================
// Workspace Type (thread-safe per-thread reusable workspace)
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_workspace *ws;
  bpath_entry *sp_buf;
  size_t sp_cap;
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
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyTypeObject WorkspaceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "bpath_py._bpath_py.Workspace",
    .tp_basicsize = sizeof(WorkspaceObject),
    .tp_dealloc = (destructor)Workspace_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Reusable thread-local C99 bpath workspace (zero-alloc repeated queries).",
    .tp_new = Workspace_new,
};

// =============================================================================
// CsrGraph Type
// =============================================================================

typedef struct {
  PyObject_HEAD
  bpath_graph g;
  bpath_workspace *default_ws;
  bpath_entry *default_buf;
} CsrGraphObject;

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
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int resolve_workspace(CsrGraphObject *self, PyObject *ws_obj,
                             bpath_workspace **out_ws,
                             bpath_entry **out_buf) {
  if (ws_obj == NULL || ws_obj == Py_None) {
    *out_ws = self->default_ws;
    if (out_buf) {
      *out_buf = self->default_buf;
    }
    return 0;
  }
  if (!PyObject_TypeCheck(ws_obj, &WorkspaceType)) {
    PyErr_SetString(PyExc_TypeError, "bpath_py: workspace must be a bpath_py.Workspace instance or None");
    return -1;
  }
  WorkspaceObject *w = (WorkspaceObject *)ws_obj;
  if (out_buf && self->g.n > 0) {
    if (Workspace_ensure_sp_buf(w, (size_t)self->g.n) < 0) {
      return -1;
    }
    *out_buf = w->sp_buf;
  } else if (out_buf) {
    *out_buf = NULL;
  }
  *out_ws = w->ws;
  return 0;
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: offset buffer must be non-decreasing");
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: edge target out of bounds [0, n)");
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
    PyErr_SetString(PyExc_ValueError, "bpath_py: u, v, w buffers must have equal length");
    return NULL;
  }

  if ((!directed && nu > (size_t)(NODE_MAX - 2) / 2u) ||
      (directed && nu >= (size_t)(NODE_MAX - 1))) {
    free(us);
    free(vs);
    free(ws);
    PyErr_SetString(PyExc_OverflowError, "bpath_py: directed arc count exceeds uint32");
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: edge vertex out of bounds [0, n)");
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
  if (!self->default_ws || (n > 0 && !self->default_buf)) {
    Py_DECREF(self);
    return PyErr_NoMemory();
  }
  return (PyObject *)self;
}

// g.solve_into(seeds, seed_d_or_none, budget, exclusive, max_settled,
//              targets_or_none, stop_any, stop_all, exec_code,
//              d_out_buf, pr_out_or_none, root_out_or_none, workspace_or_none)
static PyObject *CsrGraph_solve_into(CsrGraphObject *self, PyObject *args) {
  PyObject *seeds_obj = NULL, *seed_d_obj = Py_None, *targets_obj = Py_None;
  PyObject *max_settled_obj = NULL;
  PyObject *d_out_obj = NULL, *pr_out_obj = Py_None, *root_out_obj = Py_None;
  PyObject *ws_obj = Py_None;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, stop_any = 0, stop_all = 0, exec_code = 0;

  if (!PyArg_ParseTuple(args, "OOdpOOppiOOO|O", &seeds_obj, &seed_d_obj,
                        &budget, &exclusive, &max_settled_obj, &targets_obj,
                        &stop_any, &stop_all, &exec_code, &d_out_obj,
                        &pr_out_obj, &root_out_obj, &ws_obj)) {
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
  if (resolve_workspace(self, ws_obj, &ws, NULL) < 0) {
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: seed_d length must match seeds length");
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
      PyErr_SetString(PyExc_OverflowError, "bpath_py: targets length exceeds uint32");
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
    PyErr_SetString(PyExc_ValueError, "bpath_py: d_out buffer too small (need n * 8 bytes)");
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: pr_out buffer too small (need n * 4 bytes)");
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: root_out buffer too small (need n * 4 bytes)");
      return NULL;
    }
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  opts.max_settled = max_settled;
  opts.targets = targets;
  opts.len_targets = (node_t)n_targets;
  opts.flags = exec_flag_from_int(exec_code);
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
//                    targets_or_none, stop_any, stop_all, exec_code, workspace_or_none)
// Returns (v_ba, pr_ba, root_ba, d_ba, settled_count, boundary, executor_str, early_stopped)
static PyObject *CsrGraph_query_sparse_raw(CsrGraphObject *self, PyObject *args) {
  PyObject *seeds_obj = NULL, *seed_d_obj = Py_None, *targets_obj = Py_None;
  PyObject *max_settled_obj = NULL;
  PyObject *ws_obj = Py_None;
  double budget = (double)BPATH_UNBOUNDED;
  int exclusive = 0, stop_any = 0, stop_all = 0, exec_code = 0;

  if (!PyArg_ParseTuple(args, "OOdpOOppi|O", &seeds_obj, &seed_d_obj, &budget,
                        &exclusive, &max_settled_obj, &targets_obj, &stop_any,
                        &stop_all, &exec_code, &ws_obj)) {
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
  if (resolve_workspace(self, ws_obj, &ws, &buf) < 0) {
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
      PyErr_SetString(PyExc_ValueError, "bpath_py: seed_d length must match seeds length");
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
      PyErr_SetString(PyExc_OverflowError, "bpath_py: targets length exceeds uint32");
      return NULL;
    }
  }

  bpath_opts opts = bpath_opts_default();
  opts.budget =
      (isinf(budget) && budget > 0.0) ? BPATH_UNBOUNDED : (weight_t)budget;
  opts.max_settled = max_settled;
  opts.targets = targets;
  opts.len_targets = (node_t)n_targets;
  opts.flags = exec_flag_from_int(exec_code);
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

// g.shortest_path_p2p(src, tgt, workspace_or_none) -> (cost, path_u32_ba) or None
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
    PyErr_SetString(PyExc_ValueError, "bpath_py: source or target out of bounds [0, n)");
    return NULL;
  }
  bpath_workspace *ws = NULL;
  bpath_entry *buf = NULL;
  if (resolve_workspace(self, ws_obj, &ws, &buf) < 0) {
    return NULL;
  }

  if (src == tgt) {
    PyObject *ba = PyByteArray_FromStringAndSize(NULL, 4);
    if (!ba) return NULL;
    uint32_t s32 = (uint32_t)src;
    memcpy(PyByteArray_AS_STRING(ba), &s32, 4);
    return Py_BuildValue("(dN)", 0.0, ba);
  }

  bpath_opts opts = bpath_opts_default();
  opts.targets = &tgt;
  opts.len_targets = 1;
  opts.flags = BPATH_BOUND_INCLUSIVE | BPATH_STOP_ANY_TARGET;

  node_t n_settled = 0;
  bpath_result res;
  bpath_status st;

  Py_BEGIN_ALLOW_THREADS
  st = bpath_query_sparse_ws(ws, &self->g, &src, NULL, 1, &opts, buf, self->g.n,
                             &n_settled, &res);
  Py_END_ALLOW_THREADS

  if (st != BPATH_OK) {
    PyErr_Format(PyExc_ValueError, "bpath_py: %s", bpath_status_str(st));
    return NULL;
  }
  if (n_settled == 0 || buf[n_settled - 1].v != tgt) {
    Py_RETURN_NONE;
  }

  double total = (double)buf[n_settled - 1].d;
  size_t cap = 64, len = 0;
  uint32_t *chain = (uint32_t *)malloc(cap * sizeof(uint32_t));
  if (!chain) {
    return PyErr_NoMemory();
  }
  node_t cur = tgt;
  for (Py_ssize_t i = (Py_ssize_t)n_settled - 1; i >= 0; --i) {
    if (buf[i].v == cur) {
      if (len == cap) {
        cap *= 2;
        uint32_t *tmp = (uint32_t *)realloc(chain, cap * sizeof(uint32_t));
        if (!tmp) {
          free(chain);
          return PyErr_NoMemory();
        }
        chain = tmp;
      }
      chain[len++] = (uint32_t)cur;
      if (cur == src || buf[i].pr == NODE_MAX) {
        break;
      }
      cur = buf[i].pr;
    }
  }

  PyObject *ba = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)len * 4);
  if (!ba) {
    free(chain);
    return NULL;
  }
  uint32_t *out = (uint32_t *)PyByteArray_AS_STRING(ba);
  for (size_t k = 0; k < len; ++k) {
    out[k] = chain[len - 1 - k];
  }
  free(chain);
  return Py_BuildValue("(dN)", total, ba);
}

static PyObject *CsrGraph_num_nodes(CsrGraphObject *self, PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.n);
}

static PyObject *CsrGraph_num_arcs(CsrGraphObject *self, PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromUnsignedLong((unsigned long)self->g.m);
}

static PyMethodDef CsrGraph_methods[] = {
    {"from_csr_buffers", (PyCFunction)CsrGraph_from_csr_buffers,
     METH_VARARGS | METH_CLASS, "Build CsrGraph directly from CSR buffers."},
    {"from_edge_buffers", (PyCFunction)CsrGraph_from_edge_buffers,
     METH_VARARGS | METH_CLASS, "Build CsrGraph in 2 linear C passes from (u, v, w) buffers."},
    {"solve_into", (PyCFunction)CsrGraph_solve_into, METH_VARARGS,
     "Zero-copy dense bounded multi-source solver directly into caller writable buffers (GIL released)."},
    {"query_sparse_raw", (PyCFunction)CsrGraph_query_sparse_raw, METH_VARARGS,
     "Sublinear O(|V_B| + |E_B|) generation-stamped sparse query returning contiguous bytearrays (GIL released)."},
    {"shortest_path_p2p", (PyCFunction)CsrGraph_shortest_path_p2p, METH_VARARGS,
     "Point-to-point shortest path with BPATH_STOP_ANY_TARGET (GIL released)."},
    {"num_nodes", (PyCFunction)CsrGraph_num_nodes, METH_NOARGS, "Vertex count."},
    {"num_arcs", (PyCFunction)CsrGraph_num_arcs, METH_NOARGS, "Directed arc count."},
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

static PyModuleDef bpath_py_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bpath_py",
    .m_doc = "Zero-dependency, GIL-releasing C99 CPython bindings for bpath.",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__bpath_py(void);

PyMODINIT_FUNC PyInit__bpath_py(void) {
  PyObject *m = PyModule_Create(&bpath_py_module);
  if (!m) {
    return NULL;
  }
  if (PyModule_AddType(m, &WorkspaceType) < 0 ||
      PyModule_AddType(m, &CsrGraphType) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
