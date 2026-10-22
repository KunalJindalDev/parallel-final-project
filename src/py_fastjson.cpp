// py_fastjson.cpp - pybind11 binding.
//
//   import fastjson
//   b = fastjson.parse_ndjson(data, threads=0, simd=True)   # GIL released during parsing
//   len(b), b.error_count, b.errors()
//   b.column('status', 'int64')          # numpy array, filled in parallel without the GIL
//   b.to_pylist()                        # list of dicts (CPython object construction, GIL held)
//   fastjson.validate_ndjson(data)       # (ok, bad) - no output materialized
//   fastjson.loads(b'{"a":1}')           # single document
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "fastjson/ndjson.h"
#include "fastjson/stage1.h"
#include <omp.h>
#include <unordered_map>
#include <string_view>
#include <memory>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace py = pybind11;
using namespace fastjson;

namespace {

struct Input {
    py::buffer_info info;
    const uint8_t* ptr = nullptr;
    size_t len = 0;
};

Input get_input(py::object data) {
    if (py::isinstance<py::str>(data)) throw py::type_error("expected a bytes-like object; encode str to bytes first (the copy is the caller's cost)");
    Input in;
    py::buffer buf = py::reinterpret_borrow<py::buffer>(data);
    in.info = buf.request(false);
    if (in.info.itemsize != 1 || (in.info.ndim != 1 && in.info.ndim != 0))
        throw py::type_error("expected a contiguous 1-D byte buffer (bytes, bytearray, memoryview, np.uint8)");
    if (in.info.ndim == 1 && in.info.strides[0] != 1) throw py::type_error("buffer must be contiguous");
    in.ptr = static_cast<const uint8_t*>(in.info.ptr);
    in.len = size_t(in.info.size) * size_t(in.info.itemsize);
    return in;
}

ParseOptions make_options(int threads, bool simd, size_t chunk_kib, bool validate_only) {
    ParseOptions o;
    o.kernel = simd ? Kernel::SIMD : Kernel::SCALAR;
    if (simd && !simd_available()) throw std::runtime_error("SIMD kernel unavailable on this CPU; pass simd=False");
    o.threads = threads <= 0 ? omp_get_max_threads() : threads;
    o.chunk_bytes = chunk_kib * 1024;
    o.validate_only = validate_only;
    return o;
}

// ---------------------------------------------------------------- materialization
struct KeyCache {
    std::unordered_map<std::string_view, PyObject*> m;
    ~KeyCache() { for (auto& kv : m) Py_DECREF(kv.second); }
    PyObject* get(const char* s, uint32_t len) {   // borrowed reference
        std::string_view sv(s, len);
        auto it = m.find(sv);
        if (it != m.end()) return it->second;
        PyObject* k = PyUnicode_DecodeUTF8(s, Py_ssize_t(len), nullptr);
        if (!k) return nullptr;
        PyUnicode_InternInPlace(&k);
        m.emplace(sv, k);
        return k;
    }
};

// Builds the Python object for the value at tape[t]; advances t past it.  Returns a new reference or nullptr with a Python error set.
PyObject* build(const uint64_t* tape, uint32_t& t, const uint8_t* strings, KeyCache& kc) {
    uint64_t w = tape[t];
    switch (tag_of(w)) {
    case TAG_START_OBJECT: {
        uint32_t close = container_close(w);
        PyObject* d = PyDict_New();
        if (!d) return nullptr;
        t++;
        while (t < close) {
            StringRef k = string_at(strings, payload_of(tape[t]));
            PyObject* key = kc.get(k.data, k.len);
            if (!key) { Py_DECREF(d); return nullptr; }
            t++;
            PyObject* v = build(tape, t, strings, kc);
            if (!v) { Py_DECREF(d); return nullptr; }
            int rc = PyDict_SetItem(d, key, v);
            Py_DECREF(v);
            if (rc < 0) { Py_DECREF(d); return nullptr; }
        }
        t = close + 1;
        return d;
    }
    case TAG_START_ARRAY: {
        uint32_t close = container_close(w), cnt = container_count(w);
        t++;
        if (cnt < COUNT_SATURATED) {
            PyObject* l = PyList_New(Py_ssize_t(cnt));
            if (!l) return nullptr;
            for (uint32_t i = 0; i < cnt; i++) {
                PyObject* v = build(tape, t, strings, kc);
                if (!v) { Py_DECREF(l); return nullptr; }
                PyList_SET_ITEM(l, Py_ssize_t(i), v);
            }
            t = close + 1;
            return l;
        }
        PyObject* l = PyList_New(0);
        if (!l) return nullptr;
        while (t < close) {
            PyObject* v = build(tape, t, strings, kc);
            if (!v) { Py_DECREF(l); return nullptr; }
            int rc = PyList_Append(l, v); Py_DECREF(v);
            if (rc < 0) { Py_DECREF(l); return nullptr; }
        }
        t = close + 1;
        return l;
    }
    case TAG_STRING: {
        StringRef s = string_at(strings, payload_of(w));
        t++;
        return PyUnicode_DecodeUTF8(s.data, Py_ssize_t(s.len), nullptr);
    }
    case TAG_INT64:  { PyObject* o = PyLong_FromLongLong((long long)int64_t(tape[t + 1])); t += 2; return o; }
    case TAG_UINT64: { PyObject* o = PyLong_FromUnsignedLongLong((unsigned long long)tape[t + 1]); t += 2; return o; }
    case TAG_DOUBLE: { PyObject* o = PyFloat_FromDouble(word_as_double(tape[t + 1])); t += 2; return o; }
    case TAG_TRUE:  t++; Py_INCREF(Py_True); return Py_True;
    case TAG_FALSE: t++; Py_INCREF(Py_False); return Py_False;
    case TAG_NULL:  t++; Py_INCREF(Py_None); return Py_None;
    default:
        PyErr_SetString(PyExc_RuntimeError, "corrupt tape");
        return nullptr;
    }
}

py::object materialize(const RecordRef& r, KeyCache& kc) {
    uint32_t t = 1;
    PyObject* o = build(r.tape, t, r.strings, kc);
    if (!o) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(o);
}

// ---------------------------------------------------------------- Batch wrapper
struct PyBatch {
    std::unique_ptr<Batch> b;
    double read_s = 0;
    int threads = 1;
    bool simd = true;
    std::shared_ptr<std::vector<uint8_t>> owned;   // file contents when loaded via parse_ndjson_file

    size_t size() const { return size_t(b->n_records); }

    py::object getitem(int64_t i) const {
        if (i < 0) i += int64_t(b->n_records);
        if (i < 0 || uint64_t(i) >= b->n_records) throw py::index_error();
        RecordRef r = b->record(uint64_t(i));
        if (r.err != Error::OK) throw py::value_error(std::string("record ") + std::to_string(i) + ": " + error_name(r.err));
        KeyCache kc;
        return materialize(r, kc);
    }

    py::list errors() const {
        py::list out;
        for (uint64_t i = 0; i < b->n_records; i++) {
            RecordRef r = b->record(i);
            if (r.err != Error::OK) out.append(py::make_tuple(i, error_name(r.err)));
        }
        return out;
    }

    py::list to_pylist(const std::string& on_error) const {
        bool raise = on_error == "raise", skip = on_error == "skip";
        if (!raise && !skip && on_error != "none") throw py::value_error("on_error must be 'raise', 'skip' or 'none'");
        KeyCache kc;
        py::list out;
        PyObject* lst = out.ptr();
        for (size_t k = 0; k < b->chunks.size(); k++) {
            const ChunkResult& c = b->chunks[k];
            for (size_t j = 0; j < c.recs.size(); j++) {
                const RecordDesc& d = c.recs[j];
                if (d.err != Error::OK) {
                    if (raise) throw py::value_error("record " + std::to_string(b->first_rec[k] + j) + ": " + error_name(d.err));
                    if (skip) continue;
                    if (PyList_Append(lst, Py_None) < 0) throw py::error_already_set();
                    continue;
                }
                uint32_t t = 1;
                PyObject* o = build(c.arena.tape.data + d.tape_begin, t, c.arena.strings.data, kc);
                if (!o) throw py::error_already_set();
                int rc = PyList_Append(lst, o); Py_DECREF(o);
                if (rc < 0) throw py::error_already_set();
            }
        }
        return out;
    }

    // Finds the top-level key in record tape; returns tape index of the value or 0.
    static uint32_t find_key(const uint64_t* tape, const uint8_t* strings, std::string_view key) {
        if (tag_of(tape[1]) != TAG_START_OBJECT) return 0;
        uint32_t close = container_close(tape[1]);
        uint32_t t = 2;
        while (t < close) {
            StringRef k = string_at(strings, payload_of(tape[t]));
            if (k.len == key.size() && std::memcmp(k.data, key.data(), key.size()) == 0) return t + 1;
            t = t + 1 + value_extent(tape, t + 1);
        }
        return 0;
    }

    struct ColErr { uint64_t idx = UINT64_MAX; int kind = 0; };  // kind: 1 missing, 2 type mismatch, 3 record error

    template <class T, class F>
    void fill_column(std::string_view key, T* out, bool has_default, T dflt, int threads, F convert) const {
        ColErr err;
        const size_t K = b->chunks.size();
        #pragma omp parallel num_threads(threads)
        {
            ColErr local;
            #pragma omp for schedule(dynamic, 1)
            for (size_t k = 0; k < K; k++) {
                const ChunkResult& c = b->chunks[k];
                uint64_t base = b->first_rec[k];
                for (size_t j = 0; j < c.recs.size(); j++) {
                    const RecordDesc& d = c.recs[j];
                    uint64_t gi = base + j;
                    if (d.err != Error::OK) { if (has_default) out[gi] = dflt; else if (gi < local.idx) { local.idx = gi; local.kind = 3; } continue; }
                    const uint64_t* tape = c.arena.tape.data + d.tape_begin;
                    uint32_t v = find_key(tape, c.arena.strings.data, key);
                    if (v == 0 || tag_of(tape[v]) == TAG_NULL) { if (has_default) out[gi] = dflt; else if (gi < local.idx) { local.idx = gi; local.kind = 1; } continue; }
                    if (!convert(tape, v, c.arena.strings.data, out[gi])) { if (gi < local.idx) { local.idx = gi; local.kind = 2; } }
                }
            }
            #pragma omp critical
            if (local.idx < err.idx) err = local;
        }
        if (err.idx != UINT64_MAX) {
            std::string k(key);
            if (err.kind == 1) throw py::key_error("record " + std::to_string(err.idx) + " has no key '" + k + "' (pass default=...)");
            if (err.kind == 3) throw py::value_error("record " + std::to_string(err.idx) + " failed to parse (pass default=...)");
            throw py::type_error("record " + std::to_string(err.idx) + ": value of '" + k + "' has the wrong type");
        }
    }

    py::object column(const std::string& key, const std::string& dtype, py::object dflt, int threads) const {
        size_t n = size();
        int T = threads <= 0 ? omp_get_max_threads() : threads;
        bool has_default = !dflt.is_none();
        if (dtype == "int64") {
            py::array_t<int64_t> arr((py::ssize_t)n); int64_t* out = arr.mutable_data();
            int64_t d = has_default ? dflt.cast<int64_t>() : 0;
            { py::gil_scoped_release rel;
              fill_column<int64_t>(key, out, has_default, d, T, [](const uint64_t* tape, uint32_t v, const uint8_t*, int64_t& o) {
                  if (tag_of(tape[v]) != TAG_INT64) return false; o = int64_t(tape[v + 1]); return true; }); }
            return std::move(arr);
        }
        if (dtype == "float64") {
            py::array_t<double> arr((py::ssize_t)n); double* out = arr.mutable_data();
            double d = has_default ? dflt.cast<double>() : std::nan("");
            { py::gil_scoped_release rel;
              fill_column<double>(key, out, true, d, T, [](const uint64_t* tape, uint32_t v, const uint8_t*, double& o) {
                  switch (tag_of(tape[v])) {
                      case TAG_DOUBLE: o = word_as_double(tape[v + 1]); return true;
                      case TAG_INT64:  o = double(int64_t(tape[v + 1])); return true;
                      case TAG_UINT64: o = double(tape[v + 1]); return true;
                      default: return false; } }); }
            return std::move(arr);
        }
        if (dtype == "bool") {
            py::array_t<bool> arr((py::ssize_t)n); bool* out = arr.mutable_data();
            bool d = has_default ? dflt.cast<bool>() : false;
            { py::gil_scoped_release rel;
              fill_column<bool>(key, out, has_default, d, T, [](const uint64_t* tape, uint32_t v, const uint8_t*, bool& o) {
                  Tag tg = tag_of(tape[v]); if (tg == TAG_TRUE) { o = true; return true; } if (tg == TAG_FALSE) { o = false; return true; } return false; }); }
            return std::move(arr);
        }
        if (dtype == "str") {
            // phase 1 (no GIL): locate strings; phase 2 (GIL): decode
            std::vector<StringRef> refs(n);
            { py::gil_scoped_release rel;
              fill_column<StringRef>(key, refs.data(), /*has_default=*/true, StringRef{nullptr, 0}, T, [](const uint64_t* tape, uint32_t v, const uint8_t* strings, StringRef& o) {
                  if (tag_of(tape[v]) != TAG_STRING) return false; o = string_at(strings, payload_of(tape[v])); return true; }); }
            py::list out(n);
            for (size_t i = 0; i < n; i++) {
                PyObject* o;
                if (refs[i].data) { o = PyUnicode_DecodeUTF8(refs[i].data, Py_ssize_t(refs[i].len), nullptr); if (!o) throw py::error_already_set(); }
                else { o = dflt.ptr(); Py_INCREF(o); }
                PyList_SET_ITEM(out.ptr(), Py_ssize_t(i), o);
            }
            return std::move(out);
        }
        throw py::value_error("dtype must be 'int64', 'float64', 'bool' or 'str'");
    }
};

std::unique_ptr<PyBatch> do_parse(const uint8_t* ptr, size_t len, int threads, bool simd, size_t chunk_kib, bool validate_only) {
    ParseOptions o = make_options(threads, simd, chunk_kib, validate_only);
    auto pb = std::make_unique<PyBatch>();
    pb->b = std::make_unique<Batch>();
    pb->threads = o.threads; pb->simd = simd;
    {
        py::gil_scoped_release rel;
        parse_ndjson(ptr, len, o, *pb->b);
    }
    return pb;
}

} // namespace

PYBIND11_MODULE(fastjson, m) {
    m.doc() = "SIMD + OpenMP NDJSON parser (NCSU Parallel Systems final project)";
    m.attr("__version__") = "0.1.0";
    m.def("simd_available", &simd_available);
    m.def("simd_kernel_name", &simd_kernel_name);
    m.def("max_threads", []() { return omp_get_max_threads(); });

    py::class_<PyBatch>(m, "Batch")
        .def("__len__", &PyBatch::size)
        .def("__getitem__", &PyBatch::getitem)
        .def_property_readonly("error_count", [](const PyBatch& p) { return p.b->n_errors; })
        .def_property_readonly("empty_lines", [](const PyBatch& p) { return p.b->empty_lines; })
        .def_property_readonly("input_bytes", [](const PyBatch& p) { return p.b->input_bytes; })
        .def_property_readonly("parse_seconds", [](const PyBatch& p) { return p.b->wall_s; })
        .def_property_readonly("read_seconds", [](const PyBatch& p) { return p.read_s; })
        .def_property_readonly("threads", [](const PyBatch& p) { return p.threads; })
        .def_property_readonly("simd", [](const PyBatch& p) { return p.simd; })
        .def("stage_times", [](const PyBatch& p) {
            py::dict d; d["split"] = p.b->times.split; d["stage1"] = p.b->times.stage1; d["stage2"] = p.b->times.stage2; return d; },
            "Per-stage CPU seconds summed over chunks (and threads).")
        .def("errors", &PyBatch::errors, "List of (record_index, error_name) for records that failed to parse.")
        .def("to_pylist", &PyBatch::to_pylist, py::arg("on_error") = "raise",
             "Materialize every record as Python objects (like [json.loads(l) for l in lines]).")
        .def("column", &PyBatch::column, py::arg("key"), py::arg("dtype") = "int64", py::arg("default") = py::none(), py::arg("threads") = 0,
             "Extract a top-level field from every record into a numpy array (int64/float64/bool) or list (str). Runs in parallel without the GIL.");

    m.def("parse_ndjson", [](py::object data, int threads, bool simd, size_t chunk_kib) {
            Input in = get_input(data);
            return do_parse(in.ptr, in.len, threads, simd, chunk_kib, false);
        }, py::arg("data"), py::arg("threads") = 0, py::arg("simd") = true, py::arg("chunk_kib") = 0,
        "Parse a bytes-like NDJSON buffer. The GIL is released while parsing.");

    m.def("parse_ndjson_file", [](const std::string& path, int threads, bool simd, size_t chunk_kib) {
            auto buf = std::make_shared<std::vector<uint8_t>>();
            double t0 = now_s();
            {
                py::gil_scoped_release rel;
                FILE* f = fopen(path.c_str(), "rb");
                if (!f) throw std::runtime_error("cannot open " + path);
                fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
                buf->resize(size_t(sz));
                size_t got = fread(buf->data(), 1, size_t(sz), f);
                fclose(f);
                if (got != size_t(sz)) throw std::runtime_error("short read on " + path);
            }
            double t_read = now_s() - t0;
            auto pb = do_parse(buf->data(), buf->size(), threads, simd, chunk_kib, false);
            pb->read_s = t_read; pb->owned = buf;
            return pb;
        }, py::arg("path"), py::arg("threads") = 0, py::arg("simd") = true, py::arg("chunk_kib") = 0,
        "Read a file in C++ and parse it (read time reported separately in .read_seconds).");

    m.def("validate_ndjson", [](py::object data, int threads, bool simd) {
            Input in = get_input(data);
            auto pb = do_parse(in.ptr, in.len, threads, simd, 0, true);
            return py::make_tuple(pb->b->n_records - pb->b->n_errors, pb->b->n_errors);
        }, py::arg("data"), py::arg("threads") = 0, py::arg("simd") = true,
        "Validate every record without materializing output. Returns (ok_count, error_count).");

    m.def("loads", [](py::object data, bool simd) {
            Input in = get_input(data);
            if (simd && !simd_available()) throw std::runtime_error("SIMD kernel unavailable; pass simd=False");
            Batch b;
            Error e = parse_document(in.ptr, in.len, simd ? Kernel::SIMD : Kernel::SCALAR, b);
            if (e != Error::OK) throw py::value_error(std::string("invalid JSON: ") + error_name(e));
            KeyCache kc;
            return materialize(b.record(0), kc);
        }, py::arg("data"), py::arg("simd") = true, "Parse a single JSON document (bytes-like) into Python objects.");
}
