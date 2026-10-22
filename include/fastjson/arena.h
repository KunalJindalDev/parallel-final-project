// arena.h - growable, non-zeroing output buffers used per chunk / per thread.
#pragma once
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <new>
#include <utility>

namespace fastjson {

template <class T>
struct Buf {
    T*     data = nullptr;
    size_t size = 0;
    size_t cap  = 0;

    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : data(o.data), size(o.size), cap(o.cap) { o.data = nullptr; o.size = o.cap = 0; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) { std::free(data); data = o.data; size = o.size; cap = o.cap; o.data = nullptr; o.size = o.cap = 0; }
        return *this;
    }
    ~Buf() { std::free(data); }

    void reserve(size_t n) {
        if (n <= cap) return;
        size_t nc = cap ? cap : 4096;
        while (nc < n) nc *= 2;
        T* nd = static_cast<T*>(std::realloc(data, nc * sizeof(T)));
        if (!nd) throw std::bad_alloc();
        data = nd; cap = nc;
    }
    void ensure_extra(size_t n) { reserve(size + n); }
    void clear() { size = 0; }
    T*   end() { return data + size; }
    const T* end() const { return data + size; }
    size_t bytes() const { return size * sizeof(T); }
};

// Output arena for one chunk: tape words plus the string buffer.
struct Arena {
    Buf<uint64_t> tape;
    Buf<uint8_t>  strings;
    void clear() { tape.clear(); strings.clear(); }
};

} // namespace fastjson
