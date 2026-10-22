#define _GNU_SOURCE 1
#include "fastjson/number.h"
#include <locale.h>
#include <stdlib.h>
#include <math.h>
#include <string>
#include <cstring>

namespace fastjson {

const double POW10_TABLE[23] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};

static locale_t c_locale() {
    static locale_t loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    return loc;
}

double parse_double_slow(const uint8_t* start, const uint8_t* end, Error* err) {
    size_t n = size_t(end - start);
    char stackbuf[512];
    std::string heap;
    char* buf;
    if (n < sizeof(stackbuf)) buf = stackbuf; else { heap.resize(n + 1); buf = &heap[0]; }
    std::memcpy(buf, start, n);
    buf[n] = 0;
    char* e = nullptr;
    double d = strtod_l(buf, &e, c_locale());
    if (e != buf + n) { *err = Error::NUMBER_ERROR; return 0.0; }
    if (isinf(d)) { *err = Error::NUMBER_OUT_OF_RANGE; return d; }
    return d;
}

} // namespace fastjson
