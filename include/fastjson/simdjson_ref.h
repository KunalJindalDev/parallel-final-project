// simdjson_ref.h - reference runners and correctness oracle built on simdjson.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include "ndjson.h"

namespace fastjson {

struct RefResult { uint64_t records = 0, errors = 0; double wall_s = 0; };

// simdjson::dom per line.  threads > 1 distributes byte-range chunks over
// OpenMP threads, each with its own dom::parser (the same chunking rule as
// parse_ndjson).  `data` must be the start of a simdjson::padded_string.
RefResult simdjson_dom_lines(const uint8_t* data, size_t len, int threads);
// simdjson::dom::parser::parse_many (simdjson's own NDJSON streaming API).
RefResult simdjson_parse_many(const uint8_t* data, size_t len);

// Compare every record of `b` with simdjson's DOM of the same bytes.  Returns
// the number of mismatching records; `first_msg` describes the first one.
uint64_t check_against_simdjson(const uint8_t* data, size_t len, const Batch& b, std::string* first_msg);
// Same for one standalone document (b must come from parse_document).
bool check_document_against_simdjson(const uint8_t* data, size_t len, const Batch& b, std::string* msg);

const char* simdjson_version();
const char* simdjson_active_implementation();

} // namespace fastjson
