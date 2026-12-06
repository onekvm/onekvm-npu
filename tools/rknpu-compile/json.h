// SPDX-License-Identifier: MIT
// Minimal JSON reader for compiler specs (objects, arrays, numbers,
// strings without \u escapes beyond ASCII, true/false/null).
#ifndef ONEKVM_RKNPU_JSON_H
#define ONEKVM_RKNPU_JSON_H

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace rknpu {

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json *get(const std::string &key) const
    {
        const auto it = obj.find(key);
        return type == Object && it != obj.end() ? &it->second : nullptr;
    }
    bool is_int() const { return type == Number && num == double(static_cast<long long>(num)); }
};

// Returns "" or an error with the byte offset.
std::string parse_json(const std::string &text, Json &out);

}  // namespace rknpu

#endif
