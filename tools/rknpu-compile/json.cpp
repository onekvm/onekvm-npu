// SPDX-License-Identifier: MIT
#include "json.h"

#include <cstdlib>

namespace rknpu {

namespace {

struct Parser {
    const std::string &s;
    size_t p = 0;
    std::string err;
    int depth = 0;

    void ws()
    {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t'))
            p++;
    }
    bool fail(const char *what)
    {
        if (err.empty())
            err = std::string(what) + " at byte " + std::to_string(p);
        return false;
    }
    bool lit(const char *w)
    {
        const std::string t(w);
        if (s.compare(p, t.size(), t) != 0)
            return fail("unexpected token");
        p += t.size();
        return true;
    }
    bool string(std::string &out)
    {
        if (s[p] != '"')
            return fail("expected string");
        p++;
        while (p < s.size() && s[p] != '"') {
            char c = s[p++];
            if (c == '\\') {
                if (p >= s.size())
                    return fail("bad escape");
                c = s[p++];
                switch (c) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case '"': case '\\': case '/': break;
                default: return fail("unsupported escape");
                }
            }
            out.push_back(c);
        }
        if (p >= s.size())
            return fail("unterminated string");
        p++;
        return true;
    }
    bool value(Json &v)
    {
        if (++depth > 64)
            return fail("nesting too deep");
        ws();
        if (p >= s.size())
            return fail("unexpected end");
        const char c = s[p];
        bool ok;
        if (c == '{') {
            v.type = Json::Object;
            p++;
            ws();
            ok = true;
            if (p < s.size() && s[p] == '}') {
                p++;
            } else {
                for (;;) {
                    ws();
                    std::string key;
                    if (p >= s.size() || !string(key))
                        return fail("expected key");
                    ws();
                    if (p >= s.size() || s[p] != ':')
                        return fail("expected ':'");
                    p++;
                    if (!value(v.obj[key]))
                        return false;
                    ws();
                    if (p < s.size() && s[p] == ',') {
                        p++;
                        continue;
                    }
                    if (p < s.size() && s[p] == '}') {
                        p++;
                        break;
                    }
                    return fail("expected ',' or '}'");
                }
            }
        } else if (c == '[') {
            v.type = Json::Array;
            p++;
            ws();
            ok = true;
            if (p < s.size() && s[p] == ']') {
                p++;
            } else {
                for (;;) {
                    v.arr.emplace_back();
                    if (!value(v.arr.back()))
                        return false;
                    ws();
                    if (p < s.size() && s[p] == ',') {
                        p++;
                        continue;
                    }
                    if (p < s.size() && s[p] == ']') {
                        p++;
                        break;
                    }
                    return fail("expected ',' or ']'");
                }
            }
        } else if (c == '"') {
            v.type = Json::String;
            ok = string(v.str);
        } else if (c == 't') {
            v.type = Json::Bool;
            v.b = true;
            ok = lit("true");
        } else if (c == 'f') {
            v.type = Json::Bool;
            ok = lit("false");
        } else if (c == 'n') {
            ok = lit("null");
        } else {
            const char *start = s.c_str() + p;
            char *end = nullptr;
            v.type = Json::Number;
            v.num = std::strtod(start, &end);
            if (end == start)
                return fail("unexpected character");
            p += size_t(end - start);
            ok = true;
        }
        depth--;
        return ok;
    }
};

}  // namespace

std::string parse_json(const std::string &text, Json &out)
{
    Parser ps{text, 0, {}, 0};
    out = Json{};
    if (!ps.value(out))
        return ps.err;
    ps.ws();
    if (ps.p != text.size())
        return "trailing data at byte " + std::to_string(ps.p);
    return {};
}

}  // namespace rknpu
