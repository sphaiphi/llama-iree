// Tiny assertion helpers shared by the runtime unit tests.
// Tests are plain executables (no gtest) and return 77 to skip.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

inline int g_failures = 0;

// --- eq_str: renders a value for the failure message ----------------------
// Integers and bools go through %lld; everything else falls back to a string
// form so CHECK_EQ works on std::string, enums and size_t alike.
template <typename T>
inline std::string eq_str(const T& v) {
    if constexpr (std::is_arithmetic_v<T>) {
        return std::to_string(static_cast<long long>(v));
    } else {
        return std::string("<value>");
    }
}

inline std::string eq_str(const std::string& v) { return v; }
inline std::string eq_str(const char* v) { return std::string(v); }

template <typename T>
inline std::string eq_str(const std::vector<T>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            s += ", ";
        }
        s += eq_str(v[i]);
    }
    return s + "]";
}

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Compares two values of any type. Non-integer types (std::string, enums with
// an operator<<, ...) are printed through a `to_string` overload defined below
// rather than cast to long long.
#define CHECK_EQ(a, b)                                                         \
    do {                                                                       \
        auto _a = (a);                                                         \
        auto _b = (b);                                                         \
        if (!(_a == _b)) {                                                     \
            std::printf("FAIL %s:%d: %s != %s (%s vs %s)\n", __FILE__,         \
                        __LINE__, #a, #b, eq_str(_a).c_str(),                  \
                        eq_str(_b).c_str());                                   \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _a = (a);                                                       \
        double _b = (b);                                                       \
        if (!(_a >= _b - (tol) && _a <= _b + (tol))) {                         \
            std::printf("FAIL %s:%d: %s not within %g of %s (%g vs %g)\n",     \
                        __FILE__, __LINE__, #a, (double)(tol), #b, _a, _b);    \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

inline int test_done() {
    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}

// Writes |text| to |path| and returns true on success.
inline bool write_file(const std::string& path, const std::string& text) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    return true;
}