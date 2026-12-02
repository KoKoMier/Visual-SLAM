#ifndef OV_BOOST_COMPAT_FILESYSTEM_HPP
#define OV_BOOST_COMPAT_FILESYSTEM_HPP

#include <cstdio>
#include <string>

namespace boost {
namespace filesystem {

inline bool exists(const std::string& p) {
    if (p.empty()) return false;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f != nullptr) {
        std::fclose(f);
        return true;
    }
    return false;
}

inline bool remove(const std::string& p) {
    if (p.empty()) return false;
    return std::remove(p.c_str()) == 0;
}

} // namespace filesystem
} // namespace boost

#endif // OV_BOOST_COMPAT_FILESYSTEM_HPP
