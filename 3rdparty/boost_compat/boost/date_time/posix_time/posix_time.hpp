#ifndef OV_BOOST_COMPAT_POSIX_TIME_HPP
#define OV_BOOST_COMPAT_POSIX_TIME_HPP

#include <chrono>
#include <cstdint>

namespace boost {
namespace posix_time {

struct time_duration {
    int64_t usec = 0;
    double total_microseconds() const { return static_cast<double>(usec); }
};

struct ptime {
    std::chrono::steady_clock::time_point tp{};
    time_duration operator-(const ptime& rhs) const {
        return time_duration{
            std::chrono::duration_cast<std::chrono::microseconds>(tp - rhs.tp).count()
        };
    }
};

struct microsec_clock {
    static ptime local_time() {
        return ptime{std::chrono::steady_clock::now()};
    }
};

} // namespace posix_time
} // namespace boost

#endif // OV_BOOST_COMPAT_POSIX_TIME_HPP
