#ifndef OV_BOOST_COMPAT_THREAD_HPP
#define OV_BOOST_COMPAT_THREAD_HPP

#include <thread>
#include <mutex>
#include <functional>
#include <boost/date_time/posix_time/posix_time.hpp>

namespace boost {
using std::thread;
using std::mutex;
using std::ref;
using std::cref;
} // namespace boost

#endif // OV_BOOST_COMPAT_THREAD_HPP
