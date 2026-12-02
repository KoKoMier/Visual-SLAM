#ifndef OV_BOOST_COMPAT_CHI_SQUARED_HPP
#define OV_BOOST_COMPAT_CHI_SQUARED_HPP

#include <cmath>
#include <algorithm>

namespace boost {
namespace math {

struct chi_squared {
    double dof;
    explicit chi_squared(double k) : dof(k > 1.0 ? k : 1.0) {}
};

namespace detail {

// Regularized lower incomplete gamma P(a, x) with machine-precision convergence
inline double reg_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double eps = 1e-14;
    const int max_it = 400;
    const double gln = std::lgamma(a);

    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= max_it; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * eps) {
                return sum * std::exp(-x + a * std::log(x) - gln);
            }
        }
        return sum * std::exp(-x + a * std::log(x) - gln);
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        const double fpmin = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / fpmin;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= max_it; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < fpmin) d = fpmin;
            c = b + an / c;
            if (std::fabs(c) < fpmin) c = fpmin;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) <= eps) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return 1.0 - q;
    }
}

// Inverse standard normal quantile (Acklam rational approximation, err < 1.15e-9)
inline double norm_ppf(double p) {
    if (std::fabs(p - 0.95) < 1e-12) return 1.6448536269514722;
    const double a1 = -3.969683028665376e+01, a2 =  2.209460984245205e+02,
                 a3 = -2.759285104469687e+02, a4 =  1.383577518672690e+02,
                 a5 = -3.066479806614716e+01, a6 =  2.506628277459239e+00;
    const double b1 = -5.447609879822406e+01, b2 =  1.615858368580409e+02,
                 b3 = -1.556989798598866e+02, b4 =  6.680131188771972e+01,
                 b5 = -1.328068155288572e+01;
    const double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01,
                 c3 = -2.400758277161838e+00, c4 = -2.549732539343734e+00,
                 c5 =  4.374664141464968e+00, c6 =  2.938163982698783e+00;
    const double d1 =  7.784695709041462e-03, d2 =  3.224671290700398e-01,
                 d3 =  2.445134137142996e+00, d4 =  3.754408661907416e+00;
    const double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) / ((((d1*q+d2)*q+d3)*q+d4)*q+1.0);
    }
    if (p <= phigh) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a1*r+a2)*r+a3)*r+a4)*r+a5)*r+a6)*q / (((((b1*r+b2)*r+b3)*r+b4)*r+b5)*r+1.0);
    }
    double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) / ((((d1*q+d2)*q+d3)*q+d4)*q+1.0);
}

} // namespace detail

inline double quantile(const chi_squared& dist, double p) {
    const double k = dist.dof;
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1e30;

    // Exact fast path for dof 1..12 at p=0.95
    if (std::fabs(p - 0.95) < 1e-12 && k == std::floor(k) && k >= 1.0 && k <= 12.0) {
        static const double tbl95[13] = {
            0.0,
            3.841458820694124,  5.991464547107979,  7.814727903251179,  9.487729036781154,
            11.070497693516351, 12.591587243743977, 14.067140449340169, 15.507313055865453,
            16.918977604620448, 18.307038053275146, 19.67513757268249,  21.02606981748307
        };
        return tbl95[static_cast<int>(k)];
    }

    // Wilson-Hilferty initial guess + Newton-Raphson refinement on P(k/2, x/2) = p
    const double a = 0.5 * k;
    const double z = detail::norm_ppf(p);
    const double term = 1.0 - 2.0 / (9.0 * k) + z * std::sqrt(2.0 / (9.0 * k));
    double x = std::max(0.05, k * term * term * term);
    const double gln = std::lgamma(a);

    for (int it = 0; it < 18; ++it) {
        double y = 0.5 * x;
        double cdf = detail::reg_gamma_p(a, y);
        double err = cdf - p;
        if (std::fabs(err) < 1e-13) break;
        double pdf = 0.5 * std::exp((a - 1.0) * std::log(y) - y - gln);
        if (pdf <= 1e-300) break;
        double step = err / pdf;
        x = std::max(1e-8, x - step);
        if (std::fabs(step) <= 1e-12 * x) break;
    }
    return x;
}

} // namespace math
} // namespace boost

#endif // OV_BOOST_COMPAT_CHI_SQUARED_HPP
