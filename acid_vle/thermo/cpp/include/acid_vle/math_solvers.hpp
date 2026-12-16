#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <Eigen/Dense>

namespace acid_vle {

inline constexpr double PI_VAL = 3.141592653589793238462643383279502884;

inline double clamp_val(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct CubicRealRoots {
    std::array<double, 3> roots{0.0, 0.0, 0.0};
    int count = 0;
};

// Closed-form Cardano + Viete solver for monic cubic: z^3 + c2*z^2 + c1*z + c0 = 0.
// Returns sorted real roots (ascending) with zero heap allocations.
inline CubicRealRoots solve_cubic_monic_real(double c2, double c1, double c0) noexcept {
    CubicRealRoots out;
    const double shift = c2 / 3.0;
    const double p = c1 - (c2 * c2) / 3.0;
    const double q = (2.0 * c2 * c2 * c2) / 27.0 - (c1 * c2) / 3.0 + c0;

    const double half_q = 0.5 * q;
    const double third_p = p / 3.0;
    const double disc = half_q * half_q + third_p * third_p * third_p;

    // Tolerance matching numpy.isclose(imag, 0.0, atol=1e-7) near triple/double roots
    if (disc > 1e-28) {
        const double sqrt_disc = std::sqrt(disc);
        // Numerically stable cube-root pair avoiding catastrophic cancellation
        const double u_arg = -half_q - std::copysign(sqrt_disc, half_q);
        const double u = std::cbrt(u_arg);
        const double v = (std::abs(u) > 1e-18) ? (-third_p / u) : std::cbrt(-half_q + sqrt_disc);
        out.roots[0] = (u + v) - shift;
        out.count = 1;
        return out;
    }

    if (std::abs(disc) <= 1e-28 && std::abs(p) <= 1e-18) {
        out.roots[0] = std::cbrt(-q) - shift;
        out.count = 1;
        return out;
    }

    const double r = 2.0 * std::sqrt(std::max(-third_p, 0.0));
    double cos_arg = 0.0;
    if (r > 1e-30) {
        cos_arg = clamp_val((3.0 * q) / (p * r), -1.0, 1.0);
    }
    // Note: 4*cos^3(theta) - 3*cos(theta) = -3*q / (r * (-p)) = 3*q / (p * r) -> wait:
    // Standard depressed cubic t^3 + p*t + q = 0 with t = r*cos(theta), r = 2*sqrt(-p/3):
    // r^3 cos^3 - 3*(r^2/4)*r*cos + q = 0 => (r^3/4)*(4 cos^3 - 3 cos) = -q
    // Since r^3/4 = 2*(-p/3)^(3/2) = (-p/3)*r*(3/2)? Wait: r^3/4 = 8*(-p/3)^(3/2)/4 = 2*(-p/3)^(3/2),
    // and (-p)*r / 3 = (-p/3)*r = 2*(-p/3)^(3/2)! Thus cos(3*theta) = -q / (2*(-p/3)^(3/2)) = 3*q / (p*r)
    // because p < 0 => 3*q / (p*r) has the SAME sign as -q! Let's verify: if p = -3, q = 0:
    // r = 2, cos(3*theta) = 0 => theta = pi/6 => 2*cos(pi/6)=sqrt(3), 2*cos(pi/6 - 2pi/3)=0, 2*cos(pi/6 - 4pi/3)=-sqrt(3).
    // Check if p = -3, q = -2 => t^3 - 3t - 2 = (t - 2)(t + 1)^2 = 0:
    // 3*q / (p*r) = 3*(-2) / ((-3)*2) = +1 => theta = 0 => t0 = 2, t1 = -1, t2 = -1! Exact!
    const double theta = std::acos(cos_arg) / 3.0;
    out.roots[0] = r * std::cos(theta) - shift;
    out.roots[1] = r * std::cos(theta - 2.0 * PI_VAL / 3.0) - shift;
    out.roots[2] = r * std::cos(theta - 4.0 * PI_VAL / 3.0) - shift;
    out.count = 3;
    std::sort(out.roots.begin(), out.roots.end());
    return out;
}

// Exact port of SciPy's brentq 1D bracketed root-finder.
template <typename Func>
inline bool brentq_solve(
    Func&& f,
    double xa,
    double xb,
    double& root_out,
    double xtol = 2e-12,
    double rtol = 8.881784197001252e-16,
    int maxiter = 100
) {
    double xpre = xa;
    double xcur = xb;
    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;
    double fpre = f(xpre);
    double fcur = f(xcur);

    if (std::abs(fpre) == 0.0) {
        root_out = xpre;
        return true;
    }
    if (std::abs(fcur) == 0.0) {
        root_out = xcur;
        return true;
    }
    if ((fpre > 0.0 && fcur > 0.0) || (fpre < 0.0 && fcur < 0.0)) {
        return false;
    }

    xblk = xpre;
    fblk = fpre;
    spre = scur = xcur - xpre;

    for (int i = 0; i < maxiter; ++i) {
        if ((fblk > 0.0 && fcur > 0.0) || (fblk < 0.0 && fcur < 0.0)) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::abs(fblk) < std::abs(fcur)) {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }

        const double delta = 0.5 * (xtol + rtol * std::abs(xcur));
        const double sbis = 0.5 * (xblk - xcur);
        if (fcur == 0.0 || std::abs(sbis) < delta) {
            root_out = xcur;
            return true;
        }

        if (std::abs(spre) > delta && std::abs(fcur) < std::abs(fpre)) {
            double stry = 0.0;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                const double dpre = (fpre - fcur) / (xpre - xcur);
                const double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * std::abs(stry) < std::min(std::abs(spre), 3.0 * std::abs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if (std::abs(scur) > delta) {
            xcur += scur;
        } else {
            xcur += (sbis > 0.0 ? delta : -delta);
        }
        fcur = f(xcur);
    }

    root_out = xcur;
    return true;
}

// Fixed-size stack-allocated Levenberg-Marquardt + damped Newton solver over Eigen::Matrix<double, N, 1>.
// Zero heap allocations; supports analytical or forward finite-difference Jacobian.
template <int N, typename ResFunc, typename JacFunc>
inline double solve_lm_fixed(
    ResFunc&& res_fn,
    JacFunc&& jac_fn,
    Eigen::Matrix<double, N, 1>& x,
    double ftol = 1e-12,
    double xtol = 1e-12,
    int max_iter = 120,
    double max_step_inf = 8.0
) {
    using Vec = Eigen::Matrix<double, N, 1>;
    using Mat = Eigen::Matrix<double, N, N>;

    Vec r = res_fn(x);
    double r_inf = r.template lpNorm<Eigen::Infinity>();
    if (r_inf <= ftol) {
        return r_inf;
    }
    double cost = 0.5 * r.squaredNorm();
    double lambda = 1e-6;

    for (int iter = 0; iter < max_iter; ++iter) {
        Mat J = jac_fn(x, r);

        // Try pure / damped Newton step first when well-conditioned
        bool accepted = false;
        {
            Eigen::ColPivHouseholderQR<Mat> qr(J);
            if (qr.isInvertible()) {
                Vec dx = qr.solve(-r);
                const double dx_inf = dx.template lpNorm<Eigen::Infinity>();
                if (std::isfinite(dx_inf) && dx_inf > 0.0) {
                    if (dx_inf > max_step_inf) {
                        dx *= (max_step_inf / dx_inf);
                    }
                    double alpha = 1.0;
                    for (int ls = 0; ls < 8; ++ls) {
                        Vec x_try = x + alpha * dx;
                        Vec r_try = res_fn(x_try);
                        const double cost_try = 0.5 * r_try.squaredNorm();
                        if (std::isfinite(cost_try) && cost_try < cost * (1.0 - 1e-4 * alpha)) {
                            x = x_try;
                            r = r_try;
                            cost = cost_try;
                            r_inf = r.template lpNorm<Eigen::Infinity>();
                            lambda = std::max(lambda * 0.25, 1e-12);
                            accepted = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
                }
            }
        }

        if (!accepted) {
            // Levenberg-Marquardt trust-region fallback
            const Mat JtJ = J.transpose() * J;
            const Vec g = J.transpose() * r;
            if (g.template lpNorm<Eigen::Infinity>() <= 1e-15) {
                break;
            }
            for (int sub = 0; sub < 14; ++sub) {
                Mat H = JtJ;
                for (int k = 0; k < N; ++k) {
                    const double d = std::max(JtJ(k, k), 1e-6);
                    H(k, k) += lambda * d + 1e-14;
                }
                Vec dx = H.ldlt().solve(-g);
                const double dx_inf = dx.template lpNorm<Eigen::Infinity>();
                if (!std::isfinite(dx_inf)) {
                    lambda *= 10.0;
                    continue;
                }
                if (dx_inf <= xtol * (1.0 + x.template lpNorm<Eigen::Infinity>())) {
                    accepted = true;
                    break;
                }
                if (dx_inf > max_step_inf) {
                    dx *= (max_step_inf / dx_inf);
                }
                Vec x_try = x + dx;
                Vec r_try = res_fn(x_try);
                const double cost_try = 0.5 * r_try.squaredNorm();
                if (std::isfinite(cost_try) && cost_try < cost) {
                    x = x_try;
                    r = r_try;
                    cost = cost_try;
                    r_inf = r.template lpNorm<Eigen::Infinity>();
                    lambda = std::max(lambda * 0.3, 1e-12);
                    accepted = true;
                    break;
                }
                lambda = std::min(lambda * 5.0, 1e12);
            }
            if (!accepted) {
                break;
            }
        }

        if (r_inf <= ftol) {
            break;
        }
    }
    return r_inf;
}

template <int N, typename ResFunc>
inline double solve_lm_fd_fixed(
    ResFunc&& res_fn,
    Eigen::Matrix<double, N, 1>& x,
    double ftol = 1e-12,
    double xtol = 1e-12,
    int max_iter = 120,
    double max_step_inf = 8.0
) {
    auto fd_jac = [&res_fn](const Eigen::Matrix<double, N, 1>& xv, const Eigen::Matrix<double, N, 1>& rv) {
        Eigen::Matrix<double, N, N> J;
        Eigen::Matrix<double, N, 1> x_pert = xv;
        for (int j = 0; j < N; ++j) {
            const double h = 1.4901161193847656e-8 * std::max(1.0, std::abs(xv(j)));
            x_pert(j) = xv(j) + h;
            Eigen::Matrix<double, N, 1> r_pert = res_fn(x_pert);
            J.col(j) = (r_pert - rv) / h;
            x_pert(j) = xv(j);
        }
        return J;
    };
    return solve_lm_fixed<N>(res_fn, fd_jac, x, ftol, xtol, max_iter, max_step_inf);
}

} // namespace acid_vle
