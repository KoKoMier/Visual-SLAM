/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2019 Patrick Geneva
 * Copyright (C) 2019 Kevin Eckenhoff
 * Copyright (C) 2019 Guoquan Huang
 * Copyright (C) 2019 OpenVINS Contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#include "InertialInitializer.h"
#include <algorithm>
#include <cmath>

using namespace ov_core;


void InertialInitializer::feed_imu(double timestamp, Eigen::Matrix<double,3,1> wm, Eigen::Matrix<double,3,1> am) {

    // Create our imu data object
    IMUDATA data;
    data.timestamp = timestamp;
    data.wm = wm;
    data.am = am;

    // Append it to our vector
    imu_data.emplace_back(data);

    // Delete all measurements older than 4.5 of our initialization windows
    auto it0 = imu_data.begin();
    while(it0 != imu_data.end() && it0->timestamp < timestamp-4.5*_window_length) {
        it0 = imu_data.erase(it0);
    }

}


bool InertialInitializer::initialize_with_imu(double &time0, Eigen::Matrix<double,4,1> &q_GtoI0, Eigen::Matrix<double,3,1> &b_w0,
                                              Eigen::Matrix<double,3,1> &v_I0inG, Eigen::Matrix<double,3,1> &b_a0, Eigen::Matrix<double,3,1> &p_I0inG,
                                              bool *out_is_dynamic) {

    if (out_is_dynamic != nullptr) {
        *out_is_dynamic = false;
    }

    // Require sufficient buffered IMU readings before attempting cold initialization
    if (imu_data.size() < 20) {
        return false;
    }

    // Newest imu timestamp
    double newesttime = imu_data.back().timestamp;

    // Collect newest excitation window [T-L, T] and preceding reference window [T-2L, T-L]
    std::vector<IMUDATA> window_newest, window_secondnew;
    for (const IMUDATA &data : imu_data) {
        if (data.timestamp > newesttime - 1.0 * _window_length && data.timestamp <= newesttime) {
            window_newest.push_back(data);
        }
        if (data.timestamp > newesttime - 2.0 * _window_length && data.timestamp <= newesttime - 1.0 * _window_length) {
            window_secondnew.push_back(data);
        }
    }

    const Eigen::Vector3d bg_ref = _has_bias_prior ? _bg_prior : Eigen::Vector3d::Zero();
    const Eigen::Vector3d ba_ref = _has_bias_prior ? _ba_prior : Eigen::Vector3d::Zero();

    auto build_gravity_rot = [](const Eigen::Vector3d &specific_force_I) -> Eigen::Matrix3d {
        Eigen::Vector3d z_axis = specific_force_I.normalized();
        Eigen::Vector3d e_ref = (std::abs(z_axis.x()) < 0.85) ? Eigen::Vector3d(1.0, 0.0, 0.0) : Eigen::Vector3d(0.0, 1.0, 0.0);
        Eigen::Vector3d x_axis = (e_ref - z_axis * (z_axis.dot(e_ref))).normalized();
        Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
        Eigen::Matrix3d Ro;
        Ro.col(0) = x_axis;
        Ro.col(1) = y_axis;
        Ro.col(2) = z_axis;
        return Ro;
    };

    // Helper: select initial gyro/accel biases without allowing handheld sway to overwrite offline static calibration
    auto select_initial_biases = [&](const Eigen::Vector3d &w_obs, double w_std,
                                     const Eigen::Vector3d &a_obs, double a_std,
                                     const Eigen::Matrix3d &R_GtoI,
                                     Eigen::Vector3d &bg_out, Eigen::Vector3d &ba_out) {
        if (_has_bias_prior) {
            // Only blend raw gyro mean if sensor is genuinely desk-stationary (not handheld micro-sway)
            const bool dead_still = (w_std < 0.012) && (a_std < 0.12) && ((w_obs - bg_ref).norm() < 0.008);
            bg_out = dead_still ? (0.70 * bg_ref + 0.30 * w_obs) : bg_ref;

            Eigen::Vector3d ba_est = a_obs - R_GtoI * _gravity;
            const double max_ba_dev = dead_still ? 0.045 : 0.025;
            for (int c = 0; c < 3; ++c) {
                ba_est(c) = std::clamp(ba_est(c), ba_ref(c) - max_ba_dev, ba_ref(c) + max_ba_dev);
                ba_est(c) = std::clamp(ba_est(c), -0.50, 0.50);
            }
            ba_out = dead_still ? ba_est : (0.75 * ba_ref + 0.25 * ba_est);
        } else {
            bg_out = w_obs;
            Eigen::Vector3d ba_est = a_obs - R_GtoI * _gravity;
            for (int c = 0; c < 3; ++c) {
                ba_est(c) = std::clamp(ba_est(c), -0.50, 0.50);
            }
            ba_out = ba_est;
        }
    };

    if (window_newest.size() < 15) {
        return false;
    }
    const double span_newest = window_newest.back().timestamp - window_newest.front().timestamp;
    if (span_newest < 0.85 * _window_length) {
        return false;
    }

    // Calculate sample standard deviation of 3D acceleration and gyro in the newest window
    Eigen::Vector3d a_avg = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_avg = Eigen::Vector3d::Zero();
    for (const IMUDATA &data : window_newest) {
        a_avg += data.am;
        w_avg += data.wm;
    }
    a_avg /= static_cast<double>(window_newest.size());
    w_avg /= static_cast<double>(window_newest.size());

    double a_var = 0.0;
    double w_var = 0.0;
    double w_corr_sq = 0.0;
    for (const IMUDATA &data : window_newest) {
        a_var += (data.am - a_avg).squaredNorm();
        w_var += (data.wm - w_avg).squaredNorm();
        w_corr_sq += (data.wm - bg_ref).squaredNorm();
    }
    const double denom_new = static_cast<double>(std::max<size_t>(1, window_newest.size() - 1));
    a_var = std::sqrt(a_var / denom_new);
    const double w_std_new = std::sqrt(w_var / denom_new);
    const double w_corr_rms = _has_bias_prior
        ? std::sqrt(w_corr_sq / static_cast<double>(window_newest.size()))
        : w_std_new;

    // Direct zero-shake stationary initialization for stereo rigs (metric scale is directly observable from stereo baseline)
    if (_allow_stationary_init && window_newest.size() >= 25) {
        const Eigen::Vector3d f_grav_I = _has_bias_prior ? (a_avg - ba_ref) : a_avg;
        const double grav_err = std::abs(f_grav_I.norm() - _gravity.norm());
        if (f_grav_I.norm() > 5.0 &&
            w_std_new < 0.065 &&
            w_corr_rms < 0.085 &&
            w_avg.norm() < 0.15 &&
            a_var < 0.28 &&
            grav_err < 0.45) {
            Eigen::Matrix3d Ro = build_gravity_rot(f_grav_I);
            q_GtoI0 = rot_2_quat(Ro);
            select_initial_biases(w_avg, w_std_new, a_avg, a_var, Ro, b_w0, b_a0);
            v_I0inG.setZero();
            p_I0inG.setZero();
            size_t s_idx = window_newest.size() / 2;
            for (size_t k = window_newest.size(); k-- > 1;) {
                if (window_newest[k].timestamp <= newesttime - 0.035) {
                    s_idx = k;
                    break;
                }
            }
            time0 = window_newest[s_idx].timestamp;
            return true;
        }
    }

    if (window_secondnew.size() < 10) {
        return false;
    }
    const double span_second = window_secondnew.back().timestamp - window_secondnew.front().timestamp;
    if (span_second < 0.40 * _window_length) {
        return false;
    }

    if (a_var < _imu_excite_threshold) {
        #ifndef NDEBUG
            printf(YELLOW "InertialInitializer::initialize_with_imu(): no IMU excitation, below threshold %.4f < %.4f\n" RESET, a_var, _imu_excite_threshold);
        #endif
        return false;
    }

    // Inspect whether the preceding window was quasi-stationary or already in motion
    Eigen::Vector3d linavg = Eigen::Vector3d::Zero();
    Eigen::Vector3d angavg = Eigen::Vector3d::Zero();
    for (const IMUDATA &data : window_secondnew) {
        linavg += data.am;
        angavg += data.wm;
    }
    linavg /= static_cast<double>(window_secondnew.size());
    angavg /= static_cast<double>(window_secondnew.size());

    double a_var_sec = 0.0;
    double w_var_sec = 0.0;
    double ang_sq_sec = 0.0;
    for (const IMUDATA &data : window_secondnew) {
        a_var_sec += (data.am - linavg).squaredNorm();
        w_var_sec += (data.wm - angavg).squaredNorm();
        ang_sq_sec += (data.wm - bg_ref).squaredNorm();
    }
    const double denom_sec = static_cast<double>(std::max<size_t>(1, window_secondnew.size() - 1));
    const double a_std_second = std::sqrt(a_var_sec / denom_sec);
    const double w_std_second = std::sqrt(w_var_sec / denom_sec);
    const double ang_rms_second = std::sqrt(ang_sq_sec / static_cast<double>(window_secondnew.size()));
    const bool is_stationary_start = (ang_rms_second < 0.22 && a_std_second < 0.50);

    if (is_stationary_start) {
        const Eigen::Vector3d f_grav_I = _has_bias_prior ? (linavg - ba_ref) : linavg;
        Eigen::Matrix3d Ro = build_gravity_rot(f_grav_I);
        q_GtoI0 = rot_2_quat(Ro);
        select_initial_biases(angavg, w_std_second, linavg, a_std_second, Ro, b_w0, b_a0);
        v_I0inG.setZero();
        p_I0inG.setZero();
        time0 = window_secondnew.back().timestamp;
        return true;
    }

    // Dynamic / pre-rotated cold start:
    size_t idx_ref = imu_data.size() - 2;
    for (size_t k = imu_data.size(); k-- > 1;) {
        if (imu_data[k].timestamp <= newesttime - 0.040) {
            idx_ref = k;
            break;
        }
    }

    int best_s0 = -1, best_s1 = -1;
    double best_w_std = 1.0, best_a_std = 1.0;
    for (int s1 = static_cast<int>(idx_ref); s1 >= 12; --s1) {
        int s0 = s1;
        while (s0 > 0 && (imu_data[s1].timestamp - imu_data[s0].timestamp) < 0.40) {
            --s0;
        }
        const double span_s = imu_data[s1].timestamp - imu_data[s0].timestamp;
        const int cnt_s = s1 - s0 + 1;
        if (span_s < 0.35 || cnt_s < 12) break;

        Eigen::Vector3d a_m = Eigen::Vector3d::Zero();
        Eigen::Vector3d w_m = Eigen::Vector3d::Zero();
        for (int j = s0; j <= s1; ++j) {
            a_m += imu_data[j].am;
            w_m += imu_data[j].wm;
        }
        a_m /= static_cast<double>(cnt_s);
        w_m /= static_cast<double>(cnt_s);

        double a_v = 0.0, w_v = 0.0, w_std_v = 0.0;
        for (int j = s0; j <= s1; ++j) {
            a_v += (imu_data[j].am - a_m).squaredNorm();
            w_v += (imu_data[j].wm - bg_ref).squaredNorm();
            w_std_v += (imu_data[j].wm - w_m).squaredNorm();
        }
        const double a_std = std::sqrt(a_v / static_cast<double>(cnt_s - 1));
        const double w_std = std::sqrt(w_std_v / static_cast<double>(cnt_s - 1));
        const double w_rms = std::sqrt(w_v / static_cast<double>(cnt_s));
        if (w_rms < 0.16 && a_std < 0.35) {
            best_s0 = s0;
            best_s1 = s1;
            best_w_std = w_std;
            best_a_std = a_std;
            break;
        }
    }

    if (best_s0 >= 0 && best_s1 > best_s0) {
        const int cnt_s = best_s1 - best_s0 + 1;
        Eigen::Vector3d a_stat = Eigen::Vector3d::Zero();
        Eigen::Vector3d w_stat = Eigen::Vector3d::Zero();
        for (int j = best_s0; j <= best_s1; ++j) {
            a_stat += imu_data[j].am;
            w_stat += imu_data[j].wm;
        }
        a_stat /= static_cast<double>(cnt_s);
        w_stat /= static_cast<double>(cnt_s);

        const Eigen::Vector3d f_grav_stat = _has_bias_prior ? (a_stat - ba_ref) : a_stat;
        Eigen::Matrix3d R_GtoI = build_gravity_rot(f_grav_stat);
        Eigen::Vector3d bg_use, ba_use;
        select_initial_biases(w_stat, best_w_std, a_stat, best_a_std, R_GtoI, bg_use, ba_use);

        const int idx_mid = (best_s0 + best_s1) / 2;
        for (size_t j = static_cast<size_t>(idx_mid); j < idx_ref; ++j) {
            const double dt = imu_data[j + 1].timestamp - imu_data[j].timestamp;
            if (dt > 0.0 && dt < 0.20) {
                const Eigen::Vector3d w_mid = 0.5 * (imu_data[j].wm + imu_data[j + 1].wm) - bg_use;
                R_GtoI = exp_so3(-w_mid * dt) * R_GtoI;
            }
        }

        time0 = imu_data[idx_ref].timestamp;
        q_GtoI0 = rot_2_quat(R_GtoI);
        b_w0 = bg_use;
        b_a0 = ba_use;
        v_I0inG.setZero();
        p_I0inG.setZero();
        if (out_is_dynamic != nullptr) {
            *out_is_dynamic = true;
        }
        return true;
    }

    Eigen::Matrix3d R_Ik_to_Iref = Eigen::Matrix3d::Identity();
    Eigen::Vector3d f_sum = imu_data[idx_ref].am - ba_ref;
    int f_cnt = 1;
    const double min_dyn_ts = newesttime - 1.35 * _window_length;
    for (int k = static_cast<int>(idx_ref) - 1; k >= 0; --k) {
        if (imu_data[k].timestamp < min_dyn_ts) break;
        const double dt = imu_data[k + 1].timestamp - imu_data[k].timestamp;
        if (dt > 0.0 && dt < 0.20) {
            const Eigen::Vector3d w_mid = 0.5 * (imu_data[k].wm + imu_data[k + 1].wm) - bg_ref;
            R_Ik_to_Iref = R_Ik_to_Iref * exp_so3(-w_mid * dt);
        }
        f_sum += R_Ik_to_Iref * (imu_data[k].am - ba_ref);
        f_cnt++;
    }
    const Eigen::Vector3d f_avg_Iref = f_sum / static_cast<double>(std::max(1, f_cnt));

    Eigen::Matrix3d Ro = build_gravity_rot(f_avg_Iref);
    time0 = imu_data[idx_ref].timestamp;
    q_GtoI0 = rot_2_quat(Ro);
    b_w0 = bg_ref;
    b_a0 = ba_ref;
    v_I0inG.setZero();
    p_I0inG.setZero();
    if (out_is_dynamic != nullptr) {
        *out_is_dynamic = true;
    }
    return true;
}
