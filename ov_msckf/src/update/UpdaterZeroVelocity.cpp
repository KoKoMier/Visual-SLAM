#include "UpdaterZeroVelocity.h"

#include <algorithm>
#include <cmath>

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

bool UpdaterZeroVelocity::try_update(
    State *state,
    double timestamp,
    double prev_cam_timestamp,
    const std::vector<Propagator::IMUDATA> &imu_data,
    FeatureDatabase *db
) {
    if (state == nullptr || state->_imu == nullptr || imu_data.size() < 10) {
        return false;
    }
    if (prev_cam_timestamp <= 0.0 || timestamp <= prev_cam_timestamp) {
        return false;
    }

    // 1. Visual Optical-Flow Disparity Gate across [prev_cam_timestamp, timestamp]
    std::vector<double> flow_px;
    if (db != nullptr) {
        std::vector<Feature *> curr_feats = db->features_containing(timestamp, false);
        flow_px.reserve(curr_feats.size() * 2);

        for (Feature *feat : curr_feats) {
            if (feat == nullptr) continue;
            for (const auto &cam_pair : feat->timestamps) {
                const size_t cam_id = cam_pair.first;
                const auto &ts_vec = cam_pair.second;
                const auto &uv_vec = feat->uvs[cam_id];
                if (ts_vec.size() < 2 || uv_vec.size() != ts_vec.size()) continue;

                // Latest measurement should be at `timestamp`; scan backwards for `prev_cam_timestamp`
                int idx_curr = -1;
                int idx_prev = -1;
                for (int k = static_cast<int>(ts_vec.size()) - 1; k >= 0; --k) {
                    if (idx_curr < 0 && std::abs(ts_vec[k] - timestamp) < 1e-6) {
                        idx_curr = k;
                    } else if (std::abs(ts_vec[k] - prev_cam_timestamp) < 1e-6) {
                        idx_prev = k;
                        break;
                    }
                    if (ts_vec[k] < prev_cam_timestamp - 1e-4) break;
                }
                if (idx_curr >= 0 && idx_prev >= 0) {
                    double du = static_cast<double>(uv_vec[idx_curr](0) - uv_vec[idx_prev](0));
                    double dv = static_cast<double>(uv_vec[idx_curr](1) - uv_vec[idx_prev](1));
                    flow_px.push_back(std::hypot(du, dv));
                }
            }
        }
    }

    const bool has_visual_flow = static_cast<int>(flow_px.size()) >= _options.min_visual_tracks;
    bool strong_visual_stillness = false;
    if (has_visual_flow) {
        std::sort(flow_px.begin(), flow_px.end());
        const double med_px = flow_px[flow_px.size() / 2];
        const double p75_px = flow_px[(flow_px.size() * 3) / 4];
        if (med_px > _options.max_median_disparity_px || p75_px > _options.max_p75_disparity_px) {
            return false;
        }
        const double strong_med_lim = std::max(0.38, 0.85 * _options.max_median_disparity_px);
        const double strong_p75_lim = std::max(0.65, 0.88 * _options.max_p75_disparity_px);
        strong_visual_stillness =
            (static_cast<int>(flow_px.size()) >= std::max(16, _options.min_visual_tracks * 2)) &&
            (med_px <= strong_med_lim) &&
            (p75_px <= strong_p75_lim);
    }

    // 2. Inertial Stillness Gate over recent IMU window
    const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
    const double t_imu_end = timestamp + t_off;
    const double req_win = has_visual_flow
        ? std::max(_options.imu_window_sec, timestamp - prev_cam_timestamp)
        : std::max(_options.blank_wall_imu_window_sec, timestamp - prev_cam_timestamp);
    const double t_imu_start = t_imu_end - req_win;

    Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> win_w;
    std::vector<Eigen::Vector3d> win_a;
    std::vector<double> w_corr_vec;
    win_w.reserve(64);
    win_a.reserve(64);
    w_corr_vec.reserve(64);

    const Eigen::Vector3d bg_est = state->_imu->bias_g();
    const Eigen::Vector3d ba_est = state->_imu->bias_a();
    double max_w_corr = 0.0;

    for (auto it = imu_data.rbegin(); it != imu_data.rend(); ++it) {
        if (it->timestamp > t_imu_end + 0.010) continue;
        if (it->timestamp < t_imu_start) break;
        win_w.push_back(it->wm);
        win_a.push_back(it->am);
        w_sum += it->wm;
        a_sum += it->am;
        double w_corr = (it->wm - bg_est).norm();
        w_corr_vec.push_back(w_corr);
        if (w_corr > max_w_corr) max_w_corr = w_corr;
    }

    const int min_imu_samples = has_visual_flow ? 10 : 25;
    if (static_cast<int>(win_w.size()) < min_imu_samples) {
        return false;
    }

    std::sort(w_corr_vec.begin(), w_corr_vec.end());
    const size_t idx_p90 = std::min(w_corr_vec.size() - 1, (w_corr_vec.size() * 9) / 10);
    const double p90_w_corr = w_corr_vec[idx_p90];

    const double inv_n = 1.0 / static_cast<double>(win_w.size());
    const Eigen::Vector3d w_mean = w_sum * inv_n;
    const Eigen::Vector3d a_mean = a_sum * inv_n;

    Eigen::Vector3d w_var = Eigen::Vector3d::Zero();
    Eigen::Vector3d a_var = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < win_w.size(); ++i) {
        Eigen::Vector3d dw = win_w[i] - w_mean;
        Eigen::Vector3d da = win_a[i] - a_mean;
        w_var += dw.cwiseProduct(dw);
        a_var += da.cwiseProduct(da);
    }
    const double denom = static_cast<double>(std::max<size_t>(1, win_w.size() - 1));
    const double w_std_3d = std::sqrt(w_var.sum() / denom);
    const double a_std_3d = std::sqrt(a_var.sum() / denom);

    const double w_mean_corr = (w_mean - bg_est).norm();
    const double grav_err = std::abs((a_mean - ba_est).norm() - _gravity_mag);

    // Apply tighter IMU thresholds on blank walls, and 90th-percentile spike tolerance when strong sub-pixel visual lock confirms stillness
    const double lim_w_mean = has_visual_flow ? _options.max_gyro_mean_rad_s : (_options.max_gyro_mean_rad_s * 0.78);
    const double lim_w_std  = strong_visual_stillness ? (_options.max_gyro_std_rad_s * 1.85)
                             : (has_visual_flow ? _options.max_gyro_std_rad_s : (_options.max_gyro_std_rad_s * 0.72));
    const double lim_a_std  = strong_visual_stillness ? (_options.max_accel_std_mps2 * 1.45)
                             : (has_visual_flow ? _options.max_accel_std_mps2 : (_options.max_accel_std_mps2 * 0.70));
    const double lim_g_err  = has_visual_flow ? _options.max_gravity_err_mps2 : (_options.max_gravity_err_mps2 * 0.80);

    const bool gyro_peak_exceeded = strong_visual_stillness
        ? (p90_w_corr > 2.5 * lim_w_mean || max_w_corr > 4.8 * lim_w_mean)
        : (has_visual_flow
            ? (p90_w_corr > 2.0 * lim_w_mean || max_w_corr > 3.2 * lim_w_mean)
            : (max_w_corr > 2.0 * lim_w_mean));

    if (w_mean_corr > lim_w_mean ||
        gyro_peak_exceeded ||
        w_std_3d > lim_w_std ||
        a_std_3d > lim_a_std ||
        grav_err > lim_g_err) {
        return false;
    }

    // 3. Exact On-Manifold EKF Update (Zero Velocity + Zero Relative Pose Step)
    auto it_prev = state->_clones_IMU.find(prev_cam_timestamp);
    if (it_prev != state->_clones_IMU.end() && it_prev->second != nullptr) {
        PoseJPL *prev_clone = it_prev->second;

        std::vector<Type *> H_order = {
            state->_imu->pose(), // 6 DOF: [q_k (3), p_k (3)]
            state->_imu->v(),    // 3 DOF: [v_k (3)]
            prev_clone           // 6 DOF: [q_{k-1} (3), p_{k-1} (3)]
        };

        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(9, 15);
        Eigen::VectorXd res = Eigen::VectorXd::Zero(9);
        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(9, 9);

        // (a) Relative orientation residual: q_k * q_{k-1}^{-1} == [0, 0, 0, 1]
        const Eigen::Vector4d q_k = state->_imu->quat();
        const Eigen::Vector4d q_km1 = prev_clone->quat();
        Eigen::Vector4d dq = quat_multiply(q_k, Inv(q_km1));
        if (dq(3) < 0.0) dq = -dq;
        res.block<3, 1>(0, 0) = -2.0 * dq.head<3>();

        const Eigen::Matrix3d R_k = state->_imu->Rot();
        const Eigen::Matrix3d R_km1 = prev_clone->Rot();
        H.block<3, 3>(0, 0).setIdentity();
        H.block<3, 3>(0, 9) = -(R_k * R_km1.transpose());

        // (b) Relative position residual: p_k - p_{k-1} == 0
        res.block<3, 1>(3, 0) = prev_clone->pos() - state->_imu->pos();
        H.block<3, 3>(3, 3).setIdentity();
        H.block<3, 3>(3, 12) = -Eigen::Matrix3d::Identity();

        // (c) Zero-velocity residual: v_k == 0
        res.block<3, 1>(6, 0) = -state->_imu->vel();
        H.block<3, 3>(6, 6).setIdentity();

        R.block<3, 3>(0, 0) = std::pow(_options.sigma_rot_rad, 2) * Eigen::Matrix3d::Identity();
        R.block<3, 3>(3, 3) = std::pow(_options.sigma_pos_m, 2) * Eigen::Matrix3d::Identity();
        R.block<3, 3>(6, 6) = std::pow(_options.sigma_vel_mps, 2) * Eigen::Matrix3d::Identity();

        StateHelper::EKFUpdate(state, H_order, H, res, R);
    } else {
        std::vector<Type *> H_order = {state->_imu->v()};
        Eigen::MatrixXd H = Eigen::Matrix3d::Identity();
        Eigen::VectorXd res = -state->_imu->vel();
        Eigen::MatrixXd R = std::pow(_options.sigma_vel_mps, 2) * Eigen::Matrix3d::Identity();
        StateHelper::EKFUpdate(state, H_order, H, res, R);
    }

    // Sync FEJ on active IMU and the brand-new clone at `timestamp` (no visual features linearized at `timestamp` yet)
    if (state->_options.do_fej) {
        state->_imu->set_fej(state->_imu->value());
        auto it_curr = state->_clones_IMU.find(timestamp);
        if (it_curr != state->_clones_IMU.end() && it_curr->second != nullptr) {
            it_curr->second->set_fej(it_curr->second->value());
        }
    }

    return true;
}
