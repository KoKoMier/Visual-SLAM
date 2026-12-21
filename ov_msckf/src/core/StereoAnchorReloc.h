/*
 * Persistent Multi-Keyframe Stereo Spatial Anchor Bank (4-DOF Gravity-Aligned Loop Closure & Relocalization)
 *
 * Eliminates both short-term and multi-minute cumulative (x, y, z, yaw) drift across repeated fast rotations
 * (>180-390 deg/s), long zero-SLAM FOV wipeouts, and multi-waypoint trajectories by maintaining:
 *   - Tier-0 (Origin-Pinned): up to 8 immutable stereo 3D ORB keyframes near the starting workspace
 *   - Tier-1 (Spatial Waypoints): up to 24 settled stereo 3D ORB keyframes distributed across visited places
 *
 * STRICTLY SETTLED / ZERO-PARALLAX RELOCALIZATION:
 *   - Never runs or applies pose adjustments during active rotation or active translation (zero mid-turn sliding).
 *   - Performs full 6-DOF left+right stereo Gauss-Newton pose refinement so transient EKF Roll/Pitch drift
 *     (up to 14.5 deg after long 0-SLAM intervals) never biases 3D anchor position or fails pixel RMSE gating,
 *     then smoothly trims the VIO gauge (dx, dy, dz, dyaw) and optional settled tilt residual.
 */
#ifndef OV_MSCKF_STEREO_ANCHOR_RELOC_H
#define OV_MSCKF_STEREO_ANCHOR_RELOC_H

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "state/State.h"
#include "utils/quat_ops.h"

namespace ov_msckf {

struct StereoAnchorMatchResult {
    bool valid = false;
    int anchor_id = -1;
    bool anchor_is_pinned = false;
    int num_inliers = 0;
    int num_stereo_inliers = 0;
    double reproj_rmse_px = 0.0;
    double tilt_diff_deg = 0.0;
    Eigen::Vector3d dp_G = Eigen::Vector3d::Zero(); // target p_IinG_opt - p_IinG_est
    double dyaw_rad = 0.0;                          // target global +Z yaw rotation
    Eigen::Matrix3d R_GtoI_opt = Eigen::Matrix3d::Identity();
};

class StereoAnchorBank {
public:
    struct AnchorKeyframe {
        int id = 0;
        double timestamp = 0.0;
        bool is_pinned = false;
        Eigen::Matrix3d R_GtoI = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_IinG = Eigen::Vector3d::Zero();
        Eigen::Vector3d cam_fwd_G = Eigen::Vector3d(0.0, 1.0, 0.0);
        std::vector<Eigen::Vector3d> pts_inG;
        std::vector<cv::Point2f> uvs0;
        cv::Mat desc0; // N x 32 CV_8U
    };

    StereoAnchorBank() {
        orb_ = cv::ORB::create(600, 1.2f, 4, 16, 0, 2, cv::ORB::FAST_SCORE, 31, 7);
        clahe_ = cv::createCLAHE(2.2, cv::Size(8, 8));
        matcher_ = cv::BFMatcher::create(cv::NORM_HAMMING, false);
    }

    void reset() {
        anchors_.clear();
        next_anchor_id_ = 0;
        pinned_count_ = 0;
        ever_saw_slam_ = false;
        ever_had_zero_slam_ = false;
        origin_chain_locked_ = true;
        frames_since_zero_slam_ = 100;
        query_tick_ = 0;
        reloc_hit_count_ = 0;
    }

    size_t num_anchors() const { return anchors_.size(); }
    int num_pinned_anchors() const { return pinned_count_; }
    int reloc_hit_count() const { return reloc_hit_count_; }

    void notify_tracking_health(int num_slam_feats, double startup_elapsed_s, double dt_slam_delay_s) {
        if (num_slam_feats >= 6) {
            ever_saw_slam_ = true;
        }
        if (ever_saw_slam_ && startup_elapsed_s > dt_slam_delay_s + 0.35 && num_slam_feats <= 1) {
            ever_had_zero_slam_ = true;
            if (!anchors_.empty()) origin_chain_locked_ = false;
            frames_since_zero_slam_ = 0;
        } else if (num_slam_feats >= 6) {
            frames_since_zero_slam_++;
        }
    }

    // Attempt to match current stereo images against stored Tier-0 & Tier-1 anchors and compute 4-DOF (dx, dy, dz, dyaw) correction
    StereoAnchorMatchResult try_relocalize(
        const State* state,
        double timestamp,
        const cv::Mat& raw_img0,
        const cv::Mat& raw_img1,
        size_t cid0,
        size_t cid1,
        double frame_omega_rps,
        bool urgent_reacq
    ) {
        StereoAnchorMatchResult best_res;
        if (state == nullptr || state->_imu == nullptr || anchors_.empty()) return best_res;
        if (raw_img0.empty() || raw_img1.empty()) return best_res;
        // SETTLED / QUASI-STATIC GATE: never run PnP relocalization during active fast rotation or brisk translation,
        // while tolerating small residual velocity (<0.30 m/s) when caller confirmed physical stillness.
        if (frame_omega_rps > 0.28 || state->_imu->vel().norm() > 0.30) return best_res;

        query_tick_++;
        const int stride = urgent_reacq ? 1 : 2;
        if ((query_tick_ % stride) != 0) return best_res;

        CalibData cal;
        if (!extract_calib(state, cid0, cid1, cal)) return best_res;

        bool any_eligible = false;
        for (const auto& a : anchors_) {
            if (timestamp - a.timestamp >= 1.10) {
                any_eligible = true;
                break;
            }
        }
        if (!any_eligible) return best_res;

        StereoFrameFeatures qf;
        if (!extract_stereo_features(raw_img0, raw_img1, cal, qf) || static_cast<int>(qf.kpts0.size()) < 22) {
            return best_res;
        }

        const Eigen::Matrix3d R_GtoI_est = state->_imu->Rot();
        const Eigen::Vector3d p_IinG_est = state->_imu->pos();
        const Eigen::Vector3d g_I_est = R_GtoI_est.col(2);

        double best_score = -1.0;

        for (const auto& anchor : anchors_) {
            if (timestamp - anchor.timestamp < 1.10) continue;

            std::vector<std::vector<cv::DMatch>> knn;
            matcher_->knnMatch(anchor.desc0, qf.desc0, knn, 2);

            std::vector<int> best_a_for_q(qf.kpts0.size(), -1);
            std::vector<int> best_dist_for_q(qf.kpts0.size(), 999);
            for (size_t ai = 0; ai < knn.size(); ++ai) {
                if (knn[ai].size() < 2) continue;
                const cv::DMatch& m0 = knn[ai][0];
                const cv::DMatch& m1 = knn[ai][1];
                if (m0.distance > 58) continue;
                if (static_cast<float>(m0.distance) > 0.80f * static_cast<float>(std::max(1.0f, m1.distance))) continue;
                if (m0.trainIdx >= 0 && m0.trainIdx < static_cast<int>(qf.kpts0.size())) {
                    if (m0.distance < best_dist_for_q[m0.trainIdx]) {
                        best_dist_for_q[m0.trainIdx] = m0.distance;
                        best_a_for_q[m0.trainIdx] = static_cast<int>(ai);
                    }
                }
            }

            std::vector<cv::Point3f> obj_pts;
            std::vector<cv::Point2f> img_norm_pts;
            std::vector<int> match_ai;
            std::vector<int> match_qi;
            obj_pts.reserve(anchor.pts_inG.size());
            img_norm_pts.reserve(anchor.pts_inG.size());

            for (size_t qi = 0; qi < best_a_for_q.size(); ++qi) {
                const int ai = best_a_for_q[qi];
                if (ai < 0) continue;
                const Eigen::Vector3d& P = anchor.pts_inG[ai];
                obj_pts.emplace_back(static_cast<float>(P.x()), static_cast<float>(P.y()), static_cast<float>(P.z()));
                img_norm_pts.push_back(qf.norm0[qi]);
                match_ai.push_back(ai);
                match_qi.push_back(static_cast<int>(qi));
            }
            if (static_cast<int>(obj_pts.size()) < 12) continue;

            cv::Mat K_id = cv::Mat::eye(3, 3, CV_64F);
            cv::Mat D_zero = cv::Mat::zeros(4, 1, CV_64F);
            cv::Mat rvec, tvec;
            std::vector<int> pnp_inliers;
            const double ransac_norm_thresh = 3.2 / std::max(200.0, cal.fx_mean0);
            bool pnp_ok = false;
            try {
                pnp_ok = cv::solvePnPRansac(
                    obj_pts, img_norm_pts, K_id, D_zero, rvec, tvec,
                    false, 200, static_cast<float>(ransac_norm_thresh), 0.99,
                    pnp_inliers, cv::SOLVEPNP_EPNP
                );
            } catch (...) {
                pnp_ok = false;
            }
            if (!pnp_ok || static_cast<int>(pnp_inliers.size()) < 10) continue;

            std::vector<cv::Point3f> inl_obj;
            std::vector<cv::Point2f> inl_norm;
            inl_obj.reserve(pnp_inliers.size());
            inl_norm.reserve(pnp_inliers.size());
            for (int idx : pnp_inliers) {
                if (idx >= 0 && idx < static_cast<int>(obj_pts.size())) {
                    inl_obj.push_back(obj_pts[idx]);
                    inl_norm.push_back(img_norm_pts[idx]);
                }
            }
            try {
                cv::solvePnP(inl_obj, inl_norm, K_id, D_zero, rvec, tvec, true, cv::SOLVEPNP_ITERATIVE);
            } catch (...) {
                continue;
            }

            cv::Mat R_cv;
            cv::Rodrigues(rvec, R_cv);
            Eigen::Matrix3d R_GtoC0_pnp;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_GtoC0_pnp(r, c) = R_cv.at<double>(r, c);
            Eigen::Vector3d t_GinC0_pnp(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
            if (!R_GtoC0_pnp.allFinite() || !t_GinC0_pnp.allFinite()) continue;

            const Eigen::Matrix3d R_GtoI_pnp = cal.R_ItoC0.transpose() * R_GtoC0_pnp;
            const Eigen::Vector3d p_IinG_pnp = -R_GtoC0_pnp.transpose() * (t_GinC0_pnp - cal.p_IinC0);

            const Eigen::Vector3d g_I_pnp = R_GtoI_pnp.col(2);
            const double cos_tilt = std::clamp(g_I_pnp.dot(g_I_est), -1.0, 1.0);
            const double tilt_diff_deg = std::acos(cos_tilt) * (180.0 / M_PI);
            // Allow up to 14.5 deg transient Roll/Pitch discrepancy after long 0-SLAM intervals when 3D stereo verifies
            if (tilt_diff_deg > 14.5) continue;

            std::vector<int> verified_m;
            verified_m.reserve(match_ai.size());
            int stereo_verified = 0;
            int depth_3d_verified = 0;
            float min_u = 1e9f, max_u = -1e9f, min_v = 1e9f, max_v = -1e9f;

            for (size_t m = 0; m < match_ai.size(); ++m) {
                const Eigen::Vector3d& P_G = anchor.pts_inG[match_ai[m]];
                const int qi = match_qi[m];
                const Eigen::Vector3d p_C0 = R_GtoC0_pnp * (P_G - p_IinG_pnp) + cal.p_IinC0;
                if (p_C0.z() < 0.20 || p_C0.z() > 7.50) continue;

                cv::Point2f uv0_proj = project_distort(p_C0, cal.intr0, cal.fisheye0);
                const double err0 = cv::norm(uv0_proj - qf.kpts0[qi].pt);
                if (err0 > 3.0) continue;

                if (qf.has_stereo[qi]) {
                    const Eigen::Vector3d p_C1 = cal.R_ItoC1 * R_GtoI_pnp * (P_G - p_IinG_pnp) + cal.p_IinC1;
                    if (p_C1.z() < 0.20) continue;
                    cv::Point2f uv1_proj = project_distort(p_C1, cal.intr1, cal.fisheye1);
                    const double err1 = cv::norm(uv1_proj - qf.uv1_matched[qi]);
                    if (err1 > 3.5) continue;
                    stereo_verified++;

                    const double z_tol = std::max(0.12, 0.088 * p_C0.z() * p_C0.z());
                    if (std::abs(p_C0.z() - qf.pts_inC0[qi].z()) <= z_tol) {
                        depth_3d_verified++;
                    }
                }

                verified_m.push_back(static_cast<int>(m));
                min_u = std::min(min_u, qf.kpts0[qi].pt.x);
                max_u = std::max(max_u, qf.kpts0[qi].pt.x);
                min_v = std::min(min_v, qf.kpts0[qi].pt.y);
                max_v = std::max(max_v, qf.kpts0[qi].pt.y);
            }
            const int min_req_inliers = (tilt_diff_deg > 5.0) ? 16 : 14;
            const int min_req_stereo  = (tilt_diff_deg > 5.0) ? 7  : 5;
            if (static_cast<int>(verified_m.size()) < min_req_inliers ||
                stereo_verified < min_req_stereo ||
                depth_3d_verified < std::max(4, min_req_stereo - 1)) {
                continue;
            }
            if ((max_u - min_u) < 70.0f || (max_v - min_v) < 50.0f) continue;

            // Joint 6-DOF left+right stereo Gauss-Newton refinement on (R_GtoI_opt, p_IinG_opt):
            // Eliminates Z*sin(tilt_err) lever-arm position bias when EKF Roll/Pitch drifted slightly during 0-SLAM turns!
            Eigen::Matrix3d R_GtoI_opt = R_GtoI_pnp;
            Eigen::Vector3d p_IinG_opt = p_IinG_pnp;
            const double huber_norm = 2.5 / std::max(200.0, cal.fx_mean0);

            for (int iter = 0; iter < 3; ++iter) {
                Eigen::Matrix<double, 6, 6> H_gn = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> b_gn = Eigen::Matrix<double, 6, 1>::Zero();
                const double prior_rot_w = (tilt_diff_deg < 1.5) ? 1e-5 : 1e-7;
                H_gn.block<3, 3>(0, 0) += prior_rot_w * Eigen::Matrix3d::Identity();

                auto accum_cam_obs = [&](const Eigen::Matrix3d& R_ItoC,
                                         const Eigen::Vector3d& p_IinC,
                                         const Eigen::Vector3d& P_G,
                                         const cv::Point2f& uv_norm) {
                    const Eigen::Vector3d p_I = R_GtoI_opt * (P_G - p_IinG_opt);
                    const Eigen::Vector3d p_C = R_ItoC * p_I + p_IinC;
                    if (p_C.z() <= 0.18) return;
                    const double inv_z = 1.0 / p_C.z();
                    const double inv_z2 = inv_z * inv_z;
                    const Eigen::Vector2d res(
                        static_cast<double>(uv_norm.x) - p_C.x() * inv_z,
                        static_cast<double>(uv_norm.y) - p_C.y() * inv_z
                    );
                    const double r_n = res.norm();
                    const double w_huber = (r_n > huber_norm) ? (huber_norm / r_n) : 1.0;

                    Eigen::Matrix<double, 2, 3> J_proj;
                    J_proj << inv_z, 0.0, -p_C.x() * inv_z2,
                              0.0, inv_z, -p_C.y() * inv_z2;

                    Eigen::Matrix<double, 3, 6> J_pC;
                    J_pC.block<3, 3>(0, 0) = -R_ItoC * ov_core::skew_x(p_I);
                    J_pC.block<3, 3>(0, 3) = -R_ItoC * R_GtoI_opt;

                    const Eigen::Matrix<double, 2, 6> J = J_proj * J_pC;
                    H_gn += w_huber * (J.transpose() * J);
                    b_gn += w_huber * (J.transpose() * res);
                };

                for (int m : verified_m) {
                    const Eigen::Vector3d& P_G = anchor.pts_inG[match_ai[m]];
                    const int qi = match_qi[m];
                    accum_cam_obs(cal.R_ItoC0, cal.p_IinC0, P_G, qf.norm0[qi]);
                    if (qf.has_stereo[qi]) {
                        accum_cam_obs(cal.R_ItoC1, cal.p_IinC1, P_G, qf.norm1_matched[qi]);
                    }
                }

                Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(H_gn);
                if (ldlt.info() != Eigen::Success) break;
                const Eigen::Matrix<double, 6, 1> dx = ldlt.solve(b_gn);
                if (!dx.allFinite()) break;
                R_GtoI_opt = ov_core::exp_so3(dx.head<3>()) * R_GtoI_opt;
                p_IinG_opt += dx.tail<3>();
                if (dx.norm() < 1e-6) break;
            }
            if (!p_IinG_opt.allFinite() || !R_GtoI_opt.allFinite()) continue;

            const double cos_tilt_opt = std::clamp(R_GtoI_opt.col(2).dot(g_I_est), -1.0, 1.0);
            const double tilt_diff_opt_deg = std::acos(cos_tilt_opt) * (180.0 / M_PI);
            if (tilt_diff_opt_deg > 14.5) continue;

            const Eigen::Matrix3d R_GtoC0_opt = cal.R_ItoC0 * R_GtoI_opt;
            const Eigen::Matrix3d R_GtoC1_opt = cal.R_ItoC1 * R_GtoI_opt;
            double sq_px_sum = 0.0;
            int px_cnt = 0;
            for (int m : verified_m) {
                const Eigen::Vector3d& P_G = anchor.pts_inG[match_ai[m]];
                const int qi = match_qi[m];
                const Eigen::Vector3d p_C0 = R_GtoC0_opt * (P_G - p_IinG_opt) + cal.p_IinC0;
                if (p_C0.z() <= 0.15) { sq_px_sum += 100.0; px_cnt++; continue; }
                const double e0 = cv::norm(project_distort(p_C0, cal.intr0, cal.fisheye0) - qf.kpts0[qi].pt);
                sq_px_sum += e0 * e0;
                px_cnt++;
                if (qf.has_stereo[qi]) {
                    const Eigen::Vector3d p_C1 = R_GtoC1_opt * (P_G - p_IinG_opt) + cal.p_IinC1;
                    if (p_C1.z() > 0.15) {
                        const double e1 = cv::norm(project_distort(p_C1, cal.intr1, cal.fisheye1) - qf.uv1_matched[qi]);
                        sq_px_sum += e1 * e1;
                        px_cnt++;
                    }
                }
            }
            const double rmse_px = (px_cnt > 0) ? std::sqrt(sq_px_sum / static_cast<double>(px_cnt)) : 99.0;
            if (rmse_px > 2.35) continue;

            const Eigen::Matrix3d M = R_GtoI_opt.transpose() * R_GtoI_est;
            const double dyaw = std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));

            const Eigen::Vector3d dp_corr = p_IinG_opt - p_IinG_est;
            // Stereo 3D-3D depth verification permits safe multi-meter & full-heading loop closure over long runs
            if (dp_corr.norm() > 4.50 || std::abs(dyaw) > (175.0 * M_PI / 180.0)) continue;

            const double score = (static_cast<double>(verified_m.size()) + 0.65 * depth_3d_verified) *
                                 (anchor.is_pinned ? 1.50 : 1.00) / std::max(0.8, rmse_px);
            if (score > best_score) {
                best_score = score;
                best_res.valid = true;
                best_res.anchor_id = anchor.id;
                best_res.anchor_is_pinned = anchor.is_pinned;
                best_res.num_inliers = static_cast<int>(verified_m.size());
                best_res.num_stereo_inliers = stereo_verified;
                best_res.reproj_rmse_px = rmse_px;
                best_res.tilt_diff_deg = tilt_diff_opt_deg;
                best_res.dp_G = dp_corr;
                best_res.dyaw_rad = dyaw;
                best_res.R_GtoI_opt = R_GtoI_opt;
            }
        }

        if (best_res.valid) {
            reloc_hit_count_++;
            if (best_res.anchor_is_pinned &&
                best_res.dp_G.norm() < 0.030 &&
                std::abs(best_res.dyaw_rad) < (1.8 * M_PI / 180.0)) {
                origin_chain_locked_ = true;
            }
        }
        return best_res;
    }

    // Add Tier-0 (immutable origin-pinned) or Tier-1 (multi-place spatial waypoint) stereo 3D anchor keyframe
    bool try_add_anchor(
        const State* state,
        double timestamp,
        double startup_time,
        const cv::Mat& raw_img0,
        const cv::Mat& raw_img1,
        size_t cid0,
        size_t cid1,
        double frame_omega_rps,
        int num_slam_feats,
        bool is_relaxing_gauge
    ) {
        if (state == nullptr || state->_imu == nullptr) return false;
        if (raw_img0.empty() || raw_img1.empty()) return false;
        if (is_relaxing_gauge) return false;

        const double elapsed_init = timestamp - startup_time;
        if (elapsed_init < 0.18) return false;
        if (static_cast<int>(state->_clones_IMU.size()) < 4) return false;

        const Eigen::Vector3d p_IinG = state->_imu->pos();
        const double v_norm = state->_imu->vel().norm();

        // Tier-0: Immutable origin-hemisphere anchors (before first 0-SLAM wipeout, or right after verified Tier-0 lock)
        const bool can_pin_origin_tier =
            (pinned_count_ < 8) &&
            ((!ever_had_zero_slam_ && elapsed_init <= 12.0) || origin_chain_locked_) &&
            (p_IinG.norm() <= 0.25) &&
            (frame_omega_rps <= 0.25) &&
            (v_norm <= 0.13) &&
            (num_slam_feats >= 6);

        // Tier-1: Long-duration spatial waypoint anchors at genuinely distinct places/headings
        const bool can_add_waypoint_tier =
            !can_pin_origin_tier &&
            (elapsed_init >= 1.50) &&
            (frames_since_zero_slam_ >= 12) &&
            (frame_omega_rps <= 0.18) &&
            (v_norm <= 0.10) &&
            (static_cast<int>(state->_clones_IMU.size()) >= 6) &&
            (num_slam_feats >= 14);

        if (!can_pin_origin_tier && !can_add_waypoint_tier) return false;

        CalibData cal;
        if (!extract_calib(state, cid0, cid1, cal)) return false;

        const Eigen::Matrix3d R_GtoI = state->_imu->Rot();
        const Eigen::Vector3d cam_fwd_G = R_GtoI.transpose() * cal.R_ItoC0.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);

        const double min_dist_m  = can_pin_origin_tier ? 0.15 : 0.42;
        const double min_ang_rad = (can_pin_origin_tier ? 14.0 : 30.0) * (M_PI / 180.0);
        for (const auto& a : anchors_) {
            const double d_pos = (p_IinG - a.p_IinG).norm();
            const Eigen::Matrix3d dR = R_GtoI * a.R_GtoI.transpose();
            const double cos_ang = std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0);
            const double d_ang = std::acos(cos_ang);
            if (d_pos < min_dist_m && d_ang < min_ang_rad) {
                return false;
            }
        }

        StereoFrameFeatures sf;
        if (!extract_stereo_features(raw_img0, raw_img1, cal, sf)) return false;

        AnchorKeyframe kf;
        kf.id = next_anchor_id_++;
        kf.timestamp = timestamp;
        kf.is_pinned = can_pin_origin_tier;
        kf.R_GtoI = R_GtoI;
        kf.p_IinG = p_IinG;
        kf.cam_fwd_G = cam_fwd_G;

        std::vector<cv::Mat> desc_rows;
        float min_u = 1e9f, max_u = -1e9f, min_v = 1e9f, max_v = -1e9f;
        for (size_t i = 0; i < sf.kpts0.size(); ++i) {
            if (!sf.has_stereo[i]) continue;
            const Eigen::Vector3d& p_C0 = sf.pts_inC0[i];
            const Eigen::Vector3d P_G = R_GtoI.transpose() * cal.R_ItoC0.transpose() * (p_C0 - cal.p_IinC0) + p_IinG;
            if (!P_G.allFinite()) continue;
            kf.pts_inG.push_back(P_G);
            kf.uvs0.push_back(sf.kpts0[i].pt);
            desc_rows.push_back(sf.desc0.row(static_cast<int>(i)));
            min_u = std::min(min_u, sf.kpts0[i].pt.x);
            max_u = std::max(max_u, sf.kpts0[i].pt.x);
            min_v = std::min(min_v, sf.kpts0[i].pt.y);
            max_v = std::max(max_v, sf.kpts0[i].pt.y);
        }

        if (static_cast<int>(kf.pts_inG.size()) < 16) return false;
        if ((max_u - min_u) < 75.0f || (max_v - min_v) < 52.0f) return false;

        kf.desc0.create(static_cast<int>(desc_rows.size()), 32, CV_8U);
        for (size_t i = 0; i < desc_rows.size(); ++i) {
            desc_rows[i].copyTo(kf.desc0.row(static_cast<int>(i)));
        }

        if (static_cast<int>(anchors_.size()) >= 32) {
            for (auto it = anchors_.begin(); it != anchors_.end(); ++it) {
                if (!it->is_pinned) {
                    anchors_.erase(it);
                    break;
                }
            }
        }
        if (kf.is_pinned) pinned_count_++;
        anchors_.push_back(std::move(kf));
        return true;
    }

private:
    struct CalibData {
        Eigen::VectorXd intr0;
        Eigen::VectorXd intr1;
        bool fisheye0 = false;
        bool fisheye1 = false;
        double fx_mean0 = 640.0;
        Eigen::Matrix3d R_ItoC0 = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_IinC0 = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_ItoC1 = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_IinC1 = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_0to1 = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_0to1 = Eigen::Vector3d(-0.06, 0.0, 0.0);
    };

    struct StereoFrameFeatures {
        std::vector<cv::KeyPoint> kpts0;
        cv::Mat desc0;
        std::vector<cv::Point2f> norm0;
        std::vector<bool> has_stereo;
        std::vector<Eigen::Vector3d> pts_inC0;
        std::vector<cv::Point2f> uv1_matched;
        std::vector<cv::Point2f> norm1_matched;
    };

    static bool extract_calib(const State* state, size_t cid0, size_t cid1, CalibData& out) {
        auto it_i0 = state->_cam_intrinsics.find(cid0);
        auto it_i1 = state->_cam_intrinsics.find(cid1);
        auto it_e0 = state->_calib_IMUtoCAM.find(cid0);
        auto it_e1 = state->_calib_IMUtoCAM.find(cid1);
        if (it_i0 == state->_cam_intrinsics.end() || it_i1 == state->_cam_intrinsics.end() ||
            it_e0 == state->_calib_IMUtoCAM.end() || it_e1 == state->_calib_IMUtoCAM.end() ||
            it_i0->second == nullptr || it_i1->second == nullptr ||
            it_e0->second == nullptr || it_e1->second == nullptr) {
            return false;
        }
        out.intr0 = it_i0->second->value();
        out.intr1 = it_i1->second->value();
        if (out.intr0.size() < 8 || out.intr1.size() < 8) return false;
        out.fisheye0 = state->_cam_intrinsics_model.at(cid0);
        out.fisheye1 = state->_cam_intrinsics_model.at(cid1);
        out.fx_mean0 = 0.5 * (out.intr0(0) + out.intr0(1));
        out.R_ItoC0 = it_e0->second->Rot();
        out.p_IinC0 = it_e0->second->pos();
        out.R_ItoC1 = it_e1->second->Rot();
        out.p_IinC1 = it_e1->second->pos();
        out.R_0to1 = out.R_ItoC1 * out.R_ItoC0.transpose();
        out.t_0to1 = out.p_IinC1 - out.R_0to1 * out.p_IinC0;
        return out.t_0to1.norm() > 0.005;
    }

    static std::vector<cv::Point2f> undistort_batch(
        const std::vector<cv::KeyPoint>& kpts,
        const Eigen::VectorXd& intr,
        bool is_fisheye
    ) {
        std::vector<cv::Point2f> src, dst;
        src.reserve(kpts.size());
        for (const auto& kp : kpts) src.push_back(kp.pt);
        if (src.empty()) return dst;

        cv::Matx33d K(intr(0), 0.0, intr(2),
                      0.0, intr(1), intr(3),
                      0.0, 0.0, 1.0);
        cv::Vec4d D(intr(4), intr(5), intr(6), intr(7));
        if (is_fisheye) {
            cv::fisheye::undistortPoints(src, dst, K, D);
        } else {
            cv::undistortPoints(src, dst, K, D);
        }
        return dst;
    }

    static cv::Point2f project_distort(
        const Eigen::Vector3d& p_C,
        const Eigen::VectorXd& intr,
        bool is_fisheye
    ) {
        const double xn = p_C.x() / p_C.z();
        const double yn = p_C.y() / p_C.z();
        double xd = xn, yd = yn;
        if (is_fisheye) {
            const double r = std::hypot(xn, yn);
            if (r > 1e-8) {
                const double th = std::atan(r);
                const double th2 = th * th;
                const double th4 = th2 * th2;
                const double th6 = th4 * th2;
                const double th8 = th4 * th4;
                const double thd = th * (1.0 + intr(4) * th2 + intr(5) * th4 + intr(6) * th6 + intr(7) * th8);
                xd = (thd / r) * xn;
                yd = (thd / r) * yn;
            }
        } else {
            const double r2 = xn * xn + yn * yn;
            const double r4 = r2 * r2;
            const double radial = 1.0 + intr(4) * r2 + intr(5) * r4;
            xd = xn * radial + 2.0 * intr(6) * xn * yn + intr(7) * (r2 + 2.0 * xn * xn);
            yd = yn * radial + intr(6) * (r2 + 2.0 * yn * yn) + 2.0 * intr(7) * xn * yn;
        }
        return cv::Point2f(
            static_cast<float>(intr(0) * xd + intr(2)),
            static_cast<float>(intr(1) * yd + intr(3))
        );
    }

    bool extract_stereo_features(
        const cv::Mat& raw_img0,
        const cv::Mat& raw_img1,
        const CalibData& cal,
        StereoFrameFeatures& out
    ) {
        cv::Mat img0, img1;
        clahe_->apply(raw_img0, img0);
        clahe_->apply(raw_img1, img1);

        std::vector<cv::KeyPoint> kpts1;
        cv::Mat desc1;
        orb_->detectAndCompute(img0, cv::noArray(), out.kpts0, out.desc0);
        orb_->detectAndCompute(img1, cv::noArray(), kpts1, desc1);
        if (out.kpts0.size() < 20 || kpts1.size() < 20 || out.desc0.empty() || desc1.empty()) {
            return false;
        }

        out.norm0 = undistort_batch(out.kpts0, cal.intr0, cal.fisheye0);
        std::vector<cv::Point2f> norm1 = undistort_batch(kpts1, cal.intr1, cal.fisheye1);

        const size_t N0 = out.kpts0.size();
        out.has_stereo.assign(N0, false);
        out.pts_inC0.assign(N0, Eigen::Vector3d::Zero());
        out.uv1_matched.assign(N0, cv::Point2f(0.0f, 0.0f));
        out.norm1_matched.assign(N0, cv::Point2f(0.0f, 0.0f));

        const double baseline_m = cal.t_0to1.norm();
        Eigen::Matrix3d tx_0to1;
        tx_0to1 << 0.0, -cal.t_0to1.z(), cal.t_0to1.y(),
                   cal.t_0to1.z(), 0.0, -cal.t_0to1.x(),
                  -cal.t_0to1.y(), cal.t_0to1.x(), 0.0;
        const Eigen::Matrix3d E_0to1 = tx_0to1 * cal.R_0to1;
        const double max_epi_norm = 3.5 / std::max(200.0, cal.fx_mean0);

        for (size_t i = 0; i < N0; ++i) {
            const Eigen::Vector3d r0_epi(out.norm0[i].x, out.norm0[i].y, 1.0);
            const Eigen::Vector3d l1 = E_0to1 * r0_epi;
            const double l1_xy = std::max(1e-6, std::hypot(l1.x(), l1.y()));

            int best_j = -1;
            int best_d = 999;
            int second_d = 999;
            for (size_t j_cand = 0; j_cand < kpts1.size(); ++j_cand) {
                const double epi_err = std::abs(l1.x() * norm1[j_cand].x + l1.y() * norm1[j_cand].y + l1.z()) / l1_xy;
                if (epi_err > max_epi_norm) continue;
                const int dist = static_cast<int>(cv::norm(
                    out.desc0.row(static_cast<int>(i)),
                    desc1.row(static_cast<int>(j_cand)),
                    cv::NORM_HAMMING));
                if (dist < best_d) {
                    second_d = best_d;
                    best_d = dist;
                    best_j = static_cast<int>(j_cand);
                } else if (dist < second_d) {
                    second_d = dist;
                }
            }
            if (best_j < 0 || best_d > 64) continue;
            if (second_d < 999 && static_cast<float>(best_d) > 0.84f * static_cast<float>(std::max(1, second_d))) continue;
            const int j = best_j;

            const Eigen::Vector3d r0(out.norm0[i].x, out.norm0[i].y, 1.0);
            const Eigen::Vector3d r1(norm1[j].x, norm1[j].y, 1.0);
            const Eigen::Vector3d u = cal.R_0to1 * r0;
            const double a = u.dot(u);
            const double b = u.dot(r1);
            const double c = r1.dot(r1);
            const double d = u.dot(cal.t_0to1);
            const double e = r1.dot(cal.t_0to1);
            const double denom = a * c - b * b;
            if (denom <= 1e-7) continue;

            const double lam0 = (b * e - c * d) / denom;
            const double lam1 = (a * e - b * d) / denom;
            if (lam0 < 0.20 || lam0 > 6.50 || lam1 < 0.20 || lam1 > 6.50) continue;

            const Eigen::Vector3d p0_a = lam0 * r0;
            const Eigen::Vector3d p0_b = cal.R_0to1.transpose() * (lam1 * r1 - cal.t_0to1);
            const Eigen::Vector3d p_C0 = 0.5 * (p0_a + p0_b);
            if (p_C0.z() < 0.20 || p_C0.z() > 6.50) continue;
            if ((baseline_m / p_C0.z()) < 0.0070) continue;

            const Eigen::Vector3d p_C1 = cal.R_0to1 * p_C0 + cal.t_0to1;
            if (p_C1.z() < 0.20) continue;

            const double err0 = cv::norm(project_distort(p_C0, cal.intr0, cal.fisheye0) - out.kpts0[i].pt);
            const double err1 = cv::norm(project_distort(p_C1, cal.intr1, cal.fisheye1) - kpts1[j].pt);
            if (err0 > 1.85 || err1 > 1.85) continue;

            out.has_stereo[i] = true;
            out.pts_inC0[i] = p_C0;
            out.uv1_matched[i] = kpts1[j].pt;
            out.norm1_matched[i] = norm1[j];
        }
        return true;
    }

    cv::Ptr<cv::ORB> orb_;
    cv::Ptr<cv::CLAHE> clahe_;
    cv::Ptr<cv::BFMatcher> matcher_;
    std::vector<AnchorKeyframe> anchors_;
    int next_anchor_id_ = 0;
    int pinned_count_ = 0;
    bool ever_saw_slam_ = false;
    bool ever_had_zero_slam_ = false;
    bool origin_chain_locked_ = true;
    int frames_since_zero_slam_ = 100;
    int query_tick_ = 0;
    int reloc_hit_count_ = 0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STEREO_ANCHOR_RELOC_H
