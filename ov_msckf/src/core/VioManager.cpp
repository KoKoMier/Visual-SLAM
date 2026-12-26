/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 */
#include "VioManager.h"
#include "types/Landmark.h"
#include <mutex>
#include <map>
#include <unordered_map>
#include <cmath>

#include "utils/parse_cmd.h"
#include "tracyHelper.h"

#ifdef CYCLE_COUNT_BENCH
    static inline uint64_t read_cycles() {
        return __rdtsc();
    }
    #define GET_TIMING read_cycles()
    #define GET_TIME_DIFF(t2, t1) (double)((t2) - (t1))
#else
    #define GET_TIMING boost::posix_time::microsec_clock::local_time()
    #define GET_TIME_DIFF(t2, t1) ((t2) - (t1)).total_microseconds() * 1.0e-3
#endif

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {
struct RotJumpGuardCtx {
    double startup_ts = -1.0;
    bool had_rot_starvation = false;
    int ramp_frames = 0;
    int low_slam_streak = 0;
    int reacq_ramp_frames = 0;
    bool ever_had_slam = false;
    int coldstart_frames = 0;
    Eigen::Vector3d coldstart_anchor_pos = Eigen::Vector3d::Zero();
};
std::mutex g_rot_guard_mtx;
std::map<ov_msckf::State*, RotJumpGuardCtx> g_rot_guards;

RotJumpGuardCtx& get_rot_guard(ov_msckf::State* st, double startup_t) {
    std::lock_guard<std::mutex> lk(g_rot_guard_mtx);
    auto& g = g_rot_guards[st];
    if (std::abs(g.startup_ts - startup_t) > 1e-6) {
        g.startup_ts = startup_t;
        g.had_rot_starvation = false;
        g.ramp_frames = 0;
        g.low_slam_streak = 0;
        g.reacq_ramp_frames = 0;
        g.ever_had_slam = false;
        g.coldstart_frames = 0;
        g.coldstart_anchor_pos = (st != nullptr && st->_imu != nullptr) ? st->_imu->pos() : Eigen::Vector3d::Zero();
    }
    return g;
}

double wrap_angle_pi(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

double compute_pair_median_flow_px(ov_core::FeatureDatabase* db, double t_prev, double t_curr, int& out_tracks) {
    out_tracks = 0;
    if (db == nullptr || t_prev <= 0.0 || t_curr <= t_prev) return 0.0;
    std::vector<ov_core::Feature*> curr_feats = db->features_containing(t_curr, false);
    std::vector<double> flows;
    flows.reserve(curr_feats.size() * 2);
    for (ov_core::Feature* feat : curr_feats) {
        if (feat == nullptr) continue;
        for (const auto& cam_pair : feat->timestamps) {
            const size_t cid = cam_pair.first;
            const auto& ts_vec = cam_pair.second;
            const auto& uv_vec = feat->uvs[cid];
            if (ts_vec.size() < 2 || uv_vec.size() != ts_vec.size()) continue;
            int idx_c = -1, idx_p = -1;
            for (int k = static_cast<int>(ts_vec.size()) - 1; k >= 0; --k) {
                if (idx_c < 0 && std::abs(ts_vec[k] - t_curr) < 1e-6) {
                    idx_c = k;
                } else if (std::abs(ts_vec[k] - t_prev) < 1e-6) {
                    idx_p = k;
                    break;
                }
                if (ts_vec[k] < t_prev - 1e-4) break;
            }
            if (idx_c >= 0 && idx_p >= 0) {
                const double du = static_cast<double>(uv_vec[idx_c](0) - uv_vec[idx_p](0));
                const double dv = static_cast<double>(uv_vec[idx_c](1) - uv_vec[idx_p](1));
                flows.push_back(std::hypot(du, dv));
            }
        }
    }
    out_tracks = static_cast<int>(flows.size());
    if (flows.empty()) return 0.0;
    std::sort(flows.begin(), flows.end());
    return flows[flows.size() / 2];
}

double compute_rot_comp_parallax_px(
    const ov_msckf::State* st,
    ov_core::FeatureDatabase* db,
    const Eigen::Matrix3d& R_Iprev_to_Icurr,
    double t_prev,
    double t_curr,
    int& out_tracks,
    double& out_p75_px
) {
    out_tracks = 0;
    out_p75_px = 99.0;
    if (st == nullptr || db == nullptr || t_prev <= 0.0 || t_curr <= t_prev) return 99.0;

    std::unordered_map<size_t, Eigen::Matrix3d> R_Cprev_to_Ccurr;
    std::unordered_map<size_t, double> fx_map;
    for (const auto& kv : st->_calib_IMUtoCAM) {
        if (kv.second == nullptr) continue;
        const size_t cid = kv.first;
        const Eigen::Matrix3d R_ItoC = kv.second->Rot();
        R_Cprev_to_Ccurr[cid] = R_ItoC * R_Iprev_to_Icurr * R_ItoC.transpose();
        double fx_m = 648.0;
        auto it_i = st->_cam_intrinsics.find(cid);
        if (it_i != st->_cam_intrinsics.end() && it_i->second != nullptr && it_i->second->value().size() >= 2) {
            fx_m = 0.5 * (it_i->second->value()(0) + it_i->second->value()(1));
        }
        fx_map[cid] = fx_m;
    }
    if (R_Cprev_to_Ccurr.empty()) return 99.0;

    std::vector<ov_core::Feature*> curr_feats = db->features_containing(t_curr, false);
    std::vector<double> res_px;
    res_px.reserve(curr_feats.size() * 2);

    for (ov_core::Feature* feat : curr_feats) {
        if (feat == nullptr) continue;
        for (const auto& cam_pair : feat->timestamps) {
            const size_t cid = cam_pair.first;
            auto it_R = R_Cprev_to_Ccurr.find(cid);
            auto it_uvn = feat->uvs_norm.find(cid);
            if (it_R == R_Cprev_to_Ccurr.end() || it_uvn == feat->uvs_norm.end()) continue;
            const auto& ts_vec = cam_pair.second;
            const auto& uvn_vec = it_uvn->second;
            if (ts_vec.size() < 2 || uvn_vec.size() != ts_vec.size()) continue;

            int idx_c = -1, idx_p = -1;
            for (int k = static_cast<int>(ts_vec.size()) - 1; k >= 0; --k) {
                if (idx_c < 0 && std::abs(ts_vec[k] - t_curr) < 1e-6) {
                    idx_c = k;
                } else if (std::abs(ts_vec[k] - t_prev) < 1e-6) {
                    idx_p = k;
                    break;
                }
                if (ts_vec[k] < t_prev - 1e-4) break;
            }
            if (idx_c >= 0 && idx_p >= 0) {
                const Eigen::Vector3d ray_p(
                    static_cast<double>(uvn_vec[idx_p](0)),
                    static_cast<double>(uvn_vec[idx_p](1)),
                    1.0
                );
                const Eigen::Vector3d ray_pred = it_R->second * ray_p;
                if (ray_pred.z() <= 0.10) continue;
                const double dx_n = static_cast<double>(uvn_vec[idx_c](0)) - (ray_pred.x() / ray_pred.z());
                const double dy_n = static_cast<double>(uvn_vec[idx_c](1)) - (ray_pred.y() / ray_pred.z());
                res_px.push_back(fx_map[cid] * std::hypot(dx_n, dy_n));
            }
        }
    }

    out_tracks = static_cast<int>(res_px.size());
    if (res_px.empty()) return 99.0;
    std::sort(res_px.begin(), res_px.end());
    out_p75_px = res_px[(res_px.size() * 3) / 4];
    return res_px[res_px.size() / 2];
}

struct Stereo3dMotionEstimate {
    bool valid_step = false;
    int num_pairs = 0;
    int num_inliers = 0;
    double equiv_parallax_px = 0.0;
    double median_depth_m = 1.5;
    double se_3d_m = 99.0;
    Eigen::Vector3d dp_I_in_C0curr = Eigen::Vector3d::Zero();
    Eigen::Vector3d dp_I_in_G = Eigen::Vector3d::Zero();
};

// Fixed-baseline stereo 3D frame-to-frame motion & axial parallax estimator:
// Solves forward (+Z_C) and backward (-Z_C, "往后退") radial-contraction zero-parallax blindness where 2D pixel flow
// near the optical axis is 6x smaller than lateral parallax, while accounting for exact IMU-Cam0 lever-arm kinematics.
Stereo3dMotionEstimate compute_stereo_3d_motion_and_parallax(
    const ov_msckf::State* st,
    ov_core::FeatureDatabase* db,
    const Eigen::Matrix3d& R_GtoI_prev,
    const Eigen::Matrix3d& R_GtoI_curr,
    double t_prev,
    double t_curr,
    double frame_omega_rps
) {
    Stereo3dMotionEstimate est;
    if (st == nullptr || db == nullptr || t_prev <= 0.0 || t_curr <= t_prev) return est;
    auto it_e0 = st->_calib_IMUtoCAM.find(0);
    auto it_e1 = st->_calib_IMUtoCAM.find(1);
    auto it_i0 = st->_cam_intrinsics.find(0);
    if (it_e0 == st->_calib_IMUtoCAM.end() || it_e1 == st->_calib_IMUtoCAM.end() ||
        it_e0->second == nullptr || it_e1->second == nullptr) {
        return est;
    }

    const Eigen::Matrix3d R_ItoC0 = it_e0->second->Rot();
    const Eigen::Vector3d p_IinC0 = it_e0->second->pos();
    const Eigen::Matrix3d R_ItoC1 = it_e1->second->Rot();
    const Eigen::Vector3d p_IinC1 = it_e1->second->pos();
    const Eigen::Matrix3d R_0to1 = R_ItoC1 * R_ItoC0.transpose();
    const Eigen::Vector3d t_0to1 = p_IinC1 - R_0to1 * p_IinC0;
    const double baseline_m = t_0to1.norm();
    if (baseline_m < 0.010) return est;

    double fx0 = 626.0;
    if (it_i0 != st->_cam_intrinsics.end() && it_i0->second != nullptr && it_i0->second->value().size() >= 2) {
        fx0 = 0.5 * (it_i0->second->value()(0) + it_i0->second->value()(1));
    }

    Eigen::Matrix3d tx_0to1;
    tx_0to1 << 0.0, -t_0to1.z(), t_0to1.y(),
               t_0to1.z(), 0.0, -t_0to1.x(),
              -t_0to1.y(), t_0to1.x(), 0.0;
    const Eigen::Matrix3d E_0to1 = tx_0to1 * R_0to1;
    const double max_epi_norm = 2.6 / std::max(200.0, fx0);

    auto triangulate_pair = [&](const Eigen::VectorXf& uvn0, const Eigen::VectorXf& uvn1, Eigen::Vector3d& out_P_C0) -> bool {
        const Eigen::Vector3d r0(static_cast<double>(uvn0(0)), static_cast<double>(uvn0(1)), 1.0);
        const Eigen::Vector3d r1(static_cast<double>(uvn1(0)), static_cast<double>(uvn1(1)), 1.0);
        const Eigen::Vector3d l1 = E_0to1 * r0;
        const double l1_xy = std::max(1e-6, std::hypot(l1.x(), l1.y()));
        if (std::abs(l1.dot(r1)) / l1_xy > max_epi_norm) return false;

        const Eigen::Vector3d u = R_0to1 * r0;
        const double a = u.dot(u);
        const double b = u.dot(r1);
        const double c = r1.dot(r1);
        const double d = u.dot(t_0to1);
        const double e = r1.dot(t_0to1);
        const double denom = a * c - b * b;
        if (denom <= 1e-7) return false;
        const double lam0 = (b * e - c * d) / denom;
        const double lam1 = (a * e - b * d) / denom;
        if (lam0 < 0.18 || lam0 > 3.20 || lam1 < 0.18 || lam1 > 3.20) return false;
        const Eigen::Vector3d p0_a = lam0 * r0;
        const Eigen::Vector3d p0_b = R_0to1.transpose() * (lam1 * r1 - t_0to1);
        if ((p0_a - p0_b).norm() > 0.045 * std::max(0.5, lam0)) return false;
        out_P_C0 = 0.5 * (p0_a + p0_b);
        return (out_P_C0.z() >= 0.18 && out_P_C0.z() <= 3.10);
    };

    const Eigen::Matrix3d R_Iprev_to_Icurr = R_GtoI_curr * R_GtoI_prev.transpose();
    const Eigen::Matrix3d R_C0prev_to_C0curr = R_ItoC0 * R_Iprev_to_Icurr * R_ItoC0.transpose();

    std::vector<ov_core::Feature*> curr_feats = db->features_containing(t_curr, false);
    struct Sample3D {
        Eigen::Vector3d dp_C0;
        double z_bar;
        double weight;
    };
    std::vector<Sample3D> samples;
    samples.reserve(curr_feats.size());

    auto find_ts_idx = [](const std::vector<double>& ts_vec, double t_target) -> int {
        for (int k = static_cast<int>(ts_vec.size()) - 1; k >= 0; --k) {
            if (std::abs(ts_vec[k] - t_target) < 1e-5) return k;
            if (ts_vec[k] < t_target - 1e-4) break;
        }
        return -1;
    };

    for (ov_core::Feature* feat : curr_feats) {
        if (feat == nullptr) continue;
        auto it_t0 = feat->timestamps.find(0);
        auto it_t1 = feat->timestamps.find(1);
        auto it_n0 = feat->uvs_norm.find(0);
        auto it_n1 = feat->uvs_norm.find(1);
        if (it_t0 == feat->timestamps.end() || it_t1 == feat->timestamps.end() ||
            it_n0 == feat->uvs_norm.end() || it_n1 == feat->uvs_norm.end()) {
            continue;
        }
        if (it_t0->second.size() != it_n0->second.size() || it_t1->second.size() != it_n1->second.size()) continue;

        const int i0_c = find_ts_idx(it_t0->second, t_curr);
        const int i0_p = find_ts_idx(it_t0->second, t_prev);
        const int i1_c = find_ts_idx(it_t1->second, t_curr);
        const int i1_p = find_ts_idx(it_t1->second, t_prev);
        if (i0_c < 0 || i0_p < 0 || i1_c < 0 || i1_p < 0) continue;

        Eigen::Vector3d P_prev, P_curr;
        if (!triangulate_pair(it_n0->second[i0_p], it_n1->second[i1_p], P_prev)) continue;
        if (!triangulate_pair(it_n0->second[i0_c], it_n1->second[i1_c], P_curr)) continue;

        // Exact lever-arm-compensated IMU displacement expressed in current Cam0 frame:
        // dp_I_in_C0curr = R_C0prev_to_C0curr * (P_prev - p_IinC0) - (P_curr - p_IinC0)
        const Eigen::Vector3d dp_C0 = R_C0prev_to_C0curr * (P_prev - p_IinC0) - (P_curr - p_IinC0);
        if (!dp_C0.allFinite() || dp_C0.norm() > 0.65) continue;
        const double z_bar = 0.5 * (P_prev.z() + P_curr.z());
        const double w = 1.0 / std::max(0.16, z_bar * z_bar);
        samples.push_back(Sample3D{dp_C0, z_bar, w});
    }

    est.num_pairs = static_cast<int>(samples.size());
    if (est.num_pairs < 10 || frame_omega_rps > 1.35) return est;

    auto weighted_median_axis = [&](int axis, const std::vector<int>& idx_list) -> double {
        std::vector<std::pair<double, double>> vw;
        vw.reserve(idx_list.size());
        double w_tot = 0.0;
        for (int idx : idx_list) {
            vw.emplace_back(samples[idx].dp_C0(axis), samples[idx].weight);
            w_tot += samples[idx].weight;
        }
        std::sort(vw.begin(), vw.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
        double acc = 0.0;
        for (const auto& kv : vw) {
            acc += kv.second;
            if (acc >= 0.5 * w_tot) return kv.first;
        }
        return vw.back().first;
    };

    std::vector<int> all_idx(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) all_idx[i] = static_cast<int>(i);

    Eigen::Vector3d med0(
        weighted_median_axis(0, all_idx),
        weighted_median_axis(1, all_idx),
        weighted_median_axis(2, all_idx)
    );

    std::vector<double> abs_dz;
    abs_dz.reserve(samples.size());
    std::vector<double> depths;
    depths.reserve(samples.size());
    for (const auto& s : samples) {
        abs_dz.push_back(std::abs(s.dp_C0.z() - med0.z()));
        depths.push_back(s.z_bar);
    }
    std::sort(abs_dz.begin(), abs_dz.end());
    std::sort(depths.begin(), depths.end());
    est.median_depth_m = depths[depths.size() / 2];
    const double mad_z = std::max(0.0025, abs_dz[abs_dz.size() / 2]);
    const double step_mag0 = med0.norm();
    const double inl_gate_z = std::max(0.014, std::max(2.8 * 1.4826 * mad_z, 0.28 * step_mag0));
    const double inl_gate_xy = std::max(0.016, 0.28 * step_mag0);

    std::vector<int> inl_idx;
    inl_idx.reserve(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const Eigen::Vector3d diff = samples[i].dp_C0 - med0;
        if (std::hypot(diff.x(), diff.y()) <= inl_gate_xy && std::abs(diff.z()) <= inl_gate_z) {
            inl_idx.push_back(static_cast<int>(i));
        }
    }
    est.num_inliers = static_cast<int>(inl_idx.size());
    if (est.num_inliers < 10) return est;

    const Eigen::Vector3d dp_med(
        weighted_median_axis(0, inl_idx),
        weighted_median_axis(1, inl_idx),
        weighted_median_axis(2, inl_idx)
    );
    double var_sum = 0.0, w_sum = 0.0;
    for (int idx : inl_idx) {
        var_sum += samples[idx].weight * (samples[idx].dp_C0 - dp_med).squaredNorm();
        w_sum += samples[idx].weight;
    }
    const double rms_spread = (w_sum > 1e-9) ? std::sqrt(var_sum / w_sum) : 99.0;
    est.se_3d_m = rms_spread / std::sqrt(static_cast<double>(est.num_inliers));

    // Soft-threshold deadzone shrinkage: eliminates pitched-down +Z/+Y noise bias during wrist turns while giving 1:1 backward/forward tracking!
    const double axial_floor_m = std::max(0.0068, 2.5 * est.se_3d_m + 0.015 * frame_omega_rps);
    const double lat_floor_m   = std::max(0.0028, 1.9 * est.se_3d_m + 0.006 * frame_omega_rps);

    Eigen::Vector3d dp_clean = Eigen::Vector3d::Zero();
    if (std::abs(dp_med.x()) > lat_floor_m) {
        dp_clean.x() = (dp_med.x() > 0.0 ? 1.0 : -1.0) * (std::abs(dp_med.x()) - 0.30 * lat_floor_m);
    }
    if (std::abs(dp_med.y()) > lat_floor_m) {
        dp_clean.y() = (dp_med.y() > 0.0 ? 1.0 : -1.0) * (std::abs(dp_med.y()) - 0.30 * lat_floor_m);
    }
    if (std::abs(dp_med.z()) > axial_floor_m) {
        dp_clean.z() = (dp_med.z() > 0.0 ? 1.0 : -1.0) * (std::abs(dp_med.z()) - 0.48 * axial_floor_m);
    }

    if (dp_clean.norm() > 0.0 && est.se_3d_m <= std::max(0.0052, 0.08 * dp_clean.norm())) {
        est.dp_I_in_C0curr = dp_clean;
        est.dp_I_in_G = R_GtoI_curr.transpose() * R_ItoC0.transpose() * dp_clean;
        est.equiv_parallax_px = fx0 * (dp_clean.norm() / std::max(0.45, est.median_depth_m));
        est.valid_step = (est.num_inliers >= 12) &&
                         (frame_omega_rps <= 1.35) &&
                         (dp_clean.norm() >= 0.0040) &&
                         (dp_clean.norm() <= 0.600);
    }
    return est;
}

// Symmetric PSD-preserving congruence damping on IMU velocity (and optional position) covariance blocks:
// Prevents open-loop state->_Cov explosion and spurious Cov(theta, pos/vel) cross-terms during clamped holds/blind turns,
// eliminating the 11-deg Roll/Pitch yank upon SLAM re-acquisition!
void damp_clamped_imu_pos_vel_cov(
    ov_msckf::State* st,
    Eigen::MatrixXd& cov_mat,
    double vel_scale,
    double max_vel_std_mps,
    double max_pos_std_m = -1.0
) {
    if (st == nullptr || st->_imu == nullptr) return;
    const int id_imu = st->_imu->id();
    const int n_cov = cov_mat.rows();
    if (id_imu < 0 || id_imu + 9 > n_cov) return;

    const int id_p = id_imu + 3;
    const int id_v = id_imu + 6;
    for (int k = 0; k < 3; ++k) {
        double sv = std::clamp(vel_scale, 0.15, 1.0);
        const double cur_v_var = cov_mat(id_v + k, id_v + k);
        if (cur_v_var > 1e-12 && max_vel_std_mps > 0.0) {
            const double cur_v_std = std::sqrt(cur_v_var);
            if (cur_v_std * sv > max_vel_std_mps) {
                sv = std::clamp(max_vel_std_mps / cur_v_std, 0.05, sv);
            }
        }
        if (sv < 0.999) {
            cov_mat.row(id_v + k) *= sv;
            cov_mat.col(id_v + k) *= sv;
            if (cov_mat(id_v + k, id_v + k) < 2.5e-5) {
                cov_mat(id_v + k, id_v + k) = 2.5e-5;
            }
        }

        if (max_pos_std_m > 0.0) {
            const double cur_p_var = cov_mat(id_p + k, id_p + k);
            if (cur_p_var > max_pos_std_m * max_pos_std_m) {
                const double sp = std::clamp(max_pos_std_m / std::sqrt(cur_p_var), 0.10, 1.0);
                cov_mat.row(id_p + k) *= sp;
                cov_mat.col(id_p + k) *= sp;
                if (cov_mat(id_p + k, id_p + k) < 1.0e-5) {
                    cov_mat(id_p + k, id_p + k) = 1.0e-5;
                }
            }
        }
    }
}

void apply_gauge_pos_shift_on_state(ov_msckf::State* st, const Eigen::Vector3d& gauge_shift, bool zero_vel = false) {
    if (st == nullptr || st->_imu == nullptr || !gauge_shift.allFinite()) return;
    Eigen::Matrix<double, 16, 1> iv = st->_imu->value();
    iv.block<3, 1>(4, 0) += gauge_shift;
    if (zero_vel) iv.block<3, 1>(7, 0).setZero();
    st->_imu->set_value(iv);
    if (st->_options.do_fej) {
        Eigen::Matrix<double, 16, 1> ifej = st->_imu->fej();
        ifej.block<3, 1>(4, 0) += gauge_shift;
        if (zero_vel) ifej.block<3, 1>(7, 0).setZero();
        st->_imu->set_fej(ifej);
    }
    for (auto& kv_c : st->_clones_IMU) {
        if (kv_c.second == nullptr) continue;
        Eigen::Matrix<double, 7, 1> cv = kv_c.second->value();
        cv.block<3, 1>(4, 0) += gauge_shift;
        kv_c.second->set_value(cv);
        if (st->_options.do_fej) {
            Eigen::Matrix<double, 7, 1> cf = kv_c.second->fej();
            cf.block<3, 1>(4, 0) += gauge_shift;
            kv_c.second->set_fej(cf);
        }
    }
    for (auto& kv_f : st->_features_SLAM) {
        if (kv_f.second == nullptr) continue;
        if (!ov_type::LandmarkRepresentation::is_relative_representation(kv_f.second->_feat_representation)) {
            Eigen::VectorXd fv = kv_f.second->value();
            if (fv.rows() >= 3) {
                fv.block<3, 1>(0, 0) += gauge_shift;
                kv_f.second->set_value(fv);
                if (st->_options.do_fej) {
                    Eigen::VectorXd ff = kv_f.second->fej();
                    ff.block<3, 1>(0, 0) += gauge_shift;
                    kv_f.second->set_fej(ff);
                }
            }
        }
    }
}

bool apply_gravity_tilt_trim_on_state(
    ov_msckf::State* st,
    const Eigen::Vector3d& a_corr_mean,
    double deadzone_deg,
    double gain,
    double max_step_deg,
    Eigen::Matrix3d& out_R_tilt
) {
    out_R_tilt.setIdentity();
    if (st == nullptr || st->_imu == nullptr || !a_corr_mean.allFinite()) return false;
    const double anorm = a_corr_mean.norm();
    if (anorm < 7.5 || anorm > 12.2) return false;

    const Eigen::Vector3d z_I_acc = a_corr_mean / anorm;
    const Eigen::Matrix3d R_GtoI_cur = st->_imu->Rot();
    const Eigen::Vector3d u_G = R_GtoI_cur.transpose() * z_I_acc;
    const double theta_rad = std::acos(std::clamp(u_G.z(), -1.0, 1.0));
    const double deadzone_rad = deadzone_deg * (M_PI / 180.0);
    if (theta_rad <= deadzone_rad) return false;

    // Horizontal tilt axis u_G x [0, 0, 1]^T = [u_G.y(), -u_G.x(), 0]^T (strictly zero global yaw component!)
    Eigen::Vector3d axis_G(u_G.y(), -u_G.x(), 0.0);
    const double ax_norm = axis_G.norm();
    if (ax_norm < 1e-7) return false;
    axis_G /= ax_norm;

    const double step_rad = std::min(gain * (theta_rad - deadzone_rad), max_step_deg * (M_PI / 180.0));
    if (step_rad < 1e-6) return false;

    const Eigen::Matrix3d R_tilt = ov_core::exp_so3(step_rad * axis_G);
    const Eigen::Vector3d p_pivot = st->_imu->pos();

    {
        Eigen::Matrix<double, 16, 1> iv = st->_imu->value();
        Eigen::Matrix3d R_old = ov_core::quat_2_Rot(iv.block<4, 1>(0, 0));
        iv.block<4, 1>(0, 0) = ov_core::rot_2_quat(R_old * R_tilt.transpose());
        iv.block<3, 1>(7, 0) = R_tilt * iv.block<3, 1>(7, 0);
        st->_imu->set_value(iv);

        if (st->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> ifej = st->_imu->fej();
            Eigen::Matrix3d Rf_old = ov_core::quat_2_Rot(ifej.block<4, 1>(0, 0));
            ifej.block<4, 1>(0, 0) = ov_core::rot_2_quat(Rf_old * R_tilt.transpose());
            ifej.block<3, 1>(4, 0) = R_tilt * (ifej.block<3, 1>(4, 0) - p_pivot) + p_pivot;
            ifej.block<3, 1>(7, 0) = R_tilt * ifej.block<3, 1>(7, 0);
            st->_imu->set_fej(ifej);
        }
    }

    for (auto& kv_c : st->_clones_IMU) {
        ov_type::PoseJPL* cl = kv_c.second;
        if (cl == nullptr) continue;
        Eigen::Matrix<double, 7, 1> cv = cl->value();
        Eigen::Matrix3d Rc_old = ov_core::quat_2_Rot(cv.block<4, 1>(0, 0));
        cv.block<4, 1>(0, 0) = ov_core::rot_2_quat(Rc_old * R_tilt.transpose());
        cv.block<3, 1>(4, 0) = R_tilt * (cv.block<3, 1>(4, 0) - p_pivot) + p_pivot;
        cl->set_value(cv);
        if (st->_options.do_fej) {
            Eigen::Matrix<double, 7, 1> cf = cl->fej();
            Eigen::Matrix3d Rcf_old = ov_core::quat_2_Rot(cf.block<4, 1>(0, 0));
            cf.block<4, 1>(0, 0) = ov_core::rot_2_quat(Rcf_old * R_tilt.transpose());
            cf.block<3, 1>(4, 0) = R_tilt * (cf.block<3, 1>(4, 0) - p_pivot) + p_pivot;
            cl->set_fej(cf);
        }
    }

    for (auto& kv_f : st->_features_SLAM) {
        ov_type::Landmark* lm = kv_f.second;
        if (lm == nullptr) continue;
        if (lm->_feat_representation == ov_type::LandmarkRepresentation::Representation::GLOBAL_3D) {
            Eigen::VectorXd fv = lm->value();
            if (fv.rows() >= 3) {
                fv.block<3, 1>(0, 0) = R_tilt * (fv.block<3, 1>(0, 0) - p_pivot) + p_pivot;
                lm->set_value(fv);
                if (st->_options.do_fej) {
                    Eigen::VectorXd ff = lm->fej();
                    ff.block<3, 1>(0, 0) = R_tilt * (ff.block<3, 1>(0, 0) - p_pivot) + p_pivot;
                    lm->set_fej(ff);
                }
            }
        }
    }

    out_R_tilt = R_tilt;
    return true;
}

} // namespace


VioManager::VioManager(VioManagerOptions& params_) {
    #ifndef NDEBUG
        std::cout << "========================================" << std::endl;
        std::cout << "OPENVINS ON-MANIFOLD EKF IS STARTING" << std::endl;
        std::cout << "========================================" << std::endl;
    #endif

    this->params = params_;
    if (this->params.rolling_shutter_dt_sec > 0.0) {
        this->params.state_options.do_calib_camera_timeoffset = true;
        this->params.calib_dt_min_sec = std::min(this->params.calib_dt_min_sec, -0.045);
        this->params.calib_dt_max_sec = std::max(this->params.calib_dt_max_sec,  0.035);
    }
    if (this->params.has_calib_imu_biases) {
        this->params.imu_noises.sigma_wb = std::min(this->params.imu_noises.sigma_wb, 5.0000e-6);
        this->params.imu_noises.sigma_ab = std::min(this->params.imu_noises.sigma_ab, 1.2000e-4);
    }
    #ifndef NDEBUG
        params.print_estimator();
        params.print_noise();
        params.print_state();
        params.print_trackers();
    #endif

    state = new State(params.state_options);

    // On UVC rolling-shutter stereo rigs whose offline cam_imu_calib.yaml stores VSYNC start-of-exposure (< -3.0 ms, e.g. -6.2 ms),
    // warm-start state->_calib_dt_CAMtoIMU directly at physical mid-exposure + USB grab delay (+4.8..+8.1 ms).
    // Do NOT add +0.5*RS when offline calib_camimu_dt is already calibrated near mid-exposure (e.g. -0.2 ms in cam_imu_calib.yaml)!
    double init_camimu_dt = params.calib_camimu_dt;
    if (params.has_offline_camimu_dt && params.enable_rot_jump_guard && params.rolling_shutter_dt_sec >= 0.015 && params.calib_camimu_dt < -0.003) {
        init_camimu_dt = std::clamp(
            params.calib_camimu_dt + 0.50 * params.rolling_shutter_dt_sec,
            params.calib_dt_min_sec,
            params.calib_dt_max_sec
        );
    }
    Eigen::VectorXd temp_camimu_dt;
    temp_camimu_dt.resize(1);
    temp_camimu_dt(0) = init_camimu_dt;
    state->_calib_dt_CAMtoIMU->set_value(temp_camimu_dt);
    state->_calib_dt_CAMtoIMU->set_fej(temp_camimu_dt);

    for(int i=0; i<state->_options.num_cameras; i++) {
        state->_cam_intrinsics_model.at(i) = params.camera_fisheye.at(i);
        state->_cam_intrinsics.at(i)->set_value(params.camera_intrinsics.at(i));
        state->_cam_intrinsics.at(i)->set_fej(params.camera_intrinsics.at(i));
        state->_calib_IMUtoCAM.at(i)->set_value(params.camera_extrinsics.at(i));
        state->_calib_IMUtoCAM.at(i)->set_fej(params.camera_extrinsics.at(i));
    }

    if(params.record_timing_information) {
        if (boost::filesystem::exists(params.record_timing_filepath)) {
            boost::filesystem::remove(params.record_timing_filepath);
            printf(YELLOW "[STATS]: found old file found, deleted...\n" RESET);
        }
        of_statistics.open(params.record_timing_filepath, std::ofstream::out | std::ofstream::app);
        of_statistics << "#timestamp (ms),tracking,propagation,msckf update,";
        if(state->_options.max_slam_features > 0) {
            of_statistics << "slam update,slam delayed,";
        }
        of_statistics << "marginalization,total,";
        of_statistics << "q_GtoI.x,q_GtoI.y,q_GtoI.z,q_GtoI.w,p_IinG.x,p_IinG.y,p_IinG.z,dist" << std::endl;
    }

    if(params.use_klt) {
        auto* klt_tracker = new TrackKLT(params.num_pts,state->_options.max_aruco_features,params.fast_threshold,params.grid_x,params.grid_y,params.min_px_dist);
        klt_tracker->set_klt_window_and_levels(params.klt_pyr_levels, params.klt_win_px, params.klt_ransac_thresh_px);
        trackFEATS = klt_tracker;
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    } else {
        trackFEATS = new TrackDescriptor(params.num_pts,state->_options.max_aruco_features,params.fast_threshold,params.grid_x,params.grid_y,params.knn_ratio);
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    }

#ifdef ENABLE_ARUCO
    if(params.use_aruco) {
        trackARUCO = new TrackAruco(state->_options.max_aruco_features, params.downsize_aruco);
        trackARUCO->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    }
#else
    params.use_aruco = false;
#endif

    propagator = new Propagator(params.imu_noises, params.gravity);

    initializer = new InertialInitializer(params.gravity,params.init_window_time,params.init_imu_thresh);
    initializer->set_allow_stationary_init(params.init_allow_stationary);
    if(params.has_calib_imu_biases) {
        initializer->set_bias_priors(params.init_bg_prior, params.init_ba_prior, true);
        last_good_bg = params.init_bg_prior;
        last_good_ba = params.init_ba_prior;
        has_bias_anchor_ = true;
        bias_anchor_bg_ = params.init_bg_prior;
        bias_anchor_ba_ = params.init_ba_prior;
    }

    updaterMSCKF = new UpdaterMSCKF(params.msckf_options,params.featinit_options);
    updaterSLAM = new UpdaterSLAM(params.slam_options,params.aruco_options,params.featinit_options);
    updaterZUPT = new UpdaterZeroVelocity(params.zupt_options, params.gravity);

    total_images = 0;
    total_tracking_time = 0.0;
    total_filter_time = 0.0;
    total_frame_time = 0.0;
}


void VioManager::feed_measurement_imu(double timestamp, Eigen::Vector3d wm, Eigen::Vector3d am) {
    __ZoneScoped;
    __TracyMessageL("imu received");

    // Compensate MEMS firmware stationary zero-rate deadband (wm == [0, 0, 0]) so wm - bg == 0 when motionless
    if (params.has_calib_imu_biases && params.rolling_shutter_dt_sec > 0.0 &&
        wm.cwiseAbs().maxCoeff() < 1e-7) {
        const Eigen::Vector3d bg_ref = (is_initialized_vio && state != nullptr && state->_imu != nullptr &&
                                        state->_imu->bias_g().allFinite())
            ? state->_imu->bias_g()
            : params.init_bg_prior;
        wm = bg_ref;
    }

    propagator->feed_imu(timestamp,wm,am);

    if(!is_initialized_vio) {
        initializer->feed_imu(timestamp, wm, am);
    }
}


void VioManager::seed_klt_with_gyro_prior(double timestamp, const std::vector<size_t>& cam_ids) {
    auto* klt = dynamic_cast<TrackKLT*>(trackFEATS);
    if (klt != nullptr && propagator != nullptr && state != nullptr &&
        last_klt_track_timestamp >= 0.0 &&
        timestamp > last_klt_track_timestamp &&
        (timestamp - last_klt_track_timestamp) < 0.65) {
        const auto& imu_buf = propagator->get_imu_data();
        const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
        const double t0 = last_klt_track_timestamp + t_off;
        const double t1 = timestamp + t_off;
        if (imu_buf.size() >= 2 && imu_buf.front().timestamp <= t0 && imu_buf.back().timestamp >= t1) {
            auto seg = Propagator::select_imu_readings(imu_buf, t0, t1);
            if (seg.size() >= 2) {
                const Eigen::Vector3d bg = is_initialized_vio
                    ? state->_imu->bias_g()
                    : (params.has_calib_imu_biases ? params.init_bg_prior : Eigen::Vector3d::Zero());
                Eigen::Matrix3d R_Iprev_to_Icurr = Eigen::Matrix3d::Identity();
                for (size_t i = 0; i + 1 < seg.size(); ++i) {
                    const double dt = seg[i + 1].timestamp - seg[i].timestamp;
                    if (dt > 0.0 && dt < 0.15) {
                        const Eigen::Vector3d w_mid = 0.5 * (seg[i].wm + seg[i + 1].wm) - bg;
                        R_Iprev_to_Icurr = exp_so3(-w_mid * dt) * R_Iprev_to_Icurr;
                    }
                }
                for (size_t cid : cam_ids) {
                    auto it_c = state->_calib_IMUtoCAM.find(cid);
                    if (it_c != state->_calib_IMUtoCAM.end() && it_c->second != nullptr) {
                        const Eigen::Matrix3d R_ItoC = it_c->second->Rot();
                        const Eigen::Matrix3d R_Cprev_to_Ccurr = R_ItoC * R_Iprev_to_Icurr * R_ItoC.transpose();
                        klt->set_interframe_rotation_prior(cid, R_Cprev_to_Ccurr);
                    }
                }
            }
        }
    }
    last_klt_track_timestamp = timestamp;
}


void VioManager::feed_measurement_monocular(double timestamp, cv::Mat& img0, size_t cam_id) {
    rT1 = GET_TIMING;
    seed_klt_with_gyro_prior(timestamp, {cam_id});
    trackFEATS->feed_monocular(timestamp, img0, cam_id);
    if(trackARUCO != nullptr) {
        trackARUCO->feed_monocular(timestamp, img0, cam_id);
    }
    rT2 = GET_TIMING;

    if(!is_initialized_vio) {
        is_initialized_vio = try_to_initialize();
        if(!is_initialized_vio) return;
    }

    do_feature_propagate_update(timestamp);
}

void VioManager::feed_measurement_stereo(double timestamp, cv::Mat& img0, cv::Mat& img1, size_t cam_id0, size_t cam_id1) {
    __ZoneScoped;
    __TracyMessageL("images received");

    rT1 = GET_TIMING;
    assert(cam_id0!=cam_id1);

    seed_klt_with_gyro_prior(timestamp, {cam_id0, cam_id1});

    if(params.use_stereo) {
        trackFEATS->feed_stereo(timestamp, img0, img1, cam_id0, cam_id1);
    } else {
#ifdef ILLIXR_INTEGRATION
        std::thread t_l = std::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img0), boost::ref(cam_id0));
        std::thread t_r = std::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img1), boost::ref(cam_id1));
#else
        boost::thread t_l = boost::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img0), boost::ref(cam_id0));
        boost::thread t_r = boost::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img1), boost::ref(cam_id1));
#endif
        t_l.join();
        t_r.join();
    }

    if (params.use_stereo && params.enable_stereo_anchor_reloc) {
        cv::Mat cl0, cl1;
        if (trackFEATS != nullptr &&
            trackFEATS->get_last_image(cam_id0, cl0) &&
            trackFEATS->get_last_image(cam_id1, cl1)) {
            latest_stereo_img0_ = cl0;
            latest_stereo_img1_ = cl1;
            latest_stereo_already_clahe_ = true;
        } else {
            latest_stereo_img0_ = img0;
            latest_stereo_img1_ = img1;
            latest_stereo_already_clahe_ = false;
        }
        latest_stereo_cid0_ = cam_id0;
        latest_stereo_cid1_ = cam_id1;
        latest_stereo_ts_   = timestamp;
    }

    if(trackARUCO != nullptr) {
        trackARUCO->feed_stereo(timestamp, img0, img1, cam_id0, cam_id1);
    }
    rT2 = GET_TIMING;

    if(!is_initialized_vio) {
        is_initialized_vio = try_to_initialize();
        if(!is_initialized_vio) return;
    }

    do_feature_propagate_update(timestamp);
}


void VioManager::feed_measurement_simulation(double timestamp, const std::vector<int> &camids, const std::vector<std::vector<std::pair<size_t,Eigen::VectorXf>>> &feats) {
    rT1 = GET_TIMING;

    TrackSIM *trackSIM = dynamic_cast<TrackSIM*>(trackFEATS);
    if(trackSIM == nullptr) {
        trackFEATS = new TrackSIM(state->_options.max_aruco_features);
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
        trackSIM = (TrackSIM*)trackFEATS;
        trackSIM->set_width_height(params.camera_wh);
    }

    if(trackARUCO != nullptr) {
        trackARUCO = nullptr;
    }

    trackSIM->feed_measurement_simulation(timestamp, camids, feats);
    rT2 = GET_TIMING;

    if(!is_initialized_vio) {
        is_initialized_vio = try_to_initialize();
        if(!is_initialized_vio) return;
    }

    do_feature_propagate_update(timestamp);
}


bool VioManager::try_to_initialize() {
    __ZoneScoped;
    double time0;
    Eigen::Matrix<double, 4, 1> q_GtoI0;
    Eigen::Matrix<double, 3, 1> b_w0, v_I0inG, b_a0, p_I0inG;
    bool is_dynamic_init = false;

    bool success = initializer->initialize_with_imu(time0, q_GtoI0, b_w0, v_I0inG, b_a0, p_I0inG, &is_dynamic_init);
    if (!success) {
        return false;
    }

    // Recent-stillness gravity alignment refinement (preserves offline calibrated IMU biases during handheld sway)
    if (params.enable_rot_jump_guard && propagator != nullptr) {
        const auto& imu_buf_init = propagator->get_imu_data();
        if (imu_buf_init.size() >= 15) {
            const double newest_imu_ts = imu_buf_init.back().timestamp;
            std::vector<Propagator::IMUDATA> recent_imu;
            recent_imu.reserve(96);
            for (auto it_rec = imu_buf_init.rbegin(); it_rec != imu_buf_init.rend(); ++it_rec) {
                if (it_rec->timestamp < newest_imu_ts - 0.28) break;
                recent_imu.push_back(*it_rec);
            }
            if (recent_imu.size() >= 10) {
                const double span_rec = recent_imu.front().timestamp - recent_imu.back().timestamp;
                if (span_rec >= 0.12) {
                    Eigen::Vector3d w_avg_rec = Eigen::Vector3d::Zero();
                    Eigen::Vector3d a_avg_rec = Eigen::Vector3d::Zero();
                    for (const auto& d : recent_imu) {
                        w_avg_rec += d.wm;
                        a_avg_rec += d.am;
                    }
                    const double inv_n = 1.0 / static_cast<double>(recent_imu.size());
                    w_avg_rec *= inv_n;
                    a_avg_rec *= inv_n;
                    double w_var_rec = 0.0, a_var_rec = 0.0;
                    for (const auto& d : recent_imu) {
                        w_var_rec += (d.wm - w_avg_rec).squaredNorm();
                        a_var_rec += (d.am - a_avg_rec).squaredNorm();
                    }
                    const double denom_rec = static_cast<double>(std::max<size_t>(1, recent_imu.size() - 1));
                    const double w_std_rec = std::sqrt(w_var_rec / denom_rec);
                    const double a_std_rec = std::sqrt(a_var_rec / denom_rec);
                    const Eigen::Vector3d ba_ref_rec = params.has_calib_imu_biases ? params.init_ba_prior : b_a0;
                    const Eigen::Vector3d f_grav_rec = a_avg_rec - ba_ref_rec;
                    const double grav_err_rec = std::abs(f_grav_rec.norm() - params.gravity.norm());

                    if (f_grav_rec.norm() > 5.0 &&
                        (w_avg_rec - (params.has_calib_imu_biases ? params.init_bg_prior : Eigen::Vector3d::Zero())).norm() < 0.165 &&
                        w_std_rec < 0.115 &&
                        a_std_rec < 0.48 &&
                        grav_err_rec < 0.72) {
                        Eigen::Vector3d z_ax = f_grav_rec / f_grav_rec.norm();
                        Eigen::Vector3d e1(1.0, 0.0, 0.0);
                        Eigen::Vector3d e2(0.0, 1.0, 0.0);
                        Eigen::Vector3d ref = (std::abs(z_ax.dot(e1)) < std::abs(z_ax.dot(e2))) ? e1 : e2;
                        Eigen::Vector3d x_ax = ref - z_ax * (z_ax.dot(ref));
                        x_ax.normalize();
                        Eigen::Vector3d y_ax = skew_x(z_ax) * x_ax;
                        y_ax.normalize();
                        Eigen::Matrix3d Ro_rec;
                        Ro_rec.col(0) = x_ax;
                        Ro_rec.col(1) = y_ax;
                        Ro_rec.col(2) = z_ax;
                        q_GtoI0 = rot_2_quat(Ro_rec);

                        if (params.has_calib_imu_biases) {
                            const bool dead_still = (w_std_rec < 0.022) &&
                                                    (a_std_rec < 0.14) &&
                                                    ((w_avg_rec - params.init_bg_prior).norm() < 0.015);
                            b_w0 = dead_still ? (0.55 * params.init_bg_prior + 0.45 * w_avg_rec) : params.init_bg_prior;
                            b_a0 = params.init_ba_prior;
                        } else {
                            for (int c = 0; c < 3; ++c) {
                                b_w0(c) = std::clamp(w_avg_rec(c), -0.040, 0.040);
                            }
                            Eigen::Vector3d ba_rec = a_avg_rec - Ro_rec * params.gravity;
                            for (int c = 0; c < 3; ++c) {
                                ba_rec(c) = std::clamp(ba_rec(c), -0.50, 0.50);
                            }
                            b_a0 = ba_rec;
                        }

                        v_I0inG.setZero();
                        p_I0inG.setZero();
                        is_dynamic_init = false;

                        const double max_anchor_ts = (last_klt_track_timestamp > 0.0)
                            ? std::min(newest_imu_ts - 0.030, last_klt_track_timestamp - 0.030)
                            : (newest_imu_ts - 0.035);
                        for (const auto& d : recent_imu) {
                            if (d.timestamp <= max_anchor_ts) {
                                if (d.timestamp > time0) time0 = d.timestamp;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    Eigen::Matrix<double,16,1> imu_val;
    imu_val.block(0,0,4,1) = q_GtoI0;
    imu_val.block(4,0,3,1) = p_I0inG;
    imu_val.block(7,0,3,1) = v_I0inG;
    imu_val.block(10,0,3,1) = b_w0;
    imu_val.block(13,0,3,1) = b_a0;
    state->_imu->set_value(imu_val);
    state->_imu->set_fej(imu_val);

    const int imu_id = state->_imu->id();
    const Eigen::Matrix3d R_GtoI0 = quat_2_Rot(q_GtoI0);
    const double sig_tilt = is_dynamic_init ? 0.08 : 0.022;
    const double sig_yaw  = 0.002;
    const double sig_pos  = 0.002;
    const double sig_vel  = is_dynamic_init ? 0.35 : 0.015;
    const double sig_bg   = params.has_calib_imu_biases ? 0.0007 : (is_dynamic_init ? 0.06 : 0.018);
    const double sig_ba   = params.has_calib_imu_biases ? 0.0160 : (is_dynamic_init ? 0.14 : 0.080);
    Eigen::Matrix3d P_th_G = Eigen::Matrix3d::Zero();
    P_th_G(0, 0) = sig_tilt * sig_tilt;
    P_th_G(1, 1) = sig_tilt * sig_tilt;
    P_th_G(2, 2) = sig_yaw * sig_yaw;
    state->_Cov.block<15, 15>(imu_id, imu_id).setZero();
    state->_Cov.block<3, 3>(imu_id + 0, imu_id + 0)  = R_GtoI0 * P_th_G * R_GtoI0.transpose();
    state->_Cov.block<3, 3>(imu_id + 3, imu_id + 3)  = (sig_pos * sig_pos) * Eigen::Matrix3d::Identity();
    state->_Cov.block<3, 3>(imu_id + 6, imu_id + 6)  = (sig_vel * sig_vel) * Eigen::Matrix3d::Identity();
    state->_Cov.block<3, 3>(imu_id + 9, imu_id + 9)  = (sig_bg * sig_bg) * Eigen::Matrix3d::Identity();
    state->_Cov.block<3, 3>(imu_id + 12, imu_id + 12) = (sig_ba * sig_ba) * Eigen::Matrix3d::Identity();
    if (state->_options.do_calib_camera_timeoffset && state->_calib_dt_CAMtoIMU != nullptr) {
        const int dt_id = state->_calib_dt_CAMtoIMU->id();
        if (dt_id >= 0 && dt_id < state->_Cov.rows()) {
            const double sig_dt = 0.0075; // 7.5 ms physical USB phase prior (replaces 31.6 ms uninitialized default)
            state->_Cov.row(dt_id).setZero();
            state->_Cov.col(dt_id).setZero();
            state->_Cov(dt_id, dt_id) = sig_dt * sig_dt;
        }
    }

    state->_timestamp = time0;
    startup_time = time0;
    zupt_active = false;
    did_recover_this_frame = false;
    consecutive_lockout_frames = 0;
    consecutive_blind_frames = 0;
    consecutive_sparse_visual_frames = 0;
    consecutive_no_slam_frames = 0;
    post_blind_reacq_frames = 0;
    last_good_update_time = time0;
    last_good_pos = state->_imu->pos();
    last_good_bg = state->_imu->bias_g();
    last_good_ba = state->_imu->bias_a();
    has_bias_anchor_ = params.has_calib_imu_biases;
    bias_anchor_bg_ = params.has_calib_imu_biases ? params.init_bg_prior : state->_imu->bias_g();
    bias_anchor_ba_ = params.has_calib_imu_biases ? params.init_ba_prior : state->_imu->bias_a();
    stereo_anchor_bank_.reset();
    pending_anchor_dp_.setZero();
    pending_anchor_dyaw_ = 0.0;
    (void)get_rot_guard(state, startup_time);

    trackFEATS->get_feature_database()->cleanup_measurements(state->_timestamp);
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup_measurements(state->_timestamp);
    }

    #ifndef NDEBUG
        printf(GREEN "[INIT]: orientation = %.4f, %.4f, %.4f, %.4f\n" RESET,state->_imu->quat()(0),state->_imu->quat()(1),state->_imu->quat()(2),state->_imu->quat()(3));
        printf(GREEN "[INIT]: bias gyro = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_g()(0),state->_imu->bias_g()(1),state->_imu->bias_g()(2));
        printf(GREEN "[INIT]: velocity = %.4f, %.4f, %.4f\n" RESET,state->_imu->vel()(0),state->_imu->vel()(1),state->_imu->vel()(2));
        printf(GREEN "[INIT]: bias accel = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_a()(0),state->_imu->bias_a()(1),state->_imu->bias_a()(2));
        printf(GREEN "[INIT]: position = %.4f, %.4f, %.4f\n" RESET,state->_imu->pos()(0),state->_imu->pos()(1),state->_imu->pos()(2));
    #endif
    return true;
}


void VioManager::apply_se2_z_gauge_step(const Eigen::Vector3d& step_dp, double step_dyaw) {
    if (state == nullptr || state->_imu == nullptr) return;
    if (step_dp.norm() < 1e-8 && std::abs(step_dyaw) < 1e-8) return;

    const double cy = std::cos(step_dyaw);
    const double sy = std::sin(step_dyaw);
    Eigen::Matrix3d R_yaw;
    R_yaw << cy, -sy, 0.0,
             sy,  cy, 0.0,
             0.0, 0.0, 1.0;

    const Eigen::Vector3d p_pivot = state->_imu->pos();

    {
        Eigen::Matrix<double, 16, 1> iv = state->_imu->value();
        Eigen::Matrix3d R_old = quat_2_Rot(iv.block<4, 1>(0, 0));
        iv.block<4, 1>(0, 0) = rot_2_quat(R_old * R_yaw.transpose());
        iv.block<3, 1>(4, 0) = p_pivot + step_dp;
        iv.block<3, 1>(7, 0) = R_yaw * iv.block<3, 1>(7, 0);
        state->_imu->set_value(iv);

        if (state->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> ifej = state->_imu->fej();
            Eigen::Matrix3d Rf_old = quat_2_Rot(ifej.block<4, 1>(0, 0));
            ifej.block<4, 1>(0, 0) = rot_2_quat(Rf_old * R_yaw.transpose());
            ifej.block<3, 1>(4, 0) = R_yaw * (ifej.block<3, 1>(4, 0) - p_pivot) + p_pivot + step_dp;
            ifej.block<3, 1>(7, 0) = R_yaw * ifej.block<3, 1>(7, 0);
            state->_imu->set_fej(ifej);
        }
    }

    for (auto& kv_c : state->_clones_IMU) {
        PoseJPL* cl = kv_c.second;
        if (cl == nullptr) continue;
        Eigen::Matrix<double, 7, 1> cv = cl->value();
        Eigen::Matrix3d Rc_old = quat_2_Rot(cv.block<4, 1>(0, 0));
        cv.block<4, 1>(0, 0) = rot_2_quat(Rc_old * R_yaw.transpose());
        cv.block<3, 1>(4, 0) = R_yaw * (cv.block<3, 1>(4, 0) - p_pivot) + p_pivot + step_dp;
        cl->set_value(cv);

        if (state->_options.do_fej) {
            Eigen::Matrix<double, 7, 1> cf = cl->fej();
            Eigen::Matrix3d Rcf_old = quat_2_Rot(cf.block<4, 1>(0, 0));
            cf.block<4, 1>(0, 0) = rot_2_quat(Rcf_old * R_yaw.transpose());
            cf.block<3, 1>(4, 0) = R_yaw * (cf.block<3, 1>(4, 0) - p_pivot) + p_pivot + step_dp;
            cl->set_fej(cf);
        }
    }

    for (auto& kv_f : state->_features_SLAM) {
        Landmark* lm = kv_f.second;
        if (lm == nullptr) continue;
        if (!LandmarkRepresentation::is_relative_representation(lm->_feat_representation)) {
            if (lm->_feat_representation == LandmarkRepresentation::Representation::GLOBAL_3D) {
                Eigen::VectorXd fv = lm->value();
                if (fv.rows() >= 3) {
                    fv.block<3, 1>(0, 0) = R_yaw * (fv.block<3, 1>(0, 0) - p_pivot) + p_pivot + step_dp;
                    lm->set_value(fv);
                    if (state->_options.do_fej) {
                        Eigen::VectorXd ff = lm->fej();
                        ff.block<3, 1>(0, 0) = R_yaw * (ff.block<3, 1>(0, 0) - p_pivot) + p_pivot + step_dp;
                        lm->set_fej(ff);
                    }
                }
            }
        }
    }

    if (std::abs(step_dyaw) > 1e-7) {
        {
            auto rot_cov_3 = [&](int idx) {
                if (idx >= 0 && idx + 3 <= state->_Cov.rows()) {
                    state->_Cov.middleRows(idx, 3) = R_yaw * state->_Cov.middleRows(idx, 3);
                    state->_Cov.middleCols(idx, 3) = state->_Cov.middleCols(idx, 3) * R_yaw.transpose();
                }
            };
            const int imu_id_rc = state->_imu->id();
            rot_cov_3(imu_id_rc + 3);
            rot_cov_3(imu_id_rc + 6);
            for (const auto& kv_c : state->_clones_IMU) {
                if (kv_c.second != nullptr) rot_cov_3(kv_c.second->id() + 3);
            }
            for (const auto& kv_f : state->_features_SLAM) {
                Landmark* lm = kv_f.second;
                if (lm != nullptr && lm->_feat_representation == LandmarkRepresentation::Representation::GLOBAL_3D) {
                    rot_cov_3(lm->id());
                }
            }
        }
    }
}


void VioManager::do_feature_propagate_update(double timestamp) {
    __ZoneScoped;

    if(state->_timestamp >= timestamp) {
        printf(YELLOW "do_feature_propagate_update(): Received an update timestamp older or equal to current state, skipping %.3f <= %.3f!!!!\n" RESET, timestamp, state->_timestamp);
        return;
    }

    const double prev_state_timestamp = state->_timestamp;
    const Eigen::Vector3d prev_frame_pos = state->_imu->pos();
    const Eigen::Vector3d prev_frame_vel = state->_imu->vel();
    const Eigen::Matrix3d prev_frame_rot = state->_imu->Rot();

    propagator->propagate_and_clone(state, timestamp);
    rT3 = GET_TIMING;

    const Eigen::Matrix3d R_Iprev_to_Icurr = state->_imu->Rot() * prev_frame_rot.transpose();

    // Dual-gated Zero-Velocity Update with tight bias protection (prevents tilted ZUPT from corrupting ba!)
    const Eigen::Vector3d pre_zupt_bg = state->_imu->bias_g();
    const Eigen::Vector3d pre_zupt_ba = state->_imu->bias_a();
    zupt_active = false;
    did_recover_this_frame = false;
    if(params.use_zupt && updaterZUPT != nullptr) {
        zupt_active = updaterZUPT->try_update(
            state,
            timestamp,
            prev_state_timestamp,
            propagator->get_imu_data(),
            trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr
        );
        if(zupt_active) {
            if (params.enable_rot_jump_guard && params.rolling_shutter_dt_sec > 0.0 &&
                dynamic_cast<TrackSIM*>(trackFEATS) == nullptr && state->_imu->pos().allFinite()) {
                const Eigen::Vector3d dp_zupt = state->_imu->pos() - prev_frame_pos;
                const double max_zupt_pos_step = 0.0004; // 0.4 mm max stationary step
                if (dp_zupt.norm() > max_zupt_pos_step) {
                    const Eigen::Vector3d p_zclamp = prev_frame_pos + dp_zupt * (max_zupt_pos_step / dp_zupt.norm());
                    apply_gauge_pos_shift_on_state(state, p_zclamp - state->_imu->pos(), true);
                } else {
                    apply_gauge_pos_shift_on_state(state, Eigen::Vector3d::Zero(), true);
                }
                if (has_bias_anchor_ && state->_imu->bias_g().allFinite() && state->_imu->bias_a().allFinite()) {
                    Eigen::Vector3d zbg = state->_imu->bias_g();
                    const Eigen::Vector3d zba = pre_zupt_ba; // Freeze ba during tilted single-pose ZUPT!
                    for (int c = 0; c < 3; ++c) {
                        const double dbg = std::clamp(zbg(c) - pre_zupt_bg(c), -0.00004, 0.00004);
                        zbg(c) = std::clamp(pre_zupt_bg(c) + dbg, bias_anchor_bg_(c) - 0.00085, bias_anchor_bg_(c) + 0.00085);
                    }
                    Eigen::Matrix<double, 16, 1> iv_b = state->_imu->value();
                    iv_b.block<3, 1>(10, 0) = zbg;
                    iv_b.block<3, 1>(13, 0) = zba;
                    state->_imu->set_value(iv_b);
                    if (state->_options.do_fej) {
                        Eigen::Matrix<double, 16, 1> if_b = state->_imu->fej();
                        if_b.block<3, 1>(10, 0) = zbg;
                        if_b.block<3, 1>(13, 0) = zba;
                        state->_imu->set_fej(if_b);
                    }
                }
            }
            last_good_update_time = timestamp;
            last_good_pos = state->_imu->pos();
            if(state->_imu->bias_g().allFinite() && state->_imu->bias_g().norm() < 0.20) {
                last_good_bg = state->_imu->bias_g();
            }
            if(state->_imu->bias_a().allFinite() && state->_imu->bias_a().norm() < 0.60) {
                last_good_ba = state->_imu->bias_a();
            }
            consecutive_lockout_frames = 0;
            consecutive_blind_frames = 0;
            consecutive_sparse_visual_frames = 0;
            post_blind_reacq_frames = 0;
        }
    }

    // Cold-start rotation-compensated zero-parallax warmup hold (protects clones 1..N including hand micro-tremor!)
    RotJumpGuardCtx& rot_guard = get_rot_guard(state, startup_time);
    rot_guard.coldstart_frames++;
    if (static_cast<int>(state->_features_SLAM.size()) >= 8) {
        rot_guard.ever_had_slam = true;
    }
    const int warmup_window_frames = std::max(11, state->_options.max_clone_size + 3);
    bool coldstart_stationary_active = false;
    Eigen::Vector3d coldstart_bg_hold = state->_imu->bias_g();
    if (params.enable_rot_jump_guard && !rot_guard.ever_had_slam &&
        rot_guard.coldstart_frames <= warmup_window_frames &&
        propagator != nullptr && dynamic_cast<TrackSIM*>(trackFEATS) == nullptr) {
        const auto& imu_buf_cs = propagator->get_imu_data();
        const double t_off_cs = state->_calib_dt_CAMtoIMU->value()(0);
        const double t_cs1 = timestamp + t_off_cs + 0.005;
        const double t_cs0 = std::min(prev_state_timestamp + t_off_cs - 0.005, t_cs1 - 0.14);
        Eigen::Vector3d w_sum_cs = Eigen::Vector3d::Zero();
        Eigen::Vector3d a_sum_cs = Eigen::Vector3d::Zero();
        std::vector<Eigen::Vector3d> a_vec_cs;
        a_vec_cs.reserve(48);
        int n_cs = 0;
        for (auto it_cs = imu_buf_cs.rbegin(); it_cs != imu_buf_cs.rend(); ++it_cs) {
            if (it_cs->timestamp > t_cs1) continue;
            if (it_cs->timestamp < t_cs0) break;
            w_sum_cs += it_cs->wm;
            a_sum_cs += it_cs->am;
            a_vec_cs.push_back(it_cs->am);
            n_cs++;
        }
        if (n_cs >= 4) {
            const double inv_ncs = 1.0 / static_cast<double>(n_cs);
            const Eigen::Vector3d w_raw_cs = w_sum_cs * inv_ncs;
            const Eigen::Vector3d a_raw_cs = a_sum_cs * inv_ncs;
            double a_var_cs = 0.0;
            for (const auto& av : a_vec_cs) a_var_cs += (av - a_raw_cs).squaredNorm();
            const double a_std_cs = (a_vec_cs.size() > 1)
                ? std::sqrt(a_var_cs / static_cast<double>(a_vec_cs.size() - 1))
                : 0.0;
            const double w_eff_cs = (w_raw_cs - state->_imu->bias_g()).norm();
            const double g_err_cs = std::abs((a_raw_cs - state->_imu->bias_a()).norm() - params.gravity.norm());

            int n_par_cs = 0;
            double p75_par_cs = 99.0;
            const double med_par_cs = compute_rot_comp_parallax_px(
                state,
                trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr,
                R_Iprev_to_Icurr,
                prev_state_timestamp, timestamp, n_par_cs, p75_par_cs
            );
            int n_flow_tracks = 0;
            const double med_flow_px = compute_pair_median_flow_px(
                trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr,
                prev_state_timestamp, timestamp, n_flow_tracks
            );
            const bool has_par_cs = (n_par_cs >= 8);
            const bool flow_still_cs = has_par_cs
                ? (med_par_cs <= 0.78 && p75_par_cs <= 1.25)
                : ((n_flow_tracks >= 8) ? (med_flow_px <= 0.88) : (rot_guard.coldstart_frames <= 2));

            if (w_eff_cs < 0.220 && g_err_cs < 0.68 && a_std_cs < 0.36 && flow_still_cs) {
                coldstart_stationary_active = true;
                const Eigen::Vector3d dp_hold = rot_guard.coldstart_anchor_pos - state->_imu->pos();
                coldstart_bg_hold = state->_imu->bias_g();
                apply_gauge_pos_shift_on_state(state, dp_hold, true);
            }
        }
    }

    if((int)state->_clones_IMU.size() < std::min(state->_options.max_clone_size,5)) {
        printf("waiting for enough clone states (%d of %d)....\n",(int)state->_clones_IMU.size(),std::min(state->_options.max_clone_size,5));
        rot_guard.coldstart_anchor_pos = state->_imu->pos();
        return;
    }

    //===================================================================================
    // MSCKF features and KLT tracks that are SLAM features
    //===================================================================================

    std::vector<Feature*> feats_lost, feats_marg, feats_slam;
    feats_lost = trackFEATS->get_feature_database()->features_not_containing_newer(state->_timestamp);

    if((int)state->_clones_IMU.size() > state->_options.max_clone_size) {
        feats_marg = trackFEATS->get_feature_database()->features_containing(state->margtimestep());
        if(trackARUCO != nullptr && timestamp-startup_time >= params.dt_slam_delay) {
            feats_slam = trackARUCO->get_feature_database()->features_containing(state->margtimestep());
        }
    }

    auto it1 = feats_lost.begin();
    while(it1 != feats_lost.end()) {
        if(std::find(feats_marg.begin(),feats_marg.end(),(*it1)) != feats_marg.end()) {
            it1 = feats_lost.erase(it1);
        } else {
            it1++;
        }
    }

    std::vector<Feature*> feats_maxtracks;
    auto it2 = feats_marg.begin();
    while(it2 != feats_marg.end()) {
        bool reached_max = false;
        for (const auto &cams: (*it2)->timestamps)
            if ((int)cams.second.size() > state->_options.max_clone_size)
                reached_max = true;
        if(reached_max) {
            feats_maxtracks.push_back(*it2);
            it2 = feats_marg.erase(it2);
        } else {
            it2++;
        }
    }

    // Estimate bias-corrected RMS angular velocity, linear accel residual, intra-frame accel std,
    // and recent 0.45s dynamic accel span (separating pure-1g wrist rotation from accelerated translation!)
    double frame_omega_rps = 0.0;
    double window_omega_rps = 0.0;
    double frame_alin_mps2 = 0.0;
    double frame_astd_mps2 = 0.0;
    double window_adyn_span_mps2 = 0.0;
    Eigen::Vector3d a_mean_frame_saved = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_raw_mean_frame = Eigen::Vector3d::Zero();
    bool has_a_mean_frame = false;
    bool has_w_raw_frame = false;
    {
        const auto &imu_buf = propagator->get_imu_data();
        const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
        const double t0_frame = prev_state_timestamp + t_off - 0.005;
        const double t0_adyn  = timestamp + t_off - 0.45;
        const double t0_win   = timestamp + t_off - 0.65;
        const double t1_imu   = timestamp + t_off + 0.005;
        const Eigen::Vector3d bg_cur = state->_imu->bias_g();
        const Eigen::Vector3d ba_cur = state->_imu->bias_a();
        double w_sq_frame = 0.0, w_sq_win = 0.0;
        Eigen::Vector3d a_sum_frame = Eigen::Vector3d::Zero();
        Eigen::Vector3d w_sum_frame = Eigen::Vector3d::Zero();
        std::vector<Eigen::Vector3d> a_frame_samples;
        a_frame_samples.reserve(24);
        double anorm_min_adyn = 1e9, anorm_max_adyn = -1e9;
        int cnt_frame = 0, cnt_win = 0, cnt_adyn = 0;
        for (auto it = imu_buf.rbegin(); it != imu_buf.rend(); ++it) {
            if (it->timestamp > t1_imu) continue;
            if (it->timestamp < t0_win) break;
            const double w2 = (it->wm - bg_cur).squaredNorm();
            const Eigen::Vector3d ac = it->am - ba_cur;
            w_sq_win += w2;
            cnt_win++;
            if (it->timestamp >= t0_adyn) {
                const double an = ac.norm();
                anorm_min_adyn = std::min(anorm_min_adyn, an);
                anorm_max_adyn = std::max(anorm_max_adyn, an);
                cnt_adyn++;
            }
            if (it->timestamp >= t0_frame) {
                w_sq_frame += w2;
                w_sum_frame += it->wm;
                a_sum_frame += ac;
                a_frame_samples.push_back(ac);
                cnt_frame++;
            }
        }
        if (cnt_frame > 0) {
            frame_omega_rps = std::sqrt(w_sq_frame / static_cast<double>(cnt_frame));
            w_raw_mean_frame = w_sum_frame / static_cast<double>(cnt_frame);
            has_w_raw_frame = true;
            const Eigen::Vector3d a_mean_frame = a_sum_frame / static_cast<double>(cnt_frame);
            a_mean_frame_saved = a_mean_frame;
            has_a_mean_frame = true;
            frame_alin_mps2 = std::abs(a_mean_frame.norm() - params.gravity.norm());
            if (a_frame_samples.size() > 1) {
                double avar = 0.0;
                for (const auto& as : a_frame_samples) avar += (as - a_mean_frame).squaredNorm();
                frame_astd_mps2 = std::sqrt(avar / static_cast<double>(a_frame_samples.size() - 1));
            }
        }
        if (cnt_win > 0) window_omega_rps = std::sqrt(w_sq_win / static_cast<double>(cnt_win));
        if (cnt_adyn >= 4 && anorm_max_adyn >= anorm_min_adyn) {
            window_adyn_span_mps2 = anorm_max_adyn - anorm_min_adyn;
        }
    }
    const double eff_omega_rps = std::max(frame_omega_rps, 0.78 * window_omega_rps);

    const bool is_uvc_rig = params.enable_rot_jump_guard &&
                            (params.rolling_shutter_dt_sec > 0.0) &&
                            (dynamic_cast<TrackSIM*>(trackFEATS) == nullptr);

    // IMMEDIATELY purge dead KLT-lost zombie SLAM landmarks BEFORE counting slots or running guards!
    // Fixes the 9-clone (0.60s) zombie SLAM blind spot (e.g. F261-F270 in 104927) where lost SLAM tracks with
    // only 1 old cam0 observation sat in state->_features_SLAM blocking new SLAM landmarks and rotation damping.
    for (std::pair<const size_t, Landmark*> &landmark : state->_features_SLAM) {
        Landmark* lm = landmark.second;
        if (lm == nullptr) continue;
        if ((int)lm->_featid <= state->_options.max_aruco_features) continue;
        Feature* feat2 = trackFEATS->get_feature_database()->get_feature(lm->_featid);
        if (feat2 == nullptr) {
            lm->should_marg = true;
            continue;
        }
        if (params.enable_rot_jump_guard) {
            bool has_curr_obs = false;
            int valid_clone_meas = 0;
            for (const auto& kv_ts : feat2->timestamps) {
                for (double ts_obs : kv_ts.second) {
                    if (std::abs(ts_obs - timestamp) < 1e-5) has_curr_obs = true;
                    if (state->_clones_IMU.find(ts_obs) != state->_clones_IMU.end()) valid_clone_meas++;
                }
            }
            const int req_meas = (lm->_feat_representation == LandmarkRepresentation::Representation::ANCHORED_INVERSE_DEPTH_SINGLE) ? 3 : 2;
            if (!has_curr_obs && valid_clone_meas < req_meas) {
                feat2->to_delete = true;
                lm->should_marg = true;
            }
        }
    }
    StateHelper::marginalize_slam(state);

    int curr_aruco_tags = 0;
    for (const auto& kv_s : state->_features_SLAM) {
        if ((int)kv_s.second->_featid <= state->_options.max_aruco_features) curr_aruco_tags++;
    }

    const bool rs_whip_window = is_uvc_rig && (frame_omega_rps > 1.35 || eff_omega_rps > 1.65);
    const bool allow_new_slam = !rs_whip_window &&
                                ((params.max_slam_init_gyro_rad_s <= 0.0) ||
                                 (frame_omega_rps <= params.max_slam_init_gyro_rad_s));
    std::vector<Feature*> early_stereo_slam_cands;
    if(allow_new_slam && state->_options.max_slam_features > 0 && timestamp-startup_time >= params.dt_slam_delay && (int)state->_features_SLAM.size() < state->_options.max_slam_features+curr_aruco_tags) {
        int amount_to_add = (state->_options.max_slam_features+curr_aruco_tags)-(int)state->_features_SLAM.size();
        int valid_amount = (amount_to_add > (int)feats_maxtracks.size())? (int)feats_maxtracks.size() : amount_to_add;
        if(valid_amount > 0) {
            feats_slam.insert(feats_slam.end(), feats_maxtracks.end()-valid_amount, feats_maxtracks.end());
            feats_maxtracks.erase(feats_maxtracks.end()-valid_amount, feats_maxtracks.end());
            amount_to_add -= valid_amount;
        }

        // Fixed-Baseline Early Stereo SLAM Promotion:
        // During backward ("往后退", -Z_C) radial contraction or post-turn recovery, tracks rarely survive 10 full frames
        // or hit image borders, causing 15-second SLAM=0 starvation. Because stereo pairs have a known rigid 60mm baseline
        // on every frame, promote mature active stereo tracks (>=4 stereo clones, positive disparity) when SLAM < 22!
        const int cur_total_slam = (int)state->_features_SLAM.size() + valid_amount;
        const double max_early_slam_omega = (cur_total_slam <= 4) ? 1.20 : 0.95;
        if (is_uvc_rig && params.use_stereo && amount_to_add > 0 && cur_total_slam < 22 && frame_omega_rps <= max_early_slam_omega && trackFEATS != nullptr) {
            std::vector<Feature*> curr_active = trackFEATS->get_feature_database()->features_containing(timestamp, false);
            struct CandScore {
                Feature* feat;
                int score;
            };
            std::vector<CandScore> cands;
            for (Feature* f : curr_active) {
                if (f == nullptr || f->to_delete) continue;
                if ((int)f->featid <= state->_options.max_aruco_features) continue;
                if (state->_features_SLAM.find(f->featid) != state->_features_SLAM.end()) continue;
                if (std::find(feats_slam.begin(), feats_slam.end(), f) != feats_slam.end()) continue;
                if (std::find(feats_lost.begin(), feats_lost.end(), f) != feats_lost.end()) continue;
                if (std::find(feats_marg.begin(), feats_marg.end(), f) != feats_marg.end()) continue;
                if (std::find(feats_maxtracks.begin(), feats_maxtracks.end(), f) != feats_maxtracks.end()) continue;

                auto it0 = f->timestamps.find(0);
                auto it1 = f->timestamps.find(1);
                auto itn0 = f->uvs_norm.find(0);
                auto itn1 = f->uvs_norm.find(1);
                if (it0 == f->timestamps.end() || it1 == f->timestamps.end() ||
                    itn0 == f->uvs_norm.end() || itn1 == f->uvs_norm.end()) continue;
                if (it0->second.empty() || it1->second.empty()) continue;

                int c0_clones = 0, c1_clones = 0;
                for (double ts0 : it0->second) {
                    if (state->_clones_IMU.find(ts0) != state->_clones_IMU.end()) c0_clones++;
                }
                for (double ts1 : it1->second) {
                    if (state->_clones_IMU.find(ts1) != state->_clones_IMU.end()) c1_clones++;
                }
                const int min_c0_req = (cur_total_slam <= 2) ? 3 : 4;
                if (c0_clones < min_c0_req || c1_clones < 3) continue;

                // Verify clean positive stereo disparity on latest observation (~0.20m .. 5.0m)
                const double disp_norm = static_cast<double>(itn0->second.back()(0) - itn1->second.back()(0));
                if (disp_norm < 0.011 || disp_norm > 0.35) continue;

                cands.push_back(CandScore{f, c0_clones * 2 + c1_clones});
            }
            std::sort(cands.begin(), cands.end(), [](const CandScore& a, const CandScore& b) {
                return a.score > b.score;
            });
            const int max_early = std::min({amount_to_add, 22 - cur_total_slam, 8, static_cast<int>(cands.size())});
            for (int k = 0; k < max_early; ++k) {
                feats_slam.push_back(cands[k].feat);
                early_stereo_slam_cands.push_back(cands[k].feat);
            }
        }
    }

    for (std::pair<const size_t, Landmark*> &landmark : state->_features_SLAM) {
        if(trackARUCO != nullptr) {
            Feature* feat1 = trackARUCO->get_feature_database()->get_feature(landmark.second->_featid);
            if(feat1 != nullptr) feats_slam.push_back(feat1);
        }
        Feature* feat2 = trackFEATS->get_feature_database()->get_feature(landmark.second->_featid);
        if(feat2 != nullptr) feats_slam.push_back(feat2);
        if(feat2 == nullptr) landmark.second->should_marg = true;
    }

    StateHelper::marginalize_slam(state);

    auto erase_active_slam = [&](std::vector<Feature*>& vec) {
        auto it = vec.begin();
        while (it != vec.end()) {
            if (*it != nullptr && state->_features_SLAM.find((*it)->featid) != state->_features_SLAM.end()) {
                it = vec.erase(it);
            } else {
                ++it;
            }
        }
    };
    erase_active_slam(feats_lost);
    erase_active_slam(feats_marg);
    erase_active_slam(feats_maxtracks);

    std::vector<Feature*> feats_slam_DELAYED, feats_slam_UPDATE;
    for(size_t i=0; i<feats_slam.size(); i++) {
        if(state->_features_SLAM.find(feats_slam.at(i)->featid) != state->_features_SLAM.end()) {
            feats_slam_UPDATE.push_back(feats_slam.at(i));
        } else {
            feats_slam_DELAYED.push_back(feats_slam.at(i));
        }
    }

    std::vector<Feature*> featsup_MSCKF = feats_lost;
    featsup_MSCKF.insert(featsup_MSCKF.end(), feats_marg.begin(), feats_marg.end());
    featsup_MSCKF.insert(featsup_MSCKF.end(), feats_maxtracks.begin(), feats_maxtracks.end());

    const int num_active_slam_pre = static_cast<int>(state->_features_SLAM.size());
    const double dt_frame_sec = std::max(1e-3, timestamp - prev_state_timestamp);

    if (params.use_stereo && params.enable_stereo_anchor_reloc) {
        stereo_anchor_bank_.notify_tracking_health(num_active_slam_pre, timestamp - startup_time, params.dt_slam_delay);
    }

    // Short-track rolling-shutter MSCKF gating on instantaneous active rotation (no 0.65s post-turn lag!)
    if (params.enable_rot_jump_guard && frame_omega_rps > 0.72) {
        const int base_rot_clones = (frame_omega_rps > 1.85) ? 7 : ((frame_omega_rps > 1.15) ? 6 : 5);
        auto it_rm = featsup_MSCKF.begin();
        while (it_rm != featsup_MSCKF.end()) {
            std::vector<double> uniq_clones;
            bool has_stereo_obs = false;
            if (*it_rm != nullptr) {
                has_stereo_obs = ((*it_rm)->timestamps.find(0) != (*it_rm)->timestamps.end() &&
                                  (*it_rm)->timestamps.find(1) != (*it_rm)->timestamps.end() &&
                                  (*it_rm)->timestamps[0].size() >= 2 &&
                                  (*it_rm)->timestamps[1].size() >= 2);
                for (const auto& kv : (*it_rm)->timestamps) {
                    for (double ts : kv.second) {
                        if (state->_clones_IMU.find(ts) != state->_clones_IMU.end()) {
                            if (std::find(uniq_clones.begin(), uniq_clones.end(), ts) == uniq_clones.end()) {
                                uniq_clones.push_back(ts);
                            }
                        }
                    }
                }
            }
            const int req_clones = has_stereo_obs ? std::max(4, base_rot_clones - 1) : base_rot_clones;
            if (static_cast<int>(uniq_clones.size()) < req_clones) {
                if (*it_rm != nullptr) (*it_rm)->to_delete = true;
                it_rm = featsup_MSCKF.erase(it_rm);
            } else {
                ++it_rm;
            }
        }
    }

    if((int)featsup_MSCKF.size() > state->_options.max_msckf_in_update)
        featsup_MSCKF.erase(featsup_MSCKF.begin(), featsup_MSCKF.end()-state->_options.max_msckf_in_update);

    int qualifying_msckf = 0;
    for (Feature* f : featsup_MSCKF) {
        if (f == nullptr) continue;
        size_t ct_m = 0;
        for (const auto& kv : f->timestamps) {
            if (kv.second.size() > ct_m) ct_m = kv.second.size();
        }
        if (ct_m >= 3) qualifying_msckf++;
    }

    const int active_db_tracks = (trackFEATS != nullptr)
        ? (int)trackFEATS->get_feature_database()->features_containing(timestamp).size()
        : 0;

    int n_parallax_tracks = 0;
    double p75_parallax_px = 99.0;
    const double med_parallax_px = is_uvc_rig
        ? compute_rot_comp_parallax_px(
              state,
              trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr,
              R_Iprev_to_Icurr,
              prev_state_timestamp, timestamp,
              n_parallax_tracks, p75_parallax_px)
        : 99.0;

    const Stereo3dMotionEstimate stereo_3d_est = (is_uvc_rig && params.use_stereo && !zupt_active)
        ? compute_stereo_3d_motion_and_parallax(
              state,
              trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr,
              prev_frame_rot,
              state->_imu->Rot(),
              prev_state_timestamp,
              timestamp,
              frame_omega_rps)
        : Stereo3dMotionEstimate{};

    const double eff_parallax_px = std::max(med_parallax_px, stereo_3d_est.equiv_parallax_px);
    const double eff_p75_parallax_px = std::max(p75_parallax_px, 1.30 * stereo_3d_est.equiv_parallax_px);

    // 1) Rotation-Compensated Zero-Parallax Visual Steady-Hold (now 3D-stereo axial-motion aware!):
    //    Locks onto handheld stillness immediately while never freezing forward (+Z_C) or backward (-Z_C) walking!
    const bool visual_steady_hold =
        is_uvc_rig &&
        !zupt_active &&
        !stereo_3d_est.valid_step &&
        (n_parallax_tracks >= 10) &&
        (eff_parallax_px <= 0.78) &&
        (eff_p75_parallax_px <= 1.25) &&
        (frame_omega_rps <= 0.25) &&
        (frame_alin_mps2 <= 0.46) &&
        (frame_astd_mps2 <= 0.35);

    if (visual_steady_hold && state->_imu->vel().allFinite() && prev_frame_vel.allFinite()) {
        Eigen::Vector3d v_hold = 0.08 * prev_frame_vel;
        const double v_hold_cap = std::min(0.004, 0.02 * frame_omega_rps + 0.0006);
        if (v_hold.norm() > v_hold_cap) v_hold *= (v_hold_cap / v_hold.norm());
        const Eigen::Vector3d p_hold = prev_frame_pos + 0.5 * v_hold * dt_frame_sec;
        const Eigen::Vector3d dp_hold = p_hold - state->_imu->pos();
        Eigen::Matrix<double, 16, 1> iv_h = state->_imu->value();
        iv_h.block<3, 1>(4, 0) = p_hold;
        iv_h.block<3, 1>(7, 0) = v_hold;
        state->_imu->set_value(iv_h);
        if (state->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> if_h = state->_imu->fej();
            if_h.block<3, 1>(4, 0) += dp_hold;
            if_h.block<3, 1>(7, 0) = v_hold;
            state->_imu->set_fej(if_h);
        }
        auto it_ch = state->_clones_IMU.find(timestamp);
        if (it_ch != state->_clones_IMU.end() && it_ch->second != nullptr) {
            Eigen::Matrix<double, 7, 1> cv_h = it_ch->second->value();
            cv_h.block<3, 1>(4, 0) += dp_hold;
            it_ch->second->set_value(cv_h);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 7, 1> cf_h = it_ch->second->fej();
                cf_h.block<3, 1>(4, 0) += dp_hold;
                it_ch->second->set_fej(cf_h);
            }
        }
        damp_clamped_imu_pos_vel_cov(state, state->_Cov, 0.45, 0.030, 0.080);
    }

    // 3) Seamless Slow-to-Fast In-Place Rotation & Post-Turn Deceleration Pre-Update Guard (0..400 deg/s):
    bool low_slam_rot_starved = false;
    bool pure_inplace_rotation = false;
    bool parallax_inplace_turn = false;
    if (params.enable_rot_jump_guard && !zupt_active && !visual_steady_hold &&
        (state->_options.max_slam_features > 0) &&
        (rot_guard.ever_had_slam || (timestamp - startup_time > params.dt_slam_delay + 0.30))) {
        if (num_active_slam_pre <= 3 && eff_omega_rps > 0.35 && !stereo_3d_est.valid_step) {
            rot_guard.had_rot_starvation = true;
            rot_guard.ramp_frames = 5;
            rot_guard.reacq_ramp_frames = 4;
        }
        if (rot_guard.ever_had_slam && !stereo_3d_est.valid_step) {
            if (num_active_slam_pre <= 3) {
                rot_guard.low_slam_streak++;
            } else if (num_active_slam_pre >= 6) {
                rot_guard.low_slam_streak = 0;
            }
            if (num_active_slam_pre <= 2 || rot_guard.low_slam_streak >= 2) {
                rot_guard.had_rot_starvation = true;
                rot_guard.reacq_ramp_frames = std::max(rot_guard.reacq_ramp_frames, 4);
                rot_guard.ramp_frames = std::max(rot_guard.ramp_frames, 4);
            }
        }

        const bool confirmed_translating_parallax =
            stereo_3d_est.valid_step ||
            ((n_parallax_tracks >= 10) && (eff_parallax_px >= 1.38) && (frame_omega_rps < 2.50));

        low_slam_rot_starved = (num_active_slam_pre <= 3) &&
                               !confirmed_translating_parallax &&
                               (eff_omega_rps > 0.25 || rot_guard.had_rot_starvation || active_db_tracks < 8);

        const double rs_inplace_par_thresh_px = 1.15 + 1.35 * frame_omega_rps;
        const bool clearly_translating_turn =
            (n_parallax_tracks >= 10) &&
            (frame_omega_rps < 2.50) &&
            (eff_parallax_px > rs_inplace_par_thresh_px) &&
            (num_active_slam_pre >= 5 || stereo_3d_est.valid_step);

        pure_inplace_rotation = is_uvc_rig &&
                                !clearly_translating_turn &&
                                (frame_omega_rps > 0.42) &&
                                (frame_alin_mps2 < 0.72) &&
                                (frame_astd_mps2 < 0.55) &&
                                (window_adyn_span_mps2 < 1.20);

        parallax_inplace_turn = is_uvc_rig &&
                                !pure_inplace_rotation &&
                                !stereo_3d_est.valid_step &&
                                (n_parallax_tracks >= 8) &&
                                (eff_parallax_px <= 0.96) &&
                                (eff_p75_parallax_px <= 1.52) &&
                                (frame_omega_rps > 0.24 || (frame_omega_rps > 0.14 && window_omega_rps > 0.36)) &&
                                (frame_alin_mps2 < 0.75);

        const bool extreme_rs_whip = is_uvc_rig && (frame_omega_rps > 1.75) && (num_active_slam_pre <= 10);

        if ((low_slam_rot_starved || pure_inplace_rotation || parallax_inplace_turn || extreme_rs_whip) &&
            state->_imu->vel().allFinite() && prev_frame_vel.allFinite()) {
            Eigen::Vector3d v_new = prev_frame_vel;
            if (parallax_inplace_turn) {
                v_new = prev_frame_vel * std::exp(-dt_frame_sec / 0.055);
                const double v_cap = std::clamp(0.035 * frame_omega_rps, 0.005, 0.045);
                if (v_new.norm() > v_cap) v_new *= (v_cap / v_new.norm());
            } else if (pure_inplace_rotation) {
                v_new = prev_frame_vel * std::exp(-dt_frame_sec / 0.065);
                const double v_lever_cap = std::clamp(0.035 * frame_omega_rps, 0.008, 0.055);
                if (v_new.norm() > v_lever_cap) v_new *= (v_lever_cap / v_new.norm());
            } else {
                const double tau = (frame_omega_rps < 0.35) ? 0.060 : 0.085;
                v_new = prev_frame_vel * std::exp(-dt_frame_sec / tau);
                const double v_cap = std::clamp(0.055 * frame_omega_rps, 0.010, 0.095);
                if (v_new.norm() > v_cap) v_new *= (v_cap / v_new.norm());
            }

            const Eigen::Vector3d p_target = prev_frame_pos + 0.5 * (prev_frame_vel + v_new) * dt_frame_sec;
            const Eigen::Vector3d dp_rewind = p_target - state->_imu->pos();

            Eigen::Matrix<double, 16, 1> imu_v = state->_imu->value();
            imu_v.block<3, 1>(4, 0) = p_target;
            imu_v.block<3, 1>(7, 0) = v_new;
            state->_imu->set_value(imu_v);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 16, 1> imu_f = state->_imu->fej();
                imu_f.block<3, 1>(4, 0) += dp_rewind;
                imu_f.block<3, 1>(7, 0) = v_new;
                state->_imu->set_fej(imu_f);
            }
            auto it_cl = state->_clones_IMU.find(timestamp);
            if (it_cl != state->_clones_IMU.end() && it_cl->second != nullptr) {
                Eigen::Matrix<double, 7, 1> cl_v = it_cl->second->value();
                cl_v.block<3, 1>(4, 0) += dp_rewind;
                it_cl->second->set_value(cl_v);
                if (state->_options.do_fej) {
                    Eigen::Matrix<double, 7, 1> cl_f = it_cl->second->fej();
                    cl_f.block<3, 1>(4, 0) += dp_rewind;
                    it_cl->second->set_fej(cl_f);
                }
            }
            damp_clamped_imu_pos_vel_cov(state, state->_Cov, 0.65, 0.110, 0.140);
        }
    }

    const int attempted_visual = qualifying_msckf + (int)feats_slam_UPDATE.size() + (int)feats_slam_DELAYED.size();

    const double cur_blind_dt = (last_good_update_time > 0.0) ? (timestamp - last_good_update_time) : 0.0;
    const bool slam_starved = !zupt_active &&
                              (state->_options.max_slam_features > 0) &&
                              (timestamp - startup_time > std::max(1.2, params.dt_slam_delay + 0.5)) &&
                              (num_active_slam_pre <= 3);
    if((consecutive_blind_frames >= 3 || consecutive_sparse_visual_frames >= 4 || consecutive_no_slam_frames >= 6) &&
       cur_blind_dt <= 0.70 && attempted_visual > 0) {
        post_blind_reacq_frames = std::max(post_blind_reacq_frames, 5);
    }
    if(cur_blind_dt > 0.70) {
        post_blind_reacq_frames = 0;
    }
    const bool apply_rot_ramp = params.enable_rot_jump_guard && (rot_guard.had_rot_starvation || rot_guard.ramp_frames > 0);
    const bool apply_coldstart_lock_guard = params.enable_rot_jump_guard &&
                                            !rot_guard.ever_had_slam &&
                                            !stereo_3d_est.valid_step &&
                                            (eff_parallax_px < 1.15) &&
                                            (dynamic_cast<TrackSIM*>(trackFEATS) == nullptr);
    const bool apply_reacq_damping = apply_rot_ramp || apply_coldstart_lock_guard || ((cur_blind_dt <= 0.70) && ((post_blind_reacq_frames > 0) || slam_starved));

    const Eigen::Vector3d pre_update_bg  = state->_imu->bias_g();
    const Eigen::Vector3d pre_update_ba  = state->_imu->bias_a();
    const Eigen::Vector3d pre_update_pos = state->_imu->pos();
    const Eigen::Vector3d pre_update_vel = state->_imu->vel();

    double sigma_rs_px = 0.0;
    if(params.rolling_shutter_dt_sec > 0.0 && eff_omega_rps > 0.20) {
        double fx_ref = 648.0;
        auto it_intr = state->_cam_intrinsics.find(0);
        if(it_intr != state->_cam_intrinsics.end() && it_intr->second != nullptr && it_intr->second->value().size() >= 2) {
            fx_ref = 0.5 * (it_intr->second->value()(0) + it_intr->second->value()(1));
        }
        sigma_rs_px = std::min(12.0, 0.40 * fx_ref * params.rolling_shutter_dt_sec * (eff_omega_rps - 0.18));
    }
    const bool apply_rot_noise = (sigma_rs_px > 0.05);
    const bool override_updater_opts = apply_reacq_damping || apply_rot_noise;
    const double prev_calib_dt = state->_calib_dt_CAMtoIMU->value()(0);

    UpdaterOptions saved_msckf_opts = updaterMSCKF->get_options();
    UpdaterOptions saved_slam_opts  = updaterSLAM->get_slam_options();
    FeatureInitializerOptions saved_fi_opts = updaterMSCKF->get_featinit_options();
    const bool tighten_rot_fi = params.enable_rot_jump_guard && (eff_omega_rps > 0.75);
    if (tighten_rot_fi) {
        FeatureInitializerOptions tight_fi = saved_fi_opts;
        tight_fi.max_cond_number = std::min(saved_fi_opts.max_cond_number, 180.0);
        tight_fi.max_dist = std::min(saved_fi_opts.max_dist, 8.0);
        updaterMSCKF->set_featinit_options(tight_fi);
    }
    if(override_updater_opts) {
        double noise_scale = 1.0;
        if (post_blind_reacq_frames > 0) {
            noise_scale = std::max(noise_scale, 1.0 + 0.10 * static_cast<double>(post_blind_reacq_frames));
        } else if (slam_starved) {
            noise_scale = std::max(noise_scale, 1.25);
        }
        if (apply_coldstart_lock_guard) {
            noise_scale = std::max(noise_scale, 1.35);
        }
        if (apply_rot_ramp) {
            noise_scale = std::max(noise_scale, 1.0 + 0.14 * static_cast<double>(std::max(1, rot_guard.ramp_frames)));
        }

        UpdaterOptions damped_msckf = saved_msckf_opts;
        const double msckf_base = saved_msckf_opts.sigma_pix * noise_scale;
        damped_msckf.sigma_pix_sq = msckf_base * msckf_base + sigma_rs_px * sigma_rs_px;
        damped_msckf.sigma_pix = std::sqrt(damped_msckf.sigma_pix_sq);
        if(apply_reacq_damping) {
            damped_msckf.chi2_multipler = std::min(saved_msckf_opts.chi2_multipler, 4);
        }
        updaterMSCKF->set_options(damped_msckf);

        UpdaterOptions damped_slam = saved_slam_opts;
        const double slam_base = saved_slam_opts.sigma_pix * noise_scale;
        damped_slam.sigma_pix_sq = slam_base * slam_base + sigma_rs_px * sigma_rs_px;
        damped_slam.sigma_pix = std::sqrt(damped_slam.sigma_pix_sq);
        if(apply_reacq_damping) {
            damped_slam.chi2_multipler = (apply_rot_ramp || apply_coldstart_lock_guard) ? std::max(saved_slam_opts.chi2_multipler, 6) : std::min(saved_slam_opts.chi2_multipler, 4);
        }
        updaterSLAM->set_slam_options(damped_slam);
    }

    std::unordered_map<double, Eigen::Vector3d> pre_clone_pos_map;
    std::unordered_map<Landmark*, Eigen::VectorXd> pre_slam_val_map;
    if (is_uvc_rig && !coldstart_stationary_active) {
        pre_clone_pos_map.reserve(state->_clones_IMU.size());
        for (const auto& kv_c : state->_clones_IMU) {
            if (kv_c.second != nullptr) pre_clone_pos_map[kv_c.first] = kv_c.second->pos();
        }
        pre_slam_val_map.reserve(state->_features_SLAM.size());
        for (const auto& kv_f : state->_features_SLAM) {
            if (kv_f.second != nullptr) pre_slam_val_map[kv_f.second] = kv_f.second->value();
        }
    }

    updaterMSCKF->update(state, featsup_MSCKF);
    rT4 = GET_TIMING;

    std::vector<Feature*> feats_slam_UPDATE_TEMP;
    while(!feats_slam_UPDATE.empty()) {
        std::vector<Feature*> feat_sub_vec;
        feat_sub_vec.insert(feat_sub_vec.begin(), feats_slam_UPDATE.begin(), feats_slam_UPDATE.begin()+std::min(state->_options.max_slam_in_update,(int)feats_slam_UPDATE.size()));
        feats_slam_UPDATE.erase(feats_slam_UPDATE.begin(), feats_slam_UPDATE.begin()+std::min(state->_options.max_slam_in_update,(int)feats_slam_UPDATE.size()));
        updaterSLAM->update(state, feat_sub_vec);
        feats_slam_UPDATE_TEMP.insert(feats_slam_UPDATE_TEMP.end(), feat_sub_vec.begin(), feat_sub_vec.end());
    }
    feats_slam_UPDATE = feats_slam_UPDATE_TEMP;
    rT5 = GET_TIMING;

    // Save all currently-tracked delayed-init candidates (including 10-frame feats_maxtracks!) so a failed chi2
    // caused by 1 old whip-turn rolling-shutter clone does NOT destroy the active KLT track; marginalization
    // at end-of-frame will strip the oldest clone and let the clean 9-frame track promote on the next frame!
    std::vector<Feature*> active_slam_init_cands = early_stereo_slam_cands;
    if (is_uvc_rig) {
        for (Feature* fd : feats_slam_DELAYED) {
            if (fd == nullptr) continue;
            bool has_curr = false;
            for (const auto& kv_t : fd->timestamps) {
                if (!kv_t.second.empty() && std::abs(kv_t.second.back() - timestamp) < 1e-5) {
                    has_curr = true;
                    break;
                }
            }
            if (has_curr && std::find(active_slam_init_cands.begin(), active_slam_init_cands.end(), fd) == active_slam_init_cands.end()) {
                active_slam_init_cands.push_back(fd);
            }
        }
    }

    updaterSLAM->delayed_init(state, feats_slam_DELAYED);
    for (Feature* fc : active_slam_init_cands) {
        if (fc != nullptr && state->_features_SLAM.find(fc->featid) == state->_features_SLAM.end()) {
            fc->to_delete = false;
        }
    }
    rT6 = GET_TIMING;

    if (tighten_rot_fi) {
        updaterMSCKF->set_featinit_options(saved_fi_opts);
    }
    if(override_updater_opts) {
        updaterMSCKF->set_options(saved_msckf_opts);
        updaterSLAM->set_slam_options(saved_slam_opts);
    }

    // TRUE chi2-accepted visual update counts (since UpdaterMSCKF & UpdaterSLAM erase chi2-rejected features!)
    const int real_accepted_msckf = static_cast<int>(featsup_MSCKF.size());
    const int real_accepted_slam  = static_cast<int>(feats_slam_UPDATE.size());
    const int real_accepted_delay = static_cast<int>(feats_slam_DELAYED.size());
    const int accepted_visual     = real_accepted_msckf + real_accepted_slam + real_accepted_delay;

    // Detect healthy real 3D translation (including fixed-baseline stereo-verified backward/forward axial walking!)
    const bool healthy_translation =
        !zupt_active &&
        !visual_steady_hold &&
        !pure_inplace_rotation &&
        !parallax_inplace_turn &&
        ((accepted_visual >= 5 && (real_accepted_slam >= 2 || real_accepted_msckf >= 5)) ||
         (stereo_3d_est.valid_step && !coldstart_stationary_active)) &&
        ((n_parallax_tracks >= 8 && eff_parallax_px >= 1.28) || stereo_3d_est.valid_step) &&
        (frame_omega_rps < 2.50);

    if (healthy_translation) {
        rot_guard.had_rot_starvation = false;
        rot_guard.ramp_frames = 0;
        rot_guard.reacq_ramp_frames = 0;
        rot_guard.low_slam_streak = 0;
    }

    // Sanitize any SLAM landmarks whose inverse depth collapsed near/below zero during update
    if (is_uvc_rig) {
        for (auto& kv_f : state->_features_SLAM) {
            Landmark* lm = kv_f.second;
            if (lm == nullptr || (int)kv_f.first <= state->_options.max_aruco_features) continue;
            bool bad_lm = !lm->value().allFinite();
            if (!bad_lm && LandmarkRepresentation::is_relative_representation(lm->_feat_representation)) {
                const Eigen::Vector3d p_finA = lm->get_xyz(false);
                if (!p_finA.allFinite() || p_finA.z() <= 0.12 || p_finA.z() > 25.0) {
                    bad_lm = true;
                }
            }
            if (bad_lm) {
                auto it_fpre = pre_slam_val_map.find(lm);
                if (it_fpre != pre_slam_val_map.end() && it_fpre->second.allFinite()) {
                    lm->set_value(it_fpre->second);
                }
                lm->should_marg = true;
            }
        }
    }

    // Consistent Damped-EKF Visual Innovation Relaxation (allows full 1:1 tracking on healthy_translation!)
    if (is_uvc_rig && !coldstart_stationary_active) {
        if (!state->_imu->pos().allFinite() || !state->_imu->vel().allFinite()) {
            Eigen::Matrix<double, 16, 1> imu_v = state->_imu->value();
            imu_v.block<3, 1>(4, 0) = pre_update_pos;
            imu_v.block<3, 1>(7, 0) = zupt_active ? Eigen::Vector3d::Zero() : pre_update_vel;
            state->_imu->set_value(imu_v);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 16, 1> imu_f = state->_imu->fej();
                imu_f.block<3, 1>(4, 0) = pre_update_pos;
                imu_f.block<3, 1>(7, 0) = imu_v.block<3, 1>(7, 0);
                state->_imu->set_fej(imu_f);
            }
        } else {
            const Eigen::Vector3d dp_vis_upd = state->_imu->pos() - pre_update_pos;
            const Eigen::Vector3d dv_vis_upd = state->_imu->vel() - pre_update_vel;
            const bool inplace_turn_any = pure_inplace_rotation || parallax_inplace_turn;
            const bool rs_sparse_high_omega =
                !stereo_3d_est.valid_step &&
                (eff_omega_rps > 0.94) &&
                (real_accepted_slam <= 2 && accepted_visual <= 6);
            const bool zero_parallax_sparse =
                !healthy_translation &&
                !stereo_3d_est.valid_step &&
                ((eff_parallax_px < 1.15) || low_slam_rot_starved || (zupt_active && window_omega_rps > 0.45));
            const bool damp_rs_or_zero = rs_sparse_high_omega || zero_parallax_sparse;
            const bool post_blind_reacq_window =
                apply_reacq_damping || (post_blind_reacq_frames > 0) || (num_active_slam_pre <= 2) || (consecutive_no_slam_frames >= 3);
            // Smooth post-blind re-acquisition & physical single-frame EKF innovation bounds:
            // IMU propagation ALREADY advances pre_update_pos by v*dt (~6..10cm at 1..1.5 m/s), so bounding single-frame
            // visual innovation dp_vis_upd prevents 13..18cm post-blind covariance snaps (104927 F704, 122056 F728)
            // without ever clipping true continuous 1:1 translation!
            const double free_vis_step_m  = post_blind_reacq_window ? 0.026 : 0.048;
            const double free_vis_vel_mps = post_blind_reacq_window ? 0.240 : 0.450;
            const double max_vis_step_m  = zupt_active ? 0.0004 : (visual_steady_hold ? 0.0008 : (inplace_turn_any ? 0.0028 : (damp_rs_or_zero ? 0.008 : free_vis_step_m)));
            const double max_vis_vel_mps = zupt_active ? 0.002  : (visual_steady_hold ? 0.004  : (inplace_turn_any ? 0.020  : (damp_rs_or_zero ? 0.045 : free_vis_vel_mps)));
            const double eta_pos = (dp_vis_upd.norm() > max_vis_step_m) ? (max_vis_step_m / dp_vis_upd.norm()) : 1.0;
            const double eta_vel = (dv_vis_upd.norm() > max_vis_vel_mps) ? (max_vis_vel_mps / dv_vis_upd.norm()) : 1.0;
            const double eta = std::min(eta_pos, eta_vel);
            if (eta < 0.9999) {
                Eigen::Matrix<double, 16, 1> imu_v = state->_imu->value();
                const Eigen::Vector3d p_damped = pre_update_pos + eta * dp_vis_upd;
                const Eigen::Vector3d dp_imu_adj = p_damped - imu_v.block<3, 1>(4, 0);
                imu_v.block<3, 1>(4, 0) = p_damped;
                imu_v.block<3, 1>(7, 0) = pre_update_vel + eta * dv_vis_upd;
                state->_imu->set_value(imu_v);
                if (state->_options.do_fej) {
                    Eigen::Matrix<double, 16, 1> imu_f = state->_imu->fej();
                    imu_f.block<3, 1>(4, 0) += dp_imu_adj;
                    imu_f.block<3, 1>(7, 0) = imu_v.block<3, 1>(7, 0);
                    state->_imu->set_fej(imu_f);
                }
                for (auto& kv_c : state->_clones_IMU) {
                    PoseJPL* cl = kv_c.second;
                    auto it_pre = pre_clone_pos_map.find(kv_c.first);
                    if (cl != nullptr && it_pre != pre_clone_pos_map.end()) {
                        Eigen::Matrix<double, 7, 1> cv = cl->value();
                        const Eigen::Vector3d pc_new = it_pre->second + eta * (cv.block<3, 1>(4, 0) - it_pre->second);
                        const Eigen::Vector3d dpc_adj = pc_new - cv.block<3, 1>(4, 0);
                        cv.block<3, 1>(4, 0) = pc_new;
                        cl->set_value(cv);
                        if (state->_options.do_fej) {
                            Eigen::Matrix<double, 7, 1> cf = cl->fej();
                            cf.block<3, 1>(4, 0) += dpc_adj;
                            cl->set_fej(cf);
                        }
                    }
                }
                for (auto& kv_f : state->_features_SLAM) {
                    Landmark* lm = kv_f.second;
                    auto it_fpre = pre_slam_val_map.find(lm);
                    if (lm != nullptr && !lm->should_marg && it_fpre != pre_slam_val_map.end() && lm->value().rows() == it_fpre->second.rows()) {
                        const Eigen::VectorXd fv_new = it_fpre->second + eta * (lm->value() - it_fpre->second);
                        const Eigen::VectorXd dfv_adj = fv_new - lm->value();
                        lm->set_value(fv_new);
                        if (state->_options.do_fej && lm->fej().rows() == dfv_adj.rows()) {
                            lm->set_fej(lm->fej() + dfv_adj);
                        }
                    }
                }
            }
        }
    }

    const int num_post_slam = static_cast<int>(state->_features_SLAM.size());

    // STEREO 3D FRAME-TO-FRAME TRANSLATION TRACKING WHEN SLAM IS SPARSE (<=1 SLAM LANDMARK):
    // Guarantees immediate 1:1 backward ("往后退") & forward 3D response even during post-turn SLAM=0 intervals,
    // shifting ONLY the current IMU & current clone (preserving true inter-clone 3D baselines for triangulation!).
    const bool use_stereo_3d_low_slam_step =
        is_uvc_rig &&
        !zupt_active &&
        !coldstart_stationary_active &&
        !visual_steady_hold &&
        !pure_inplace_rotation &&
        !parallax_inplace_turn &&
        stereo_3d_est.valid_step &&
        (real_accepted_slam <= 1);

    if (use_stereo_3d_low_slam_step && state->_imu->pos().allFinite() && prev_frame_vel.allFinite()) {
        const Eigen::Vector3d dp_ekf = state->_imu->pos() - prev_frame_pos;
        const double w_st = (accepted_visual <= 2) ? 0.80 : 0.58;
        const Eigen::Vector3d dp_blend = w_st * stereo_3d_est.dp_I_in_G + (1.0 - w_st) * dp_ekf;
        const Eigen::Vector3d p_target = prev_frame_pos + dp_blend;
        const Eigen::Vector3d dp_adj = p_target - state->_imu->pos();
        const Eigen::Vector3d v_target = 0.72 * (dp_blend / dt_frame_sec) + 0.28 * prev_frame_vel;

        Eigen::Matrix<double, 16, 1> iv_s = state->_imu->value();
        iv_s.block<3, 1>(4, 0) = p_target;
        iv_s.block<3, 1>(7, 0) = v_target;
        state->_imu->set_value(iv_s);
        if (state->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> if_s = state->_imu->fej();
            if_s.block<3, 1>(4, 0) += dp_adj;
            if_s.block<3, 1>(7, 0) = v_target;
            state->_imu->set_fej(if_s);
        }
        auto it_cs = state->_clones_IMU.find(timestamp);
        if (it_cs != state->_clones_IMU.end() && it_cs->second != nullptr) {
            Eigen::Matrix<double, 7, 1> cv_s = it_cs->second->value();
            cv_s.block<3, 1>(4, 0) += dp_adj;
            it_cs->second->set_value(cv_s);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 7, 1> cf_s = it_cs->second->fej();
                cf_s.block<3, 1>(4, 0) += dp_adj;
                it_cs->second->set_fej(cf_s);
            }
        }
        damp_clamped_imu_pos_vel_cov(state, state->_Cov, 0.90, -1.0, 0.140);
    }

    // POST-UPDATE BLIND / CHI2-REJECTED OPEN-LOOP IMU REWIND (with PSD covariance damping!):
    const bool post_update_blind =
        is_uvc_rig &&
        !zupt_active &&
        !coldstart_stationary_active &&
        !use_stereo_3d_low_slam_step &&
        (accepted_visual == 0 || (real_accepted_slam == 0 && accepted_visual <= 2 && !healthy_translation));

    if (post_update_blind && state->_imu->pos().allFinite() && prev_frame_vel.allFinite()) {
        rot_guard.had_rot_starvation = true;
        rot_guard.ramp_frames = std::max(rot_guard.ramp_frames, 4);
        const double tau_b = (frame_omega_rps < 0.30) ? 0.055 : 0.085;
        Eigen::Vector3d v_b = prev_frame_vel * std::exp(-dt_frame_sec / tau_b);
        const double v_b_cap = std::clamp(0.08 * frame_omega_rps, 0.006, 0.110);
        if (v_b.norm() > v_b_cap) v_b *= (v_b_cap / v_b.norm());
        const Eigen::Vector3d p_b_target = prev_frame_pos + 0.5 * (prev_frame_vel + v_b) * dt_frame_sec;
        apply_gauge_pos_shift_on_state(state, p_b_target - state->_imu->pos(), false);
        Eigen::Matrix<double, 16, 1> iv_b = state->_imu->value();
        iv_b.block<3, 1>(7, 0) = v_b;
        state->_imu->set_value(iv_b);
        if (state->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> if_b = state->_imu->fej();
            if_b.block<3, 1>(7, 0) = v_b;
            state->_imu->set_fej(if_b);
        }
        damp_clamped_imu_pos_vel_cov(state, state->_Cov, 0.50, 0.085, 0.120);
    }

    // POST-UPDATE 2-DOF QUASI-1G ROLL/PITCH GRAVITY ALIGNMENT GUARD (strictly zero global yaw change):
    // Runs AFTER visual updates so noisy rolling-shutter SLAM re-acquisitions (e.g. 122056 F871 & F1094) can NEVER
    // yank Roll/Pitch 5..11 deg away from true physical 1g gravity and leak 1..2 m/s^2 horizontal drift!
    if (is_uvc_rig && has_a_mean_frame) {
        const bool strict_static_1g =
            (zupt_active || visual_steady_hold || frame_omega_rps <= 0.18) &&
            (frame_omega_rps <= 0.18) &&
            (frame_alin_mps2 <= 0.25) &&
            (frame_astd_mps2 <= 0.21) &&
            (window_adyn_span_mps2 <= 0.50);
        const bool gentle_quasi_1g =
            !strict_static_1g &&
            (frame_omega_rps <= 0.36) &&
            (frame_alin_mps2 <= 0.35) &&
            (frame_astd_mps2 <= 0.30) &&
            (window_adyn_span_mps2 <= 0.68);
        if (strict_static_1g || gentle_quasi_1g) {
            const double deadzone_deg = strict_static_1g ? 0.70 : 1.55;
            const double g_gain       = strict_static_1g ? 0.26 : 0.38;
            const double g_max_deg    = strict_static_1g ? 0.65 : 1.50;
            Eigen::Matrix3d R_tilt_post = Eigen::Matrix3d::Identity();
            if (apply_gravity_tilt_trim_on_state(state, a_mean_frame_saved, deadzone_deg, g_gain, g_max_deg, R_tilt_post)) {
                auto rot_cov_3 = [&](int idx) {
                    if (idx >= 0 && idx + 3 <= state->_Cov.rows()) {
                        state->_Cov.middleRows(idx, 3) = R_tilt_post * state->_Cov.middleRows(idx, 3);
                        state->_Cov.middleCols(idx, 3) = state->_Cov.middleCols(idx, 3) * R_tilt_post.transpose();
                    }
                };
                const int imu_id_rc = state->_imu->id();
                rot_cov_3(imu_id_rc + 3);
                rot_cov_3(imu_id_rc + 6);
                for (const auto& kv_c : state->_clones_IMU) {
                    if (kv_c.second != nullptr) rot_cov_3(kv_c.second->id() + 3);
                }
                for (const auto& kv_f : state->_features_SLAM) {
                    Landmark* lm = kv_f.second;
                    if (lm != nullptr && lm->_feat_representation == LandmarkRepresentation::Representation::GLOBAL_3D) {
                        rot_cov_3(lm->id());
                    }
                }
            }
        }
    }

    // Smoothly bound online camera-IMU timeoffset convergence inside physical UVC mid-exposure window:
    if(state->_options.do_calib_camera_timeoffset) {
        const bool dt_observable = !zupt_active &&
                                   !coldstart_stationary_active &&
                                   (frame_omega_rps >= 0.32 && frame_omega_rps <= 1.85) &&
                                   (real_accepted_slam >= 5 || accepted_visual >= 10);
        double cur_dt = state->_calib_dt_CAMtoIMU->value()(0);
        if(!std::isfinite(cur_dt) || (is_uvc_rig && !dt_observable)) {
            cur_dt = prev_calib_dt;
        }
        const double max_step = is_uvc_rig ? 0.0014 : 0.0045;
        double clamped_dt = std::clamp(cur_dt, prev_calib_dt - max_step, prev_calib_dt + max_step);
        double dt_lo = params.calib_dt_min_sec;
        double dt_hi = params.calib_dt_max_sec;
        if (is_uvc_rig) {
            if (params.has_offline_camimu_dt && params.calib_camimu_dt < -0.003) {
                const double mid_ref = params.calib_camimu_dt + 0.50 * params.rolling_shutter_dt_sec;
                dt_lo = std::max(dt_lo, mid_ref - 0.0070);
                dt_hi = std::min(dt_hi, mid_ref + 0.0085);
            } else {
                dt_lo = std::max(dt_lo, params.calib_camimu_dt - 0.0165);
                dt_hi = std::min(dt_hi, params.calib_camimu_dt + 0.0120);
            }
        }
        clamped_dt = std::clamp(clamped_dt, dt_lo, dt_hi);
        if(std::abs(clamped_dt - state->_calib_dt_CAMtoIMU->value()(0)) > 1e-12) {
            Eigen::VectorXd dt_vec(1);
            dt_vec(0) = clamped_dt;
            state->_calib_dt_CAMtoIMU->set_value(dt_vec);
            if (state->_options.do_fej) {
                state->_calib_dt_CAMtoIMU->set_fej(dt_vec);
            }
        }
    }

    // Preserve stationary cold-start anchor across zero-parallax warmup frames ONLY when genuinely still
    if (coldstart_stationary_active && !zupt_active && state->_imu->pos().allFinite()) {
        const Eigen::Vector3d g_shift_cs = rot_guard.coldstart_anchor_pos - state->_imu->pos();
        Eigen::Matrix<double, 16, 1> iv_post = state->_imu->value();
        iv_post.block<3, 1>(4, 0) = rot_guard.coldstart_anchor_pos;
        iv_post.block<3, 1>(7, 0).setZero();
        iv_post.block<3, 1>(10, 0) = coldstart_bg_hold;
        state->_imu->set_value(iv_post);
        if (state->_options.do_fej) {
            Eigen::Matrix<double, 16, 1> if_post = state->_imu->fej();
            if_post.block<3, 1>(4, 0) = rot_guard.coldstart_anchor_pos;
            if_post.block<3, 1>(7, 0).setZero();
            if_post.block<3, 1>(10, 0) = coldstart_bg_hold;
            state->_imu->set_fej(if_post);
        }
        auto it_ccs = state->_clones_IMU.find(timestamp);
        if (it_ccs != state->_clones_IMU.end() && it_ccs->second != nullptr) {
            Eigen::Matrix<double, 7, 1> cv = it_ccs->second->value();
            cv.block<3, 1>(4, 0) += g_shift_cs;
            it_ccs->second->set_value(cv);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 7, 1> cf = it_ccs->second->fej();
                cf.block<3, 1>(4, 0) += g_shift_cs;
                it_ccs->second->set_fej(cf);
            }
        }
    }

    // Gauge-Invariant Total Frame Step Limiter (strictly stationary / blind / pure in-place turns; never clips translation!):
    const bool apply_step_guard = params.enable_rot_jump_guard &&
                                  !healthy_translation &&
                                  !stereo_3d_est.valid_step &&
                                  (zupt_active || visual_steady_hold || post_update_blind || parallax_inplace_turn ||
                                   apply_coldstart_lock_guard || low_slam_rot_starved || pure_inplace_rotation);
    if (apply_step_guard && state->_imu->pos().allFinite()) {
        const Eigen::Vector3d dp_total = state->_imu->pos() - prev_frame_pos;
        double max_reanchor_step_m = 0.0090;
        if (zupt_active) {
            max_reanchor_step_m = 0.0004;
        } else if (visual_steady_hold) {
            max_reanchor_step_m = std::clamp(0.02 * frame_omega_rps * dt_frame_sec + 0.0004, 0.0005, 0.0010);
        } else if (parallax_inplace_turn) {
            max_reanchor_step_m = std::clamp(0.030 * frame_omega_rps * dt_frame_sec + 0.0010, 0.0015, 0.0045);
        } else if (post_update_blind) {
            max_reanchor_step_m = std::clamp(0.045 * frame_omega_rps * dt_frame_sec + 0.0012, 0.0020, 0.0075);
        } else if (pure_inplace_rotation) {
            max_reanchor_step_m = std::clamp(0.035 * frame_omega_rps * dt_frame_sec + 0.0012, 0.0025, 0.0065);
        }
        if (dp_total.norm() > max_reanchor_step_m) {
            const Eigen::Vector3d gauge_shift = dp_total * (max_reanchor_step_m / dp_total.norm() - 1.0);
            apply_gauge_pos_shift_on_state(state, gauge_shift, zupt_active);
            if (!zupt_active) {
                Eigen::Matrix<double, 16, 1> imu_v = state->_imu->value();
                if (visual_steady_hold) {
                    imu_v.block<3, 1>(7, 0) *= 0.08;
                    if (imu_v.block<3, 1>(7, 0).norm() > 0.004) {
                        imu_v.block<3, 1>(7, 0) *= (0.004 / imu_v.block<3, 1>(7, 0).norm());
                    }
                } else if (parallax_inplace_turn || post_update_blind) {
                    imu_v.block<3, 1>(7, 0) *= 0.42;
                    if (imu_v.block<3, 1>(7, 0).norm() > 0.090) {
                        imu_v.block<3, 1>(7, 0) *= (0.090 / imu_v.block<3, 1>(7, 0).norm());
                    }
                } else if (apply_coldstart_lock_guard) {
                    imu_v.block<3, 1>(7, 0) *= 0.25;
                } else {
                    imu_v.block<3, 1>(7, 0) *= 0.58;
                }
                state->_imu->set_value(imu_v);
                if (state->_options.do_fej) {
                    Eigen::Matrix<double, 16, 1> imu_f = state->_imu->fej();
                    imu_f.block<3, 1>(7, 0) = imu_v.block<3, 1>(7, 0);
                    state->_imu->set_fej(imu_f);
                }
            }
        } else if (visual_steady_hold) {
            Eigen::Matrix<double, 16, 1> imu_v = state->_imu->value();
            imu_v.block<3, 1>(7, 0) *= 0.12;
            if (imu_v.block<3, 1>(7, 0).norm() > 0.004) {
                imu_v.block<3, 1>(7, 0) *= (0.004 / imu_v.block<3, 1>(7, 0).norm());
            }
            state->_imu->set_value(imu_v);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 16, 1> imu_f = state->_imu->fej();
                imu_f.block<3, 1>(7, 0) = imu_v.block<3, 1>(7, 0);
                state->_imu->set_fej(imu_f);
            }
        }
    }

    if ((rot_guard.had_rot_starvation || rot_guard.ramp_frames > 0 || rot_guard.reacq_ramp_frames > 0) &&
        (real_accepted_slam >= 4 || accepted_visual >= 6) && frame_omega_rps < 0.85) {
        if (rot_guard.ramp_frames > 0) rot_guard.ramp_frames--;
        if (rot_guard.reacq_ramp_frames > 0) rot_guard.reacq_ramp_frames--;
        if (rot_guard.ramp_frames == 0) {
            rot_guard.had_rot_starvation = false;
        }
    }
    if (num_post_slam >= 8) {
        rot_guard.ever_had_slam = true;
    }
    rot_guard.coldstart_anchor_pos = state->_imu->pos();

    // Dual Bias Protection:
    //   - 100% FREEZE ba during stationary/quasi-static holds & rolling-shutter turns (zero stationary creep, zero ZUPT ba corruption!)
    //   - Allow gentle ba adaptation (+/-0.048 m/s^2) ONLY during active multi-pose 3D visual motion (absorbs 3D MEMS tilt scale asymmetry!)
    //   - Lock bg tightly (+/-0.00085 rad/s) around 58-window static calibration to prevent multi-minute yaw drift!
    if ((is_uvc_rig || apply_reacq_damping || accepted_visual < 4) &&
        state->_imu->bias_g().allFinite() && state->_imu->bias_a().allFinite()) {
        Eigen::Vector3d cur_bg = state->_imu->bias_g();
        Eigen::Vector3d cur_ba = state->_imu->bias_a();
        const bool rs_or_sparse = !zupt_active &&
                                  (frame_omega_rps > 0.55 || window_omega_rps > 0.70 ||
                                   real_accepted_slam < 4 || accepted_visual < 8 ||
                                   post_update_blind || parallax_inplace_turn || pure_inplace_rotation || apply_reacq_damping);
        const bool freeze_ba_now = zupt_active || visual_steady_hold || rs_or_sparse || (eff_parallax_px < 0.90);
        const double max_dbg = has_bias_anchor_
            ? (zupt_active ? 0.00004 : (visual_steady_hold ? 0.00003 : (rs_or_sparse ? 0.00001 : 0.00005)))
            : (zupt_active ? 0.00020 : (rs_or_sparse ? 0.00003 : 0.00015));
        const double max_dba = freeze_ba_now
            ? 0.00000
            : (has_bias_anchor_ ? 0.00100 : 0.00250);
        bool bias_clamped = false;

        // Sub-pixel visually-locked turn-on gyro bias anchor adaptation:
        // Absorbs day-to-day MEMS power-on temperature offset (up to +/-0.7 deg/s) ONLY when raw uncompensated optical flow <= 0.35 px!
        if (has_bias_anchor_ && is_uvc_rig && has_w_raw_frame && (zupt_active || visual_steady_hold) && frame_astd_mps2 <= 0.24) {
            int n_raw_flow_bg = 0;
            const double med_raw_flow_bg = compute_pair_median_flow_px(
                trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr,
                prev_state_timestamp, timestamp, n_raw_flow_bg
            );
            if (n_raw_flow_bg >= 16 && med_raw_flow_bg <= 0.35 &&
                (w_raw_mean_frame - params.init_bg_prior).norm() <= 0.015) {
                const Eigen::Vector3d bg_cand = 0.96 * bias_anchor_bg_ + 0.04 * w_raw_mean_frame;
                for (int c = 0; c < 3; ++c) {
                    bias_anchor_bg_(c) = std::clamp(bg_cand(c), params.init_bg_prior(c) - 0.012, params.init_bg_prior(c) + 0.012);
                }
            }
        }

        for (int c = 0; c < 3; ++c) {
            if (is_uvc_rig) {
                const double dbg = cur_bg(c) - pre_update_bg(c);
                if (std::abs(dbg) > max_dbg) {
                    cur_bg(c) = pre_update_bg(c) + (dbg > 0.0 ? max_dbg : -max_dbg);
                    bias_clamped = true;
                }
            }
            const double dba = cur_ba(c) - pre_update_ba(c);
            if (std::abs(dba) > max_dba) {
                cur_ba(c) = pre_update_ba(c) + (dba > 0.0 ? max_dba : -max_dba);
                bias_clamped = true;
            }
            if (has_bias_anchor_) {
                if (zupt_active || visual_steady_hold) {
                    cur_bg(c) += 0.015 * (bias_anchor_bg_(c) - cur_bg(c));
                    bias_clamped = true;
                }
                const double bg_corridor = 0.00110; // +/- 0.063 deg/s around adaptive static gyro bias anchor
                const double ba_corridor = 0.0480;  // +/- 4.9 mg multi-pose 3D scale-asymmetry corridor
                if (cur_bg(c) > bias_anchor_bg_(c) + bg_corridor) { cur_bg(c) = bias_anchor_bg_(c) + bg_corridor; bias_clamped = true; }
                if (cur_bg(c) < bias_anchor_bg_(c) - bg_corridor) { cur_bg(c) = bias_anchor_bg_(c) - bg_corridor; bias_clamped = true; }
                if (cur_ba(c) > bias_anchor_ba_(c) + ba_corridor) { cur_ba(c) = bias_anchor_ba_(c) + ba_corridor; bias_clamped = true; }
                if (cur_ba(c) < bias_anchor_ba_(c) - ba_corridor) { cur_ba(c) = bias_anchor_ba_(c) - ba_corridor; bias_clamped = true; }
            }
        }
        if (bias_clamped) {
            Eigen::Matrix<double, 16, 1> v_imu = state->_imu->value();
            v_imu.block<3, 1>(10, 0) = cur_bg;
            v_imu.block<3, 1>(13, 0) = cur_ba;
            state->_imu->set_value(v_imu);
            if (state->_options.do_fej) {
                Eigen::Matrix<double, 16, 1> v_fej = state->_imu->fej();
                v_fej.block<3, 1>(10, 0) = cur_bg;
                v_fej.block<3, 1>(13, 0) = cur_ba;
                state->_imu->set_fej(v_fej);
            }
        }
    }

    // Multi-Keyframe Stereo Spatial Anchor Bank (Tier-0 Origin + Tier-1 Waypoints):
    //   - Uses 6-DOF stereo Gauss-Newton pose refinement so Roll/Pitch drift up to 14.5 deg never fails loop closure
    //   - Gently co-trims Roll/Pitch toward stereo+gravity consensus when settled
    if (is_uvc_rig && params.use_stereo && params.enable_stereo_anchor_reloc &&
        std::abs(latest_stereo_ts_ - timestamp) < 1e-4 &&
        !latest_stereo_img0_.empty() && !latest_stereo_img1_.empty() &&
        state->_imu->pos().allFinite()) {

        const bool zero_trans_for_anchor =
            !stereo_3d_est.valid_step &&
            ((n_parallax_tracks < 8)
                ? (state->_imu->vel().norm() < 0.06 && frame_alin_mps2 < 0.30)
                : (eff_parallax_px <= 0.92 && eff_p75_parallax_px <= 1.48));
        const bool settled_for_anchor =
            !healthy_translation &&
            zero_trans_for_anchor &&
            (zupt_active ||
             visual_steady_hold ||
             (frame_omega_rps < 0.24 &&
              window_omega_rps < 0.40 &&
              state->_imu->vel().norm() < 0.16 &&
              frame_alin_mps2 < 0.46));

        const bool can_query_handheld_reloc =
            settled_for_anchor ||
            (!pure_inplace_rotation &&
             !parallax_inplace_turn &&
             (frame_omega_rps <= 0.61) &&
             (window_omega_rps <= 0.85) &&
             (state->_imu->vel().norm() <= 0.70) &&
             (frame_alin_mps2 <= 1.35));

        bool matched_existing_anchor = false;

        if (!can_query_handheld_reloc) {
            stereo_anchor_bank_.notify_reloc_gate_skipped();
            if (frame_omega_rps > 0.95) {
                pending_anchor_dp_ *= 0.80;
                pending_anchor_dyaw_ *= 0.80;
            }
            if (pending_anchor_dp_.norm() < 5e-4) pending_anchor_dp_.setZero();
            if (std::abs(pending_anchor_dyaw_) < 2e-4) pending_anchor_dyaw_ = 0.0;
        } else {
            const bool urgent_reloc =
                settled_for_anchor ||
                (pending_anchor_dp_.norm() >= 0.050) ||
                (std::abs(pending_anchor_dyaw_) >= (3.0 * M_PI / 180.0)) ||
                (post_blind_reacq_frames > 0);
            const bool low_slam_moving =
                (consecutive_no_slam_frames > 0) ||
                (stereo_anchor_bank_.frames_since_zero_slam() < 6);
            const int query_stride = urgent_reloc ? 1 : (low_slam_moving ? 2 : 3);
            StereoAnchorMatchResult reloc = stereo_anchor_bank_.try_relocalize(
                state, timestamp,
                latest_stereo_img0_, latest_stereo_img1_,
                latest_stereo_cid0_, latest_stereo_cid1_,
                frame_omega_rps, query_stride,
                latest_stereo_already_clahe_
            );

            const bool strong_handheld_match =
                settled_for_anchor
                    ? (reloc.anchor_is_pinned || reloc.num_stereo_inliers >= 7)
                    : ((reloc.anchor_is_pinned || reloc.num_stereo_inliers >= 9) &&
                       reloc.num_inliers >= 18 &&
                       reloc.num_stereo_inliers >= 8 &&
                       reloc.reproj_rmse_px <= 2.15);

            if (reloc.valid && strong_handheld_match) {
                matched_existing_anchor = true;
                if (reloc.dp_G.norm() > 0.005 || std::abs(reloc.dyaw_rad) > (0.25 * M_PI / 180.0)) {
                    const double alpha = settled_for_anchor
                        ? (reloc.anchor_is_pinned ? 0.72 : 0.56)
                        : (reloc.anchor_is_pinned ? 0.62 : 0.46);
                    pending_anchor_dp_ = (1.0 - alpha) * pending_anchor_dp_ + alpha * reloc.dp_G;
                    const double dyaw_diff = wrap_angle_pi(reloc.dyaw_rad - pending_anchor_dyaw_);
                    pending_anchor_dyaw_ = wrap_angle_pi(pending_anchor_dyaw_ + alpha * dyaw_diff);
                } else {
                    pending_anchor_dp_ *= 0.45;
                    pending_anchor_dyaw_ *= 0.45;
                }

                // If stereo 6-DOF anchor match shows >1.0 deg Roll/Pitch drift while settled, gently trim 2-DOF tilt
                // toward the stereo anchor's global gravity vector (verified against current IMU accelerometer!)
                if (settled_for_anchor && reloc.tilt_diff_deg > 1.0 && frame_omega_rps <= 0.16 && has_a_mean_frame && frame_alin_mps2 <= 0.40) {
                    const Eigen::Vector3d g_I_pnp = reloc.R_GtoI_opt.col(2);
                    const Eigen::Vector3d g_I_imu = a_mean_frame_saved.normalized();
                    const double imu_pnp_agree_deg = std::acos(std::clamp(g_I_pnp.dot(g_I_imu), -1.0, 1.0)) * (180.0 / M_PI);
                    if (imu_pnp_agree_deg <= 3.8) {
                        Eigen::Matrix3d R_tilt_reloc = Eigen::Matrix3d::Identity();
                        if (apply_gravity_tilt_trim_on_state(state, g_I_pnp * params.gravity.norm(), 0.35, 0.28, 0.65, R_tilt_reloc)) {
                            auto rot_cov_3 = [&](int idx) {
                                if (idx >= 0 && idx + 3 <= state->_Cov.rows()) {
                                    state->_Cov.middleRows(idx, 3) = R_tilt_reloc * state->_Cov.middleRows(idx, 3);
                                    state->_Cov.middleCols(idx, 3) = state->_Cov.middleCols(idx, 3) * R_tilt_reloc.transpose();
                                }
                            };
                            const int imu_id_rc = state->_imu->id();
                            rot_cov_3(imu_id_rc + 3);
                            rot_cov_3(imu_id_rc + 6);
                            for (const auto& kv_c : state->_clones_IMU) {
                                if (kv_c.second != nullptr) rot_cov_3(kv_c.second->id() + 3);
                            }
                            for (const auto& kv_f : state->_features_SLAM) {
                                Landmark* lm = kv_f.second;
                                if (lm != nullptr && lm->_feat_representation == LandmarkRepresentation::Representation::GLOBAL_3D) {
                                    rot_cov_3(lm->id());
                                }
                            }
                        }
                    }
                }
            }

            if (pending_anchor_dp_.norm() > 4e-4 || std::abs(pending_anchor_dyaw_) > 1e-4) {
                const double gain = settled_for_anchor ? ((recovery_count > 0) ? 0.34 : 0.24) : 0.16;
                const double max_pos_step_m = settled_for_anchor
                    ? std::clamp(0.20 * pending_anchor_dp_.norm(), 0.014, 0.036)
                    : std::clamp(0.15 * pending_anchor_dp_.norm(), 0.008, 0.025);
                const double max_yaw_step_r = (settled_for_anchor ? 1.35 : 0.85) * (M_PI / 180.0);

                Eigen::Vector3d step_dp = gain * pending_anchor_dp_;
                if (step_dp.norm() > max_pos_step_m) {
                    step_dp *= (max_pos_step_m / step_dp.norm());
                }
                const double step_dyaw = std::clamp(gain * pending_anchor_dyaw_, -max_yaw_step_r, max_yaw_step_r);

                apply_se2_z_gauge_step(step_dp, step_dyaw);
                pending_anchor_dp_ -= step_dp;
                pending_anchor_dyaw_ = wrap_angle_pi(pending_anchor_dyaw_ - step_dyaw);
                if (settled_for_anchor && pending_anchor_dp_.norm() > 0.008 && !zupt_active) {
                    Eigen::Matrix<double, 16, 1> iv_r = state->_imu->value();
                    iv_r.block<3, 1>(7, 0) *= 0.35;
                    state->_imu->set_value(iv_r);
                    if (state->_options.do_fej) {
                        Eigen::Matrix<double, 16, 1> if_r = state->_imu->fej();
                        if_r.block<3, 1>(7, 0) = iv_r.block<3, 1>(7, 0);
                        state->_imu->set_fej(if_r);
                    }
                }
                last_good_pos = state->_imu->pos();
            }
        }

        const bool is_relaxing = matched_existing_anchor ||
                                 (pending_anchor_dp_.norm() > 0.012) ||
                                 (std::abs(pending_anchor_dyaw_) > 0.012);
        stereo_anchor_bank_.try_add_anchor(
            state, timestamp, startup_time,
            latest_stereo_img0_, latest_stereo_img1_,
            latest_stereo_cid0_, latest_stereo_cid1_,
            frame_omega_rps, num_post_slam, is_relaxing,
            latest_stereo_already_clahe_
        );
    }

    if(accepted_visual >= 3) {
        consecutive_blind_frames = 0;
        consecutive_sparse_visual_frames = 0;
        if(post_blind_reacq_frames > 0) post_blind_reacq_frames--;
    } else if(accepted_visual > 0) {
        consecutive_blind_frames = 0;
        if(!zupt_active) consecutive_sparse_visual_frames++;
        if(post_blind_reacq_frames > 0 && (int)state->_features_SLAM.size() > 3) post_blind_reacq_frames--;
    } else if(!zupt_active) {
        consecutive_blind_frames++;
        consecutive_sparse_visual_frames++;
    }
    if(state->_options.max_slam_features > 0 && (timestamp - startup_time) >= params.dt_slam_delay) {
        if((int)state->_features_SLAM.size() >= 4) {
            consecutive_no_slam_frames = 0;
        } else if(!zupt_active) {
            consecutive_no_slam_frames++;
        }
    }

    //===================================================================================
    // Update our visualization feature set, and clean up the old features
    //===================================================================================

    good_features_MSCKF.clear();
    for(Feature* feat : featsup_MSCKF) {
        good_features_MSCKF.push_back(feat->p_FinG);
        feat->to_delete = true;
    }

    trackFEATS->get_feature_database()->cleanup();
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup();
    }

    //===================================================================================
    // Cleanup, marginalize out what we don't need any more...
    //===================================================================================

    {
        __ZoneScopedN("marginalize");
        updaterSLAM->change_anchors(state);

        if((int)state->_clones_IMU.size() > state->_options.max_clone_size) {
            trackFEATS->get_feature_database()->cleanup_measurements(state->margtimestep());
            if(trackARUCO != nullptr) {
                trackARUCO->get_feature_database()->cleanup_measurements(state->margtimestep());
            }
            StateHelper::marginalize_old_clone(state);
        }

        if(state->_options.do_calib_camera_intrinsics) {
            __ZoneScopedN("do_calib_camera_intrinsics");
            std::map<size_t, Eigen::VectorXd> cameranew_calib;
            std::map<size_t, bool> cameranew_fisheye;
            for(int i=0; i<state->_options.num_cameras; i++) {
                Vec* calib = state->_cam_intrinsics.at(i);
                bool isfish = state->_cam_intrinsics_model.at(i);
                cameranew_calib.insert({i,calib->value()});
                cameranew_fisheye.insert({i,isfish});
            }
            trackFEATS->set_calibration(cameranew_calib, cameranew_fisheye, true);
            if(trackARUCO != nullptr) {
                trackARUCO->set_calibration(cameranew_calib, cameranew_fisheye, true);
            }
        }
        rT7 = GET_TIMING;
    }

    //===================================================================================
    // Lockout & Blind-Outage Divergence Watchdog (Soft Sliding-Window Self-Healing)
    //===================================================================================
    if(params.use_watchdog_reset) {
        const bool finite_ok = state->_imu->pos().allFinite() &&
                               state->_imu->vel().allFinite() &&
                               state->_imu->quat().allFinite();
        const double cur_speed = finite_ok ? state->_imu->vel().norm() : 1e9;
        const double blind_dt = (last_good_update_time > 0.0) ? (timestamp - last_good_update_time) : 0.0;
        const double blind_disp = finite_ok ? (state->_imu->pos() - last_good_pos).norm() : 1e9;

        if(!finite_ok) {
            recover_sliding_window(timestamp, "non-finite filter state");
        } else if(accepted_visual > 0 && cur_speed < 15.0 && post_blind_reacq_frames == 0 && !(is_uvc_rig && blind_dt > 1.8 && blind_disp > 3.00)) {
            consecutive_lockout_frames = 0;
            last_good_update_time = timestamp;
            last_good_pos = state->_imu->pos();
            if(accepted_visual >= 2) {
                if(state->_imu->bias_g().allFinite() && state->_imu->bias_g().norm() < 0.20) {
                    last_good_bg = state->_imu->bias_g();
                }
                if(state->_imu->bias_a().allFinite() && state->_imu->bias_a().norm() < 0.60) {
                    last_good_ba = state->_imu->bias_a();
                }
            }
        } else if(!zupt_active) {
            const bool window_full = (int)state->_clones_IMU.size() >= state->_options.max_clone_size;
            if(window_full && accepted_visual == 0 && active_db_tracks >= 12 && attempted_visual >= 6) {
                consecutive_lockout_frames++;
            } else if(accepted_visual > 0) {
                consecutive_lockout_frames = 0;
            }
            const bool cooldown_ok = (last_recovery_time < 0.0) || ((timestamp - last_recovery_time) >= 1.2);

            if(cooldown_ok) {
                if(consecutive_lockout_frames >= 4 && blind_dt > 0.60 && (cur_speed > 3.50 || blind_disp > 1.80)) {
                    recover_sliding_window(timestamp, "chi2 lockout spiral after low-texture interval");
                } else if(blind_dt > 1.8 && (cur_speed > 5.00 || blind_disp > 3.00)) {
                    recover_sliding_window(timestamp, "prolonged visual outage velocity runaway");
                }
            }
        }
    }

    double time_track       = GET_TIME_DIFF(rT2, rT1);
    double time_prop        = GET_TIME_DIFF(rT3, rT2);
    double time_msckf       = GET_TIME_DIFF(rT4, rT3);
    double time_slam_update = GET_TIME_DIFF(rT5, rT4);
    double time_slam_delay  = GET_TIME_DIFF(rT6, rT5);
    double time_marg        = GET_TIME_DIFF(rT7, rT6);
    double time_total       = GET_TIME_DIFF(rT7, rT1);

#ifndef NDEBUG
    printf(BLUE "[TIME]: %.4f ms for tracking\n" RESET, time_track);
    printf(BLUE "[TIME]: %.4f ms for propagation\n" RESET, time_prop);
    printf(BLUE "[TIME]: %.4f ms for MSCKF update (%d features)\n" RESET, time_msckf, (int)featsup_MSCKF.size());
    if(state->_options.max_slam_features > 0) {
        printf(BLUE "[TIME]: %.4f ms for SLAM update (%d feats)\n" RESET, time_slam_update, (int)feats_slam_UPDATE.size());
        printf(BLUE "[TIME]: %.4f ms for SLAM delayed init (%d feats)\n" RESET, time_slam_delay, (int)feats_slam_DELAYED.size());
    }
    printf(BLUE "[TIME]: %.4f ms for marginalization (%d clones in state)\n" RESET, time_marg, (int)state->_clones_IMU.size());
    printf(BLUE "[TIME]: %.4f ms for total\n" RESET, time_total);
#endif

    total_images++;
    total_tracking_time += time_track;
    total_filter_time += (time_total - time_track);
    total_frame_time += time_total;

    if(params.record_timing_information && of_statistics.is_open()) {
        of_statistics << std::fixed << std::setprecision(4);
        of_statistics << state->_timestamp << ",";
        of_statistics << std::fixed << std::setprecision(4);
        of_statistics << time_track << "," << time_prop << "," << time_msckf << ",";
        if(state->_options.max_slam_features > 0) {
            of_statistics << time_slam_update << "," << time_slam_delay << ",";
        }
        of_statistics << time_marg << "," << time_total << std::endl;
        of_statistics.flush();
    }

    if(timelastupdate != -1 && state->_clones_IMU.find(timelastupdate) != state->_clones_IMU.end()) {
        Eigen::Matrix<double,3,1> dx = state->_imu->pos() - state->_clones_IMU.at(timelastupdate)->pos();
        distance += dx.norm();
    }
    timelastupdate = timestamp;
}


void VioManager::recover_sliding_window(double timestamp, const char* reason) {
    if(state == nullptr || state->_imu == nullptr) return;

    Eigen::Vector3d p_new = last_good_pos.allFinite() ? last_good_pos : Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_GtoI_new = state->_imu->quat().allFinite() ? state->_imu->Rot() : Eigen::Matrix3d::Identity();
    Eigen::Vector3d last_w = Eigen::Vector3d::Zero();

    const Eigen::Vector3d bg_safe = has_bias_anchor_ ? bias_anchor_bg_ : last_good_bg;
    const Eigen::Vector3d ba_safe = has_bias_anchor_ ? bias_anchor_ba_ : last_good_ba;

    const auto &imu_buf = propagator->get_imu_data();
    const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
    const double t_imu_end = timestamp + t_off;
    const double t_imu_start = t_imu_end - 0.15;

    Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
    int n_imu = 0;
    for(auto it = imu_buf.rbegin(); it != imu_buf.rend(); ++it) {
        if(it->timestamp > t_imu_end + 0.01) continue;
        if(it->timestamp < t_imu_start) break;
        w_sum += it->wm;
        a_sum += it->am;
        n_imu++;
    }
    if(n_imu > 0) {
        Eigen::Vector3d w_mean = w_sum / static_cast<double>(n_imu);
        last_w = w_mean - bg_safe;
        Eigen::Vector3d a_corr = (a_sum / static_cast<double>(n_imu)) - ba_safe;
        const double a_norm = a_corr.norm();
        const double g_norm = params.gravity.norm();
        if(std::abs(a_norm - g_norm) < 1.2 && last_w.norm() < 1.5 && a_norm > 1e-3) {
            Eigen::Vector3d g_in_I_meas = a_corr / a_norm;
            Eigen::Vector3d g_in_I_pred = R_GtoI_new.col(2);
            Eigen::Vector3d axis = g_in_I_pred.cross(g_in_I_meas);
            double sin_a = axis.norm();
            double cos_a = std::clamp(g_in_I_pred.dot(g_in_I_meas), -1.0, 1.0);
            if(sin_a > 1e-6) {
                Eigen::Vector3d rot_vec = (axis / sin_a) * std::atan2(sin_a, cos_a);
                R_GtoI_new = exp_so3(-rot_vec) * R_GtoI_new;
            }
        }
    }

    const double prev_speed = state->_imu->vel().allFinite() ? state->_imu->vel().norm() : 0.0;
    const double snap_m = state->_imu->pos().allFinite() ? (state->_imu->pos() - p_new).norm() : 0.0;
    last_recovery_pre_speed = prev_speed;
    last_recovery_snap_m = snap_m;

    Eigen::Matrix<double, 16, 1> new_imu_val;
    new_imu_val.block<4, 1>(0, 0)  = rot_2_quat(R_GtoI_new);
    new_imu_val.block<3, 1>(4, 0)  = p_new;
    new_imu_val.block<3, 1>(7, 0)  = Eigen::Vector3d::Zero();
    new_imu_val.block<3, 1>(10, 0) = bg_safe;
    new_imu_val.block<3, 1>(13, 0) = ba_safe;

    const double old_v = state->_imu->vel().allFinite() ? state->_imu->vel().norm() : -1.0;
    StateHelper::reset_sliding_window_and_imu_cov(state, new_imu_val, timestamp, last_w);

    if(trackFEATS != nullptr) {
        trackFEATS->get_feature_database()->cleanup_measurements(timestamp);
    }
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup_measurements(timestamp);
    }

    consecutive_lockout_frames = 0;
    consecutive_blind_frames = 0;
    consecutive_sparse_visual_frames = 0;
    consecutive_no_slam_frames = 0;
    post_blind_reacq_frames = 0;
    pending_anchor_dp_.setZero();
    pending_anchor_dyaw_ = 0.0;
    {
        RotJumpGuardCtx& rg = get_rot_guard(state, startup_time);
        rg.had_rot_starvation = false;
        rg.ramp_frames = 0;
        rg.low_slam_streak = 0;
        rg.reacq_ramp_frames = 0;
        rg.coldstart_anchor_pos = p_new;
    }
    recovery_count++;
    did_recover_this_frame = true;
    last_recovery_reason = (reason != nullptr) ? reason : "watchdog_reset";
    last_recovery_time = timestamp;
    last_good_update_time = timestamp;
    last_good_pos = p_new;
    timelastupdate = timestamp;

    printf(YELLOW "[RECOVERY #%d @ %.2fs]: %s (|v|=%.2f m/s -> 0, snap=%.3fm, re-anchored at [%+.3f, %+.3f, %+.3f]m)\n" RESET,
           recovery_count, timestamp, reason, old_v, snap_m, p_new.x(), p_new.y(), p_new.z());
}
