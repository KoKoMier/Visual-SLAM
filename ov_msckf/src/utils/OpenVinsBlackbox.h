#ifndef OV_MSCKF_OPENVINS_BLACKBOX_H
#define OV_MSCKF_OPENVINS_BLACKBOX_H

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include <Eigen/Dense>
#include <Eigen/SVD>

#include "core/VioManager.h"
#include "state/StateHelper.h"
#include "utils/quat_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace ov_blackbox {

inline void ensure_dir(const std::string& path) {
    if (path.empty()) return;
#ifdef _WIN32
    CreateDirectoryA(path.c_str(), NULL);
#else
    ::mkdir(path.c_str(), 0755);
#endif
}

inline void ensure_dir_recursive(const std::string& path) {
    std::string norm = path;
    for (char& c : norm) {
        if (c == '\\') c = '/';
    }
    std::string cur;
    for (size_t i = 0; i < norm.size(); ++i) {
        cur.push_back(norm[i]);
        if (norm[i] == '/' && cur.size() > 3) {
            ensure_dir(cur);
        }
    }
    ensure_dir(norm);
}

inline Eigen::Vector3d rot_wb_to_rpy_deg(const Eigen::Matrix3d& R_wb) {
    const double rad2deg = 180.0 / M_PI;
    double roll  = std::atan2(R_wb(2, 1), R_wb(2, 2)) * rad2deg;
    double pitch = std::asin(std::clamp(-R_wb(2, 0), -1.0, 1.0)) * rad2deg;
    double yaw   = std::atan2(R_wb(1, 0), R_wb(0, 0)) * rad2deg;
    return Eigen::Vector3d(roll, pitch, yaw);
}

inline double so3_geodesic_deg(const Eigen::Matrix3d& R1, const Eigen::Matrix3d& R2) {
    Eigen::Matrix3d dR = R1 * R2.transpose();
    double cos_ang = std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cos_ang) * (180.0 / M_PI);
}

struct StatsSummary {
    double rmse = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double max_val = 0.0;
    double min_val = 0.0;
};

inline StatsSummary compute_stats(const std::vector<double>& vals) {
    StatsSummary s;
    if (vals.empty()) return s;
    std::vector<double> sorted = vals;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0, sq_sum = 0.0;
    for (double v : sorted) {
        sum += v;
        sq_sum += v * v;
    }
    const size_t n = sorted.size();
    s.mean = sum / static_cast<double>(n);
    s.rmse = std::sqrt(sq_sum / static_cast<double>(n));
    s.min_val = sorted.front();
    s.max_val = sorted.back();
    s.median = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    size_t idx95 = std::min(n - 1, static_cast<size_t>(std::floor(0.95 * static_cast<double>(n - 1))));
    s.p95 = sorted[idx95];
    return s;
}

// Umeyama 3D alignment: aligns est_pts to gt_pts via p_aligned = scale * R * p_est + t
inline std::vector<double> compute_umeyama_errors(
    const std::vector<Eigen::Vector3d>& est_pts,
    const std::vector<Eigen::Vector3d>& gt_pts,
    bool estimate_scale,
    double& out_scale
) {
    out_scale = 1.0;
    const size_t n = std::min(est_pts.size(), gt_pts.size());
    std::vector<double> errs;
    if (n < 3) return errs;

    Eigen::Vector3d mu_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_gt  = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < n; ++i) {
        mu_est += est_pts[i];
        mu_gt  += gt_pts[i];
    }
    mu_est /= static_cast<double>(n);
    mu_gt  /= static_cast<double>(n);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    double var_est = 0.0;
    for (size_t i = 0; i < n; ++i) {
        Eigen::Vector3d de = est_pts[i] - mu_est;
        Eigen::Vector3d dg = gt_pts[i]  - mu_gt;
        cov += dg * de.transpose();
        var_est += de.squaredNorm();
    }
    cov /= static_cast<double>(n);
    var_est /= static_cast<double>(n);

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Vector3d S_diag = Eigen::Vector3d::Ones();
    if ((U * V.transpose()).determinant() < 0.0) {
        S_diag(2) = -1.0;
    }
    Eigen::Matrix3d R = U * S_diag.asDiagonal() * V.transpose();
    if (estimate_scale && var_est > 1e-12) {
        out_scale = (svd.singularValues().dot(S_diag)) / var_est;
    }
    Eigen::Vector3d t = mu_gt - out_scale * (R * mu_est);

    errs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        Eigen::Vector3d p_al = out_scale * (R * est_pts[i]) + t;
        errs.push_back((p_al - gt_pts[i]).norm());
    }
    return errs;
}

class OpenVinsBlackboxLogger {
public:
    OpenVinsBlackboxLogger(const std::string& base_output_dir, const std::string& mode_tag, const std::string& dataset_name = "")
        : mode_tag_(mode_tag), dataset_name_(dataset_name) {
        for (char& c : dataset_name_) {
            if (c == '\\') c = '/';
            else if (static_cast<unsigned char>(c) >= 0x80) c = '_';
        }
        std::time_t now_c = std::time(nullptr);
        std::tm tm_buf{};
#ifdef _WIN32
        localtime_s(&tm_buf, &now_c);
#else
        localtime_r(&now_c, &tm_buf);
#endif
        char ts_str[32];
        char iso_str[32];
        std::strftime(ts_str, sizeof(ts_str), "%Y%m%d_%H%M%S", &tm_buf);
        std::strftime(iso_str, sizeof(iso_str), "%Y-%m-%dT%H:%M:%S", &tm_buf);
        start_time_iso_ = iso_str;

        base_dir_ = base_output_dir + "/blackbox_logs";
        run_id_ = std::string("run_") + ts_str + "_" + mode_tag_;
        run_dir_ = base_dir_ + "/" + run_id_;
        ensure_dir_recursive(run_dir_);

        csv_path_ = run_dir_ + "/frames.csv";
        events_path_ = run_dir_ + "/events.jsonl";
        summary_path_ = run_dir_ + "/summary.json";
        report_path_ = run_dir_ + "/report.md";
        index_path_ = base_dir_ + "/history_index.jsonl";

        fp_csv_ = std::fopen(csv_path_.c_str(), "w");
        if (fp_csv_) {
            std::fprintf(
                fp_csv_,
                "frame_idx,timestamp_s,rel_time_s,dt_s,state,"
                "est_px_m,est_py_m,est_pz_m,est_qx,est_qy,est_qz,est_qw,"
                "est_roll_deg,est_pitch_deg,est_yaw_deg,"
                "est_vx_mps,est_vy_mps,est_vz_mps,est_speed_mps,step_dist_m,est_travel_m,"
                "bg_x_rads,bg_y_rads,bg_z_rads,ba_x_mps2,ba_y_mps2,ba_z_mps2,calib_dt_ms,pos_std_m,"
                "num_clones,num_slam_feats,num_msckf_good,imu_samples_frame,raw_acc_norm_mps2,raw_gyro_degs,"
                "proc_ms,inst_fps,"
                "has_gt,gt_px_m,gt_py_m,gt_pz_m,gt_roll_deg,gt_pitch_deg,gt_yaw_deg,"
                "gt_vx_mps,gt_vy_mps,gt_vz_mps,gt_speed_mps,gt_travel_m,"
                "err_dx_m,err_dy_m,err_dz_m,err_3d_m,err_rot_deg,err_vel_mps\n"
            );
            std::fflush(fp_csv_);
        }

        fp_events_ = std::fopen(events_path_.c_str(), "w");
        char start_msg[512];
        std::snprintf(start_msg, sizeof(start_msg),
                      "{\"event\":\"run_start\",\"run_id\":\"%s\",\"mode\":\"%s\",\"dataset\":\"%s\",\"start_time\":\"%s\"}",
                      run_id_.c_str(), mode_tag_.c_str(), dataset_name_.c_str(), start_time_iso_.c_str());
        write_event_line(start_msg);
        std::printf("[Blackbox] Recording -> %s\n", run_dir_.c_str());
    }

    ~OpenVinsBlackboxLogger() {
        close();
    }

    const std::string& run_dir() const { return run_dir_; }
    const std::string& run_id() const { return run_id_; }

    void log_frame(
        int frame_idx,
        double timestamp_s,
        ov_msckf::VioManager& sys,
        double proc_ms,
        int imu_samples_frame,
        const Eigen::Vector3d& last_raw_acc,
        const Eigen::Vector3d& last_raw_gyro,
        bool has_gt,
        const Eigen::Matrix<double, 17, 1>& gt_imustate
    ) {
        if (!has_first_ts_) {
            first_ts_ = timestamp_s;
            prev_ts_ = timestamp_s;
            has_first_ts_ = true;
        }
        double rel_t = timestamp_s - first_ts_;
        double dt_s = std::max(0.0, timestamp_s - prev_ts_);
        prev_ts_ = timestamp_s;
        frame_count_++;

        ov_msckf::State* st = sys.get_state();
        bool is_init = sys.initialized();
        bool is_zupt = is_init && sys.is_zupt_active();
        bool is_watchdog_reset = is_init && (sys.is_recovery_frame() || sys.get_recovery_count() > prev_sys_recovery_count_);
        if (is_zupt) zupt_frame_count_++;
        if (is_watchdog_reset) {
            watchdog_reset_count_++;
            prev_sys_recovery_count_ = sys.get_recovery_count();
        }
        std::string state_str = !is_init ? "INITIALIZING" : (is_watchdog_reset ? "WATCHDOG_RESET" : (is_zupt ? "ZUPT" : "TRACKING"));

        Eigen::Vector3d est_p = st->_imu->pos();
        Eigen::Vector4d est_q = st->_imu->quat(); // JPL [qx, qy, qz, qw]
        Eigen::Matrix3d R_GtoI_est = st->_imu->Rot();
        Eigen::Matrix3d R_ItoG_est = R_GtoI_est.transpose();
        Eigen::Vector3d est_rpy = rot_wb_to_rpy_deg(R_ItoG_est);
        Eigen::Vector3d est_v = st->_imu->vel();
        double est_speed = est_v.norm();
        Eigen::Vector3d bg = st->_imu->bias_g();
        Eigen::Vector3d ba = st->_imu->bias_a();
        double calib_dt_ms = st->_calib_dt_CAMtoIMU->value()(0) * 1000.0;

        double pos_std_m = 0.0;
        if (is_init) {
            std::vector<ov_type::Type*> order = {st->_imu};
            Eigen::MatrixXd P_imu = ov_msckf::StateHelper::get_marginal_covariance(st, order);
            if (P_imu.rows() >= 6 && P_imu.cols() >= 6) {
                double tr_p = std::max(0.0, P_imu.block<3, 3>(3, 3).trace());
                pos_std_m = std::sqrt(tr_p / 3.0);
            }
        }

        double step_dist = 0.0;
        if (is_init) {
            if (is_watchdog_reset) {
                const double raw_snap = has_prev_est_pos_ ? (est_p - prev_est_pos_).norm() : sys.get_last_recovery_snap_m();
                char rev[384];
                std::snprintf(
                    rev, sizeof(rev),
                    "{\"event\":\"watchdog_reset\",\"recovery_idx\":%d,\"frame_idx\":%d,\"rel_time_s\":%.4f,"
                    "\"snap_dist_m\":%.5f,\"pre_speed_mps\":%.4f,\"reason\":\"%s\"}",
                    watchdog_reset_count_, frame_idx, rel_t, raw_snap,
                    sys.get_last_recovery_pre_speed(), sys.get_last_recovery_reason().c_str()
                );
                write_event_line(rev);
                step_dist = 0.0;
            } else if (has_prev_est_pos_) {
                step_dist = (est_p - prev_est_pos_).norm();
                if (step_dist < 5.0) est_travel_m_ += step_dist;
            }
            prev_est_pos_ = est_p;
            has_prev_est_pos_ = true;
        }

        proc_ms_vec_.push_back(proc_ms);
        if (!was_init_) {
            pre_init_cpu_ms_ += proc_ms;
        }

        if (is_init && !was_init_) {
            was_init_ = true;
            init_frame_idx_ = frame_idx;
            init_wait_s_ = rel_t;
            init_trigger_ms_ = proc_ms;
            char ev[320];
            std::snprintf(ev, sizeof(ev),
                          "{\"event\":\"vio_initialized\",\"frame_idx\":%d,\"rel_time_s\":%.4f,\"init_cpu_ms\":%.3f,\"trigger_frame_ms\":%.3f}",
                          frame_idx, rel_t, pre_init_cpu_ms_, init_trigger_ms_);
            write_event_line(ev);
        }

        int num_clones = static_cast<int>(st->_clones_IMU.size());
        int num_slam = static_cast<int>(st->_features_SLAM.size());
        int num_msckf = static_cast<int>(sys.get_good_features_MSCKF().size());
        double acc_norm = last_raw_acc.norm();
        double gyro_degs = last_raw_gyro.norm() * (180.0 / M_PI);
        double inst_fps = 1000.0 / std::max(0.2, proc_ms);

        Eigen::Vector3d gt_p = Eigen::Vector3d::Zero();
        Eigen::Vector3d gt_rpy = Eigen::Vector3d::Zero();
        Eigen::Vector3d gt_v = Eigen::Vector3d::Zero();
        double gt_speed = 0.0;
        Eigen::Vector3d err_d = Eigen::Vector3d::Zero();
        double err_3d = 0.0;
        double err_rot = 0.0;
        double err_vel = 0.0;

        if (has_gt) {
            Eigen::Vector4d gt_q = gt_imustate.block<4, 1>(1, 0);
            gt_p = gt_imustate.block<3, 1>(5, 0);
            gt_v = gt_imustate.block<3, 1>(8, 0);
            gt_speed = gt_v.norm();
            Eigen::Matrix3d R_GtoI_gt = ov_core::quat_2_Rot(gt_q);
            gt_rpy = rot_wb_to_rpy_deg(R_GtoI_gt.transpose());
            last_gt_bg_ = gt_imustate.block<3, 1>(11, 0);
            last_gt_ba_ = gt_imustate.block<3, 1>(14, 0);
            last_est_bg_ = bg;
            last_est_ba_ = ba;
            has_final_bias_gt_ = true;

            if (is_init) {
                if (has_prev_gt_pos_) {
                    double d_gt = (gt_p - prev_gt_pos_).norm();
                    if (d_gt < 5.0) gt_travel_m_ += d_gt;
                }
                prev_gt_pos_ = gt_p;
                has_prev_gt_pos_ = true;

                if (!has_origin_offset_) {
                    // 4-DoF gravity-preserving gauge alignment (removes only unobservable global compass yaw & origin, preserving roll/pitch tilt error)
                    Eigen::Matrix3d M = R_GtoI_est.transpose() * R_GtoI_gt;
                    double dyaw = std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));
                    double cy = std::cos(dyaw), sy = std::sin(dyaw);
                    R_Ggt_to_Gest_yaw_ << cy, -sy, 0.0,
                                          sy,  cy, 0.0,
                                          0.0, 0.0, 1.0;
                    gt_origin_p0_ = gt_p;
                    est_origin_p0_ = est_p;
                    init_yaw_align_deg_ = dyaw * (180.0 / M_PI);
                    has_origin_offset_ = true;
                }
                Eigen::Vector3d gt_aligned = R_Ggt_to_Gest_yaw_ * (gt_p - gt_origin_p0_) + est_origin_p0_;
                Eigen::Vector3d gt_v_aligned = R_Ggt_to_Gest_yaw_ * gt_v;
                Eigen::Matrix3d R_Gest_to_I_gt = R_GtoI_gt * R_Ggt_to_Gest_yaw_.transpose();
                err_d = est_p - gt_aligned;
                err_3d = err_d.norm();
                err_rot = so3_geodesic_deg(R_GtoI_est, R_Gest_to_I_gt);
                err_vel = (est_v - gt_v_aligned).norm();

                est_pts_valid_.push_back(est_p);
                gt_pts_valid_.push_back(gt_aligned);
                raw_ate_vec_.push_back(err_3d);
                rot_err_vec_.push_back(err_rot);
                vel_err_vec_.push_back(err_vel);

                if (err_3d > 0.50 && !warned_drift_) {
                    warned_drift_ = true;
                    char ev[256];
                    std::snprintf(ev, sizeof(ev),
                                  "{\"event\":\"drift_exceeded_0.5m\",\"frame_idx\":%d,\"rel_time_s\":%.3f,\"err_3d_m\":%.4f}",
                                  frame_idx, rel_t, err_3d);
                    write_event_line(ev);
                }
            }
        }

        if (fp_csv_) {
            std::fprintf(
                fp_csv_,
                "%d,%.6f,%.4f,%.4f,%s,"
                "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                "%.3f,%.3f,%.3f,"
                "%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,"
                "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.5f,"
                "%d,%d,%d,%d,%.4f,%.3f,"
                "%.3f,%.2f,"
                "%d,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,"
                "%.5f,%.5f,%.5f,%.5f,%.4f,"
                "%.6f,%.6f,%.6f,%.6f,%.4f,%.5f\n",
                frame_idx, timestamp_s, rel_t, dt_s, state_str.c_str(),
                est_p.x(), est_p.y(), est_p.z(), est_q(0), est_q(1), est_q(2), est_q(3),
                est_rpy.x(), est_rpy.y(), est_rpy.z(),
                est_v.x(), est_v.y(), est_v.z(), est_speed, step_dist, est_travel_m_,
                bg.x(), bg.y(), bg.z(), ba.x(), ba.y(), ba.z(), calib_dt_ms, pos_std_m,
                num_clones, num_slam, num_msckf, imu_samples_frame, acc_norm, gyro_degs,
                proc_ms, inst_fps,
                has_gt ? 1 : 0, gt_p.x(), gt_p.y(), gt_p.z(), gt_rpy.x(), gt_rpy.y(), gt_rpy.z(),
                gt_v.x(), gt_v.y(), gt_v.z(), gt_speed, gt_travel_m_,
                err_d.x(), err_d.y(), err_d.z(), err_3d, err_rot, err_vel
            );
            std::fflush(fp_csv_);
        }

        if (frame_count_ % 100 == 0) {
            write_summary_and_report(false);
        }
    }

    void close() {
        if (closed_) return;
        closed_ = true;
        write_summary_and_report(true);

        char end_ev[384];
        StatsSummary raw_s = compute_stats(raw_ate_vec_);
        StatsSummary ms_s  = compute_stats(proc_ms_vec_);
        std::snprintf(end_ev, sizeof(end_ev),
                      "{\"event\":\"run_finished\",\"frames\":%d,\"raw_ate_rmse_m\":%.5f,\"avg_ms\":%.3f}",
                      frame_count_, raw_s.rmse, ms_s.mean);
        write_event_line(end_ev);

        if (fp_csv_) { std::fclose(fp_csv_); fp_csv_ = nullptr; }
        if (fp_events_) { std::fclose(fp_events_); fp_events_ = nullptr; }
    }

private:
    void write_event_line(const std::string& json_line) {
        if (fp_events_) {
            std::fprintf(fp_events_, "%s\n", json_line.c_str());
            std::fflush(fp_events_);
        }
    }

    void write_summary_and_report(bool is_final) {
        StatsSummary raw_s = compute_stats(raw_ate_vec_);
        StatsSummary rot_s = compute_stats(rot_err_vec_);
        StatsSummary vel_s = compute_stats(vel_err_vec_);
        StatsSummary ms_s  = compute_stats(proc_ms_vec_);

        double dummy_s1 = 1.0, sim3_scale = 1.0;
        std::vector<double> se3_errs = compute_umeyama_errors(est_pts_valid_, gt_pts_valid_, false, dummy_s1);
        std::vector<double> sim3_errs = compute_umeyama_errors(est_pts_valid_, gt_pts_valid_, true, sim3_scale);
        StatsSummary se3_s  = compute_stats(se3_errs);
        StatsSummary sim3_s = compute_stats(sim3_errs);

        double duration_s = has_first_ts_ ? std::max(0.0, prev_ts_ - first_ts_) : 0.0;
        double avg_fps = (ms_s.mean > 1e-6) ? (1000.0 / ms_s.mean) : 0.0;
        double drift_pct = (gt_travel_m_ > 0.1) ? (se3_s.rmse / gt_travel_m_ * 100.0) : 0.0;
        double bg_err = has_final_bias_gt_ ? (last_est_bg_ - last_gt_bg_).norm() : 0.0;
        double ba_err = has_final_bias_gt_ ? (last_est_ba_ - last_gt_ba_).norm() : 0.0;

        FILE* fj = std::fopen(summary_path_.c_str(), "w");
        if (fj) {
            std::fprintf(fj,
                "{\n"
                "  \"run_id\": \"%s\",\n"
                "  \"mode\": \"%s\",\n"
                "  \"dataset\": \"%s\",\n"
                "  \"start_time\": \"%s\",\n"
                "  \"is_final\": %s,\n"
                "  \"total_frames\": %d,\n"
                "  \"evaluated_gt_frames\": %zu,\n"
                "  \"zupt_frames\": %d,\n"
                "  \"watchdog_resets\": %d,\n"
                "  \"init_frame_idx\": %d,\n"
                "  \"init_wait_s\": %.4f,\n"
                "  \"init_cpu_ms\": %.3f,\n"
                "  \"init_trigger_frame_ms\": %.3f,\n"
                "  \"init_yaw_align_deg\": %.3f,\n"
                "  \"duration_s\": %.3f,\n"
                "  \"est_travel_m\": %.4f,\n"
                "  \"gt_travel_m\": %.4f,\n"
                "  \"raw_ate_rmse_m\": %.6f,\n"
                "  \"raw_ate_mean_m\": %.6f,\n"
                "  \"raw_ate_median_m\": %.6f,\n"
                "  \"raw_ate_p95_m\": %.6f,\n"
                "  \"raw_ate_max_m\": %.6f,\n"
                "  \"se3_ate_rmse_m\": %.6f,\n"
                "  \"se3_ate_mean_m\": %.6f,\n"
                "  \"se3_ate_median_m\": %.6f,\n"
                "  \"se3_ate_max_m\": %.6f,\n"
                "  \"sim3_ate_rmse_m\": %.6f,\n"
                "  \"sim3_scale_factor\": %.6f,\n"
                "  \"drift_percent_se3\": %.4f,\n"
                "  \"rot_rmse_deg\": %.4f,\n"
                "  \"rot_mean_deg\": %.4f,\n"
                "  \"rot_max_deg\": %.4f,\n"
                "  \"vel_rmse_mps\": %.5f,\n"
                "  \"vel_mean_mps\": %.5f,\n"
                "  \"final_bg_err_rads\": %.6f,\n"
                "  \"final_ba_err_mps2\": %.6f,\n"
                "  \"proc_mean_ms\": %.3f,\n"
                "  \"proc_median_ms\": %.3f,\n"
                "  \"proc_p95_ms\": %.3f,\n"
                "  \"proc_max_ms\": %.3f,\n"
                "  \"avg_fps\": %.2f\n"
                "}\n",
                run_id_.c_str(), mode_tag_.c_str(), dataset_name_.c_str(), start_time_iso_.c_str(),
                is_final ? "true" : "false",
                frame_count_, raw_ate_vec_.size(), zupt_frame_count_, watchdog_reset_count_, init_frame_idx_,
                init_wait_s_, pre_init_cpu_ms_, init_trigger_ms_, init_yaw_align_deg_, duration_s,
                est_travel_m_, gt_travel_m_,
                raw_s.rmse, raw_s.mean, raw_s.median, raw_s.p95, raw_s.max_val,
                se3_s.rmse, se3_s.mean, se3_s.median, se3_s.max_val,
                sim3_s.rmse, sim3_scale, drift_pct,
                rot_s.rmse, rot_s.mean, rot_s.max_val,
                vel_s.rmse, vel_s.mean,
                bg_err, ba_err,
                ms_s.mean, ms_s.median, ms_s.p95, ms_s.max_val, avg_fps
            );
            std::fclose(fj);
        }

        if (is_final) {
            FILE* fr = std::fopen(report_path_.c_str(), "w");
            if (fr) {
                std::fprintf(fr,
                    "# OpenVINS Blackbox Flight Report (`%s`)\n\n"
                    "- **Mode**: `%s`\n"
                    "- **Dataset**: `%s`\n"
                    "- **Frames / Duration**: `%d` frames (`%.2f s`, ZUPT locked: `%d` frames, Watchdog resets: `%d`)\n"
                    "- **Travel Distance**: Est `%.3f m` vs GT `%.3f m`\n\n"
                    "## Accuracy vs Ground Truth\n\n"
                    "| Metric | Value |\n"
                    "| :--- | :--- |\n"
                    "| **Raw Direct ATE RMSE** | **`%.4f m` (`%.2f cm`)** |\n"
                    "| **SE(3) Rigid ATE RMSE** | **`%.4f m` (`%.2f cm`)** |\n"
                    "| **Sim(3) Scale-Aligned ATE RMSE** | **`%.4f m` (`%.2f cm`, scale=`%.4f`)** |\n"
                    "| **Max 3D Position Error (Raw)** | `%.4f m` (`%.2f cm`) |\n"
                    "| **Relative Drift Rate (SE3 RMSE / Length)** | `%.3f%%` |\n"
                    "| **3D Orientation RMSE** | `%.3f deg` (Max `%.3f deg`) |\n"
                    "| **3D Velocity RMSE** | `%.4f m/s` |\n\n"
                    "## Real-Time Timing\n\n"
                    "- **Mean / Median Frame Time**: `%.2f ms` / `%.2f ms` (**`%.1f FPS`**)\n"
                    "- **P95 / Max Frame Time**: `%.2f ms` / `%.2f ms`\n",
                    run_id_.c_str(), mode_tag_.c_str(), dataset_name_.c_str(),
                    frame_count_, duration_s, zupt_frame_count_, watchdog_reset_count_, est_travel_m_, gt_travel_m_,
                    raw_s.rmse, raw_s.rmse * 100.0,
                    se3_s.rmse, se3_s.rmse * 100.0,
                    sim3_s.rmse, sim3_s.rmse * 100.0, sim3_scale,
                    raw_s.max_val, raw_s.max_val * 100.0,
                    drift_pct,
                    rot_s.rmse, rot_s.max_val,
                    vel_s.rmse,
                    ms_s.mean, ms_s.median, avg_fps,
                    ms_s.p95, ms_s.max_val
                );
                std::fclose(fr);
            }

            FILE* fi = std::fopen(index_path_.c_str(), "a");
            if (fi) {
                std::fprintf(fi,
                    "{\"run_id\":\"%s\",\"mode\":\"%s\",\"frames\":%d,\"zupt_frames\":%d,\"watchdog_resets\":%d,"
                    "\"est_travel_m\":%.3f,\"gt_travel_m\":%.3f,"
                    "\"raw_ate_rmse_m\":%.5f,\"se3_ate_rmse_m\":%.5f,\"sim3_scale\":%.5f,"
                    "\"rot_rmse_deg\":%.3f,\"vel_rmse_mps\":%.4f,\"avg_ms\":%.2f,\"avg_fps\":%.1f}\n",
                    run_id_.c_str(), mode_tag_.c_str(), frame_count_, zupt_frame_count_, watchdog_reset_count_,
                    est_travel_m_, gt_travel_m_,
                    raw_s.rmse, se3_s.rmse, sim3_scale, rot_s.rmse, vel_s.rmse, ms_s.mean, avg_fps
                );
                std::fclose(fi);
            }
        }
    }

    std::string base_dir_;
    std::string mode_tag_;
    std::string dataset_name_;
    std::string run_id_;
    std::string run_dir_;
    std::string start_time_iso_;

    std::string csv_path_;
    std::string events_path_;
    std::string summary_path_;
    std::string report_path_;
    std::string index_path_;

    FILE* fp_csv_ = nullptr;
    FILE* fp_events_ = nullptr;
    bool closed_ = false;

    int frame_count_ = 0;
    int zupt_frame_count_ = 0;
    int watchdog_reset_count_ = 0;
    int prev_sys_recovery_count_ = 0;
    int init_frame_idx_ = -1;
    double init_wait_s_ = 0.0;
    double pre_init_cpu_ms_ = 0.0;
    double init_trigger_ms_ = 0.0;
    double init_yaw_align_deg_ = 0.0;
    bool was_init_ = false;
    bool warned_drift_ = false;

    bool has_first_ts_ = false;
    double first_ts_ = 0.0;
    double prev_ts_ = 0.0;

    bool has_prev_est_pos_ = false;
    Eigen::Vector3d prev_est_pos_ = Eigen::Vector3d::Zero();
    double est_travel_m_ = 0.0;

    bool has_prev_gt_pos_ = false;
    Eigen::Vector3d prev_gt_pos_ = Eigen::Vector3d::Zero();
    double gt_travel_m_ = 0.0;

    bool has_origin_offset_ = false;
    Eigen::Matrix3d R_Ggt_to_Gest_yaw_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d gt_origin_p0_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d est_origin_p0_ = Eigen::Vector3d::Zero();

    bool has_final_bias_gt_ = false;
    Eigen::Vector3d last_gt_bg_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_gt_ba_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_est_bg_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_est_ba_ = Eigen::Vector3d::Zero();

    std::vector<Eigen::Vector3d> est_pts_valid_;
    std::vector<Eigen::Vector3d> gt_pts_valid_;
    std::vector<double> raw_ate_vec_;
    std::vector<double> rot_err_vec_;
    std::vector<double> vel_err_vec_;
    std::vector<double> proc_ms_vec_;
};

} // namespace ov_blackbox

#endif // OV_MSCKF_OPENVINS_BLACKBOX_H
