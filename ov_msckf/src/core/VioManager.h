/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 */
#ifndef OV_MSCKF_VIOMANAGER_H
#define OV_MSCKF_VIOMANAGER_H

#include <string>
#include <algorithm>
#include <fstream>
#include <Eigen/StdVector>
#include <boost/filesystem.hpp>

#ifdef ENABLE_ARUCO
#include "track/TrackAruco.h"
#endif
#include "track/TrackDescriptor.h"
#include "track/TrackKLT.h"
#include "track/TrackSIM.h"
#include "init/InertialInitializer.h"
#include "types/LandmarkRepresentation.h"
#include "types/Landmark.h"

#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "update/UpdaterMSCKF.h"
#include "update/UpdaterSLAM.h"
#include "update/UpdaterZeroVelocity.h"

#include "VioManagerOptions.h"
#include "StereoAnchorReloc.h"

namespace ov_msckf {

    class VioManager {

    public:

        VioManager(VioManagerOptions& params_);

        void feed_measurement_imu(double timestamp, Eigen::Vector3d wm, Eigen::Vector3d am);

        void feed_measurement_monocular(double timestamp, cv::Mat& img0, size_t cam_id);

        void feed_measurement_stereo(double timestamp, cv::Mat& img0, cv::Mat& img1, size_t cam_id0, size_t cam_id1);

        void feed_measurement_simulation(double timestamp, const std::vector<int> &camids, const std::vector<std::vector<std::pair<size_t,Eigen::VectorXf>>> &feats);

        void initialize_with_gt(Eigen::Matrix<double,17,1> imustate) {

            state->_imu->set_value(imustate.block(1,0,16,1));
            state->_imu->set_fej(imustate.block(1,0,16,1));

            // Initialize physically realistic GT prior covariance on 15-DOF IMU state
            // (prevents uninitialized 1e-3 default variance from letting early 5-frame MSCKF noise yank GT attitude by >2 deg!)
            const int imu_id = state->_imu->id();
            if (imu_id >= 0 && imu_id + 15 <= state->_Cov.rows()) {
                const double sig_rot = 0.0030; // ~0.17 deg Vicon/GT attitude precision
                const double sig_pos = 0.0020; // 2 mm GT position precision
                const double sig_vel = 0.0150; // 1.5 cm/s GT finite-diff velocity precision
                const double sig_bg  = 0.0020; // 0.11 deg/s initial gyro bias uncertainty
                const double sig_ba  = 0.0250; // 2.5 mg initial accel bias uncertainty
                state->_Cov.block<15, 15>(imu_id, imu_id).setZero();
                state->_Cov.block<3, 3>(imu_id + 0, imu_id + 0)   = (sig_rot * sig_rot) * Eigen::Matrix3d::Identity();
                state->_Cov.block<3, 3>(imu_id + 3, imu_id + 3)   = (sig_pos * sig_pos) * Eigen::Matrix3d::Identity();
                state->_Cov.block<3, 3>(imu_id + 6, imu_id + 6)   = (sig_vel * sig_vel) * Eigen::Matrix3d::Identity();
                state->_Cov.block<3, 3>(imu_id + 9, imu_id + 9)   = (sig_bg * sig_bg) * Eigen::Matrix3d::Identity();
                state->_Cov.block<3, 3>(imu_id + 12, imu_id + 12) = (sig_ba * sig_ba) * Eigen::Matrix3d::Identity();
            }

            state->_timestamp = imustate(0,0);
            startup_time = imustate(0,0);
            is_initialized_vio = true;
            zupt_active = false;
            did_recover_this_frame = false;
            consecutive_lockout_frames = 0;
            consecutive_blind_frames = 0;
            consecutive_sparse_visual_frames = 0;
            consecutive_no_slam_frames = 0;
            post_blind_reacq_frames = 0;
            last_good_update_time = state->_timestamp;
            last_good_pos = state->_imu->pos();
            last_good_bg = state->_imu->bias_g();
            last_good_ba = state->_imu->bias_a();
            bias_anchor_bg_ = state->_imu->bias_g();
            bias_anchor_ba_ = state->_imu->bias_a();
            stereo_anchor_bank_.reset();
            pending_anchor_dp_.setZero();
            pending_anchor_dyaw_ = 0.0;

            trackFEATS->get_feature_database()->cleanup_measurements(state->_timestamp);
            if(trackARUCO != nullptr) {
                trackARUCO->get_feature_database()->cleanup_measurements(state->_timestamp);
            }

            printf(GREEN "[INIT]: INITIALIZED FROM GROUNDTRUTH FILE!!!!!\n" RESET);
            printf(GREEN "[INIT]: orientation = %.4f, %.4f, %.4f, %.4f\n" RESET,state->_imu->quat()(0),state->_imu->quat()(1),state->_imu->quat()(2),state->_imu->quat()(3));
            printf(GREEN "[INIT]: bias gyro = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_g()(0),state->_imu->bias_g()(1),state->_imu->bias_g()(2));
            printf(GREEN "[INIT]: velocity = %.4f, %.4f, %.4f\n" RESET,state->_imu->vel()(0),state->_imu->vel()(1),state->_imu->vel()(2));
            printf(GREEN "[INIT]: bias accel = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_a()(0),state->_imu->bias_a()(1),state->_imu->bias_a()(2));
            printf(GREEN "[INIT]: position = %.4f, %.4f, %.4f\n" RESET,state->_imu->pos()(0),state->_imu->pos()(1),state->_imu->pos()(2));

        }

        bool initialized() {
            return is_initialized_vio;
        }

        bool is_zupt_active() const {
            return zupt_active;
        }

        int get_recovery_count() const {
            return recovery_count;
        }

        bool is_recovery_frame() const {
            return did_recover_this_frame;
        }

        const std::string& get_last_recovery_reason() const {
            return last_recovery_reason;
        }
        double get_last_recovery_pre_speed() const {
            return last_recovery_pre_speed;
        }
        double get_last_recovery_snap_m() const {
            return last_recovery_snap_m;
        }

        int get_anchor_count() const {
            return static_cast<int>(stereo_anchor_bank_.num_anchors());
        }
        int get_pinned_anchor_count() const {
            return stereo_anchor_bank_.num_pinned_anchors();
        }
        int get_anchor_reloc_hits() const {
            return stereo_anchor_bank_.reloc_hit_count();
        }

        double initialized_time() {
            return startup_time;
        }

        State* get_state() {
            return state;
        }

        Propagator* get_propagator() {
            return propagator;
        }

        TrackBase* get_track_feat() {
            return trackFEATS;
        }

        TrackBase* get_track_aruco() {
            return trackARUCO;
        }

        std::vector<Eigen::Vector3d> get_good_features_MSCKF() {
            return good_features_MSCKF;
        }

        std::vector<Eigen::Vector3d> get_features_SLAM() {
            std::vector<Eigen::Vector3d> slam_feats;
            for (auto &f : state->_features_SLAM) {
                if((int)f.first <= state->_options.max_aruco_features) continue;
                if(LandmarkRepresentation::is_relative_representation(f.second->_feat_representation)) {
                    assert(f.second->_anchor_cam_id!=-1);
                    Eigen::Matrix<double, 3, 3> R_ItoC = state->_calib_IMUtoCAM.at(f.second->_anchor_cam_id)->Rot();
                    Eigen::Matrix<double, 3, 1> p_IinC = state->_calib_IMUtoCAM.at(f.second->_anchor_cam_id)->pos();
                    Eigen::Matrix<double,3,3> R_GtoI = state->_clones_IMU.at(f.second->_anchor_clone_timestamp)->Rot();
                    Eigen::Matrix<double,3,1> p_IinG = state->_clones_IMU.at(f.second->_anchor_clone_timestamp)->pos();
                    slam_feats.push_back(R_GtoI.transpose() * R_ItoC.transpose()*(f.second->get_xyz(false) - p_IinC) + p_IinG);
                } else {
                    slam_feats.push_back(f.second->get_xyz(false));
                }
            }
            return slam_feats;
        }

        std::vector<Eigen::Vector3d> get_features_ARUCO() {
            std::vector<Eigen::Vector3d> aruco_feats;
            for (auto &f : state->_features_SLAM) {
                if((int)f.first > state->_options.max_aruco_features) continue;
                if(LandmarkRepresentation::is_relative_representation(f.second->_feat_representation)) {
                    assert(f.second->_anchor_cam_id!=-1);
                    Eigen::Matrix<double, 3, 3> R_ItoC = state->_calib_IMUtoCAM.at(f.second->_anchor_cam_id)->Rot();
                    Eigen::Matrix<double, 3, 1> p_IinC = state->_calib_IMUtoCAM.at(f.second->_anchor_cam_id)->pos();
                    Eigen::Matrix<double,3,3> R_GtoI = state->_clones_IMU.at(f.second->_anchor_clone_timestamp)->Rot();
                    Eigen::Matrix<double,3,1> p_IinG = state->_clones_IMU.at(f.second->_anchor_clone_timestamp)->pos();
                    aruco_feats.push_back(R_GtoI.transpose() * R_ItoC.transpose()*(f.second->get_xyz(false) - p_IinC) + p_IinG);
                } else {
                    aruco_feats.push_back(f.second->get_xyz(false));
                }
            }
            return aruco_feats;
        }

    protected:

        bool try_to_initialize();

        void do_feature_propagate_update(double timestamp);

        void apply_se2_z_gauge_step(const Eigen::Vector3d& step_dp, double step_dyaw);

        VioManagerOptions params;
        State* state;
        Propagator* propagator;
        TrackBase* trackFEATS = nullptr;
        TrackBase* trackARUCO = nullptr;
        InertialInitializer* initializer;
        bool is_initialized_vio = false;

        UpdaterMSCKF* updaterMSCKF;
        UpdaterSLAM* updaterSLAM;
        UpdaterZeroVelocity* updaterZUPT = nullptr;

        void recover_sliding_window(double timestamp, const char* reason);

        void seed_klt_with_gyro_prior(double timestamp, const std::vector<size_t>& cam_ids);
        double last_klt_track_timestamp = -1.0;

        std::vector<Eigen::Vector3d> good_features_MSCKF;

        bool zupt_active = false;
        bool did_recover_this_frame = false;
        int recovery_count = 0;
        int consecutive_lockout_frames = 0;
        int consecutive_blind_frames = 0;
        int consecutive_sparse_visual_frames = 0;
        int consecutive_no_slam_frames = 0;
        int post_blind_reacq_frames = 0;
        double last_good_update_time = -1.0;
        double last_recovery_time = -1.0;
        double last_recovery_pre_speed = 0.0;
        double last_recovery_snap_m = 0.0;
        std::string last_recovery_reason;
        Eigen::Vector3d last_good_pos = Eigen::Vector3d::Zero();
        Eigen::Vector3d last_good_bg = Eigen::Vector3d::Zero();
        Eigen::Vector3d last_good_ba = Eigen::Vector3d::Zero();

        /// Calibrated IMU bias reference anchor & Stereo Keyframe Spatial Anchor Bank
        bool has_bias_anchor_ = false;
        Eigen::Vector3d bias_anchor_bg_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d bias_anchor_ba_ = Eigen::Vector3d::Zero();
        StereoAnchorBank stereo_anchor_bank_;
        cv::Mat latest_stereo_img0_;
        cv::Mat latest_stereo_img1_;
        size_t latest_stereo_cid0_ = 0;
        size_t latest_stereo_cid1_ = 1;
        double latest_stereo_ts_ = -1.0;
        bool latest_stereo_already_clahe_ = false;
        Eigen::Vector3d pending_anchor_dp_ = Eigen::Vector3d::Zero();
        double pending_anchor_dyaw_ = 0.0;

        std::ofstream of_statistics;
#ifdef CYCLE_COUNT_BENCH
        uint64_t rT1, rT2, rT3, rT4, rT5, rT6, rT7;
#else
        boost::posix_time::ptime rT1, rT2, rT3, rT4, rT5, rT6, rT7;
#endif
        unsigned total_images;
        double total_tracking_time;
        double total_filter_time;
        double total_frame_time;

        double timelastupdate = -1;
        double distance = 0;
        double startup_time = -1;

    };

}

#endif //OV_MSCKF_VIOMANAGER_H
