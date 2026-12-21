/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 */
#ifndef OV_MSCKF_VIOMANAGEROPTIONS_H
#define OV_MSCKF_VIOMANAGEROPTIONS_H

#include <string>
#include <vector>
#include <iostream>
#include <Eigen/Eigen>

#include "state/StateOptions.h"
#include "state/Propagator.h"
#include "update/UpdaterOptions.h"
#include "update/UpdaterZeroVelocity.h"
#include "feat/FeatureInitializerOptions.h"
#include "utils/colors.h"
#include "utils/quat_ops.h"

using namespace std;
using namespace ov_core;

namespace ov_msckf {

    /**
     * @brief Struct which stores all options needed for state estimation.
     */
    struct VioManagerOptions {

        // ESTIMATOR ===============================

        StateOptions state_options;

        Eigen::Vector3d gravity = {0.0, 0.0, 9.81};

        double dt_slam_delay = 2.0;

        double init_window_time = 1.0;

        double init_imu_thresh = 1.0;

        /// Allow direct zero-shake stationary initialization for stereo cameras (metric scale directly observable)
        bool init_allow_stationary = false;

        bool record_timing_information = false;

        std::string record_timing_filepath = "ov_msckf_timing.txt";

        void print_estimator() {
            #ifndef NDEBUG
                printf("ESTIMATOR PARAMETERS:\n");
                state_options.print();
                printf("\t- gravity: %.3f, %.3f, %.3f\n", gravity(0), gravity(1), gravity(2));
                printf("\t- dt_slam_delay: %.1f\n", dt_slam_delay);
                printf("\t- init_window_time: %.2f\n", init_window_time);
                printf("\t- init_imu_thresh: %.2f\n", init_imu_thresh);
                printf("\t- record timing?: %d\n", (int)record_timing_information);
                printf("\t- record timing filepath: %s\n", record_timing_filepath.c_str());
            #endif
        }

        // NOISE / CHI2 ============================

        Propagator::NoiseManager imu_noises;

        UpdaterOptions msckf_options;

        UpdaterOptions slam_options;

        UpdaterOptions aruco_options;

        /// Enable dual-gated Zero-Velocity Update (IMU + optical flow stillness)
        bool use_zupt = false;

        /// Zero-Velocity Update options
        ZeroVelocityOptions zupt_options;

        /// Enable sliding-window auto-recovery on chi2 lockout or blind outage runaway
        bool use_watchdog_reset = false;

        /// Effective rolling-shutter & UVC exposure-jitter time spread (sec) for angular-rate pixel noise scaling (0 = global shutter)
        double rolling_shutter_dt_sec = 0.0;

        /// Maximum angular velocity (rad/s) allowed for anchoring new delayed-init SLAM landmarks (0 = unrestricted)
        double max_slam_init_gyro_rad_s = 0.0;

        /// Physical clamp bounds [min, max] (sec) for online camera-IMU timeoffset estimation
        double calib_dt_min_sec = -0.060;
        double calib_dt_max_sec =  0.045;

        /// Enable high-rate pure-rotation short-track MSCKF gate & blind-spin velocity decay
        bool enable_rot_jump_guard = true;

        /// Enable persistent stereo keyframe spatial anchor bank (4-DOF gravity-aligned relocalization & loop closure)
        bool enable_stereo_anchor_reloc = true;

        void print_noise() {
            #ifndef NDEBUG
                printf("NOISE PARAMETERS:\n");
                imu_noises.print();
                printf("\tUpdater MSCKF Feats:\n");
                msckf_options.print();
                printf("\tUpdater SLAM Feats:\n");
                slam_options.print();
                printf("\tUpdater ARUCO Tags:\n");
                aruco_options.print();
            #endif
        }

        // STATE DEFAULTS ==========================

        double calib_camimu_dt = 0.0;

        /// True when calib_camimu_dt was loaded from an offline cam_imu_calib.yaml (locks dt against RS drift)
        bool has_offline_camimu_dt = false;

        /// Optional offline-calibrated IMU bias priors for warm-starting cold initialization
        bool has_calib_imu_biases = false;
        Eigen::Vector3d init_bg_prior = Eigen::Vector3d::Zero();
        Eigen::Vector3d init_ba_prior = Eigen::Vector3d::Zero();

        std::map<size_t,bool> camera_fisheye;

        std::map<size_t,Eigen::VectorXd> camera_intrinsics;

        std::map<size_t,Eigen::VectorXd> camera_extrinsics;

        std::map<size_t,std::pair<int,int>> camera_wh;

        void print_state() {
            #ifndef NDEBUG
                printf("STATE PARAMETERS:\n");
                printf("\t- calib_camimu_dt: %.4f\n", calib_camimu_dt);
            #endif

            assert(state_options.num_cameras==(int)camera_fisheye.size());
            for(int n=0; n<state_options.num_cameras; n++) {
                #ifndef NDEBUG
                    std::cout << "cam_" << n << "_fisheye:" << camera_fisheye.at(n) << std::endl;
                    std::cout << "cam_" << n << "_wh:" << endl << camera_wh.at(n).first << " x " << camera_wh.at(n).second << std::endl;
                    std::cout << "cam_" << n << "_intrinsic(0:3):" << endl << camera_intrinsics.at(n).block(0,0,4,1).transpose() << std::endl;
                    std::cout << "cam_" << n << "_intrinsic(4:7):" << endl << camera_intrinsics.at(n).block(4,0,4,1).transpose() << std::endl;
                    std::cout << "cam_" << n << "_extrinsic(0:3):" << endl << camera_extrinsics.at(n).block(0,0,4,1).transpose() << std::endl;
                    std::cout << "cam_" << n << "_extrinsic(4:6):" << endl << camera_extrinsics.at(n).block(4,0,3,1).transpose() << std::endl;
                #endif
                Eigen::Matrix4d T_CtoI = Eigen::Matrix4d::Identity();
                T_CtoI.block(0,0,3,3) = quat_2_Rot(camera_extrinsics.at(n).block(0,0,4,1)).transpose();
                T_CtoI.block(0,3,3,1) = -T_CtoI.block(0,0,3,3)*camera_extrinsics.at(n).block(4,0,3,1);
                #ifndef NDEBUG
                    std::cout << "T_C" << n << "toI:" << endl << T_CtoI << std::endl << std::endl;
                #endif
            }
        }

        // TRACKERS ===============================

        bool use_stereo = true;
        bool use_klt = true;
        bool use_aruco = true;
        bool downsize_aruco = true;
        int num_pts = 150;
        int fast_threshold = 20;
        int grid_x = 5;
        int grid_y = 5;
        int min_px_dist = 10;
        int klt_pyr_levels = 4;
        int klt_win_px = 15;
        double klt_ransac_thresh_px = 1.0;
        double knn_ratio = 0.85;

        FeatureInitializerOptions featinit_options;

        void print_trackers() {
            #ifndef NDEBUG
                printf("FEATURE TRACKING PARAMETERS:\n");
                printf("\t- num_pts: %d\n", num_pts);
                printf("\t- use_stereo: %d\n", use_stereo);
            #endif
            featinit_options.print();
        }

        // SIMULATOR ===============================

        string sim_traj_path = "../ov_data/sim/udel_gore.txt";
        double sim_distance_threshold = 1.0;
        double sim_freq_cam = 10.0;
        double sim_freq_imu = 400.0;
        int sim_seed_state_init = 0;
        int sim_seed_preturb = 0;
        int sim_seed_measurements = 0;
        bool sim_do_perturbation = false;

        void print_simulation() {
            printf("SIMULATION PARAMETERS:\n");
            printf(BOLDRED "\t- state init seed: %d \n" RESET, sim_seed_state_init);
            printf(BOLDRED "\t- perturb seed: %d \n" RESET, sim_seed_preturb);
            printf(BOLDRED "\t- measurement seed: %d \n" RESET, sim_seed_measurements);
            printf("\t- traj path: %s\n", sim_traj_path.c_str());
            printf("\t- dist thresh: %.2f\n", sim_distance_threshold);
            printf("\t- cam feq: %.2f\n", sim_freq_cam);
            printf("\t- imu feq: %.2f\n", sim_freq_imu);
        }

    };

}

#endif //OV_MSCKF_VIOMANAGEROPTIONS_H
