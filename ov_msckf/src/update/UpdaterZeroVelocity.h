/*
 * Dual-Gated Zero-Velocity Updater (ZUPT) for OpenVINS
 * Triggered strictly when BOTH raw IMU window statistics AND KLT optical-flow
 * pixel displacements confirm physical stillness, updating State via exact
 * on-manifold StateHelper::EKFUpdate without double-counting raw IMU samples.
 */
#ifndef OV_MSCKF_UPDATER_ZERO_VELOCITY_H
#define OV_MSCKF_UPDATER_ZERO_VELOCITY_H

#include <Eigen/Eigen>
#include <vector>

#include "feat/FeatureDatabase.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "utils/quat_ops.h"

namespace ov_msckf {

struct ZeroVelocityOptions {
    /// Minimum IMU lookback window (seconds) for stillness statistics
    double imu_window_sec = 0.20;

    /// Extended IMU lookback window (seconds) required when scene has < min_visual_tracks (e.g. blank wall)
    double blank_wall_imu_window_sec = 0.30;

    /// Maximum bias-corrected mean gyro norm (rad/s) during stillness (~2.6 deg/s)
    double max_gyro_mean_rad_s = 0.045;

    /// Maximum 3D gyro sample standard deviation (rad/s) during stillness
    double max_gyro_std_rad_s = 0.025;

    /// Maximum 3D accelerometer sample standard deviation (m/s^2) during stillness
    double max_accel_std_mps2 = 0.20;

    /// Maximum gravity norm discrepancy | ||a_mean - ba|| - ||g|| | (m/s^2)
    double max_gravity_err_mps2 = 0.35;

    /// Minimum tracked visual features across [prev_ts, curr_ts] to use visual flow gate
    int min_visual_tracks = 6;

    /// Maximum median raw pixel optical flow between consecutive frames (pixels)
    double max_median_disparity_px = 0.45;

    /// Maximum 75th-percentile raw pixel optical flow between consecutive frames (pixels)
    double max_p75_disparity_px = 0.75;

    /// Zero-velocity measurement noise sigma (m/s)
    double sigma_vel_mps = 0.008;

    /// Inter-frame zero-translation measurement noise sigma (m)
    double sigma_pos_m = 0.001;

    /// Inter-frame zero-rotation measurement noise sigma (rad)
    double sigma_rot_rad = 0.002;
};

class UpdaterZeroVelocity {
public:
    UpdaterZeroVelocity(const ZeroVelocityOptions &options, const Eigen::Vector3d &gravity)
        : _options(options), _gravity_mag(gravity.norm()) {}

    /**
     * @brief Checks dual IMU + visual optical-flow stillness criteria and applies
     *        an on-manifold EKF zero-velocity & zero-relative-pose update if stationary.
     * @param state Active EKF state (already propagated & cloned to timestamp)
     * @param timestamp Current camera timestamp
     * @param prev_cam_timestamp Previous camera clone timestamp
     * @param imu_data Raw IMU buffer from Propagator
     * @param db Active KLT feature database
     * @return True if sensor was confirmed stationary and ZUPT update was applied
     */
    bool try_update(
        State *state,
        double timestamp,
        double prev_cam_timestamp,
        const std::vector<Propagator::IMUDATA> &imu_data,
        ov_core::FeatureDatabase *db
    );

private:
    ZeroVelocityOptions _options;
    double _gravity_mag = 9.81;
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_ZERO_VELOCITY_H
