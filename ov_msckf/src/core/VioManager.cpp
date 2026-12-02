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
#include "VioManager.h"
#include "types/Landmark.h"

#include "utils/parse_cmd.h"


#include "tracyHelper.h"

#ifdef CYCLE_COUNT_BENCH
    static inline uint64_t read_cycles() {
        uint64_t cycles;
        asm volatile("rdcycle %0" : "=r" (cycles));
        return cycles;
    }
    #define GET_TIMING read_cycles()
    #define GET_TIME_DIFF(tf, ti) (tf-ti)
#else
    #define GET_TIMING boost::posix_time::microsec_clock::local_time()
    #define GET_TIME_DIFF(tf, ti) (tf-ti).total_microseconds() * 1e-3
#endif

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

VioManager::VioManager(VioManagerOptions& params_) {
    __ZoneScoped;
    // Nice startup message
    #ifndef NDEBUG
        printf("=======================================\n");
        printf("OPENVINS ON-MANIFOLD EKF IS STARTING\n");
        printf("=======================================\n");
    #endif

    this->params = params_;
    #ifndef NDEBUG
        params.print_estimator();
        params.print_noise();
        params.print_state();
        params.print_trackers();
    #endif

    // Create the state!!
    state = new State(params.state_options);

    // Timeoffset from camera to IMU
    Eigen::VectorXd temp_camimu_dt;
    temp_camimu_dt.resize(1);
    temp_camimu_dt(0) = params.calib_camimu_dt;
    state->_calib_dt_CAMtoIMU->set_value(temp_camimu_dt);
    state->_calib_dt_CAMtoIMU->set_fej(temp_camimu_dt);

    // Loop through through, and load each of the cameras
    for(int i=0; i<state->_options.num_cameras; i++) {

        // If our distortions are fisheye or not!
        state->_cam_intrinsics_model.at(i) = params.camera_fisheye.at(i);

        // Camera intrinsic properties
        state->_cam_intrinsics.at(i)->set_value(params.camera_intrinsics.at(i));
        state->_cam_intrinsics.at(i)->set_fej(params.camera_intrinsics.at(i));

        // Our camera extrinsic transform
        state->_calib_IMUtoCAM.at(i)->set_value(params.camera_extrinsics.at(i));
        state->_calib_IMUtoCAM.at(i)->set_fej(params.camera_extrinsics.at(i));

    }

    //===================================================================================
    //===================================================================================
    //===================================================================================

    // If we are recording statistics, then open our file
    if(params.record_timing_information) {
        // If the file exists, then delete it
        if (boost::filesystem::exists(params.record_timing_filepath)) {
            boost::filesystem::remove(params.record_timing_filepath);
            printf(YELLOW "[STATS]: found old file found, deleted...\n" RESET);
        }
        // Open our statistics file!
        of_statistics.open(params.record_timing_filepath, std::ofstream::out | std::ofstream::app);
        // Write the header information into it
        of_statistics << "#timestamp (ms),tracking,propagation,msckf update,";
        if(state->_options.max_slam_features > 0) {
            of_statistics << "slam update,slam delayed,";
        }
        of_statistics << "marginalization,total,";
        of_statistics << "q_GtoI.x,q_GtoI.y,q_GtoI.z,q_GtoI.w,p_IinG.x,p_IinG.y,p_IinG.z,dist" << std::endl;
    }


    //===================================================================================
    //===================================================================================
    //===================================================================================


    // Lets make a feature extractor
    if(params.use_klt) {
        trackFEATS = new TrackKLT(params.num_pts,state->_options.max_aruco_features,params.fast_threshold,params.grid_x,params.grid_y,params.min_px_dist);
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    } else {
        trackFEATS = new TrackDescriptor(params.num_pts,state->_options.max_aruco_features,params.fast_threshold,params.grid_x,params.grid_y,params.knn_ratio);
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    }

    // Initialize our aruco tag extractor
#ifdef ENABLE_ARUCO
    if(params.use_aruco) {
        trackARUCO = new TrackAruco(state->_options.max_aruco_features, params.downsize_aruco);
        trackARUCO->set_calibration(params.camera_intrinsics, params.camera_fisheye);
    }
#else
    params.use_aruco = false;
#endif

    // Initialize our state propagator
    propagator = new Propagator(params.imu_noises, params.gravity);

    // Our state initialize
    initializer = new InertialInitializer(params.gravity,params.init_window_time,params.init_imu_thresh);

    // Make the updater!
    updaterMSCKF = new UpdaterMSCKF(params.msckf_options,params.featinit_options);
    updaterSLAM = new UpdaterSLAM(params.slam_options,params.aruco_options,params.featinit_options);
    updaterZUPT = new UpdaterZeroVelocity(params.zupt_options, params.gravity);

    // Init timing info
    total_images = 0;
    total_tracking_time = 0.0;
    total_filter_time = 0.0;
    total_frame_time = 0.0;
}


void VioManager::feed_measurement_imu(double timestamp, Eigen::Vector3d wm, Eigen::Vector3d am) {
    __ZoneScoped;
    __TracyMessageL("imu received");

    // Push back to our propagator
    propagator->feed_imu(timestamp,wm,am);

    // Push back to our initializer
    if(!is_initialized_vio) {
        initializer->feed_imu(timestamp, wm, am);
    }

}


void VioManager::feed_measurement_monocular(double timestamp, cv::Mat& img0, size_t cam_id) {

    // Start timing
    rT1 =  GET_TIMING;

    // Feed our trackers
    trackFEATS->feed_monocular(timestamp, img0, cam_id);

    // If aruoc is avalible, the also pass to it
    if(trackARUCO != nullptr) {
        trackARUCO->feed_monocular(timestamp, img0, cam_id);
    }
    rT2 =  GET_TIMING;

    // If we do not have VIO initialization, then try to initialize
    // TODO: Or if we are trying to reset the system, then do that here!
    if(!is_initialized_vio) {
        is_initialized_vio = try_to_initialize();
        if(!is_initialized_vio) return;
    }

    // Call on our propagate and update function
    do_feature_propagate_update(timestamp);


}

void VioManager::feed_measurement_stereo(double timestamp, cv::Mat& img0, cv::Mat& img1, size_t cam_id0, size_t cam_id1) {

    __ZoneScoped;
    __TracyMessageL("images received");

    // Start timing
    rT1 =  GET_TIMING;

    // Assert we have good ids
    assert(cam_id0!=cam_id1);

    // Feed our stereo trackers, if we are not doing binocular
    if(params.use_stereo) {
        trackFEATS->feed_stereo(timestamp, img0, img1, cam_id0, cam_id1);
    } else {
#ifdef ILLIXR_INTEGRATION
        std::thread t_l = std::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img0), boost::ref(cam_id0));
        std::thread t_r = std::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img1), boost::ref(cam_id1));
#else /// ILLIXR_INTEGRATION
        boost::thread t_l = boost::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img0), boost::ref(cam_id0));
        boost::thread t_r = boost::thread(&TrackBase::feed_monocular, trackFEATS, boost::ref(timestamp), boost::ref(img1), boost::ref(cam_id1));
#endif /// ILLIXR_INTEGRATION
        t_l.join();
        t_r.join();
    }

    // If aruoc is avalible, the also pass to it
    // NOTE: binocular tracking for aruco doesn't make sense as we by default have the ids
    // NOTE: thus we just call the stereo tracking if we are doing binocular!
    if(trackARUCO != nullptr) {
        trackARUCO->feed_stereo(timestamp, img0, img1, cam_id0, cam_id1);
    }
    rT2 =  GET_TIMING;

    // If we do not have VIO initialization, then try to initialize
    // TODO: Or if we are trying to reset the system, then do that here!
    if(!is_initialized_vio) {
        is_initialized_vio = try_to_initialize();
        if(!is_initialized_vio) return;
    }

    // Call on our propagate and update function
    do_feature_propagate_update(timestamp);

}



void VioManager::feed_measurement_simulation(double timestamp, const std::vector<int> &camids, const std::vector<std::vector<std::pair<size_t,Eigen::VectorXf>>> &feats) {

    // Start timing
    rT1 =  GET_TIMING;

    // Check if we actually have a simulated tracker
    TrackSIM *trackSIM = dynamic_cast<TrackSIM*>(trackFEATS);
    if(trackSIM == nullptr) {
        //delete trackFEATS; //(fix this error in the future)
        trackFEATS = new TrackSIM(state->_options.max_aruco_features);
        trackFEATS->set_calibration(params.camera_intrinsics, params.camera_fisheye);
        printf(RED "[SIM]: casting our tracker to a TrackSIM object!\n" RESET);
    }

    // Cast the tracker to our simulation tracker
    trackSIM = dynamic_cast<TrackSIM*>(trackFEATS);
    trackSIM->set_width_height(params.camera_wh);

    // Feed our simulation tracker
    trackSIM->feed_measurement_simulation(timestamp, camids, feats);
    rT2 =  GET_TIMING;

    // If we do not have VIO initialization, then return an error
    if(!is_initialized_vio) {
        printf(RED "[SIM]: your vio system should already be initialized before simulating features!!!\n" RESET);
        printf(RED "[SIM]: initialize your system first before calling feed_measurement_simulation()!!!!\n" RESET);
        std::exit(EXIT_FAILURE);
    }

    // Call on our propagate and update function
    do_feature_propagate_update(timestamp);


}


bool VioManager::try_to_initialize() {
    __ZoneScoped;
    // Returns from our initializer
    double time0;
    Eigen::Matrix<double, 4, 1> q_GtoI0;
    Eigen::Matrix<double, 3, 1> b_w0, v_I0inG, b_a0, p_I0inG;

    // Try to initialize the system
    bool success = initializer->initialize_with_imu(time0, q_GtoI0, b_w0, v_I0inG, b_a0, p_I0inG);

    // Return if it failed
    if (!success) {
        return false;
    }

    // Make big vector (q,p,v,bg,ba), and update our state
    // Note: start from zero position, as this is what our covariance is based off of
    Eigen::Matrix<double,16,1> imu_val;
    imu_val.block(0,0,4,1) = q_GtoI0;
    imu_val.block(4,0,3,1) << 0,0,0;
    imu_val.block(7,0,3,1) = v_I0inG;
    imu_val.block(10,0,3,1) = b_w0;
    imu_val.block(13,0,3,1) = b_a0;
    //imu_val.block(10,0,3,1) << 0,0,0;
    //imu_val.block(13,0,3,1) << 0,0,0;
    state->_imu->set_value(imu_val);
    state->_imu->set_fej(imu_val);
    state->_timestamp = time0;
    startup_time = time0;
    zupt_active = false;
    consecutive_lockout_frames = 0;
    last_good_update_time = time0;
    last_good_pos = state->_imu->pos();
    last_good_bg = state->_imu->bias_g();
    last_good_ba = state->_imu->bias_a();

    // Cleanup any features older then the initialization time
    trackFEATS->get_feature_database()->cleanup_measurements(state->_timestamp);
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup_measurements(state->_timestamp);
    }

    // Else we are good to go, print out our stats
    #ifndef NDEBUG
        printf(GREEN "[INIT]: orientation = %.4f, %.4f, %.4f, %.4f\n" RESET,state->_imu->quat()(0),state->_imu->quat()(1),state->_imu->quat()(2),state->_imu->quat()(3));
        printf(GREEN "[INIT]: bias gyro = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_g()(0),state->_imu->bias_g()(1),state->_imu->bias_g()(2));
        printf(GREEN "[INIT]: velocity = %.4f, %.4f, %.4f\n" RESET,state->_imu->vel()(0),state->_imu->vel()(1),state->_imu->vel()(2));
        printf(GREEN "[INIT]: bias accel = %.4f, %.4f, %.4f\n" RESET,state->_imu->bias_a()(0),state->_imu->bias_a()(1),state->_imu->bias_a()(2));
        printf(GREEN "[INIT]: position = %.4f, %.4f, %.4f\n" RESET,state->_imu->pos()(0),state->_imu->pos()(1),state->_imu->pos()(2));
    #endif
    return true;

}



void VioManager::do_feature_propagate_update(double timestamp) {
    __ZoneScoped;


    //===================================================================================
    // State propagation, and clone augmentation
    //===================================================================================

    // Return if the camera measurement is out of order
    if(state->_timestamp >= timestamp) {
        printf(YELLOW "image received out of order (prop dt = %3f)\n" RESET,(timestamp-state->_timestamp));
        return;
    }

    const double prev_state_timestamp = state->_timestamp;

    // Propagate the state forward to the current update time
    // Also augment it with a new clone!
    propagator->propagate_and_clone(state, timestamp);
    rT3 =  GET_TIMING;

    // Return if we where unable to propagate
    if(state->_timestamp != timestamp) {
		printf(RED "[PROP]: Propagator unable to propagate the state forward in time!\n" RESET);
		printf(RED "[PROP]: It has been %.3f since last time we propagated\n" RESET,timestamp-state->_timestamp);
        return;
    }

    // Dual-gated Zero-Velocity Update (strictly requires BOTH IMU stillness & sub-pixel optical flow)
    zupt_active = false;
    if(params.use_zupt && updaterZUPT != nullptr) {
        zupt_active = updaterZUPT->try_update(
            state, timestamp, prev_state_timestamp,
            propagator->get_imu_data(),
            trackFEATS != nullptr ? trackFEATS->get_feature_database() : nullptr
        );
        if(zupt_active) {
            last_good_update_time = timestamp;
            last_good_pos = state->_imu->pos();
            if(state->_imu->bias_g().allFinite() && state->_imu->bias_g().norm() < 0.20) {
                last_good_bg = state->_imu->bias_g();
            }
            if(state->_imu->bias_a().allFinite() && state->_imu->bias_a().norm() < 0.60) {
                last_good_ba = state->_imu->bias_a();
            }
            consecutive_lockout_frames = 0;
        }
    }

    // If we have not reached max clones, we should just return...
    // This isn't super ideal, but it keeps the logic after this easier...
    // We can start processing things when we have at least 5 clones since we can start triangulating things...
    if((int)state->_clones_IMU.size() < std::min(state->_options.max_clone_size,5)) {
		printf("waiting for enough clone states (%d of %d)....\n",(int)state->_clones_IMU.size(),std::min(state->_options.max_clone_size,5));
        timelastupdate = timestamp;
        return;
    }

    //===================================================================================
    // MSCKF features and KLT tracks that are SLAM features
    //===================================================================================


    // Now, lets get all features that should be used for an update that are lost in the newest frame
    std::vector<Feature*> feats_lost, feats_marg, feats_slam;
    feats_lost = trackFEATS->get_feature_database()->features_not_containing_newer(state->_timestamp);

    // Don't need to get the oldest features untill we reach our max number of clones
    if((int)state->_clones_IMU.size() > state->_options.max_clone_size) {
        feats_marg = trackFEATS->get_feature_database()->features_containing(state->margtimestep());
        if(trackARUCO != nullptr && timestamp-startup_time >= params.dt_slam_delay) {
            feats_slam = trackARUCO->get_feature_database()->features_containing(state->margtimestep());
        }
    }

    // We also need to make sure that the max tracks does not contain any lost features
    // This could happen if the feature was lost in the last frame, but has a measurement at the marg timestep
    auto it1 = feats_lost.begin();
    while(it1 != feats_lost.end()) {
        if(std::find(feats_marg.begin(),feats_marg.end(),(*it1)) != feats_marg.end()) {
            //printf(YELLOW "FOUND FEATURE THAT WAS IN BOTH feats_lost and feats_marg!!!!!!\n" RESET);
            it1 = feats_lost.erase(it1);
        } else {
            it1++;
        }
    }

    // Find tracks that have reached max length, these can be made into SLAM features
    std::vector<Feature*> feats_maxtracks;
    auto it2 = feats_marg.begin();
    while(it2 != feats_marg.end()) {
        // See if any of our camera's reached max track
        bool reached_max = false;
        for (const auto &cams: (*it2)->timestamps) {
            if ((int)cams.second.size() > state->_options.max_clone_size) {
                reached_max = true;
                break;
            }
        }
        // If max track, then add it to our possible slam feature list
        if(reached_max) {
            feats_maxtracks.push_back(*it2);
            it2 = feats_marg.erase(it2);
        } else {
            it2++;
        }
    }

    // Count how many aruco tags we have in our state
    int curr_aruco_tags = 0;
    auto it0 = state->_features_SLAM.begin();
    while(it0 != state->_features_SLAM.end()) {
        if ((int) (*it0).second->_featid <= state->_options.max_aruco_features) curr_aruco_tags++;
        it0++;
    }

    // Append a new SLAM feature if we have the room to do so
    // Also check that we have waited our delay amount (normally prevents bad first set of slam points)
    if(state->_options.max_slam_features > 0 && timestamp-startup_time >= params.dt_slam_delay && (int)state->_features_SLAM.size() < state->_options.max_slam_features+curr_aruco_tags) {
        // Get the total amount to add, then the max amount that we can add given our marginalize feature array
        int amount_to_add = (state->_options.max_slam_features+curr_aruco_tags)-(int)state->_features_SLAM.size();
        int valid_amount = (amount_to_add > (int)feats_maxtracks.size())? (int)feats_maxtracks.size() : amount_to_add;
        // If we have at least 1 that we can add, lets add it!
        // Note: we remove them from the feat_marg array since we don't want to reuse information...
        if(valid_amount > 0) {
            feats_slam.insert(feats_slam.end(), feats_maxtracks.end()-valid_amount, feats_maxtracks.end());
            feats_maxtracks.erase(feats_maxtracks.end()-valid_amount, feats_maxtracks.end());
        }
    }

    // Loop through current SLAM features, we have tracks of them, grab them for this update!
    // Note: if we have a slam feature that has lost tracking, then we should marginalize it out
    // Note: if you do not use FEJ, these types of slam features *degrade* the estimator performance....
    for (std::pair<const size_t, Landmark*> &landmark : state->_features_SLAM) {
        if(trackARUCO != nullptr) {
            Feature* feat1 = trackARUCO->get_feature_database()->get_feature(landmark.second->_featid);
            if(feat1 != nullptr) feats_slam.push_back(feat1);
        }
        Feature* feat2 = trackFEATS->get_feature_database()->get_feature(landmark.second->_featid);
        if(feat2 != nullptr) feats_slam.push_back(feat2);
        if(feat2 == nullptr) landmark.second->should_marg = true;
    }

    // Lets marginalize out all old SLAM features here
    // These are ones that where not successfully tracked into the current frame
    // We do *NOT* marginalize out our aruco tags
    StateHelper::marginalize_slam(state);

    // Separate our SLAM features into new ones, and old ones
    std::vector<Feature*> feats_slam_DELAYED, feats_slam_UPDATE;
    for(size_t i=0; i<feats_slam.size(); i++) {
        if(state->_features_SLAM.find(feats_slam.at(i)->featid) != state->_features_SLAM.end()) {
            feats_slam_UPDATE.push_back(feats_slam.at(i));
            //printf("[UPDATE-SLAM]: found old feature %d (%d measurements)\n",(int)feats_slam.at(i)->featid,(int)feats_slam.at(i)->timestamps_left.size());
        } else {
            feats_slam_DELAYED.push_back(feats_slam.at(i));
            //printf("[UPDATE-SLAM]: new feature ready %d (%d measurements)\n",(int)feats_slam.at(i)->featid,(int)feats_slam.at(i)->timestamps_left.size());
        }
    }

    // Concatenate our MSCKF feature arrays (i.e., ones not being used for slam updates)
    std::vector<Feature*> featsup_MSCKF = feats_lost;
    featsup_MSCKF.insert(featsup_MSCKF.end(), feats_marg.begin(), feats_marg.end());
    featsup_MSCKF.insert(featsup_MSCKF.end(), feats_maxtracks.begin(), feats_maxtracks.end());


    //===================================================================================
    // Now that we have a list of features, lets do the EKF update for MSCKF and SLAM!
    //===================================================================================

    // Pass them to our MSCKF updater
    // NOTE: if we have more then the max, we select the "best" ones (i.e. max tracks) for this update
    // NOTE: this should only really be used if you want to track a lot of features, or have limited computational resources
    if((int)featsup_MSCKF.size() > state->_options.max_msckf_in_update)
        featsup_MSCKF.erase(featsup_MSCKF.begin(), featsup_MSCKF.end()-state->_options.max_msckf_in_update);

    const int active_db_tracks = (trackFEATS != nullptr)
        ? (int)trackFEATS->get_feature_database()->features_containing(timestamp).size()
        : 0;
    int qualifying_msckf = 0;
    for (Feature* f : featsup_MSCKF) {
        if (f == nullptr) continue;
        int ct_m = 0;
        for (const auto& kv : f->timestamps) {
            for (double ts : kv.second) {
                if (state->_clones_IMU.find(ts) != state->_clones_IMU.end()) ct_m++;
            }
        }
        if (ct_m >= 3) qualifying_msckf++;
    }
    const int attempted_visual = qualifying_msckf + (int)feats_slam_UPDATE.size() + (int)feats_slam_DELAYED.size();

    updaterMSCKF->update(state, featsup_MSCKF);
    rT4 =  GET_TIMING;

    // Perform SLAM delay init and update
    // NOTE: that we provide the option here to do a *sequential* update
    // NOTE: this will be a lot faster but won't be as accurate.
    std::vector<Feature*> feats_slam_UPDATE_TEMP;
    while(!feats_slam_UPDATE.empty()) {
        // Get sub vector of the features we will update with
        std::vector<Feature*> featsup_TEMP;
        featsup_TEMP.insert(featsup_TEMP.begin(), feats_slam_UPDATE.begin(), feats_slam_UPDATE.begin()+std::min(state->_options.max_slam_in_update,(int)feats_slam_UPDATE.size()));
        feats_slam_UPDATE.erase(feats_slam_UPDATE.begin(), feats_slam_UPDATE.begin()+std::min(state->_options.max_slam_in_update,(int)feats_slam_UPDATE.size()));
        // Do the update
        updaterSLAM->update(state, featsup_TEMP);
        feats_slam_UPDATE_TEMP.insert(feats_slam_UPDATE_TEMP.end(), featsup_TEMP.begin(), featsup_TEMP.end());
    }
    feats_slam_UPDATE = feats_slam_UPDATE_TEMP;
    rT5 =  GET_TIMING;
    updaterSLAM->delayed_init(state, feats_slam_DELAYED);
    rT6 =  GET_TIMING;

    const int accepted_visual = (int)featsup_MSCKF.size() + (int)feats_slam_UPDATE.size() + (int)feats_slam_DELAYED.size();


    //===================================================================================
    // Update our visualization feature set, and clean up the old features
    //===================================================================================


    // Save all the MSCKF features used in the update
    good_features_MSCKF.clear();
    for(Feature* feat : featsup_MSCKF) {
        good_features_MSCKF.push_back(feat->p_FinG);
        feat->to_delete = true;
    }

    // Remove features that where used for the update from our extractors at the last timestep
    // This allows for measurements to be used in the future if they failed to be used this time
    // Note we need to do this before we feed a new image, as we want all new measurements to NOT be deleted
    trackFEATS->get_feature_database()->cleanup();
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup();
    }

    //===================================================================================
    // Cleanup, marginalize out what we don't need any more...
    //===================================================================================

{
    __ZoneScopedN("marginalize");
    // First do anchor change if we are about to lose an anchor pose
    updaterSLAM->change_anchors(state);

    // Marginalize the oldest clone of the state if we are at max length
    if((int)state->_clones_IMU.size() > state->_options.max_clone_size) {
        // Cleanup any features older then the marginalization time
        trackFEATS->get_feature_database()->cleanup_measurements(state->margtimestep());
        if(trackARUCO != nullptr) {
            trackARUCO->get_feature_database()->cleanup_measurements(state->margtimestep());
        }
        // Finally marginalize that clone
        StateHelper::marginalize_old_clone(state);
    }

    // Finally if we are optimizing our intrinsics, update our trackers
    if(state->_options.do_calib_camera_intrinsics) {
        __ZoneScopedN("do_calib_camera_intrinsics");
        // Get vectors arrays
        std::map<size_t, Eigen::VectorXd> cameranew_calib;
        std::map<size_t, bool> cameranew_fisheye;
        for(int i=0; i<state->_options.num_cameras; i++) {
            Vec* calib = state->_cam_intrinsics.at(i);
            bool isfish = state->_cam_intrinsics_model.at(i);
            cameranew_calib.insert({i,calib->value()});
            cameranew_fisheye.insert({i,isfish});
        }
        // Update the trackers and their databases
        trackFEATS->set_calibration(cameranew_calib, cameranew_fisheye, true);
        if(trackARUCO != nullptr) {
            trackARUCO->set_calibration(cameranew_calib, cameranew_fisheye, true);
        }
    }
    rT7 =  GET_TIMING;

}

    //===================================================================================
    // Lockout & Blind-Outage Divergence Watchdog (Soft Sliding-Window Self-Healing)
    //===================================================================================
    if(params.use_watchdog_reset) {
        const bool finite_ok = state->_imu->pos().allFinite() &&
                               state->_imu->vel().allFinite() &&
                               state->_imu->quat().allFinite();
        const double cur_speed = finite_ok ? state->_imu->vel().norm() : 1e9;

        if(!finite_ok) {
            recover_sliding_window(timestamp, "non-finite filter state");
        } else if(accepted_visual > 0 && cur_speed < 3.5) {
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
            const double blind_dt = (last_good_update_time > 0.0) ? (timestamp - last_good_update_time) : 0.0;
            const double blind_disp = (state->_imu->pos() - last_good_pos).norm();
            const bool cooldown_ok = (last_recovery_time < 0.0) || ((timestamp - last_recovery_time) >= 1.2);

            if(cooldown_ok) {
                if(consecutive_lockout_frames >= 4 && blind_dt > 0.60 && (cur_speed > 0.45 || blind_disp > 0.35)) {
                    recover_sliding_window(timestamp, "chi2 lockout spiral after low-texture interval");
                } else if(blind_dt > 1.5 && (cur_speed > 2.0 || blind_disp > 1.6)) {
                    recover_sliding_window(timestamp, "prolonged visual outage velocity runaway");
                }
            }
        }
    }

    //===================================================================================
    // Debug info, and stats tracking
    //===================================================================================

    // Get timing statitics information
    double time_track       = GET_TIME_DIFF(rT2, rT1);
    double time_prop        = GET_TIME_DIFF(rT3, rT2);
    double time_msckf       = GET_TIME_DIFF(rT4, rT3);
    double time_slam_update = GET_TIME_DIFF(rT5, rT4);
    double time_slam_delay  = GET_TIME_DIFF(rT6, rT5);
    double time_marg        = GET_TIME_DIFF(rT7, rT6);
    double time_total       = GET_TIME_DIFF(rT7, rT1);

#ifndef NDEBUG
    // Timing information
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

    // Keep track of average
    total_images++;
    total_tracking_time += time_track;
    total_filter_time += (time_total - time_track);
    total_frame_time += time_total;

#ifndef NDEBUG
    // Average time breakdown between frontend and backend
    printf(GREEN "[AVG-TIME]: %.4f ms for tracking\n" RESET, total_tracking_time / (double) total_images);
    printf(GREEN "[AVG-TIME]: %.4f ms for filter\n" RESET, total_filter_time / (double) total_images);
    printf(GREEN "[AVG-TIME]: %.4f ms for total\n" RESET, total_frame_time / (double) total_images);
#endif

    // Update our distance traveled
    if(timelastupdate != -1 && state->_clones_IMU.find(timelastupdate) != state->_clones_IMU.end()) {
        Eigen::Matrix<double,3,1> dx = state->_imu->pos() - state->_clones_IMU.at(timelastupdate)->pos();
        distance += dx.norm();
    }
    timelastupdate = timestamp;

    // Finally if we are saving stats to file, lets save it to file
    if(params.record_timing_information && of_statistics.is_open()) {
        // We want to publish in the IMU clock frame
        // The timestamp in the state will be the last camera time
        double t_ItoC = state->_calib_dt_CAMtoIMU->value()(0);
        double timestamp_inI = state->_timestamp + t_ItoC;
        // Append to the file
        of_statistics << std::fixed << std::setprecision(15)
                      << timestamp_inI << ","
                      << std::fixed << std::setprecision(5)
                      << time_track << "," << time_prop << "," << time_msckf << ",";
        if(state->_options.max_slam_features > 0) {
            of_statistics << time_slam_update << "," << time_slam_delay << ",";
        }
        of_statistics << time_marg << "," << time_total << ",";
        of_statistics << state->_imu->quat()(0)<<","<<state->_imu->quat()(1)<<","<<state->_imu->quat()(2)<<","<<state->_imu->quat()(3)<<","; 
        of_statistics << state->_imu->pos()(0)<<","<<state->_imu->pos()(1)<<","<<state->_imu->pos()(2)<<","<<distance<< std::endl;
        of_statistics.flush();
    }


#ifndef NDEBUG
    // Debug, print our current state
    printf("q_GtoI = %.3f,%.3f,%.3f,%.3f | p_IinG = %.3f,%.3f,%.3f | dist = %.2f (meters)\n",
            state->_imu->quat()(0),state->_imu->quat()(1),state->_imu->quat()(2),state->_imu->quat()(3),
            state->_imu->pos()(0),state->_imu->pos()(1),state->_imu->pos()(2),distance);
    printf("bg = %.4f,%.4f,%.4f | ba = %.4f,%.4f,%.4f\n",
             state->_imu->bias_g()(0),state->_imu->bias_g()(1),state->_imu->bias_g()(2),
             state->_imu->bias_a()(0),state->_imu->bias_a()(1),state->_imu->bias_a()(2));
#endif


// #ifndef NDEBUG
//     // Debug for camera imu offset
//     if(state->_options.do_calib_camera_timeoffset) {
//         printf("camera-imu timeoffset = %.5f\n",state->_calib_dt_CAMtoIMU->value()(0));
//     }
// #endif

// #ifndef NDEBUG
//     // Debug for camera intrinsics
//     if(state->_options.do_calib_camera_intrinsics) {
//         for(int i=0; i<state->_options.num_cameras; i++) {
//             Vec* calib = state->_cam_intrinsics.at(i);
//             printf("cam%d intrinsics = %.3f,%.3f,%.3f,%.3f | %.3f,%.3f,%.3f,%.3f\n",(int)i,
//                      calib->value()(0),calib->value()(1),calib->value()(2),calib->value()(3),
//                      calib->value()(4),calib->value()(5),calib->value()(6),calib->value()(7));
//         }
//     }
// #endif

// #ifndef NDEBUG
//     // Debug for camera extrinsics
//     if(state->_options.do_calib_camera_pose) {
//         for(int i=0; i<state->_options.num_cameras; i++) {
//             PoseJPL* calib = state->_calib_IMUtoCAM.at(i);
//             printf("cam%d extrinsics = %.3f,%.3f,%.3f,%.3f | %.3f,%.3f,%.3f\n",(int)i,
//                      calib->quat()(0),calib->quat()(1),calib->quat()(2),calib->quat()(3),
//                      calib->pos()(0),calib->pos()(1),calib->pos()(2));
//         }
//     }
// #endif

}

void VioManager::recover_sliding_window(double timestamp, const char* reason) {
    if(state == nullptr || state->_imu == nullptr) return;

    // 1. Preserve yaw while gently re-aligning roll/pitch to gravity if recent IMU specific force is near 1g
    Eigen::Matrix3d R_GtoI_new = state->_imu->quat().allFinite() ? state->_imu->Rot() : Eigen::Matrix3d::Identity();
    Eigen::Vector3d last_w = Eigen::Vector3d::Zero();

    const auto &imu_buf = propagator->get_imu_data();
    const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
    const double t_imu_end = timestamp + t_off;
    Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
    int n_imu = 0;

    for(auto it = imu_buf.rbegin(); it != imu_buf.rend(); ++it) {
        if(it->timestamp > t_imu_end + 0.010) continue;
        if(it->timestamp < t_imu_end - 0.25) break;
        a_sum += it->am;
        w_sum += it->wm;
        n_imu++;
    }
    if(n_imu > 0) {
        Eigen::Vector3d w_mean = w_sum / static_cast<double>(n_imu);
        last_w = w_mean - last_good_bg;
        Eigen::Vector3d a_corr = (a_sum / static_cast<double>(n_imu)) - last_good_ba;
        const double a_norm = a_corr.norm();
        const double g_norm = params.gravity.norm();
        if(std::abs(a_norm - g_norm) < 1.2 && last_w.norm() < 1.5 && a_norm > 1e-3) {
            Eigen::Vector3d z_col = a_corr / a_norm; // image of world +Z_G in IMU frame
            Eigen::Vector3d x_raw = R_GtoI_new.col(0);
            Eigen::Vector3d y_col = z_col.cross(x_raw);
            if(y_col.norm() > 1e-4) {
                y_col.normalize();
                Eigen::Vector3d x_col = y_col.cross(z_col).normalized();
                R_GtoI_new.col(0) = x_col;
                R_GtoI_new.col(1) = y_col;
                R_GtoI_new.col(2) = z_col;
            }
        }
    }

    // 2. Re-anchor position smoothly at last validated position if filter drifted away
    Eigen::Vector3d p_new = last_good_pos;
    if(state->_imu->pos().allFinite() && (state->_imu->pos() - last_good_pos).norm() <= 0.30) {
        p_new = state->_imu->pos();
    }

    Eigen::Matrix<double, 16, 1> new_imu_val;
    new_imu_val.block<4, 1>(0, 0)  = rot_2_quat(R_GtoI_new);
    new_imu_val.block<3, 1>(4, 0)  = p_new;
    new_imu_val.block<3, 1>(7, 0)  = Eigen::Vector3d::Zero();
    new_imu_val.block<3, 1>(10, 0) = last_good_bg;
    new_imu_val.block<3, 1>(13, 0) = last_good_ba;

    const double old_v = state->_imu->vel().allFinite() ? state->_imu->vel().norm() : -1.0;
    StateHelper::reset_sliding_window_and_imu_cov(state, new_imu_val, timestamp, last_w);

    // 3. Purge pre-`timestamp` corrupted measurements while keeping current-frame (`timestamp`) stereo points!
    if(trackFEATS != nullptr) {
        trackFEATS->get_feature_database()->cleanup_measurements(timestamp - 1e-6);
    }
    if(trackARUCO != nullptr) {
        trackARUCO->get_feature_database()->cleanup_measurements(timestamp - 1e-6);
    }

    consecutive_lockout_frames = 0;
    recovery_count++;
    last_recovery_time = timestamp;
    last_good_update_time = timestamp;
    last_good_pos = p_new;
    timelastupdate = timestamp;

    printf(YELLOW "[RECOVERY #%d @ %.2fs]: %s (|v|=%.2f m/s -> 0, re-anchored at [%+.3f, %+.3f, %+.3f]m)\n" RESET,
           recovery_count, timestamp, reason, old_v, p_new.x(), p_new.y(), p_new.z());
}























