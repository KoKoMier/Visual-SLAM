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
#include "TrackKLT.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "tracyHelper.h"

using namespace ov_core;


void TrackKLT::apply_rotation_prior_seed(size_t cam_id, int img_w, int img_h,
                                         const std::vector<cv::KeyPoint> &pts_prev,
                                         std::vector<cv::KeyPoint> &pts_seed_out) {
    pts_seed_out = pts_prev;
    Eigen::Matrix3d R_prior = Eigen::Matrix3d::Identity();
    bool use_prior = false;
    {
        std::unique_lock<std::mutex> lck(mtx_rot_prior);
        auto it = has_rot_prior.find(cam_id);
        if (it != has_rot_prior.end() && it->second) {
            R_prior = rot_prior_Cprev_to_Ccurr[cam_id];
            it->second = false;
            use_prior = true;
        }
    }
    if (!use_prior || pts_prev.empty()) return;
    if (camera_k_OPENCV.find(cam_id) == camera_k_OPENCV.end() ||
        camera_d_OPENCV.find(cam_id) == camera_d_OPENCV.end()) {
        return;
    }

    // Only spend work warping if inter-frame rotation exceeds ~0.4 deg
    const double cos_ang = std::clamp((R_prior.trace() - 1.0) * 0.5, -1.0, 1.0);
    if (cos_ang > 0.999975) return;

    const cv::Matx33d &K = camera_k_OPENCV.at(cam_id);
    const cv::Vec4d &D = camera_d_OPENCV.at(cam_id);
    const bool is_fisheye = (camera_fisheye.find(cam_id) != camera_fisheye.end()) && camera_fisheye.at(cam_id);

    for (size_t i = 0; i < pts_prev.size(); ++i) {
        cv::Point2f un = undistort_point(pts_prev[i].pt, cam_id);
        Eigen::Vector3d ray_curr = R_prior * Eigen::Vector3d(un.x, un.y, 1.0);
        if (ray_curr.z() <= 0.20) {
            pts_seed_out[i].pt = cv::Point2f(-100.0f, -100.0f);
            continue;
        }
        const double xn = ray_curr.x() / ray_curr.z();
        const double yn = ray_curr.y() / ray_curr.z();

        double xd = xn, yd = yn;
        if (is_fisheye) {
            const double r = std::sqrt(xn * xn + yn * yn);
            if (r > 1e-8) {
                const double th = std::atan(r);
                const double th2 = th * th;
                const double thd = th * (1.0 + D(0) * th2 + D(1) * th2 * th2 + D(2) * th2 * th2 * th2 + D(3) * th2 * th2 * th2 * th2);
                xd = (thd / r) * xn;
                yd = (thd / r) * yn;
            }
        } else {
            const double r2 = xn * xn + yn * yn;
            const double r4 = r2 * r2;
            const double radial = 1.0 + D(0) * r2 + D(1) * r4;
            xd = xn * radial + 2.0 * D(2) * xn * yn + D(3) * (r2 + 2.0 * xn * xn);
            yd = yn * radial + D(2) * (r2 + 2.0 * yn * yn) + 2.0 * D(3) * xn * yn;
        }
        const float u_pred = static_cast<float>(K(0, 0) * xd + K(0, 2));
        const float v_pred = static_cast<float>(K(1, 1) * yd + K(1, 2));
        if (u_pred >= 2.0f && u_pred < static_cast<float>(img_w - 2) &&
            v_pred >= 2.0f && v_pred < static_cast<float>(img_h - 2)) {
            pts_seed_out[i].pt = cv::Point2f(u_pred, v_pred);
        } else if (u_pred < -12.0f || u_pred > static_cast<float>(img_w + 12) ||
                   v_pred < -12.0f || v_pred > static_cast<float>(img_h + 12)) {
            // Pre-reject features that physically rotated out of camera FoV so they never match interior corners & corrupt RANSAC
            pts_seed_out[i].pt = cv::Point2f(-100.0f, -100.0f);
        }
    }
}


void TrackKLT::feed_monocular(double timestamp, cv::Mat &img, size_t cam_id) {
    __ZoneScoped;

    // Start timing
    rT1 =  boost::posix_time::microsec_clock::local_time();

    // Lock this data feed for this camera
    std::unique_lock<std::mutex> lck(mtx_feeds.at(cam_id));

    // Adaptive CLAHE contrast normalization (caps noise amplification on flat indoor walls/desks)
    {
        cv::Mat img_clahe;
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.5, cv::Size(8, 8));
        clahe->apply(img, img_clahe);
        img = img_clahe;
    }

    // Extract the new image pyramid
    std::vector<cv::Mat> imgpyr;
    cv::buildOpticalFlowPyramid(img, imgpyr, win_size, pyr_levels);
    rT2 =  boost::posix_time::microsec_clock::local_time();

    // If we didn't have any successful tracks last time, just extract this time
    // This also handles, the tracking initalization on the first call to this extractor
    if(pts_last[cam_id].empty()) {
        // Detect new features
        perform_detection_monocular(imgpyr, pts_last[cam_id], ids_last[cam_id]);
        // Save the current image and pyramid
        img_last[cam_id] = img.clone();
        img_pyramid_last[cam_id] = imgpyr;
        return;
    }

    // First we should make that the last images have enough features so we can do KLT
    // This will "top-off" our number of tracks so always have a constant number
    perform_detection_monocular(img_pyramid_last[cam_id], pts_last[cam_id], ids_last[cam_id]);
    rT3 =  boost::posix_time::microsec_clock::local_time();

    //===================================================================================
    //===================================================================================

    // Debug
    //printf("current points = %d,%d\n",(int)pts_left_last.size(),(int)pts_right_last.size());

    // Our return success masks, and gyro-predicted new features
    std::vector<uchar> mask_ll;
    std::vector<cv::KeyPoint> pts_left_new;
    apply_rotation_prior_seed(cam_id, img.cols, img.rows, pts_last[cam_id], pts_left_new);

    // Lets track temporally
    perform_matching(img_pyramid_last[cam_id],imgpyr,pts_last[cam_id],pts_left_new,cam_id,cam_id,mask_ll);
    rT4 =  boost::posix_time::microsec_clock::local_time();

    //===================================================================================
    //===================================================================================

    // If any of our mask is empty, that means we didn't have enough to do ransac, so just return
    if(mask_ll.empty()) {
        img_last[cam_id] = img.clone();
        img_pyramid_last[cam_id] = imgpyr;
        pts_last[cam_id].clear();
        ids_last[cam_id].clear();
        printf(RED "[KLT-EXTRACTOR]: Failed to get enough points to do RANSAC, resetting.....\n" RESET);
        return;
    }

    // Get our "good tracks"
    std::vector<cv::KeyPoint> good_left;
    std::vector<size_t> good_ids_left;

    // Loop through all left points
    for(size_t i=0; i<pts_left_new.size(); i++) {
        // Ensure we do not have any bad KLT tracks (i.e., points are negative)
        if(pts_left_new[i].pt.x < 0 || pts_left_new[i].pt.y < 0)
            continue;
        // If it is a good track, and also tracked from left to right
        if(mask_ll[i]) {
            good_left.push_back(pts_left_new[i]);
            good_ids_left.push_back(ids_last[cam_id][i]);
        }
    }


    //===================================================================================
    //===================================================================================


    // Update our feature database, with theses new observations
    for(size_t i=0; i<good_left.size(); i++) {
        cv::Point2f npt_l = undistort_point(good_left.at(i).pt, cam_id);
        database->update_feature(good_ids_left.at(i), timestamp, cam_id,
                                 good_left.at(i).pt.x, good_left.at(i).pt.y,
                                 npt_l.x, npt_l.y);
    }

    // Move forward in time
    img_last[cam_id] = img.clone();
    img_pyramid_last[cam_id] = imgpyr;
    pts_last[cam_id] = good_left;
    ids_last[cam_id] = good_ids_left;
    rT5 =  boost::posix_time::microsec_clock::local_time();

    // Timing information
    //printf("[TIME-KLT]: %.4f seconds for pyramid\n",(rT2-rT1).total_microseconds() * 1e-6);
    //printf("[TIME-KLT]: %.4f seconds for detection\n",(rT3-rT2).total_microseconds() * 1e-6);
    //printf("[TIME-KLT]: %.4f seconds for temporal klt\n",(rT4-rT3).total_microseconds() * 1e-6);
    //printf("[TIME-KLT]: %.4f seconds for feature DB update (%d features)\n",(rT5-rT4).total_microseconds() * 1e-6, (int)good_left.size());
    //printf("[TIME-KLT]: %.4f seconds for total\n",(rT5-rT1).total_microseconds() * 1e-6);


}


void TrackKLT::feed_stereo(double timestamp, cv::Mat &img_leftin, cv::Mat &img_rightin, size_t cam_id_left, size_t cam_id_right) {
    __ZoneScoped;

    // Start timing
    rT1 =  boost::posix_time::microsec_clock::local_time();

    // Lock this data feed for this camera
    std::unique_lock<std::mutex> lck1(mtx_feeds.at(cam_id_left));
    std::unique_lock<std::mutex> lck2(mtx_feeds.at(cam_id_right));

    cv::Mat img_left, img_right;
{
    __ZoneScopedN("cv::CLAHE");
    std::thread t_lhe([&]() {
        cv::Ptr<cv::CLAHE> clahe_l = cv::createCLAHE(2.5, cv::Size(8, 8));
        clahe_l->apply(img_leftin, img_left);
    });
    std::thread t_rhe([&]() {
        cv::Ptr<cv::CLAHE> clahe_r = cv::createCLAHE(2.5, cv::Size(8, 8));
        clahe_r->apply(img_rightin, img_right);
    });
    t_lhe.join();
    t_rhe.join();
}

    // Extract image pyramids (boost seems to require us to put all the arguments even if there are defaults....)
    std::vector<cv::Mat> imgpyr_left, imgpyr_right;
{
    __ZoneScopedN("cv::buildOpticalFlowPyramid");
    std::thread t_lp([&]() {
        cv::buildOpticalFlowPyramid(img_left, imgpyr_left, win_size, pyr_levels, false,
                                    cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, true);
    });
    std::thread t_rp([&]() {
        cv::buildOpticalFlowPyramid(img_right, imgpyr_right, win_size, pyr_levels, false,
                                    cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, true);
    });
    t_lp.join();
    t_rp.join();
}

    rT2 =  boost::posix_time::microsec_clock::local_time();

    // If we didn't have any successful tracks last time, just extract this time
    // This also handles, the tracking initalization on the first call to this extractor
    if(pts_last[cam_id_left].empty() || pts_last[cam_id_right].empty()) {
        // Track into the new image
        perform_detection_stereo(imgpyr_left, imgpyr_right, pts_last[cam_id_left], pts_last[cam_id_right], ids_last[cam_id_left], ids_last[cam_id_right]);
        // Save the current image and pyramid
        img_last[cam_id_left] = img_left.clone();
        img_last[cam_id_right] = img_right.clone();
        img_pyramid_last[cam_id_left] = imgpyr_left;
        img_pyramid_last[cam_id_right] = imgpyr_right;
        return;
    }

    // First we should make that the last images have enough features so we can do KLT
    // This will "top-off" our number of tracks so always have a constant number
    perform_detection_stereo(img_pyramid_last[cam_id_left], img_pyramid_last[cam_id_right],
                             pts_last[cam_id_left], pts_last[cam_id_right],
                             ids_last[cam_id_left], ids_last[cam_id_right]);
    rT3 =  boost::posix_time::microsec_clock::local_time();


    //===================================================================================
    //===================================================================================

    // Our return success masks, and gyro-predicted new features
    std::vector<uchar> mask_ll, mask_rr;
    std::vector<cv::KeyPoint> pts_left_new, pts_right_new;
    apply_rotation_prior_seed(cam_id_left, img_left.cols, img_left.rows, pts_last[cam_id_left], pts_left_new);
    apply_rotation_prior_seed(cam_id_right, img_right.cols, img_right.rows, pts_last[cam_id_right], pts_right_new);

{
    __ZoneScopedN("TrackKLT::perform_matching");
    // Lets track temporally
#ifdef ILLIXR_INTEGRATION
    std::thread t_ll = std::thread(&TrackKLT::perform_matching, this, boost::cref(img_pyramid_last[cam_id_left]), boost::cref(imgpyr_left),
                                       boost::ref(pts_last[cam_id_left]), boost::ref(pts_left_new), cam_id_left, cam_id_left, boost::ref(mask_ll));
    std::thread t_rr = std::thread(&TrackKLT::perform_matching, this, boost::cref(img_pyramid_last[cam_id_right]), boost::cref(imgpyr_right),
                                       boost::ref(pts_last[cam_id_right]), boost::ref(pts_right_new), cam_id_right, cam_id_right, boost::ref(mask_rr));
#else /// ILLIXR_INTEGRATION
    boost::thread t_ll = boost::thread(&TrackKLT::perform_matching, this, boost::cref(img_pyramid_last[cam_id_left]), boost::cref(imgpyr_left),
                                       boost::ref(pts_last[cam_id_left]), boost::ref(pts_left_new), cam_id_left, cam_id_left, boost::ref(mask_ll));
    boost::thread t_rr = boost::thread(&TrackKLT::perform_matching, this, boost::cref(img_pyramid_last[cam_id_right]), boost::cref(imgpyr_right),
                                       boost::ref(pts_last[cam_id_right]), boost::ref(pts_right_new), cam_id_right, cam_id_right, boost::ref(mask_rr));
#endif /// ILLIXR_INTEGRATION

    // Wait till both threads finish
    t_ll.join();
    t_rr.join();
}

    rT4 =  boost::posix_time::microsec_clock::local_time();


    //===================================================================================
    //===================================================================================


    // left to right matching
    // TODO: we should probably still do this to reject outliers
    // TODO: maybe we should collect all tracks that are in both frames and make they pass this?
    //std::vector<uchar> mask_lr;
    //perform_matching(imgpyr_left, imgpyr_right, pts_left_new, pts_right_new, cam_id_left, cam_id_right, mask_lr);
    rT5 =  boost::posix_time::microsec_clock::local_time();


    //===================================================================================
    //===================================================================================

    // If any of our masks are empty, that means we didn't have enough to do ransac, so just return
    if(mask_ll.empty() || mask_rr.empty()) {
        img_last[cam_id_left] = img_left.clone();
        img_last[cam_id_right] = img_right.clone();
        img_pyramid_last[cam_id_left] = imgpyr_left;
        img_pyramid_last[cam_id_right] = imgpyr_right;
        pts_last[cam_id_left].clear();
        pts_last[cam_id_right].clear();
        ids_last[cam_id_left].clear();
        ids_last[cam_id_right].clear();
        printf(RED "[KLT-EXTRACTOR]: Failed to get enough points to do RANSAC, resetting....." RESET);
        return;
    }

    // Get our "good tracks"
    std::vector<cv::KeyPoint> good_left, good_right;
    std::vector<size_t> good_ids_left, good_ids_right;
{
    __ZoneScopedN("filter good tracks");
    // Loop through all left points
    for(size_t i=0; i<pts_left_new.size(); i++) {
        // Ensure we do not have any bad KLT tracks (i.e., points are negative)
        if(pts_left_new[i].pt.x < 0 || pts_left_new[i].pt.y < 0)
            continue;
        // See if we have the same feature in the right
        bool found_right = false;
        size_t index_right = 0;
        for(size_t n=0; n<ids_last[cam_id_right].size(); n++) {
            if(ids_last[cam_id_left].at(i)==ids_last[cam_id_right].at(n)) {
                found_right = true;
                index_right = n;
                break;
            }
        }
        // If it is a good track, and also tracked from left to right
        // Else track it as a mono feature in just the left image
        if(mask_ll[i] && found_right && mask_rr[index_right]) {
            // Ensure we do not have any bad KLT tracks (i.e., points are negative)
            if(pts_right_new.at(index_right).pt.x < 0 || pts_right_new.at(index_right).pt.y < 0)
                continue;
            good_left.push_back(pts_left_new.at(i));
            good_right.push_back(pts_right_new.at(index_right));
            good_ids_left.push_back(ids_last[cam_id_left].at(i));
            good_ids_right.push_back(ids_last[cam_id_right].at(index_right));
            //std::cout << "adding to stereo - " << ids_last[cam_id_left].at(i) << " , " << ids_last[cam_id_right].at(index_right) << std::endl;
        } else if(mask_ll[i]) {
            good_left.push_back(pts_left_new.at(i));
            good_ids_left.push_back(ids_last[cam_id_left].at(i));
            //std::cout << "adding to left - " << ids_last[cam_id_left].at(i) << std::endl;
        }
    }

    // Loop through all right points
    for(size_t i=0; i<pts_right_new.size(); i++) {
        // Ensure we do not have any bad KLT tracks (i.e., points are negative)
        if(pts_right_new[i].pt.x < 0 || pts_right_new[i].pt.y < 0)
            continue;
        // See if we have the same feature in the right
        bool added_already = (std::find(good_ids_right.begin(),good_ids_right.end(),ids_last[cam_id_right].at(i))!=good_ids_right.end());
        // If it has not already been added as a good feature, add it as a mono track
        if(mask_rr[i] && !added_already) {
            good_right.push_back(pts_right_new.at(i));
            good_ids_right.push_back(ids_last[cam_id_right].at(i));
            //std::cout << "adding to right - " << ids_last[cam_id_right].at(i) << std::endl;
        }
    }
}
    //===================================================================================
    //===================================================================================
{
    __ZoneScopedN("Update feature DB");
    // Update our feature database, with theses new observations
    for(size_t i=0; i<good_left.size(); i++) {
        cv::Point2f npt_l = undistort_point(good_left.at(i).pt, cam_id_left);
        database->update_feature(good_ids_left.at(i), timestamp, cam_id_left,
                                 good_left.at(i).pt.x, good_left.at(i).pt.y,
                                 npt_l.x, npt_l.y);
    }
    for(size_t i=0; i<good_right.size(); i++) {
        cv::Point2f npt_r = undistort_point(good_right.at(i).pt, cam_id_right);
        database->update_feature(good_ids_right.at(i), timestamp, cam_id_right,
                                 good_right.at(i).pt.x, good_right.at(i).pt.y,
                                 npt_r.x, npt_r.y);
    }
}
    // Move forward in time
    img_last[cam_id_left] = img_left.clone();
    img_last[cam_id_right] = img_right.clone();
    img_pyramid_last[cam_id_left] = imgpyr_left;
    img_pyramid_last[cam_id_right] = imgpyr_right;
    pts_last[cam_id_left] = good_left;
    pts_last[cam_id_right] = good_right;
    ids_last[cam_id_left] = good_ids_left;
    ids_last[cam_id_right] = good_ids_right;
    rT6 =  boost::posix_time::microsec_clock::local_time();

#ifndef NDEBUG
    // Timing information
    const auto pyramid_time = (rT2-rT1).total_microseconds() * 1e-3;
    const auto detection_time = (rT3-rT2).total_microseconds() * 1e-3;
    const auto temporal_klt_time = (rT4-rT3).total_microseconds() * 1e-3;
    const auto stereo_klt_time = (rT5-rT4).total_microseconds() * 1e-3;
    const auto matching_time = temporal_klt_time + stereo_klt_time;
    const auto db_time = (rT6-rT5).total_microseconds() * 1e-3;
    const auto total = (rT6-rT1).total_microseconds() * 1e-3;

    total_images++;
    total_pyramid_time += pyramid_time;
    total_detection_time += detection_time;
    total_matching_time += matching_time;
    total_db_time += db_time;
    total_time += total;

    printf(CYAN "[TIME-KLT]: %.4f ms for pyramid\n" RESET, pyramid_time);
    printf(CYAN "[TIME-KLT]: %.4f ms for detection\n" RESET, detection_time);
    printf(CYAN "[TIME-KLT]: %.4f ms for temporal klt\n" RESET, temporal_klt_time);
    printf(CYAN "[TIME-KLT]: %.4f ms for stereo klt\n" RESET, stereo_klt_time);
    printf(CYAN "[TIME-KLT]: %.4f ms for feature DB update (%d features)\n" RESET, db_time, (int)good_left.size());
    printf(CYAN "[TIME-KLT]: %.4f ms for total\n" RESET, total);

    printf(WHITE "[AVG-TIME-KLT]: %.4f ms for pyramid\n" RESET, total_pyramid_time / (double) total_images);
    printf(WHITE "[AVG-TIME-KLT]: %.4f ms for detection\n" RESET, total_detection_time / (double) total_images);
    printf(WHITE "[AVG-TIME-KLT]: %.4f ms for matching\n" RESET, total_matching_time / (double) total_images);
    printf(WHITE "[AVG-TIME-KLT]: %.4f ms for feature DB update\n" RESET, total_db_time / (double) total_images);
    printf(WHITE "[AVG-TIME-KLT]: %.4f ms for total\n" RESET, total_time / (double) total_images);
#endif /// NDEBUG
}

void TrackKLT::perform_detection_monocular(const std::vector<cv::Mat> &img0pyr, std::vector<cv::KeyPoint> &pts0, std::vector<size_t> &ids0) {

    // Create a 2D occupancy grid for this current image
    // Note that we scale this down, so that each grid point is equal to a set of pixels
    // This means that we will reject points that less then grid_px_size points away then existing features
    Eigen::MatrixXi grid_2d = Eigen::MatrixXi::Zero((int)(img0pyr.at(0).rows/min_px_dist)+2, (int)(img0pyr.at(0).cols/min_px_dist)+2);
    auto it0 = pts0.begin();
    auto it2 = ids0.begin();
    while(it0 != pts0.end()) {
        // Get current left keypoint
        cv::KeyPoint kpt = *it0;
        // Check if this keypoint is near another point
        if(grid_2d((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1) {
            it0 = pts0.erase(it0);
            it2 = ids0.erase(it2);
            continue;
        }
        // Else we are good, move forward to the next point
        grid_2d((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
        it0++;
        it2++;
    }

    // First compute how many more features we need to extract from this image
    int num_featsneeded = num_features - (int)pts0.size();

    // If we don't need any features, just return
    if(num_featsneeded < 1)
        return;

    // Extract our features (use fast with griding)
    std::vector<cv::KeyPoint> pts0_ext;
    Grider_FAST::perform_griding(img0pyr.at(0), pts0_ext, num_featsneeded, grid_x, grid_y, threshold, true);

    // Now, reject features that are close a current feature
    std::vector<cv::KeyPoint> kpts0_new;
    std::vector<cv::Point2f> pts0_new;
    for(auto& kpt : pts0_ext) {
        // See if there is a point at this location
        if(grid_2d((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1)
            continue;
        // Else lets add it!
        kpts0_new.push_back(kpt);
        pts0_new.push_back(kpt.pt);
        grid_2d((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
    }

    // Loop through and record only ones that are valid
    for(size_t i=0; i<pts0_new.size(); i++) {
        // update the uv coordinates
        kpts0_new.at(i).pt = pts0_new.at(i);
        // append the new uv coordinate
        pts0.push_back(kpts0_new.at(i));
        // move id foward and append this new point
        size_t temp = ++currid;
        ids0.push_back(temp);
    }

}


void TrackKLT::perform_detection_stereo(const std::vector<cv::Mat> &img0pyr, const std::vector<cv::Mat> &img1pyr,
                                        std::vector<cv::KeyPoint> &pts0, std::vector<cv::KeyPoint> &pts1,
                                        std::vector<size_t> &ids0, std::vector<size_t> &ids1) {

    __ZoneScoped;

    // Create a 2D occupancy grid for this current image
    // Note that we scale this down, so that each grid point is equal to a set of pixels
    // This means that we will reject points that less then grid_px_size points away then existing features
    Eigen::MatrixXi grid_2d_0 = Eigen::MatrixXi::Zero((int)(img0pyr.at(0).rows/min_px_dist)+2, (int)(img0pyr.at(0).cols/min_px_dist)+2);
    Eigen::MatrixXi grid_2d_1 = Eigen::MatrixXi::Zero((int)(img1pyr.at(0).rows/min_px_dist)+2, (int)(img1pyr.at(0).cols/min_px_dist)+2);
    auto it0 = pts0.begin();
    auto it1 = ids0.begin();
    while(it0 != pts0.end()) {
        // Get current left keypoint
        cv::KeyPoint kpt = *it0;
        // Check if this keypoint is near another point
        if(grid_2d_0((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1) {
            it0 = pts0.erase(it0);
            it1 = ids0.erase(it1);
            continue;
        }
        // Else we are good, move forward to the next point
        grid_2d_0((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
        it0++;
        it1++;
    }
    it0 = pts1.begin();
    it1 = ids1.begin();
    while(it0 != pts1.end()) {
        // Get current right keypoint
        cv::KeyPoint kpt = *it0;
        // Check if this keypoint is near another point
        if(grid_2d_1((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1) {
            it0 = pts1.erase(it0);
            it1 = ids1.erase(it1);
            continue;
        }
        // Else we are good, move forward to the next point
        grid_2d_1((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
        it0++;
        it1++;
    }

    // First compute how many more features we need to extract from this image
    int num_featsneeded_0 = num_features - (int)pts0.size();

    // LEFT: if we need features we should extract them in the current frame
    // LEFT: we will also try to track them from this frame over to the right frame
    // LEFT: in the case that we have two features that are the same, then we should merge them
    if(num_featsneeded_0 > 1) {

        // Extract our features (use fast with griding)
        std::vector<cv::KeyPoint> pts0_ext;
        Grider_FAST::perform_griding(img0pyr.at(0), pts0_ext, num_featsneeded_0, grid_x, grid_y, threshold, true);

        // Now, reject features that are close a current feature
        std::vector<cv::KeyPoint> kpts0_new;
        std::vector<cv::Point2f> pts0_new;
        for(auto& kpt : pts0_ext) {
            // See if there is a point at this location
            if(grid_2d_0((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1)
                continue;
            // Else lets add it!
            kpts0_new.push_back(kpt);
            pts0_new.push_back(kpt.pt);
            grid_2d_0((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
        }

        // Initialize right-camera search locations via calibrated cam0->cam1 infinite-depth intrinsics transfer
        // (resolves principal-point & focal offsets such as |cx0 - cx1| ~ 37 px on side-by-side USB stereo rigs)
        std::vector<cv::KeyPoint> kpts1_new = kpts0_new;
        std::vector<cv::Point2f> pts1_new = pts0_new;
        if(camera_k_OPENCV.find(0) != camera_k_OPENCV.end() && camera_k_OPENCV.find(1) != camera_k_OPENCV.end()) {
            const cv::Matx33d &K1 = camera_k_OPENCV.at(1);
            const int w1 = img1pyr.at(0).cols;
            const int h1 = img1pyr.at(0).rows;
            for(size_t i=0; i<pts0_new.size(); i++) {
                cv::Point2f un0 = undistort_point(pts0_new.at(i), 0);
                float u1_init = static_cast<float>(K1(0, 0) * un0.x + K1(0, 2));
                float v1_init = static_cast<float>(K1(1, 1) * un0.y + K1(1, 2));
                if(u1_init >= 0.0f && u1_init < static_cast<float>(w1) &&
                   v1_init >= 0.0f && v1_init < static_cast<float>(h1)) {
                    pts1_new.at(i) = cv::Point2f(u1_init, v1_init);
                    kpts1_new.at(i).pt = pts1_new.at(i);
                }
            }
        }

        // If we have points, do KLT tracking to get the valid projections
        if(!pts0_new.empty()) {

            // Do our KLT tracking from the left to the right frame of reference
            // Followed by bidirectional right->left verification to reject motion-blurred / periodic false stereo matches
            std::vector<uchar> mask, mask_back;
            std::vector<float> error, error_back;
            cv::TermCriteria term_crit = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 24, 0.01);
            cv::calcOpticalFlowPyrLK(img0pyr, img1pyr, pts0_new, pts1_new, mask, error, win_size, pyr_levels, term_crit, cv::OPTFLOW_USE_INITIAL_FLOW);

            std::vector<cv::Point2f> pts0_back = pts0_new;
            cv::calcOpticalFlowPyrLK(img1pyr, img0pyr, pts1_new, pts0_back, mask_back, error_back, win_size, pyr_levels, term_crit, cv::OPTFLOW_USE_INITIAL_FLOW);

            // Loop through and record only ones that are valid
            for(size_t i=0; i<pts0_new.size(); i++) {

                // Check that our tracks are in bounds
                bool outof_bounds_0 = (pts0_new.at(i).x < 0 || pts0_new.at(i).y < 0 || pts0_new.at(i).x >= img0pyr.at(0).cols || pts0_new.at(i).y >= img0pyr.at(0).rows);
                bool outof_bounds_1 = (pts1_new.at(i).x < 0 || pts1_new.at(i).y < 0 || pts1_new.at(i).x >= img1pyr.at(0).cols || pts1_new.at(i).y >= img1pyr.at(0).rows);
                bool fb_consistent = (i < mask_back.size() && mask_back[i] == 1 &&
                                      cv::norm(pts0_back.at(i) - pts0_new.at(i)) <= 1.8f);

                // If this is not already in the right image and passes bidirectional stereo consistency, treat it as stereo
                // Otherwise we will treat this as just a monocular track of the feature
                if(!outof_bounds_0 && mask[i] == 1 && fb_consistent && !outof_bounds_1 && !(grid_2d_1((int)(pts1_new.at(i).y/min_px_dist),(int)(pts1_new.at(i).x/min_px_dist)) == 1)) {
                    // update the uv coordinates
                    kpts0_new.at(i).pt = pts0_new.at(i);
                    kpts1_new.at(i).pt = pts1_new.at(i);
                    // append the new uv coordinate
                    pts0.push_back(kpts0_new.at(i));
                    pts1.push_back(kpts1_new.at(i));
                    // move id forward and append this new point
                    size_t temp = ++currid;
                    ids0.push_back(temp);
                    ids1.push_back(temp);
                } else if(!outof_bounds_0) {
                    // update the uv coordinates
                    kpts0_new.at(i).pt = pts0_new.at(i);
                    // append the new uv coordinate
                    pts0.push_back(kpts0_new.at(i));
                    // move id forward and append this new point
                    size_t temp = ++currid;
                    ids0.push_back(temp);
                }
            }

        }
    }

    // RIGHT: if we need features we should extract them in the current frame
    // RIGHT: note that we don't track them to the left as we already did left->right tracking above
    int num_featsneeded_1 = num_features - (int)pts1.size();
    if(num_featsneeded_1 > 1) {

        // Extract our features (use fast with griding)
        std::vector<cv::KeyPoint> pts1_ext;
        Grider_FAST::perform_griding(img1pyr.at(0), pts1_ext, num_featsneeded_1, grid_x, grid_y, threshold, true);

        // Now, reject features that are close a current feature
        for(auto& kpt : pts1_ext) {
            // See if there is a point at this location
            if(grid_2d_1((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) == 1)
                continue;
            // Else lets add it!
            pts1.push_back(kpt);
            size_t temp = ++currid;
            ids1.push_back(temp);
            grid_2d_1((int)(kpt.pt.y/min_px_dist),(int)(kpt.pt.x/min_px_dist)) = 1;
        }


    }


}


void TrackKLT::perform_matching(const std::vector<cv::Mat>& img0pyr, const std::vector<cv::Mat>& img1pyr,
                                std::vector<cv::KeyPoint>& kpts0, std::vector<cv::KeyPoint>& kpts1,
                                size_t id0, size_t id1,
                                std::vector<uchar>& mask_out) {

    // We must have equal vectors
    assert(kpts0.size() == kpts1.size());

    // Return if we don't have any points
    if(kpts0.empty() || kpts1.empty())
        return;

    // Convert keypoints into points (stupid opencv stuff)
    std::vector<cv::Point2f> pts0, pts1;
    for(size_t i=0; i<kpts0.size(); i++) {
        pts0.push_back(kpts0.at(i).pt);
        pts1.push_back(kpts1.at(i).pt);
    }

    // If we don't have enough points for ransac just return empty
    // We set the mask to be all zeros since all points failed RANSAC
    if(pts0.size() < 10) {
        for(size_t i=0; i<pts0.size(); i++)
            mask_out.push_back((uchar)0);
        return;
    }

    // Now do KLT tracking to get the valid new points
    std::vector<uchar> mask_klt;
    std::vector<float> error;
    cv::TermCriteria term_crit = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 24, 0.01);
    cv::calcOpticalFlowPyrLK(img0pyr, img1pyr, pts0, pts1, mask_klt, error, win_size, pyr_levels, term_crit, cv::OPTFLOW_USE_INITIAL_FLOW);


    // Normalize these points, so we can then do ransac
    // We don't want to do ransac on distorted image uvs since the mapping is nonlinear
    std::vector<cv::Point2f> pts0_n, pts1_n;
    for(size_t i=0; i<pts0.size(); i++) {
        pts0_n.push_back(undistort_point(pts0.at(i),id0));
        pts1_n.push_back(undistort_point(pts1.at(i),id1));
    }

    // Do RANSAC outlier rejection (note since we normalized the max pixel error is now in the normalized cords)
    std::vector<uchar> mask_rsc;
    double max_focallength_img0 = std::max(camera_k_OPENCV.at(id0)(0,0),camera_k_OPENCV.at(id0)(1,1));
    double max_focallength_img1 = std::max(camera_k_OPENCV.at(id1)(0,0),camera_k_OPENCV.at(id1)(1,1));
    double max_focallength = std::max(max_focallength_img0,max_focallength_img1);
    cv::findFundamentalMat(pts0_n, pts1_n, cv::FM_RANSAC, ransac_thresh_px / max_focallength, 0.999, mask_rsc);

    // Loop through and record only ones that are valid
    for(size_t i=0; i<mask_klt.size(); i++) {
        auto mask = (uchar)((i < mask_klt.size() && mask_klt[i] && i < mask_rsc.size() && mask_rsc[i])? 1 : 0);
        mask_out.push_back(mask);
    }

    // Copy back the updated positions
    for(size_t i=0; i<pts0.size(); i++) {
        kpts0.at(i).pt = pts0.at(i);
        kpts1.at(i).pt = pts1.at(i);
    }

}



