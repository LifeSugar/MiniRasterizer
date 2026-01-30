//
// Created by LEI XU on 4/27/19.
//

#ifndef RASTERIZER_TEXTURE_H
#define RASTERIZER_TEXTURE_H
#include "global.hpp"
#include <eigen3/Eigen/Eigen>
#include <opencv2/opencv.hpp>
#include <iostream>
class Texture{
private:
    cv::Mat image_data;

public:
    Texture(const std::string& name)
    {
        image_data = cv::imread(name);
        if (image_data.empty())
        {
            std::cerr << "Error: Failed to load texture from: " << name << std::endl;
            std::cerr << "Please check if the file exists and the path is correct." << std::endl;
            // Create a default 1x1 texture to prevent crash
            image_data = cv::Mat(1, 1, CV_8UC3, cv::Scalar(255, 255, 255));
            width = 1;
            height = 1;
            return;
        }
        cv::cvtColor(image_data, image_data, cv::COLOR_RGB2BGR);
        width = image_data.cols;
        height = image_data.rows;
    }

    int width, height;

    Eigen::Vector3f getColor(float u, float v)
    {
        // Clamp u and v to [0, 1]
        if (u < 0) u = 0;
        if (u > 1) u = 1;
        if (v < 0) v = 0;
        if (v > 1) v = 1;
        
        // Convert to pixel coordinates and clamp to valid range [0, width-1] and [0, height-1]
        auto u_img = std::min(static_cast<int>(u * width), width - 1);
        auto v_img = std::min(static_cast<int>((1 - v) * height), height - 1);
        
        auto color = image_data.at<cv::Vec3b>(v_img, u_img);
        return Eigen::Vector3f(color[0], color[1], color[2]);
    }

};
#endif //RASTERIZER_TEXTURE_H
