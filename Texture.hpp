//
// Created by LEI XU on 4/27/19.
//

#ifndef RASTERIZER_TEXTURE_H
#define RASTERIZER_TEXTURE_H
#include "global.hpp"
#include <eigen3/Eigen/Eigen>
#include <iostream>
#include <memory>

class Texture{
private:
    std::shared_ptr<unsigned char> image_data;

public:
    int width, height;
    int channels;

    Texture(const std::string& name);
    // Destructor not needed as shared_ptr handles cleanup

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
        
        int index = (v_img * width + u_img) * channels;
        // Check if image_data is valid
        if (!image_data) return Eigen::Vector3f(0, 0, 0);

        unsigned char* data = image_data.get();
        if (channels >= 3) {
            return Eigen::Vector3f(data[index], data[index+1], data[index+2]);
        } else if (channels == 1) {
            // Grayscale
            return Eigen::Vector3f(data[index], data[index], data[index]);
        }
        return Eigen::Vector3f(255, 255, 255);
    }

};
#endif //RASTERIZER_TEXTURE_H
