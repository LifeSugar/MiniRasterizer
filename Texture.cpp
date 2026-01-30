//
// Created by LEI XU on 4/27/19.
//

// STB declarations
#include <stb_image.h>

#include "Texture.hpp"

Texture::Texture(const std::string& name)
{
    unsigned char* data = stbi_load(name.c_str(), &width, &height, &channels, 0);
    if (!data)
    {
        std::cerr << "Warning: Failed to load texture from: " << name << std::endl;
        // Create a default 1x1 white texture to prevent crash
        width = 1;
        height = 1;
        channels = 3;
        // Use malloc to be compatible with stbi_image_free
        data = (unsigned char*)malloc(3);
        if (data) {
            data[0] = 255; data[1] = 255; data[2] = 255;
        }
    }
    
    // Use shared_ptr with custom deleter that calls stbi_image_free
    image_data = std::shared_ptr<unsigned char>(data, [](unsigned char* p) {
        if (p) stbi_image_free(p);
    });
}
// Destructor removed as shared_ptr handles cleanup