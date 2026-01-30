#include <iostream>
#include <fstream>
#include <SDL2/SDL.h>
// STB declarations
#include <stb_image_write.h>

#include "global.hpp"
#include "rasterizer.hpp"
#include "Triangle.hpp"
#include "Shader.hpp"
#include "Texture.hpp"
#include "OBJ_Loader.h"

Eigen::Matrix4f get_view_matrix(Eigen::Vector3f eye_pos)
{
    Eigen::Matrix4f view = Eigen::Matrix4f::Identity();

    Eigen::Matrix4f translate;
    translate << 1,0,0,-eye_pos[0],
                 0,1,0,-eye_pos[1],
                 0,0,1,-eye_pos[2],
                 0,0,0,1;

    view = translate*view;

    return view;
}

Eigen::Matrix4f get_model_matrix(float angle)
{
    Eigen::Matrix4f rotation;
    angle = angle * MY_PI / 180.f;
    rotation << cos(angle), 0, sin(angle), 0,
                0, 1, 0, 0,
                -sin(angle), 0, cos(angle), 0,
                0, 0, 0, 1;

    Eigen::Matrix4f scale;
    scale << 2, 0, 0, 0,
              0, 2, 0, 0,
              0, 0, 2, 0,
              0, 0, 0, 1;

    Eigen::Matrix4f translate;
    translate << 1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1;

    return translate * rotation * scale;
}

Eigen::Matrix4f get_projection_matrix(float eye_fov, float aspect_ratio, float zNear, float zFar)
{
    Eigen::Matrix4f projection;

    Eigen::Matrix4f Perspective_to_Orthographic;
    Perspective_to_Orthographic << zNear, 0, 0, 0,
            0, zNear, 0, 0,
            0, 0, zNear + zFar, -zNear*zFar,
            0, 0, 1, 0;

    //将透视的视锥变换到正交的cube中的zFar和zNear是正的，正交的projection变换的n和l是负的
    float HalveFOV = eye_fov/2.0f/180.0f * MY_PI;
    float  top = zNear * std::tan(HalveFOV);
    float  bottom = -top;
    float  right = top * aspect_ratio;
    float  lift = -right;
    float  near = -zNear;
    float  far = -zFar;

    Eigen::Matrix4f Orthographic;
    Orthographic << -2.f/(right - lift), 0, 0, 0,
            0, -2.f/(top - bottom), 0, 0,
            0, 0, -2.f/(near - far), (near + far)/(near - far),
            0, 0, 0, 1;

    projection = Orthographic * Perspective_to_Orthographic;
    return projection;

}

Eigen::Vector3f vertex_shader(const vertex_shader_payload& payload)
{
    return payload.position;
}

Eigen::Vector3f normal_fragment_shader(const fragment_shader_payload& payload) //这里其实是在计算法线向量，然后上颜色
{
    Eigen::Vector3f return_color = (payload.normal.head<3>().normalized() + Eigen::Vector3f(1.0f, 1.0f, 1.0f)) / 2.f;
    Eigen::Vector3f result;
    result << return_color.x() * 255, return_color.y() * 255, return_color.z() * 255;
    return result;
}

static Eigen::Vector3f reflect(const Eigen::Vector3f& vec, const Eigen::Vector3f& axis)
{
    auto costheta = vec.dot(axis);
    return (2 * costheta * axis - vec).normalized();
}

struct light
{
    Eigen::Vector3f position;
    Eigen::Vector3f intensity;
};

Eigen::Vector3f texture_fragment_shader(const fragment_shader_payload& payload)
{
    Eigen::Vector3f return_color = {0.0f, 0.0f, 0.0f};
    if (payload.texture)
    {

        return_color = payload.texture->getColor(payload.tex_coords.x(), payload.tex_coords.y()); //关键部分

    }
    Eigen::Vector3f texture_color;
    texture_color << return_color.x(), return_color.y(), return_color.z();

    Eigen::Vector3f ka = Eigen::Vector3f(0.005f, 0.005f, 0.005f);
    Eigen::Vector3f kd = texture_color / 255.f;
    Eigen::Vector3f ks = Eigen::Vector3f(0.7937f, 0.7937f, 0.7937f);

    auto l1 = light{{20, 20, 20}, {500, 500, 500}};
    auto l2 = light{{-20, 20, 0}, {500, 500, 500}};

    std::vector<light> lights = {l1, l2};
    Eigen::Vector3f amb_light_intensity{10, 10, 10};
    Eigen::Vector3f eye_pos{0, 0, 10};

    float p = 150.0f;

    Eigen::Vector3f color = texture_color;
    Eigen::Vector3f point = payload.view_pos;
    Eigen::Vector3f normal = payload.normal;

    Eigen::Vector3f result_color = {0.0f, 0.0f, 0.0f};
    
    for (auto& light : lights)
    {
        // TODO: For each light source in the code, calculate what the *ambient*, *diffuse*, and *specular*
        // components are. Then, accumulate that result on the *result_color* object.
        auto v = eye_pos - point;
        auto l = light.position - point;
        auto h = (v + l).normalized();
        auto r = l.dot(l);
        auto ambient = ka.cwiseProduct(amb_light_intensity);
        auto diffuse = kd.cwiseProduct(light.intensity / r) * std::max(0.0f, normal.normalized().dot(l.normalized()));
        auto specular = ks.cwiseProduct(light.intensity / r) * std::pow(std::max(0.0f, normal.normalized().dot(h)), p);
        result_color += (ambient + diffuse + specular);
    }

    return result_color * 255.f;
}

Eigen::Vector3f phong_fragment_shader(const fragment_shader_payload& payload)
{
    Eigen::Vector3f ka = Eigen::Vector3f(0.005f, 0.005f, 0.005f); //漫反射系数
    Eigen::Vector3f kd = payload.color; //颜色系数
    Eigen::Vector3f ks = Eigen::Vector3f(0.7937f, 0.7937f, 0.7937f); //高光系数

    auto l1 = light{{20, 20, 20}, {500, 500, 500}};
    auto l2 = light{{-20, 20, 0}, {500, 500, 500}};

    std::vector<light> lights = {l1, l2};
    Eigen::Vector3f amb_light_intensity{10, 10, 10};
    Eigen::Vector3f eye_pos{0, 0, 10};

    float p = 150.0f;

    Eigen::Vector3f color = payload.color;
    Eigen::Vector3f point = payload.view_pos;
    Eigen::Vector3f normal = payload.normal;

    Eigen::Vector3f result_color = {0.0f, 0.0f, 0.0f};
    for (auto& light : lights)
    {
        auto v = eye_pos - point;
        auto l = light.position - point;
        auto h = (v + l).normalized();
        auto r = l.dot(l);
        auto ambient = ka.cwiseProduct(amb_light_intensity);
        auto diffuse = kd.cwiseProduct(light.intensity / r) * std::max(0.0f, normal.normalized().dot(l.normalized()));
        auto specular = ks.cwiseProduct(light.intensity / r) * std::pow(std::max(0.0f, normal.normalized().dot(h)), p);
        result_color += (ambient + diffuse + specular);
        
    }

    return result_color * 255.f;
}



Eigen::Vector3f displacement_fragment_shader(const fragment_shader_payload& payload)
{

    Eigen::Vector3f ka = Eigen::Vector3f(0.005f, 0.005f, 0.005f);
    Eigen::Vector3f kd = payload.color;
    Eigen::Vector3f ks = Eigen::Vector3f(0.7937f, 0.7937f, 0.7937f);

    auto l1 = light{{20, 20, 20}, {500, 500, 500}};
    auto l2 = light{{-20, 20, 0}, {500, 500, 500}};

    std::vector<light> lights = {l1, l2};
    Eigen::Vector3f amb_light_intensity{10, 10, 10};
    Eigen::Vector3f eye_pos{0, 0, 10};

    float p = 150.0f;

    Eigen::Vector3f color = payload.color;
    Eigen::Vector3f point = payload.view_pos;
    Eigen::Vector3f normal = payload.normal;

    float kh = 0.2f, kn = 0.1f;

    // TODO: Implement displacement mapping here
    // Let n = normal = (x, y, z)
    // Vector t = (x*y/sqrt(x*x+z*z),sqrt(x*x+z*z),z*y/sqrt(x*x+z*z))
    // Vector b = n cross product t
    // Matrix TBN = [t b n]
    // dU = kh * kn * (h(u+1/w,v)-h(u,v))
    // dV = kh * kn * (h(u,v+1/h)-h(u,v))
    // Vector ln = (-dU, -dV, 1)
    // Position p = p + kn * n * h(u,v)
    // Normal n = normalize(TBN * ln)
    float x = normal.x();
    float y = normal.y();
    float z = normal.z();
    Eigen::Vector3f t, b;
    t << x * y / std::sqrt(x * x + z * z), std::sqrt(x * x + z * z), z* y / std::sqrt(x * x + z * z);
    b = normal.cross(t);
    Eigen::Matrix3f TBN;
    TBN <<
        t.x(), b.x(), x,
            t.y(), b.y(), y,
            t.z(), b.z(), z;

    float u = payload.tex_coords.x();
    float v = payload.tex_coords.y();
    float w = payload.texture->width;
    float h = payload.texture->height;

    // dU = kh * kn * (h(u+1/w,v)-h(u,v))，
    // dV = kh * kn * (h(u,v+1/h)-h(u,v))
    float dU = kh * kn * (payload.texture->getColor(u + 1.0f / w, v).norm() - payload.texture->getColor(u, v).norm());
    float dV = kh * kn * (payload.texture->getColor(u, v + 1.0f / h).norm() - payload.texture->getColor(u, v).norm());

    // Vector ln = (-dU, -dV, 1)
    // Position p = p + kn * n * h(u,v)
    // Normal n = normalize(TBN * ln)
    Eigen::Vector3f ln;
    ln << -dU, -dV, 1.0f;

    normal = (TBN * ln).normalized();
    point += kn * normal * payload.texture->getColor(u, v).norm();
    Eigen::Vector3f result_color = {0.0f, 0.0f, 0.0f};

    for (auto& light : lights)
    {
        // TODO: For each light source in the code, calculate what the *ambient*, *diffuse*, and *specular*
        // components are. Then, accumulate that result on the *result_color* object.
        //向量l，v，h
        Eigen::Vector3f light_vector = (light.position - point).normalized();//得到后还须归一化
        Eigen::Vector3f view_vector = (eye_pos - point).normalized();
        Eigen::Vector3f half_vector = (light_vector + view_vector).normalized();
        Eigen::Vector3f n_vector = normal.normalized();

        //光源到物体的距离————light到point的
        float r2 = (light.position - point).dot(light.position - point);//利用了 a·b/|a||b|=cos<a,b>

        //ambient 环境光
        Eigen::Vector3f la = ka.cwiseProduct(amb_light_intensity);
        //diffuse 漫反射
        Eigen::Vector3f ld = kd.cwiseProduct(light.intensity / r2) * std::max(0.0f, n_vector.dot(light_vector));
        //specular 高光
        Eigen::Vector3f ls = ks.cwiseProduct(light.intensity / r2) * std::pow(std::max(0.0f, n_vector.dot(half_vector)), p);

        result_color += la + ld + ls;

    }

    return result_color * 255.f;

}


Eigen::Vector3f bump_fragment_shader(const fragment_shader_payload& payload)
{

    Eigen::Vector3f ka = Eigen::Vector3f(0.005f, 0.005f, 0.005f);
    Eigen::Vector3f kd = payload.color;
    Eigen::Vector3f ks = Eigen::Vector3f(0.7937f, 0.7937f, 0.7937f);

    auto l1 = light{ {20, 20, 20}, {500, 500, 500} };
    auto l2 = light{ {-20, 20, 0}, {500, 500, 500} };

    std::vector<light> lights = { l1, l2 };
    Eigen::Vector3f amb_light_intensity{ 10, 10, 10 };
    Eigen::Vector3f eye_pos{ 0, 0, 10 };

    float p = 150.0f;

    Eigen::Vector3f color = payload.color;
    Eigen::Vector3f point = payload.view_pos;
    Eigen::Vector3f normal = payload.normal; //世界空间的法线向量

    float kh = 0.2f, kn = 0.1f;//常量影响系数，类比课上提到的c1和c2

    float x = normal.x();
    float y = normal.y();
    float z = normal.z();
    Eigen::Vector3f t, b;
    t << x * y / std::sqrt(x * x + z * z), std::sqrt(x * x + z * z), z * y / std::sqrt(x * x + z * z);
    b = normal.cross(t);
    Eigen::Matrix3f TBN;
    TBN <<
        t.x(), b.x(), x,
            t.y(), b.y(), y,
            t.z(), b.z(), z;

    float u = payload.tex_coords.x();
    float v = payload.tex_coords.y();
    float w = payload.texture->width;
    float h = payload.texture->height;

    // dU = kh * kn * (h(u+1/w,v)-h(u,v))
    // dV = kh * kn * (h(u,v+1/h)-h(u,v))
    float dU = kh * kn * (payload.texture->getColor(u + 1.0f / w, v).norm() - payload.texture->getColor(u, v).norm());
    float dV = kh * kn * (payload.texture->getColor(u, v + 1.0f / h).norm() - payload.texture->getColor(u, v).norm());

    // Vector ln = (-dU, -dV, 1)
    // Normal n = normalize(TBN * ln)
    Eigen::Vector3f ln;
    ln<<-dU, -dV, 1.0f;
    normal = (TBN * ln).normalized();

    Eigen::Vector3f result_color = {0.0f, 0.0f, 0.0f};
    result_color = normal;

    return result_color * 255.f;

}

// Helper function to find the correct resource path
std::string find_resource_path(const std::string& relative_path)
{
    // Try different possible base paths
    std::vector<std::string> possible_paths = {
        relative_path,                           // Current directory
        "../../" + relative_path,                // From build/debug
        "../" + relative_path,                   // From build
    };
    
    for (const auto& path : possible_paths)
    {
        std::ifstream file(path);
        if (file.good())
        {
            std::cout << "Found resource at: " << path << std::endl;
            return path;
        }
    }
    
    std::cerr << "Warning: Could not find resource: " << relative_path << std::endl;
    return relative_path; // Return original path as fallback
}

#undef main  // Undefine SDL's main macro
int main(int argc, const char** argv)
{
    std::vector<Triangle*> TriangleList;

    float angle = 140.0f;
    bool command_line = false;

    std::string filename = "output.png";
    objl::Loader Loader;
    
    // Find correct path from different working directories
    std::string obj_file = find_resource_path("models/spot/spot_triangulated_good.obj");
    std::string obj_path = obj_file.substr(0, obj_file.find_last_of("/") + 1);

    // Load .obj File
    std::cout << "========================================" << std::endl;
    std::cout << "Loading OBJ file: " << obj_file << std::endl;
    bool loadout = Loader.LoadFile(obj_file);
    
    if (!loadout)
    {
        std::cerr << "ERROR: Failed to load OBJ file!" << std::endl;
        return -1;
    }
    
    std::cout << "OBJ file loaded successfully!" << std::endl;
    std::cout << "Number of meshes: " << Loader.LoadedMeshes.size() << std::endl;
    
    int mesh_index = 0;
    for(auto mesh:Loader.LoadedMeshes)
    {
        std::cout << "\n--- Mesh " << mesh_index++ << ": " << mesh.MeshName << " ---" << std::endl;
        std::cout << "  Total vertices: " << mesh.Vertices.size() << std::endl;
        std::cout << "  Total indices: " << mesh.Indices.size() << std::endl;
        
        // Check if vertices count is multiple of 3 for triangles
        if (mesh.Vertices.size() % 3 != 0)
        {
            std::cout << "  WARNING: Vertex count is not multiple of 3!" << std::endl;
        }
        
        // Validate vertex access
        bool has_error = false;
        for(int i=0;i<mesh.Vertices.size();i+=3)
        {
            // Check if we can safely access i, i+1, i+2
            if (i + 2 >= mesh.Vertices.size())
            {
                std::cerr << "  ERROR: Trying to access vertex index " << (i+2) 
                          << " but only " << mesh.Vertices.size() << " vertices exist!" << std::endl;
                has_error = true;
                break;
            }
            
            Triangle* t = new Triangle();
            for(int j=0;j<3;j++)
            {
                int idx = i + j;
                auto& vertex = mesh.Vertices[idx];
                
                // Validate texture coordinates
                if (std::isnan(vertex.TextureCoordinate.X) || std::isnan(vertex.TextureCoordinate.Y))
                {
                    std::cerr << "  WARNING: NaN texture coordinate at vertex " << idx << std::endl;
                }
                
                t->setVertex(j,Vector4f(vertex.Position.X, vertex.Position.Y, vertex.Position.Z, 1.0));
                t->setNormal(j,Vector3f(vertex.Normal.X, vertex.Normal.Y, vertex.Normal.Z));
                t->setTexCoord(j,Vector2f(vertex.TextureCoordinate.X, vertex.TextureCoordinate.Y));
            }
            TriangleList.push_back(t);
        }
        
        if (has_error)
        {
            std::cerr << "  CRITICAL: Mesh has data integrity issues!" << std::endl;
        }
        else
        {
            std::cout << "  Mesh validated successfully, created " << (mesh.Vertices.size() / 3) << " triangles" << std::endl;
        }
    }
    
    std::cout << "\nTotal triangles created: " << TriangleList.size() << std::endl;
    std::cout << "========================================\n" << std::endl;

    rst::rasterizer r(700, 700);

    // Bunny model doesn't have texture, use spot texture as fallback
    auto texture_path = find_resource_path("models/spot/spot_texture.png");
    std::cout << "Loading texture: " << texture_path << std::endl;
    r.set_texture(Texture(texture_path));
    std::cout << "Texture loaded.\n" << std::endl;

    std::function<Eigen::Vector3f(fragment_shader_payload)> active_shader = texture_fragment_shader;

    if (argc >= 2)
    {
        command_line = true;
        filename = std::string(argv[1]);

        if (argc == 3 && std::string(argv[2]) == "texture")
        {
            std::cout << "Rasterizing using the texture shader\n";
            active_shader = texture_fragment_shader;
            texture_path = "spot_texture.png";
            r.set_texture(Texture(obj_path + texture_path));
        }
        else if (argc == 3 && std::string(argv[2]) == "normal")
        {
            std::cout << "Rasterizing using the normal shader\n";
            active_shader = normal_fragment_shader;
        }
        else if (argc == 3 && std::string(argv[2]) == "phong")
        {
            std::cout << "Rasterizing using the phong shader\n";
            active_shader = phong_fragment_shader;
        }
        else if (argc == 3 && std::string(argv[2]) == "bump")
        {
            std::cout << "Rasterizing using the bump shader\n";
            active_shader = bump_fragment_shader;
        }
        else if (argc == 3 && std::string(argv[2]) == "displacement")
        {
            std::cout << "Rasterizing using the bump shader\n";
            active_shader = displacement_fragment_shader;
        }
    }

    Eigen::Vector3f eye_pos = {0,0,10};

    r.set_vertex_shader(vertex_shader);
    r.set_fragment_shader(active_shader);

    int frame_count = 0;

    if (command_line)
    {
        r.clear(rst::Buffers::Color | rst::Buffers::Depth);
        r.set_model(get_model_matrix(angle));
        r.set_view(get_view_matrix(eye_pos));
        r.set_projection(get_projection_matrix(45.0f, 1.0f, 0.1f, 50.0f));

        r.draw(TriangleList);
        
        // Convert frame buffer to 8-bit RGB
        const auto& frame_buffer = r.frame_buffer();
        std::vector<unsigned char> image_data(1200 * 1200 * 3);
        for (int i = 0; i < 1200 * 1200; i++) {
            image_data[i * 3 + 0] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].x()));
            image_data[i * 3 + 1] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].y()));
            image_data[i * 3 + 2] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].z()));
        }
        
        stbi_write_png(filename.c_str(), 1200, 1200, 3, image_data.data(), 1200 * 3);
        std::cout << "Image saved to: " << filename << std::endl;

        return 0;
    }

    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        std::cerr << "SDL initialization failed: " << SDL_GetError() << std::endl;
        return -1;
    }

    SDL_Window* window = SDL_CreateWindow("MiniRasterizer", 
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 
        700, 700, SDL_WINDOW_SHOWN);
    
    if (!window) {
        std::cerr << "Window creation failed: " << SDL_GetError() << std::endl;
        SDL_Quit();
        return -1;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    if (!renderer) {
        std::cerr << "Renderer creation failed: " << SDL_GetError() << std::endl;
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    SDL_Texture* texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, 
        SDL_TEXTUREACCESS_STREAMING, 700, 700);

    std::cout << "Starting rendering loop..." << std::endl;
    
    try {
        bool running = true;
        SDL_Event event;
        
        while(running)
        {
            // Handle events
            while(SDL_PollEvent(&event)) {
                if (event.type == SDL_QUIT) {
                    running = false;
                } else if (event.type == SDL_KEYDOWN) {
                    if (event.key.keysym.sym == SDLK_ESCAPE) {
                        running = false;
                    } else if (event.key.keysym.sym == SDLK_a) {
                        angle -= 0.1f;
                    } else if (event.key.keysym.sym == SDLK_d) {
                        angle += 0.1f;
                    }
                }
            }

            r.clear(rst::Buffers::Color | rst::Buffers::Depth);
            r.set_model(get_model_matrix(angle));
            r.set_view(get_view_matrix(eye_pos));
            r.set_projection(get_projection_matrix(45.0f, 1.0f, 0.1f, 50.0f));

            r.draw(TriangleList);
            
            // Convert frame buffer to RGB24 for SDL
            const auto& frame_buffer = r.frame_buffer();
            std::vector<unsigned char> pixels(700 * 700 * 3);
            for (int i = 0; i < 700 * 700; i++) {
                pixels[i * 3 + 0] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].x()));
                pixels[i * 3 + 1] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].y()));
                pixels[i * 3 + 2] = static_cast<unsigned char>(std::min(255.0f, frame_buffer[i].z()));
            }

            // Update SDL texture and render
            SDL_UpdateTexture(texture, nullptr, pixels.data(), 700 * 3);
            SDL_RenderClear(renderer);
            SDL_RenderCopy(renderer, texture, nullptr, nullptr);
            SDL_RenderPresent(renderer);

            // Save image periodically
            if (frame_count % 60 == 0) {
                stbi_write_png(filename.c_str(), 700, 700, 3, pixels.data(), 700 * 3);
            }
            frame_count++;

            SDL_Delay(10);
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "EXCEPTION CAUGHT during rendering:" << std::endl;
        std::cerr << e.what() << std::endl;
        std::cerr << "========================================\n" << std::endl;
        
        SDL_DestroyTexture(texture);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }
    catch (...)
    {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "UNKNOWN EXCEPTION CAUGHT during rendering!" << std::endl;
        std::cerr << "========================================\n" << std::endl;
        
        SDL_DestroyTexture(texture);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }
    
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    
    std::cout << "Program terminated normally." << std::endl;
    return 0;
}
