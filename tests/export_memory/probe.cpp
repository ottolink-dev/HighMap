#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "highmap/export/asset.hpp"

#include <assimp/Importer.hpp>
#include <assimp/material.h>
#include <assimp/scene.h>
#include <nlohmann/json.hpp>

// A fresh-process probe shared by baseline and candidate builds. No importer or
// snapshot allocation is performed in memory-only mode.
int main(int argc, char **argv)
{
  if (argc != 8) return 2;
  const std::filesystem::path folder(argv[1]);
  const auto format = static_cast<hmap::AssetExportFormat>(std::stoi(argv[2]));
  const std::string mode(argv[3]);
  const bool        fit = std::stoi(argv[4]);
  const int         width = std::stoi(argv[5]), height = std::stoi(argv[6]);
  const bool        snapshot = std::stoi(argv[7]);
  std::filesystem::create_directories(folder);
  std::filesystem::current_path(folder);
  hmap::Array source(glm::ivec2(width, height)),
      mask(glm::ivec2(width, height));
  for (int j = 0; j < height; ++j)
    for (int i = 0; i < width; ++i)
    {
      const double u = double(i) / width, v = double(j) / height;
      source(i, j) = std::exp(-((u - .4) * (u - .4) + (v - .5) * (v - .5)) /
                              (.22 * .22));
      if (mode == "dense") mask(i, j) = 1;
      if (mode == "holes") mask(i, j) = ((i * 7 + j * 13) % 11) > 2;
      if (mode == "sparse") mask(i, j) = i == j || (i < 2 && j < 2);
      if (mode == "isolated") mask(i, j) = i == width / 2 && j == height / 2;
      // Full-input assessment's Gaussian mask is nonzero over this domain.
      if (mode == "gaussian")
        mask(i, j) = std::exp(-((u - .55) * (u - .55) + (v - .5) * (v - .5)) /
                              (.22 * .22));
    }
  const auto     name = std::string("asset");
  const bool     unmasked = mode == "unmasked" || mode == "optimized";
  const bool     ok = unmasked ? hmap::export_asset(name,
                                                source,
                                                mode == "optimized"
                                                        ? hmap::TRI_OPTIMIZED
                                                        : hmap::TRI,
                                                format,
                                                .375f,
                                                "color.png",
                                                "normal.png",
                                                .0005f,
                                                fit)
                               : hmap::export_asset(name,
                                                source,
                                                mask,
                                                format,
                                                .375f,
                                                "color.png",
                                                "normal.png",
                                                fit);
  nlohmann::json result{{"exported", ok}};
  std::ofstream("result.json") << result.dump();
  if (ok && snapshot)
  {
    Assimp::Importer importer;
    const auto       path = name + "." +
                      hmap::asset_export_format_as_string.at(format)[2];
    const aiScene *scene = importer.ReadFile(path, 0);
    result["imported"] = scene != nullptr;
    if (scene)
    {
      result["meshes"] = nlohmann::json::array();
      for (unsigned m = 0; m < scene->mNumMeshes; ++m)
      {
        const auto     mesh = scene->mMeshes[m];
        nlohmann::json item{{"material", mesh->mMaterialIndex},
                            {"primitive", mesh->mPrimitiveTypes}};
        auto           channel = [&](const char *key, const aiVector3D *values)
        {
          if (!values) return;
          item[key] = nlohmann::json::array();
          for (unsigned i = 0; i < mesh->mNumVertices; ++i)
            item[key].push_back({values[i].x, values[i].y, values[i].z});
        };
        channel("positions", mesh->mVertices);
        channel("normals", mesh->mNormals);
        channel("tangents", mesh->mTangents);
        channel("bitangents", mesh->mBitangents);
        channel("uvs", mesh->mTextureCoords[0]);
        item["faces"] = nlohmann::json::array();
        for (unsigned i = 0; i < mesh->mNumFaces; ++i)
          item["faces"].push_back(std::vector<unsigned>(
              mesh->mFaces[i].mIndices,
              mesh->mFaces[i].mIndices + mesh->mFaces[i].mNumIndices));
        result["meshes"].push_back(item);
      }
      result["materials"] = nlohmann::json::array();
      for (unsigned m = 0; m < scene->mNumMaterials; ++m)
      {
        nlohmann::json item = nlohmann::json::object();
        for (unsigned i = 0; i < scene->mMaterials[m]->mNumProperties; ++i)
        {
          const auto p = scene->mMaterials[m]->mProperties[i];
          const auto key = std::string(p->mKey.C_Str()) + ":" +
                           std::to_string(p->mSemantic) + ":" +
                           std::to_string(p->mIndex);
          item[key] = {{"type", p->mType},
                       {"data",
                        std::vector<unsigned char>(p->mData,
                                                   p->mData + p->mDataLength)}};
        }
        result["materials"].push_back(item);
      }
    }
  }
  std::ofstream("result.json") << result.dump();
  return 0;
}
