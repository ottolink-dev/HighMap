/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "hmm/src/heightmap.h"
#include "hmm/src/triangulator.h"

#include "highmap/algebra.hpp"
#include "highmap/array.hpp"
#include "highmap/export/asset.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/operator.hpp"
#include "highmap/profiling.hpp"

#include <assimp/Exporter.hpp>
#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/metadata.h>
#include <assimp/scene.h>
#include <assimp/types.h>
#include <assimp/vector3.h>
#include <unordered_map>

namespace hmap
{

bool helper_build_mesh_masked(aiMesh      *p_mesh,
                              const Array &array,
                              const Array &mask,
                              float        elevation_scaling,
                              bool         fit_boundaries)
{
  HMAP_PROFILE_ZONE("HighMap::export_asset.mesh_masked");
  float x_max = fit_boundaries
                    ? 1.f
                    : (array.shape.x > 0 ? 1.f - 1.f / (float)array.shape.x
                                         : 1.f);
  float y_max = fit_boundaries
                    ? 1.f
                    : (array.shape.y > 0 ? 1.f - 1.f / (float)array.shape.y
                                         : 1.f);

  std::vector<float> x = linspace(0.f, x_max, array.shape.x);
  std::vector<float> y = linspace(y_max, 0.f, array.shape.y);
  std::vector<float> y_uv = linspace(0.f, y_max, array.shape.y);

  {
    std::uint32_t n_vertices = count_non_zero(mask);
    // Assimp formats cannot consistently represent an empty mesh. In
    // particular CopyScene may shallow-copy zero-length buffers and double-free.
    if (n_vertices == 0) return false;

    p_mesh->mVertices = new aiVector3D[n_vertices];
    p_mesh->mNumVertices = n_vertices;

    p_mesh->mTextureCoords[0] = new aiVector3D[n_vertices];
    p_mesh->mNumUVComponents[0] = 2;

    // --- generate vertices

    std::unordered_map<glm::ivec2, std::uint32_t, IVec2Hash, IVec2Eq> index_map;

    std::uint32_t k = 0;

    for (int j = 0; j < array.shape.y; j++)
      for (int i = 0; i < array.shape.x; i++)
      {
        if (mask(i, j))
        {
          p_mesh->mVertices[k] = aiVector3D(y[j],
                                            elevation_scaling * array(i, j),
                                            x[i]);

          p_mesh->mTextureCoords[0][k] = aiVector3D(x[i], y_uv[j], 0.f);

          // store association
          index_map[{i, j}] = k;
          k++;
        }
      }

    // --- generate faces

    std::uint32_t n_faces = 0;

    for (int j = 0; j < array.shape.y - 1; j++)
      for (int i = 0; i < array.shape.x - 1; i++)
      {
        if (mask(i, j) && mask(i, j + 1) && mask(i + 1, j)) n_faces++;
        if (mask(i + 1, j) && mask(i, j + 1) && mask(i + 1, j + 1)) n_faces++;
      }

    p_mesh->mNumFaces = n_faces;
    p_mesh->mFaces = new aiFace[n_faces];
    p_mesh->mPrimitiveTypes = aiPrimitiveType_TRIANGLE;

    k = 0;

    for (int j = 0; j < array.shape.y - 1; j++)
      for (int i = 0; i < array.shape.x - 1; i++)
      {
        if (mask(i, j) && mask(i, j + 1) && mask(i + 1, j))
        {
          p_mesh->mFaces[k].mNumIndices = 3;
          p_mesh->mFaces[k].mIndices = new unsigned[3]{index_map[{i, j}],
                                                       index_map[{i, j + 1}],
                                                       index_map[{i + 1, j}]};
          k++;
        }

        if (mask(i + 1, j) && mask(i, j + 1) && mask(i + 1, j + 1))
        {
          p_mesh->mFaces[k].mNumIndices = 3;
          p_mesh->mFaces[k].mIndices = new unsigned[3]{
              index_map[{i + 1, j}],
              index_map[{i, j + 1}],
              index_map[{i + 1, j + 1}]};
          k++;
        }
      }
  }
  return true;
}

void helper_build_mesh(aiMesh      *p_mesh,
                       const Array &array,
                       MeshType     mesh_type,
                       float        elevation_scaling,
                       float        max_error,
                       bool         fit_boundaries)
{
  HMAP_PROFILE_ZONE("HighMap::export_asset.mesh");
  float x_max = fit_boundaries
                    ? 1.f
                    : (array.shape.x > 0 ? 1.f - 1.f / (float)array.shape.x
                                         : 1.f);
  float y_max = fit_boundaries
                    ? 1.f
                    : (array.shape.y > 0 ? 1.f - 1.f / (float)array.shape.y
                                         : 1.f);

  std::vector<float> x = linspace(0.f, x_max, array.shape.x);
  std::vector<float> y = linspace(y_max, 0.f, array.shape.y);
  std::vector<float> y_uv = linspace(0.f, y_max, array.shape.y);

  switch (mesh_type)
  {
  case hmap::MeshType::TRI:
  {
    std::uint32_t n_vertices = array.size();
    std::uint32_t n_faces = 2 * (array.shape.x - 1) * (array.shape.y - 1);

    p_mesh->mVertices = new aiVector3D[n_vertices];
    p_mesh->mNumVertices = n_vertices;

    p_mesh->mTextureCoords[0] = new aiVector3D[n_vertices];
    p_mesh->mNumUVComponents[0] = 2;

    for (int j = 0; j < array.shape.y; j++)
      for (int i = 0; i < array.shape.x; i++)
      {
        int k = array.linear_index(i, j);

        p_mesh->mVertices[k] = aiVector3D(y[j],
                                          elevation_scaling * array(i, j),
                                          x[i]);

        p_mesh->mTextureCoords[0][k] = aiVector3D(x[i], y_uv[j], 0.f);
      }

    p_mesh->mNumFaces = n_faces;
    p_mesh->mFaces = new aiFace[n_faces];
    p_mesh->mPrimitiveTypes = aiPrimitiveType_TRIANGLE;

    int k = 0;

    for (int j = 0; j < array.shape.y - 1; j++)
      for (int i = 0; i < array.shape.x - 1; i++)
      {
        p_mesh->mFaces[k].mNumIndices = 3;
        p_mesh->mFaces[k].mIndices = new unsigned[3]{
            (std::uint32_t)array.linear_index(i, j),
            (std::uint32_t)array.linear_index(i, j + 1),
            (std::uint32_t)array.linear_index(i + 1, j)};
        k++;

        p_mesh->mFaces[k].mNumIndices = 3;
        p_mesh->mFaces[k].mIndices = new unsigned[3]{
            (std::uint32_t)array.linear_index(i + 1, j),
            (std::uint32_t)array.linear_index(i, j + 1),
            (std::uint32_t)array.linear_index(i + 1, j + 1)};
        k++;
      }
  }
  break;

  case hmap::MeshType::TRI_OPTIMIZED:
  {
    HeightmapMesh hm_mesh = build_mesh(array,
                                       mesh_type,
                                       elevation_scaling,
                                       max_error,
                                       fit_boundaries,
                                       false,
                                       false);

    std::uint32_t n_vertices = static_cast<std::uint32_t>(
        hm_mesh.vertices.size() / 3);
    std::uint32_t n_faces = static_cast<std::uint32_t>(hm_mesh.indices.size() /
                                                       3);

    p_mesh->mVertices = new aiVector3D[n_vertices];
    p_mesh->mNumVertices = n_vertices;

    p_mesh->mTextureCoords[0] = new aiVector3D[n_vertices];
    p_mesh->mNumUVComponents[0] = 2;

    for (size_t k = 0; k < n_vertices; k++)
    {
      p_mesh->mVertices[k] = aiVector3D(hm_mesh.vertices[k * 3 + 0],
                                        hm_mesh.vertices[k * 3 + 1],
                                        hm_mesh.vertices[k * 3 + 2]);

      p_mesh->mTextureCoords[0][k] = aiVector3D(hm_mesh.uvs[k * 2 + 0],
                                                hm_mesh.uvs[k * 2 + 1],
                                                0.f);
    }

    p_mesh->mNumFaces = n_faces;
    p_mesh->mFaces = new aiFace[n_faces];
    p_mesh->mPrimitiveTypes = aiPrimitiveType_TRIANGLE;

    for (size_t k = 0; k < n_faces; k++)
    {
      p_mesh->mFaces[k].mNumIndices = 3;
      p_mesh->mFaces[k].mIndices = new unsigned[3]{hm_mesh.indices[k * 3 + 0],
                                                   hm_mesh.indices[k * 3 + 1],
                                                   hm_mesh.indices[k * 3 + 2]};
    }
  }
  break;

  default: hmap::log::error("unknown mesh type"); break;
  }
}

HeightmapMesh build_mesh(const Array &array,
                         MeshType     mesh_type,
                         float        elevation_scaling,
                         float        max_error,
                         bool         fit_boundaries,
                         bool         z_up,
                         bool         center_xy)
{
  HeightmapMesh out;
  if (!validate_non_empty(array)) return out;

  if (mesh_type != MeshType::TRI_OPTIMIZED)
  {
    hmap::log::error("build_mesh: only TRI_OPTIMIZED is supported");
    return out;
  }

  // heightmap consumes row-major samples, just like Array; swapping these
  // dimensions reshapes rectangular inputs instead of transposing them
  auto p_hmap = std::make_shared<Heightmap>(array.shape.x,
                                            array.shape.y,
                                            array.get_vector());

  Triangulator tri(p_hmap);

  const int max_triangles = 0;
  const int max_points = 0;

  hmap::log::trace("remeshing (Delaunay)");
  {
    HMAP_PROFILE_ZONE("HighMap::build_mesh.triangulate");
    tri.Run(max_error, max_triangles, max_points);
  }

  auto points = tri.Points(elevation_scaling);
  auto triangles = tri.Triangles();

  float ax = fit_boundaries
                 ? (array.shape.x > 1 ? 1.f / (float)(array.shape.x - 1) : 1.f)
                 : 1.f / (float)array.shape.x;
  float ay = fit_boundaries
                 ? (array.shape.y > 1 ? 1.f / (float)(array.shape.y - 1) : 1.f)
                 : 1.f / (float)array.shape.y;

  float offset = center_xy ? 0.5f : 0.0f;

  out.vertices.resize(points.size() * 3);
  out.uvs.resize(points.size() * 2);
  out.indices.resize(triangles.size() * 3);

  for (size_t k = 0; k < points.size(); k++)
  {
    float px = ax * points[k].x - offset;
    float py = ay * points[k].y - offset;
    float pz = points[k].z;

    if (z_up)
    {
      out.vertices[k * 3 + 0] = px;
      out.vertices[k * 3 + 1] = -py;
      out.vertices[k * 3 + 2] = pz;
    }
    else
    {
      out.vertices[k * 3 + 0] = py;
      out.vertices[k * 3 + 1] = pz;
      out.vertices[k * 3 + 2] = px;
    }

    out.uvs[k * 2 + 0] = ax * points[k].x;
    out.uvs[k * 2 + 1] = ay * ((array.shape.y - 1) - points[k].y);
  }

  for (size_t k = 0; k < triangles.size(); k++)
  {
    out.indices[k * 3 + 0] = static_cast<uint32_t>(triangles[k].x);
    out.indices[k * 3 + 1] = static_cast<uint32_t>(triangles[k].y);
    out.indices[k * 3 + 2] = static_cast<uint32_t>(triangles[k].z);
  }

  return out;
}

bool export_asset(const std::string &fname,
                  const Array       &array,
                  MeshType           mesh_type,
                  AssetExportFormat  export_format,
                  float              elevation_scaling,
                  const std::string &texture_fname,
                  const std::string &normal_map_fname,
                  float              max_error,
                  bool               fit_boundaries)
{
  if (!validate_non_empty(array)) return false;

  hmap::log::trace("exporting asset, format [{}] aka [{}]",
                   asset_export_format_as_string.at(export_format)[0],
                   asset_export_format_as_string.at(export_format)[1]);

  auto p_scene = std::make_unique<aiScene>();
  aiMesh  *p_mesh = new aiMesh();

  // --- generate mesh

  aiMaterial *p_material = new aiMaterial();
  aiNode     *p_root = new aiNode();
  p_root->mNumMeshes = 1;
  p_root->mMeshes = new unsigned[]{0};

  p_scene->mNumMeshes = 1;
  p_scene->mMeshes = new aiMesh *[] { p_mesh };
  p_scene->mNumMaterials = 1;
  p_scene->mMaterials = new aiMaterial *[] { p_material };
  p_scene->mRootNode = p_root;
  p_scene->mMetaData = new aiMetadata();

  if (texture_fname != "")
  {
    aiString fname = aiString(texture_fname);
    p_material->AddProperty(&fname, AI_MATKEY_TEXTURE_DIFFUSE(0));
  }

  if (normal_map_fname != "")
  {
    aiString fname = aiString(normal_map_fname);
    p_material->AddProperty(&fname, AI_MATKEY_TEXTURE_NORMALS(0));
  }

  // --- build mesh

  helper_build_mesh(p_mesh,
                    array,
                    mesh_type,
                    elevation_scaling,
                    max_error,
                    fit_boundaries);

  // ExportAsset writes triangle meshes, not point clouds. Reject empty
  // selections before Assimp touches zero-length mesh/face buffers.
  if (p_mesh->mNumFaces == 0) return false;

  // --- export

  Assimp::Exporter exporter;

  std::string format_id = asset_export_format_as_string.at(export_format)[1];
  std::string format_extension = "." + asset_export_format_as_string.at(
                                           export_format)[2];

  aiReturn err;
  {
    HMAP_PROFILE_ZONE("HighMap::export_asset.write");
#ifdef HIGHMAP_ASSIMP_INPLACE_EXPORT
    // The scene is disposable and exclusively owned here. Assimp still runs
    // every required format conversion, directly on this owned storage.
    err = exporter.ExportInPlace(p_scene.get(), format_id.c_str(),
                                  (fname + format_extension).c_str(), 0);
#else
    err = exporter.Export(p_scene.get(), format_id, fname + format_extension, 0);
#endif
  }

  if (err == aiReturn_SUCCESS)
    return true;
  else
  {
    hmap::log::error("failed to export asset: {}", exporter.GetErrorString());
    return false;
  }
}

bool export_asset(const std::string &fname,
                  const Array       &array,
                  const Array       &mask,
                  AssetExportFormat  export_format,
                  float              elevation_scaling,
                  const std::string &texture_fname,
                  const std::string &normal_map_fname,
                  bool               fit_boundaries)
{
  if (!validate_non_empty(array) || !validate_same_shape(array, mask))
    return false;

  hmap::log::trace("exporting asset, format [{}] aka [{}]",
                   asset_export_format_as_string.at(export_format)[0],
                   asset_export_format_as_string.at(export_format)[1]);

  auto p_scene = std::make_unique<aiScene>();
  aiMesh  *p_mesh = new aiMesh();

  // --- generate mesh

  aiMaterial *p_material = new aiMaterial();
  aiNode     *p_root = new aiNode();
  p_root->mNumMeshes = 1;
  p_root->mMeshes = new unsigned[]{0};

  p_scene->mNumMeshes = 1;
  p_scene->mMeshes = new aiMesh *[] { p_mesh };
  p_scene->mNumMaterials = 1;
  p_scene->mMaterials = new aiMaterial *[] { p_material };
  p_scene->mRootNode = p_root;
  p_scene->mMetaData = new aiMetadata();

  if (texture_fname != "")
  {
    aiString fname = aiString(texture_fname);
    p_material->AddProperty(&fname, AI_MATKEY_TEXTURE_DIFFUSE(0));
  }

  if (normal_map_fname != "")
  {
    aiString fname = aiString(normal_map_fname);
    p_material->AddProperty(&fname, AI_MATKEY_TEXTURE_NORMALS(0));
  }

  // --- build mesh

  if (!helper_build_mesh_masked(p_mesh, array, mask, elevation_scaling,
                                 fit_boundaries))
    return false;

  // ExportAsset writes triangle meshes, not point clouds. Reject empty
  // selections before Assimp touches zero-length mesh/face buffers.
  if (p_mesh->mNumFaces == 0) return false;

  // --- export

  Assimp::Exporter exporter;

  std::string format_id = asset_export_format_as_string.at(export_format)[1];
  std::string format_extension = "." + asset_export_format_as_string.at(
                                           export_format)[2];

  aiReturn err;
  {
    HMAP_PROFILE_ZONE("HighMap::export_asset.write");
#ifdef HIGHMAP_ASSIMP_INPLACE_EXPORT
    // The scene is disposable and exclusively owned here. Assimp still runs
    // every required format conversion, directly on this owned storage.
    err = exporter.ExportInPlace(p_scene.get(), format_id.c_str(),
                                  (fname + format_extension).c_str(), 0);
#else
    err = exporter.Export(p_scene.get(), format_id, fname + format_extension, 0);
#endif
  }

  if (err == aiReturn_SUCCESS)
    return true;
  else
  {
    hmap::log::error("failed to export asset: {}", exporter.GetErrorString());
    return false;
  }

  return true;
}

} // namespace hmap
