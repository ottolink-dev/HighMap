# Assimp export memory patch

`assimp-6.0.5-export-memory.patch` applies to upstream Assimp commit
`392a658f9c271be965271f45e7521a1b80ea4392` (v6.0.5), under the adjacent BSD license.
It has not been accepted upstream.

- `Exporter::ExportInPlace` keeps ownership with the caller and allows required
  export preprocessing to mutate its disposable scene. The existing const
  `Export`/`ExportToBlob` APIs still copy and preserve their input.
- Vertex joining stores source vertex indices, rather than a full `Vertex`
  containing eight UV and color slots per hash-table entry. Hashing, equality,
  traversal, remapping and format-required processing are unchanged. The lookup
  is destroyed before mesh buffers are replaced.
- Upstream-format unit tests cover both export ownership contracts and joining
  with unused vertices and late UV/color channels.

HighMap uses this pinned dependency by default. Configure
`-DHIGHMAP_USE_PATCHED_ASSIMP=OFF` to use the system Assimp API; that build retains
its original memory cost. To build offline, supply a writable pristine source
copy using `-DFETCHCONTENT_SOURCE_DIR_HIGHMAP_ASSIMP=/path/to/assimp-6.0.5`.
The configure step checks and applies the same patch to source overrides and
skips it only when the complete reverse patch validates. Unexpected source
versions fail configuration instead of silently using an unpatched library.

The in-place API must not be called with a cast of an importer's const scene.
HighMap constructs and exclusively owns its scene with `std::unique_ptr`, which
also releases it after failed exports. Masks selecting no triangles now return `false` before export because empty
and point-only scenes are not consistently supported by Assimp.
