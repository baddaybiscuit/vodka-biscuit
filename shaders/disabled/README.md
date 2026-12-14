# Disabled replacements

These hand-written mesh shaders shipped in v0.4.6–v0.4.8 and are not built or shipped since v0.4.9,
because they cause vertex explosions on palms, plants and ground cover (issue #16). The layer uses
its own translated shader for these hashes instead.

- `adc5c689b0552cc2` rigid prop foliage, `89a622617919c92a` skinned prop foliage (both use `foliage_mesh_common.hlsli`)
- `a6a6702e5c2a8ba9` ground cover
- `b7a81f5b96f4ca93` PBR meshlet shader (removed with the others in the user test that cleared the bug; not shown to be faulty)

Known bug (foliage_mesh_common.hlsli and a6a6702e): in packed meshlet groups (`packShift != 0`) the
meshlet was previously chosen from the vertex-side index `subV`, while the triangle side indexed that
meshlet's triangle list with `localP`/`subP`, and strides used each meshlet's own counts instead of
the pack counts (`packV`/`packP`). That bug has been fixed in both `foliage_mesh_common.hlsli` and
`a6a6702e5c2a8ba9.mesh.hlsl` (using `packV`/`packP` strides, separate primitive-side meshlet lookup
for `primMeshletSlot = baseMeshlet + subP`, and bounds checks `localP < primMPrimCount` and
`localV < mVertCount`). Keep these files here until verified against the translated shader
(`LARP_SHADER_SAVE`) at the gas station with plants, then move them back to `../replace/`.
