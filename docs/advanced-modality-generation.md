# Advanced modality output heads and patch assembly

The shared AURORA system now has dedicated research heads for three additional
families:

- **Biological sequences:** a configurable categorical alphabet projection.
  The alphabet and token-ID mapping must be versioned and supplied by the
  dataset/tokenizer owner; the default vocabulary size is only a scaffold.
- **Graphs and networks:** node-feature prediction plus dense pairwise edge
  logits and a thresholded adjacency prediction. This is a dense directed
  representation, not a guarantee of graph validity or domain constraints.
- **3D geometry:** point-coordinate prediction with optional point attributes.
  Every output requires explicit coordinate-frame and coordinate-unit metadata.

Image and video patch assembly helpers now reconstruct raster-ordered model
patch tensors into pixel tensors. The patch ordering is row-major. These helpers
do not encode PNG/JPEG/MP4 files, infer a missing patch grid, or validate
perceptual quality.

All outputs remain randomly initialized research predictions until trained.
The biological vocabulary is not a universal biological language; graph
generation does not yet cover typed hypergraphs, chemistry validity or
constraint solving; 3D output is a point cloud, not a watertight mesh or
volumetric representation. Dedicated decoders and validators are still needed
for those output families.
