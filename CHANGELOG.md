# Changelog

## 1.2.1 (2026-12-14)

First public release.

- Upper-airway segmentation on CT and CBCT with the upstream nnU-Net model, followed by island
  cleanup and recovery of the paranasal sinuses.
- Optional segment for the air in front of the face, kept separate or merged with the airway.
- Inferior airway extension for flow modelling. Only the airway segments are extended; the
  external air is left as it is. The extension can also run straight after segmentation.
- Embedded Segment Editor for manual refinement between segmentation and extension.
- Export to STL, OBJ, NIfTI and NRRD for the airway, the external air or both.
- Batch processing of a folder or a JSON template, with one output subfolder per scan and
  recursive DICOM detection. The same batch runs headless from the command line.
- One-click installation of PyTorch and nnU-Net, with the PyTorch build chosen from the GPU.
- Optional MCP server to drive the extension from an AI agent. Off by default.
- Progress bar with stage and estimated time left, in the panel, the command line and the MCP
  server.
