# AURORA typed output and decoding API

`AuroraMultimodalSystem.generate_text_tokens` now performs autoregressive
byte-token decoding: each predicted token is appended and passed through the
shared text pathway again. It supports greedy decoding (`temperature=0`) and
temperature sampling with optional top-k filtering. The byte vocabulary does
not reserve an EOS token, so callers must bound generation with
`max_new_tokens`.

`AuroraMultimodalSystem.generate_from_hidden` exposes currently configured
task heads as typed outputs:
- text/code/document-like token predictions (parallel prediction, not an
  autoregressive sequence by itself);
- image patch tensors;
- audio waveform chunks and concatenated waveform tensors;
- video frame-patch tensors;
- configured structured and spatial feature tensors.

These are model-native tensors, not encoded PNG/JPEG/WAV/MP4 files. Image patch
grid assembly, video patch-grid assembly, audio sample-rate/channel policy,
codecs, token decoding, and domain-specific schema validation remain explicit
downstream responsibilities. Graph link scoring is not graph generation;
3D geometry and other unconfigured families still need dedicated native heads.

All heads are randomly initialized unless a separately documented training
run produces verified checkpoints. Decoding code therefore does not imply
useful generation quality or a trained AURORA model.
