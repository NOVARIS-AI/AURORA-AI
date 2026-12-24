# Third-party notices

The SDK declares Three.js as its only runtime dependency. Three.js is distributed under the MIT License; see https://github.com/mrdoob/three.js/blob/dev/LICENSE.

No Three.js source files are vendored or modified here. The project uses the published package and imports its public modules. Review the exact dependency version's licence before redistribution.

Potential future integrations are not included as dependencies:
- Babylon.js (Apache-2.0): alternative full 3D/XR backend.
- PlayCanvas Engine (MIT): alternative WebGL/WebGPU runtime and Gaussian-splat support.
- AR.js (MIT): marker/location-based browser AR adapter candidate.
- Google model-viewer (Apache-2.0): optional web component for model viewing and AR handoff.

Do not treat an evaluated project as an installed or integrated dependency.
