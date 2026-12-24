# NOVARIS HOLO ENGINE

A standalone, reusable real-time 3D rendering SDK for holographic-style visuals. This integration is deliberately isolated from AURORA's model-training and inference code.

## Included

- Three.js WebGL renderer with GPU-aware quality presets.
- Fresnel rim lighting, animated scanlines, sweep bands and flicker shader.
- GPU point-particle field and projector pedestal effects.
- Built-in torus knot, planet, cube, reactor and helix models.
- GLB, self-contained GLTF and OBJ model loading.
- Orbit controls, camera reset, frame capture, resize handling and telemetry.
- Standard rendering and four-view Pepper's Ghost cross-layout output.
- Public SDK methods, state/capability reporting and deterministic disposal.

## Install

From this directory:

```bash
npm install
npm run check
npm test
```

## Quick start

```js
import { NovarisEngine } from "./src/NovarisEngine.js";

const engine = new NovarisEngine({
  container: document.querySelector("#viewport"),
  mode: "standard",
  color: "#00e5ff",
  quality: "balanced",
  autoRotate: true
});

engine.start();
engine.setModel("reactor");
engine.updateUniforms({ fresnelPower: 2.4, scanlineDensity: 34, opacity: 0.9 });
engine.setMode("peppers-ghost");

// On page teardown:
engine.dispose();
```

## Public API

- `setModel(name)`: `torus`, `planet`, `cube`, `reactor`, `helix`.
- `loadModelFile(file)`: `.glb`, self-contained `.gltf`, or `.obj`.
- `setMode(mode)`: `standard` or `peppers-ghost`.
- `updateUniforms({ color, fresnelPower, scanlineDensity, flickerSpeed, opacity })`.
- `setQuality("low" | "balanced" | "high")`.
- `setParticlesVisible(boolean)`, `setParticleDensity(0..1)`.
- `setProjectorVisible(boolean)`, `setAutoRotate(boolean)`, `setPaused(boolean)`.
- `setBackground(color)`, `resetCamera()`, `resize()`, `captureFrame()`.
- `getCapabilities()`, `getState()`, `dispose()`.

## Important optical boundary

This software produces real-time 3D graphics, shader-based holographic styling and a four-view Pepper's Ghost layout. It does **not** create a free-space hologram or reconstruct a physical light field/wavefront on an ordinary phone display. Pepper's Ghost requires a suitable physical reflector; AR requires a compatible device/browser and a separate AR runtime. The capability report intentionally states that free-space holography is unsupported.

## Architecture boundary

This is a graphics subsystem only. It does not import AURORA model weights, modify training data, or connect to AURORA inference. AURORA may later consume it as a visualization tool through its public SDK.

## Open-source dependencies

- Three.js: MIT; renderer, geometry, shader materials, GLTF/OBJ loaders and orbit controls.
- No upstream source is copied into this directory. Dependencies are installed from their own package distribution.
- Babylon.js and PlayCanvas remain evaluated alternatives rather than duplicated render backends in this first integration.
