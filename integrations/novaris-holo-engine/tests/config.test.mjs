import test from "node:test";
import assert from "node:assert/strict";
import { normaliseHoloConfig } from "../src/NovarisEngine.js";

test("normalises defaults", () => {
  const config = normaliseHoloConfig({});
  assert.equal(config.mode, "standard");
  assert.equal(config.quality, "balanced");
  assert.equal(config.color, "#00e5ff");
  assert.equal(config.autoRotate, true);
});

test("rejects unknown projection modes", () => {
  assert.throws(() => normaliseHoloConfig({ mode: "hologram-in-space" }), /Unsupported projection mode/);
});

test("rejects unknown quality presets", () => {
  assert.throws(() => normaliseHoloConfig({ quality: "ultra" }), /quality must be/);
});

test("clamps particle allocation", () => {
  assert.equal(normaliseHoloConfig({ maxParticles: 50000 }).maxParticles, 10000);
  assert.equal(normaliseHoloConfig({ maxParticles: -2 }).maxParticles, 0);
});
