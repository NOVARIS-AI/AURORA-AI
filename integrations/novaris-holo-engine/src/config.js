export function normaliseHoloConfig(input = {}) {
  const config = { ...input };
  const modes = ["standard", "peppers-ghost"];
  if (config.mode && !modes.includes(config.mode)) {
    throw new TypeError(`Unsupported projection mode: ${config.mode}`);
  }
  config.color ??= "#00e5ff";
  config.mode ??= "standard";
  config.quality ??= "balanced";
  config.autoRotate ??= true;
  const requestedParticles = Number(config.maxParticles ?? 900);
  config.maxParticles = Number.isFinite(requestedParticles)
    ? Math.max(0, Math.min(10000, Math.floor(requestedParticles)))
    : 900;
  if (!["low", "balanced", "high"].includes(config.quality)) {
    throw new TypeError("quality must be low, balanced, or high");
  }
  return config;
}
