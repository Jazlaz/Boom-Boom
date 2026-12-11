export const volumeNormalization = 'peak-minus-3db-v1';
export const normalizedAudioFolder = 'normalized';

const targetPeak = 10 ** (-3 / 20);
const maximumBoost = 10 ** (36 / 20);
const quietPeak = 0.005;

export function peakAmplitude(samples: Float32Array): number {
  let peak = 0;
  for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
  return peak;
}

export function normalizeVolume(samples: Float32Array): void {
  const peak = peakAmplitude(samples);
  if (!Number.isFinite(peak) || peak < quietPeak) return;
  const gain = Math.min(maximumBoost, targetPeak / peak);
  for (let index = 0; index < samples.length; index += 1) samples[index] *= gain;
}
