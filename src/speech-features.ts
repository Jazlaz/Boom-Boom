import Meyda from 'meyda';
import { peakAmplitude } from './audio-normalization';

export interface VoiceTake {
  samples: Float32Array<ArrayBuffer>;
  sampleRate: number;
}

const extractors = new Map<number, typeof Meyda>();
const mfccCount = 13;
const regions = 3;
const bandEdges = [500, 1000, 2000, 4000, 8000];
const mfccFeatures = regions * (mfccCount - 1);
const fluxFeatures = regions * 2;
export const featureCounts = {
  mfcc: mfccFeatures,
  flux: mfccFeatures + fluxFeatures,
  fluxDelta: mfccFeatures + fluxFeatures + mfccCount - 1,
  bandsFlux: mfccFeatures + regions * bandEdges.length + fluxFeatures,
};
type FeatureSet = keyof typeof featureCounts;

export function speechFeatures({ samples, sampleRate }: VoiceTake, featureSet: FeatureSet = 'mfcc'): number[] {
  let extractor = extractors.get(sampleRate);
  if (!extractor) {
    // Keep the frame length near 24 ms at any of the browser's sample rates.
    const bufferSize = 2 ** Math.round(Math.log2(sampleRate * 0.024));
    extractor = { ...Meyda, bufferSize, sampleRate, numberOfMFCCCoefficients: mfccCount };
    extractors.set(sampleRate, extractor);
  }

  const peak = peakAmplitude(samples);
  if (!(peak > 0) || !Number.isFinite(peak)) throw new Error('Empty or invalid voice take.');

  const { bufferSize } = extractor;
  const hop = bufferSize / 2;
  const frameCount = Math.max(1, 1 + Math.ceil((samples.length - bufferSize) / hop));
  const frame = new Float32Array(bufferSize);
  const levels: number[] = [];
  const coefficients: number[][] = [];
  const spectra: Float32Array[] = [];

  for (let index = 0; index < frameCount; index += 1) {
    const start = index * hop;
    let energy = 0;
    for (let offset = 0; offset < bufferSize; offset += 1) {
      const sample = (samples[start + offset] ?? 0) / peak;
      frame[offset] = sample;
      energy += sample * sample;
    }
    levels.push(Math.sqrt(energy / bufferSize));
    const analysis = extractor.extract(featureSet === 'mfcc' ? ['mfcc'] : ['mfcc', 'amplitudeSpectrum'], frame);
    if (!analysis?.mfcc) throw new Error('Could not extract voice features from a take.');
    coefficients.push(analysis.mfcc.slice(1)); // Skip the coefficient most related to overall energy.
    if (analysis.amplitudeSpectrum) spectra.push(analysis.amplitudeSpectrum);
  }

  const voiceFloor = Math.max(...levels) * 0.075;
  const startsAt = levels.findIndex((level) => level >= voiceFloor);
  let endsAt = levels.length - 1;
  while (levels[endsAt] < voiceFloor) endsAt -= 1;
  const voiced = coefficients.slice(startsAt, endsAt + 1);

  // Keep the beginning, middle, and end distinct, so attacks and consonants matter.
  const features: number[] = [];
  const bands: number[] = [];
  const flux: number[] = [];
  const edges = bandEdges.map((hz) => Math.min(bufferSize / 2, Math.ceil(hz * bufferSize / sampleRate)));
  const bins = edges[edges.length - 1];
  const previous = new Float32Array(bins);
  for (let part = 0; part < regions; part += 1) {
    const first = Math.floor(part * voiced.length / regions);
    const end = Math.max(first + 1, Math.floor((part + 1) * voiced.length / regions));
    const segment = voiced.slice(first, end);
    for (let coefficient = 0; coefficient < mfccCount - 1; coefficient += 1) {
      const sum = segment.reduce((total, mfcc) => total + mfcc[coefficient], 0);
      features.push(sum / segment.length);
    }
    if (featureSet === 'mfcc') continue;

    // Measure positive spectral changes below 8 kHz. Normalize each frame so
    // speaking louder alone does not increase flux. Carry state across thirds.
    const powers = new Array<number>(edges.length).fill(0);
    let totalFlux = 0;
    let peakFlux = 0;
    for (let index = first; index < end; index++) {
      const spectrum = spectra[startsAt + index];
      let amplitude = 0;
      let band = 0;
      for (let bin = 0; bin < bins; bin++) {
        const value = spectrum[bin];
        amplitude += value;
        if (featureSet === 'bandsFlux') {
          if (bin >= edges[band]) band++;
          powers[band] += value * value;
        }
      }
      let change = 0;
      const scale = Math.max(amplitude, 1e-12);
      for (let bin = 0; bin < bins; bin++) {
        const normalized = Math.fround(spectrum[bin] / scale);
        if (index > 0) change += Math.max(0, normalized - previous[bin]);
        previous[bin] = normalized;
      }
      totalFlux += change;
      peakFlux = Math.max(peakFlux, change);
    }
    flux.push(totalFlux / segment.length, peakFlux);
    if (featureSet === 'bandsFlux') {
      const total = Math.max(1e-12, powers.reduce((sum, power) => sum + power, 0));
      for (const power of powers) bands.push(Math.log(1e-6 + power / total));
    }
  }
  features.push(...bands, ...flux);
  if (featureSet === 'fluxDelta') {
    // Average absolute frame-to-frame movement of each MFCC.
    for (let coefficient = 0; coefficient < mfccCount - 1; coefficient++) {
      let delta = 0;
      for (let index = 1; index < voiced.length; index++) {
        delta += Math.abs(voiced[index][coefficient] - voiced[index - 1][coefficient]) / (voiced.length - 1);
      }
      features.push(delta);
    }
  }
  return features;
}
