import Meyda from 'meyda';
import { peakAmplitude } from './audio-normalization';

export interface VoiceTake {
  samples: Float32Array<ArrayBuffer>;
  sampleRate: number;
}

const extractors = new Map<number, typeof Meyda>();
const mfccCount = 13;
const regions = 3;
export const speechFeatureCount = regions * (mfccCount - 1);

export function speechFeatures({ samples, sampleRate }: VoiceTake): number[] {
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

  for (let index = 0; index < frameCount; index += 1) {
    const start = index * hop;
    let energy = 0;
    for (let offset = 0; offset < bufferSize; offset += 1) {
      const sample = (samples[start + offset] ?? 0) / peak;
      frame[offset] = sample;
      energy += sample * sample;
    }
    levels.push(Math.sqrt(energy / bufferSize));
    const mfcc = extractor.extract(['mfcc'], frame)?.mfcc;
    if (!mfcc) throw new Error('Could not extract voice features from a take.');
    coefficients.push(mfcc.slice(1)); // Skip the coefficient most related to overall energy.
  }

  const voiceFloor = Math.max(...levels) * 0.075;
  const startsAt = levels.findIndex((level) => level >= voiceFloor);
  let endsAt = levels.length - 1;
  while (levels[endsAt] < voiceFloor) endsAt -= 1;
  const voiced = coefficients.slice(startsAt, endsAt + 1);

  // Keep the beginning, middle, and end distinct, so attacks and consonants matter.
  const features: number[] = [];
  for (let part = 0; part < regions; part += 1) {
    const first = Math.floor(part * voiced.length / regions);
    const end = Math.max(first + 1, Math.floor((part + 1) * voiced.length / regions));
    const segment = voiced.slice(first, end);
    for (let coefficient = 0; coefficient < mfccCount - 1; coefficient += 1) {
      const sum = segment.reduce((total, mfcc) => total + mfcc[coefficient], 0);
      features.push(sum / segment.length);
    }
  }
  return features;
}
