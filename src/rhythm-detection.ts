import { normalizeVolume } from './audio-normalization';
import { onsetAtDownbeat, placeHit, type RhythmTiming } from './rhythm-timing';
import type { VoiceTake } from './speech-features';
import { WordDetector } from './word-detector';

export const rhythmGapFrames = 3;

export interface DetectedHit extends VoiceTake {
  step: number;
  hitTime: number;
  onsetTime: number;
  startTime: number;
  endTime: number;
}

export interface RhythmSource extends VoiceTake {
  firstFrameTime: number;
  roomNoise: number;
  timing: RhythmTiming;
}

export function placeRecordedHit(
  detection: Pick<DetectedHit, 'samples' | 'startTime' | 'onsetTime' | 'endTime'>,
  sampleRate: number,
  timing: RhythmTiming,
  noiseFloorScale: number,
): DetectedHit | undefined {
  const onsetTime = onsetAtDownbeat(detection.onsetTime, timing.start, sampleRate);
  if (onsetTime === undefined) return;
  const placement = placeHit({ ...detection, onsetTime }, sampleRate, timing, noiseFloorScale);
  if (!placement) return;
  normalizeVolume(detection.samples);
  return { ...detection, onsetTime, sampleRate, ...placement };
}

export function detectRhythm(source: RhythmSource, noiseFloorScale: number): DetectedHit[] {
  const { samples, sampleRate, firstFrameTime, roomNoise, timing } = source;
  const detector = new WordDetector(rhythmGapFrames, noiseFloorScale, roomNoise);
  const frameSize = Math.round(sampleRate / 100);
  const duration = frameSize / sampleRate;
  const hits: DetectedHit[] = [];
  for (let offset = 0; offset + frameSize <= samples.length; offset += frameSize) {
    const time = firstFrameTime + offset / sampleRate;
    const frame = samples.subarray(offset, offset + frameSize);
    const detection = detector.push(frame, time, duration);
    if (detection?.kind !== 'take') continue;
    const hit = placeRecordedHit(detection, sampleRate, timing, noiseFloorScale);
    if (hit) hits.push(hit);
  }
  return hits;
}
