import type { VoiceTake } from './speech-features';
import type { DatasetEntry } from './dataset';
import type { WordPrediction } from './word-prediction';

export interface RhythmClip {
  metadata: Pick<DatasetEntry['metadata'],
    'step' | 'stepsPerBeat' | 'startSeconds' | 'endSeconds' | 'onsetSeconds' | 'timingSeconds' | 'prediction' | 'model'>;
  wav: Blob;
  archived?: DatasetEntry;
}

export interface RhythmClassification {
  model: string;
  name: string;
  predictions: WordPrediction[];
}

export interface RhythmAudio extends VoiceTake {
  bars: number;
  leadSamples: number;
  tailSamples: number;
  clips?: RhythmClip[];
  classification?: RhythmClassification;
}

export function copyAudioFrame(samples: Float32Array, frame: Float32Array, offset: number): void {
  const to = Math.max(0, offset);
  const from = Math.max(0, -offset);
  const length = Math.min(samples.length - to, frame.length - from);
  if (length > 0) samples.set(frame.subarray(from, from + length), to);
}
