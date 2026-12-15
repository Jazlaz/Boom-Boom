export const beatsPerBar = 4;
export const countInBars = 2;
export const countInBeats = countInBars * beatsPerBar;
export const stepsPerBeat = 8;
export const stepsPerBar = beatsPerBar * stepsPerBeat;
export const swingCycleSteps = stepsPerBeat / 2;

// Swing delays the second sixteenth in each pair. Interpolate the 32nd notes
// between those sixteenth-note positions.
export function swungStep(step: number, swing: number): number {
  const phase = step % swingCycleSteps;
  return step + Math.min(phase, swingCycleSteps - phase) * (swing / 50 - 1);
}

export interface RhythmSettings {
  tempo: number;
  bars: number;
}

export function rhythmTiming({ tempo, bars }: RhythmSettings, countIn: number) {
  const beat = 60 / tempo;
  const start = countIn + countInBeats * beat;
  const end = start + bars * beatsPerBar * beat;
  return { countIn, start, end, beat, steps: bars * stepsPerBar };
}

export type RhythmTiming = ReturnType<typeof rhythmTiming>;

export function firstWordLead(timing: RhythmTiming): number {
  // Allow anticipation and device timing error while staying clear of the last click.
  return Math.min(0.1, timing.beat * 0.4);
}

export function onsetAtDownbeat(onset: number, downbeat: number, sampleRate: number): number | undefined {
  // The detector timestamps the start of its 10 ms frame. The frame containing beat 1 can straddle it.
  const frameDuration = Math.round(sampleRate / 100) / sampleRate;
  if (onset + frameDuration <= downbeat) return;
  return Math.max(onset, downbeat);
}

export function outputDelay(context: AudioContext): number {
  return (context.baseLatency || 0) + (context.outputLatency || 0);
}

export function audibleTime(context: AudioContext, now: number): number {
  const timestamp = context.getOutputTimestamp?.();
  if (timestamp?.performanceTime && timestamp.contextTime !== undefined) {
    return Math.min(context.currentTime, timestamp.contextTime + (now - timestamp.performanceTime) / 1000);
  }
  return context.currentTime - outputDelay(context);
}

export function placeHit(
  { samples, startTime, onsetTime }: { samples: Float32Array; startTime: number; onsetTime: number },
  sampleRate: number,
  timing: RhythmTiming,
  noiseFloorScale = 1,
): { step: number; hitTime: number } | undefined {
  if (onsetTime < timing.start || onsetTime >= timing.end) return;
  const stepDuration = timing.beat / stepsPerBeat;

  // Limit how much of the detector's quiet lead-in can influence a hit.
  const attackStart = Math.max(startTime, onsetTime - Math.min(0.045, stepDuration * 0.4));
  const attackEnd = onsetTime + Math.min(0.07, stepDuration * 0.5);
  const first = Math.round((attackStart - startTime) * sampleRate);
  const end = Math.min(samples.length, Math.ceil((attackEnd - startTime) * sampleRate));
  const windowSize = Math.max(1, Math.round(sampleRate * 0.005));
  const hop = Math.max(1, Math.floor(windowSize / 2));
  const energies: number[] = [];
  let peakTime = onsetTime;
  let peakEnergy = 0;
  for (let from = first; from + windowSize <= end; from += hop) {
    let energy = 0;
    for (let index = from; index < from + windowSize; index += 1) energy += samples[index] * samples[index];
    energies.push(energy);
    if (energy <= peakEnergy) continue;
    peakEnergy = energy;
    peakTime = startTime + (from + windowSize / 2) / sampleRate;
  }

  const noiseSamples = Math.min(first, Math.round(sampleRate * 0.02));
  let noiseEnergy = 0;
  for (let index = 0; index < noiseSamples; index += 1) noiseEnergy += samples[index] * samples[index];
  const noisePower = noiseEnergy / Math.max(1, noiseSamples);
  const noiseThreshold = Math.max(1.1, 1.6 * noiseFloorScale);
  const threshold = Math.max(peakEnergy * 0.18 ** 2, windowSize * noisePower * noiseThreshold ** 2);
  // Two overlapping windows above the floor reject a brief bump in the lead-in.
  const rise = energies.findIndex((energy, index) => energy > threshold && energies[index + 1] > threshold);
  let attackTime: number | undefined;
  let hitTime = attackStart + (peakTime - attackStart) / 3;
  if (rise >= 0) {
    const riseTime = startTime + (first + rise * hop + windowSize / 2) / sampleRate;
    attackTime = attackStart + (riseTime - attackStart) / 2;
    // Let the peak nudge the attack by at most 4 ms.
    hitTime = attackTime + Math.max(0, Math.min(0.004, (peakTime - riseTime) / 8));
  }

  const position = (hitTime - timing.start) / stepDuration;
  const earlierStep = Math.floor(position);
  const midpoint = timing.start + (earlierStep + 0.5) * stepDuration;
  const margin = Math.min(0.01, stepDuration * 0.1);
  let step = Math.round(position);
  if (step > earlierStep && hitTime <= midpoint + margin &&
      attackTime !== undefined && attackTime <= midpoint + margin / 2) {
    step = earlierStep;
  }
  step = Math.max(0, Math.min(timing.steps - 1, step));
  return { step, hitTime: Math.max(timing.start, hitTime) };
}
