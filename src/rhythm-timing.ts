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
  // Allow one microphone frame of tolerance around the boundary.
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

export function isPreferredStep(step: number): boolean {
  const subdivision = step % stepsPerBeat + 1;
  return subdivision === 1 || subdivision === 5;
}

export function snapWindow(stepDuration: number, strength: number): number {
  const normal = Math.min(stepDuration / 8, 0.008);
  const maximum = Math.min(stepDuration / 2, 0.04);
  return strength <= 1 ? strength * normal : normal + (strength - 1) * (maximum - normal);
}

export function stepAtOnset(onsetTime: number, timing: RhythmTiming, snapStrength = 1): number | undefined {
  if (onsetTime < timing.start || onsetTime >= timing.end) return;
  const stepDuration = timing.beat / stepsPerBeat;
  const position = (onsetTime - timing.start) / stepDuration;
  const boundary = Math.round(position);
  const tolerance = snapWindow(stepDuration, snapStrength) / stepDuration;
  if (tolerance > 0 && boundary > 0 && boundary < timing.steps && Math.abs(position - boundary) <= tolerance) {
    if (isPreferredStep(boundary)) return boundary;
    if (isPreferredStep(boundary - 1)) return boundary - 1;
  }
  // The tiny offset corrects floating-point error at grid lines.
  return Math.min(timing.steps - 1, Math.floor(position + 1e-9));
}
