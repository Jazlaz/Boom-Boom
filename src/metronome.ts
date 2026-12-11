import { beatsPerBar } from './rhythm-timing';

export const metronomeFrequencies = [950, 1360] as const;
const clickDuration = 0.032;
const clickMidpoint = clickDuration / 2;
const clickEnvelope = Float32Array.from({ length: 33 }, (_, index) => Math.sin(Math.PI * index / 32) ** 2);

interface MetronomeOptions {
  beats: number;
  volume?: number;
}

export function scheduleMetronome(
  context: BaseAudioContext,
  firstBeat: number,
  beatDuration: number,
  { beats, volume = 1 }: MetronomeOptions,
): () => void {
  const pending = new Set<OscillatorNode>();
  const accentEnvelope = clickEnvelope.map((level) => level * 0.24 * volume);
  const beatEnvelope = clickEnvelope.map((level) => level * 0.15 * volume);

  for (let beat = 0; beat < beats; beat += 1) {
    // Beat times mark the peak of the click envelope.
    const time = firstBeat + beat * beatDuration - clickMidpoint;
    if (time < context.currentTime) continue;
    const accented = beat % beatsPerBar === 0;
    const click = context.createOscillator();
    const envelope = context.createGain();
    click.frequency.value = metronomeFrequencies[accented ? 1 : 0];
    envelope.gain.setValueCurveAtTime(accented ? accentEnvelope : beatEnvelope, time, clickDuration);
    click.connect(envelope).connect(context.destination);

    pending.add(click);
    click.addEventListener('ended', () => {
      click.disconnect();
      envelope.disconnect();
      pending.delete(click);
    }, { once: true });
    click.start(time);
    click.stop(time + clickDuration);
  }

  return () => {
    for (const click of pending) click.stop();
    pending.clear();
  };
}
