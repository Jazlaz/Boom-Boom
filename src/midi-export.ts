import { beatsPerBar, stepsPerBeat, swungStep } from './rhythm-timing';

interface DrumPattern {
  tempo: number;
  steps: number;
  swing: number;
  tracks: readonly { midiNote: number; hits: readonly boolean[] }[];
}

const ticksPerBeat = 960;
const ticksPerStep = ticksPerBeat / stepsPerBeat;
const drumChannel = 9; // MIDI channels are numbered from zero in event status bytes.
const noteOn = 0x90 | drumChannel;
const noteOff = 0x80 | drumChannel;

function deltaTime(ticks: number): number[] {
  const bytes = [ticks & 0x7f];
  for (let remaining = ticks >>> 7; remaining > 0; remaining >>>= 7) {
    bytes.unshift(0x80 | (remaining & 0x7f));
  }
  return bytes;
}

export function encodeDrumMidi({ tempo, steps, swing, tracks }: DrumPattern): Uint8Array<ArrayBuffer> {
  const tempoMicros = Math.round(60_000_000 / tempo);
  const endTick = steps * ticksPerStep;
  const events: { tick: number; status: number; note: number; velocity: number }[] = [];

  for (const { midiNote, hits } of tracks) {
    for (let step = 0; step < steps; step += 1) {
      if (!hits[step]) continue;
      const tick = Math.round(swungStep(step, swing) * ticksPerStep);
      events.push({ tick, status: noteOn, note: midiNote, velocity: 100 });
      const release = Math.min(endTick, tick + ticksPerStep / 2);
      events.push({ tick: release, status: noteOff, note: midiNote, velocity: 0 });
    }
  }
  // A note ending on the next hit's tick must release before the next note-on.
  events.sort((left, right) => left.tick - right.tick || left.status - right.status);

  const track = [
    0, 0xff, 0x51, 3, tempoMicros >>> 16, (tempoMicros >>> 8) & 0xff, tempoMicros & 0xff,
    0, 0xff, 0x58, 4, beatsPerBar, 2, 24, 8, // 4/4, one metronome click per quarter.
  ];
  let previousTick = 0;
  for (const { tick, status, note, velocity } of events) {
    track.push(...deltaTime(tick - previousTick), status, note, velocity);
    previousTick = tick;
  }
  track.push(...deltaTime(endTick - previousTick), 0xff, 0x2f, 0);

  const bytes = new Uint8Array(22 + track.length);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x4d546864); // MThd
  header.setUint32(4, 6);
  header.setUint16(8, 0); // Format 0, one track.
  header.setUint16(10, 1);
  header.setUint16(12, ticksPerBeat);
  header.setUint32(14, 0x4d54726b); // MTrk
  header.setUint32(18, track.length);
  bytes.set(track, 22);
  return bytes;
}
