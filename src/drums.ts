export interface DrumSound {
  id: string;
  name: string;
  createBuffer(context: AudioContext): AudioBuffer;
}

export interface DrumLane {
  id: string;
  name: string;
  word: string;
  midiNote: number;
  sounds: readonly DrumSound[];
}

const tau = 2 * Math.PI;

function renderSound(
  context: AudioContext,
  duration: number,
  renderSample: (time: number) => number,
): AudioBuffer {
  const buffer = context.createBuffer(1, Math.ceil(duration * context.sampleRate), context.sampleRate);
  const samples = buffer.getChannelData(0);

  for (let frame = 0; frame < samples.length; frame += 1) {
    const time = frame / context.sampleRate;
    const attack = Math.min(1, time / 0.002);
    const release = Math.max(0, Math.min(1, (duration - time) / 0.012));
    samples[frame] = renderSample(time) * attack * release;
  }

  return buffer;
}

function noiseGenerator(seed: number): () => number {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2147483648 - 1;
  };
}

function kick(
  context: AudioContext,
  initialPitch: number,
  finalPitch: number,
  decay: number,
): AudioBuffer {
  const bend = 0.032;
  return renderSound(context, decay * 5, (time) => {
    const cycles = finalPitch * time + (initialPitch - finalPitch) * bend * (1 - Math.exp(-time / bend));
    return 0.92 * Math.sin(tau * cycles) * Math.exp(-time / decay);
  });
}

function snare(
  context: AudioContext,
  pitch: number,
  decay: number,
  brightness: number,
  seed: number,
): AudioBuffer {
  const noise = noiseGenerator(seed);
  let low = 0;
  const smooth = 1 - Math.exp(-tau * 1300 / context.sampleRate);

  return renderSound(context, decay * 5, (time) => {
    const white = noise();
    low += smooth * (white - low);
    const burst = (white - brightness * low) * Math.exp(-time / decay);
    const body = Math.sin(tau * pitch * time) * Math.exp(-time / 0.04);
    return 0.65 * burst + 0.24 * body;
  });
}

export const drumLanes: readonly DrumLane[] = [
  {
    id: 'kick',
    name: 'Kick',
    word: 'boom',
    midiNote: 36,
    sounds: [
      { id: 'round-kick', name: 'Round kick', createBuffer: (context) => kick(context, 145, 52, 0.09) },
      { id: 'deep-kick', name: 'Deep kick', createBuffer: (context) => kick(context, 115, 43, 0.145) },
      { id: 'tight-kick', name: 'Tight kick', createBuffer: (context) => kick(context, 185, 60, 0.048) },
    ],
  },
  {
    id: 'snare',
    name: 'Snare',
    word: 'pap',
    midiNote: 38,
    sounds: [
      { id: 'dry-snare', name: 'Dry snare', createBuffer: (context) => snare(context, 190, 0.053, 0.7, 3) },
      { id: 'snap-snare', name: 'Snap snare', createBuffer: (context) => snare(context, 245, 0.032, 1, 7) },
      { id: 'wide-snare', name: 'Wide snare', createBuffer: (context) => snare(context, 155, 0.09, 0.35, 11) },
    ],
  },
];
