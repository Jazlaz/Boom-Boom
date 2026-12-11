export const micAudioFilter = 'high-pass-200hz';
const cutoff = 200;

// Second-order Butterworth high-pass, with state carried across live mic frames.
export function createMicHighPass(sampleRate: number): (samples: Float32Array) => void {
  const omega = 2 * Math.PI * cutoff / sampleRate;
  const cosine = Math.cos(omega);
  const alpha = Math.sin(omega) / Math.SQRT2;
  const a0 = 1 + alpha;
  const b0 = (1 + cosine) / (2 * a0);
  const a1 = -2 * cosine / a0;
  const a2 = (1 - alpha) / a0;
  let state1 = 0;
  let state2 = 0;

  return (samples) => {
    for (let index = 0; index < samples.length; index += 1) {
      const input = samples[index];
      const output = b0 * input + state1;
      state1 = -2 * b0 * input - a1 * output + state2;
      state2 = b0 * input - a2 * output;
      samples[index] = output;
    }
  };
}
