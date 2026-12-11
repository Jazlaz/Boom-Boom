import type { VoiceTake } from './speech-features';

export function encodeWav({ samples, sampleRate }: VoiceTake): Blob {
  const data = new DataView(new ArrayBuffer(44 + samples.length * 2));
  data.setUint32(0, 0x52494646); // RIFF
  data.setUint32(4, data.byteLength - 8, true);
  data.setUint32(8, 0x57415645); // WAVE
  data.setUint32(12, 0x666d7420); // fmt
  data.setUint32(16, 16, true);
  data.setUint16(20, 1, true); // PCM
  data.setUint16(22, 1, true); // mono
  data.setUint32(24, sampleRate, true);
  data.setUint32(28, sampleRate * 2, true);
  data.setUint16(32, 2, true);
  data.setUint16(34, 16, true);
  data.setUint32(36, 0x64617461); // data
  data.setUint32(40, samples.length * 2, true);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    data.setInt16(44 + index * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new Blob([data.buffer], { type: 'audio/wav' });
}

// Archive files written by Boom Boom use a fixed 44-byte, mono PCM16 header.
export function decodeArchiveWav(buffer: ArrayBuffer): VoiceTake {
  if (buffer.byteLength < 46) throw new Error('Empty archive WAV.');
  const data = new DataView(buffer);
  const sampleRate = data.getUint32(24, true);
  const size = data.getUint32(40, true);
  if (data.getUint32(0) !== 0x52494646 || data.getUint32(8) !== 0x57415645 ||
      data.getUint16(20, true) !== 1 || data.getUint16(22, true) !== 1 ||
      data.getUint16(34, true) !== 16 || data.getUint32(36) !== 0x64617461 ||
      !sampleRate || !size || size % 2 !== 0 || size > buffer.byteLength - 44) {
    throw new Error('Invalid archive WAV.');
  }

  const samples = new Float32Array(size / 2);
  for (let index = 0; index < samples.length; index += 1) {
    const pcm = data.getInt16(44 + index * 2, true);
    samples[index] = pcm / (pcm < 0 ? 32768 : 32767);
  }
  return { samples, sampleRate };
}
