import { randomUUID } from 'node:crypto';
import { mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { normalizeVolume, normalizedAudioFolder } from './src/audio-normalization.ts';
import { createMicHighPass, micAudioFilter } from './src/mic-high-pass.ts';
import { decodeArchiveWav, encodeWav } from './src/wav.ts';

const dataset = fileURLToPath(new URL('./dataset/', import.meta.url));
const destination = join(dataset, normalizedAudioFolder);
await mkdir(destination, { recursive: true });

const sources = new Map();
for (const folder of ['audio', micAudioFilter]) {
  const files = await readdir(join(dataset, folder), { withFileTypes: true }).catch((error) => {
    if (error.code === 'ENOENT') return [];
    throw error;
  });
  for (const file of files) {
    if (file.isFile() && file.name.endsWith('.wav')) sources.set(file.name, folder);
  }
}

const existing = new Set(await readdir(destination));
let created = 0;
let skipped = 0;
let failed = 0;
for (const [name, folder] of sources) {
  if (existing.has(name)) {
    skipped += 1;
    continue;
  }
  const target = join(destination, name);
  const temporary = `${target}.${randomUUID()}.tmp`;
  try {
    const bytes = await readFile(join(dataset, folder, name));
    const take = decodeArchiveWav(Uint8Array.from(bytes).buffer);
    if (folder === 'audio') createMicHighPass(take.sampleRate)(take.samples);
    normalizeVolume(take.samples);
    await writeFile(temporary, new Uint8Array(await encodeWav(take).arrayBuffer()), { flag: 'wx' });
    await rename(temporary, target);
    created += 1;
  } catch (error) {
    failed += 1;
    console.error(`${name}: ${error.message}`);
  } finally {
    await rm(temporary, { force: true });
  }
}

console.log(`${created} WAVs normalized, ${skipped} already normalized, ${failed} failed.`);
if (failed) process.exitCode = 1;
