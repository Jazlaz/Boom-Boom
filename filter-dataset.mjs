import { randomUUID } from 'node:crypto';
import { access, mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createMicHighPass, micAudioFilter } from './src/mic-high-pass.ts';
import { decodeArchiveWav, encodeWav } from './src/wav.ts';

const dataset = fileURLToPath(new URL('./dataset/', import.meta.url));
const originals = join(dataset, 'audio');
const filtered = join(dataset, micAudioFilter);
const files = await readdir(originals, { withFileTypes: true });
await mkdir(filtered, { recursive: true });

let created = 0;
let existing = 0;
let failed = 0;
for (const file of files) {
  if (!file.isFile() || !file.name.endsWith('.wav')) continue;
  const target = join(filtered, file.name);
  const temporary = `${target}.${randomUUID()}.tmp`;

  try {
    const alreadyFiltered = await access(target).then(() => true, (error) => {
      if (error.code === 'ENOENT') return false;
      throw error;
    });
    if (alreadyFiltered) {
      existing += 1;
      continue;
    }

    const bytes = await readFile(join(originals, file.name));
    const take = decodeArchiveWav(Uint8Array.from(bytes).buffer);
    createMicHighPass(take.sampleRate)(take.samples);
    await writeFile(temporary, new Uint8Array(await encodeWav(take).arrayBuffer()), { flag: 'wx' });
    // Publish the completed derivative so the dev server never reads a partial WAV.
    await rename(temporary, target);
    created += 1;
  } catch (error) {
    if (error.code === 'EEXIST') {
      existing += 1;
    } else {
      failed += 1;
      console.error(`${file.name}: ${error.message}`);
    }
  } finally {
    await rm(temporary, { force: true });
  }
}

console.log(`${created} WAVs filtered, ${existing} already filtered, ${failed} failed.`);
if (failed) process.exitCode = 1;
