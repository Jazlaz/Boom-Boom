import { randomUUID } from 'node:crypto';
import { mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { normalizedAudioFolder, volumeNormalization } from './src/audio-normalization.ts';
import { micAudioFilter } from './src/mic-high-pass.ts';
import { isReviewClip } from './src/review-split.ts';

const endpoint = '/__boom-dataset';
const trainingEndpoint = `${endpoint}/training`;
const maxBytes = 8 * 1024 * 1024;
const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
const loopback = /^(127\.0\.0\.1|localhost)(:\d+)?$/i;
const localAddresses = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1']);

export function datasetFiles() {
  return {
    name: 'boom-local-dataset',
    apply: 'serve',
    configureServer(server) {
      const directory = join(server.config.root, 'dataset');
      server.middlewares.use((request, response, next) => {
        if (request.url !== endpoint && request.url !== trainingEndpoint) return next();
        const { host, origin } = request.headers;
        if (!localAddresses.has(request.socket.remoteAddress) || !loopback.test(host ?? '') || origin !== `http://${host}`) {
          response.writeHead(403).end();
          return;
        }
        const training = request.url === trainingEndpoint;
        const method = training ? 'POST' : 'PUT';
        if (request.method !== method || (!training && request.headers['content-type'] !== 'audio/wav')) {
          response.writeHead(405, { Allow: method }).end();
          return;
        }
        const task = training ? listTraining(response, directory) : saveRecording(request, response, directory);
        void task.catch((error) => {
          server.config.logger.error(`Dataset request failed: ${error.message}`);
          if (!response.headersSent) response.writeHead(500).end();
        });
      });
    },
  };
}

async function listTraining(response, directory) {
  const records = join(directory, 'records');
  const audio = join(directory, 'audio');
  const filteredAudio = join(directory, micAudioFilter);
  const normalizedAudio = join(directory, normalizedAudioFolder);
  const names = await readdir(records).catch((error) => {
    if (error.code === 'ENOENT') return [];
    throw error;
  });
  const entries = [];
  for (const name of names) {
    const id = name.slice(0, -5);
    if (!name.endsWith('.json') || !uuid.test(id)) continue;
    try {
      const metadata = JSON.parse(await readFile(join(records, name), 'utf8'));
      const word = typeof metadata.label?.word === 'string' ? metadata.label.word.trim().toLowerCase() : '';
      const expected = { kick: 'boom', snare: 'pap' }[metadata.label?.laneId];
      const teaching = metadata.source === 'teach' && expected === word;
      const reviewed = isReviewClip(metadata);
      if (metadata.id !== id || (!teaching && !reviewed)) continue;
      const file = `${id}.wav`;
      const normalized = await readIfPresent(join(normalizedAudio, file));
      if (normalized) {
        entries.push({
          metadata: {
            ...metadata, file: `${normalizedAudioFolder}/${file}`,
            audioFilter: micAudioFilter, audioNormalization: volumeNormalization,
          },
          wav: normalized.toString('base64'),
        });
        continue;
      }
      delete metadata.audioNormalization;
      const filtered = await readIfPresent(join(filteredAudio, file));
      if (filtered) {
        entries.push({
          metadata: { ...metadata, file: `${micAudioFilter}/${file}`, audioFilter: micAudioFilter },
          wav: filtered.toString('base64'),
        });
      } else {
        delete metadata.audioFilter;
        const wav = (await readFile(join(audio, file))).toString('base64');
        entries.push({ metadata, wav });
      }
    } catch (error) {
      if (error.code !== 'ENOENT' && !(error instanceof SyntaxError)) throw error;
    }
  }
  response.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }).end(JSON.stringify(entries));
}

function readIfPresent(file) {
  return readFile(file).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
  });
}

async function saveRecording(request, response, directory) {
  let metadata;
  try {
    metadata = JSON.parse(decodeURIComponent(request.headers['x-boom-record'] ?? ''));
  } catch {
    response.writeHead(400).end();
    return;
  }
  if (!metadata || !uuid.test(String(metadata.id)) || metadata.version !== 1) {
    response.writeHead(400).end();
    return;
  }

  const chunks = [];
  let bytes = 0;
  for await (const chunk of request) {
    bytes += chunk.length;
    if (bytes > maxBytes) {
      response.writeHead(413, { Connection: 'close' }).end();
      return;
    }
    chunks.push(chunk);
  }
  const wav = Buffer.concat(chunks);
  if (wav.length < 44 || wav.toString('ascii', 0, 4) !== 'RIFF' || wav.toString('ascii', 8, 12) !== 'WAVE') {
    response.writeHead(400).end();
    return;
  }

  const audioFolder = metadata.audioNormalization === volumeNormalization ? normalizedAudioFolder
    : metadata.audioFilter === micAudioFilter ? micAudioFilter : 'audio';
  const audioDirectory = join(directory, audioFolder);
  const metadataDirectory = join(directory, 'records');
  await Promise.all([mkdir(audioDirectory, { recursive: true }), mkdir(metadataDirectory, { recursive: true })]);
  await atomicWrite(join(audioDirectory, `${metadata.id}.wav`), wav);
  metadata.file = `${audioFolder}/${metadata.id}.wav`;
  await atomicWrite(join(metadataDirectory, `${metadata.id}.json`), JSON.stringify(metadata, null, 2) + '\n');
  response.writeHead(204).end();
}

async function atomicWrite(file, contents) {
  const temporary = `${file}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, contents, { flag: 'wx' });
    await rename(temporary, file);
  } finally {
    await rm(temporary, { force: true });
  }
}
