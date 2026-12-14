// Bundle with esbuild for Node, then run from the project root.
// The intermediate file goes inside the private, ignored dataset folder.
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import type { DatasetEntry } from '../src/dataset';
import { reviewedWord } from '../src/model-validation';
import { isReviewClip, isTrainingReview, recordingGroup } from '../src/review-split';
import { speechFeatures } from '../src/speech-features';
import { decodeArchiveWav } from '../src/wav';

// The offline augmenter sends batches of mono float32 audio through a local pipe.
// Extract with the same framing, normalization and MFCCs as the live microphone.
async function extractVariants(): Promise<void> {
  for await (const line of createInterface({ input: process.stdin })) {
    const { sampleRate, audio }: { sampleRate: number; audio: string[] } = JSON.parse(line);
    const features = audio.map((encoded) => {
      const bytes = Buffer.from(encoded, 'base64');
      const samples = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
      const values = speechFeatures({ samples, sampleRate }, 'fluxDelta');
      if (!values.every(Number.isFinite)) throw new Error('Invalid augmented features.');
      return values;
    });
    console.log(JSON.stringify(features));
  }
}

async function main(): Promise<void> {
  if (process.argv.includes('--variants')) return extractVariants();
  const examples = [];
  for (const name of (await readdir('dataset/records')).sort()) {
    if (!name.endsWith('.json')) continue;
    const metadata: DatasetEntry['metadata'] = JSON.parse(await readFile(`dataset/records/${name}`, 'utf8'));
    if (metadata.source !== 'teach' && !isReviewClip(metadata)) continue;
    const actual = reviewedWord(metadata);
    if (!actual) continue;

    const wav = await readFile(`dataset/normalized/${metadata.id}.wav`);
    const bytes = wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.byteLength) as ArrayBuffer;
    const features = speechFeatures(decodeArchiveWav(bytes), 'fluxDelta');
    if (!features.every(Number.isFinite)) throw new Error(`Invalid voice features for ${metadata.id}.`);
    examples.push({
      id: metadata.id, features, label: actual.laneId, group: recordingGroup(metadata),
      reviewed: isReviewClip(metadata),
      training: metadata.source === 'teach' || isTrainingReview(metadata),
    });
  }
  await writeFile('dataset/.starter-features.json', JSON.stringify(examples));
  console.log(`Extracted features for ${examples.length} labeled clips.`);
}

void main().catch((error) => { console.error(error); process.exitCode = 1; });
