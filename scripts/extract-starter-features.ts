// Bundle with esbuild for Node, then run from the project root.
// The intermediate file goes inside the private, ignored dataset folder.
import { readdir, readFile, writeFile } from 'node:fs/promises';
import type { DatasetEntry } from '../src/dataset';
import { reviewedWord } from '../src/model-validation';
import { isReviewClip, isTrainingReview, recordingGroup } from '../src/review-split';
import { speechFeatures } from '../src/speech-features';
import { decodeArchiveWav } from '../src/wav';

async function main(): Promise<void> {
  const examples = [];
  for (const name of (await readdir('dataset/records')).sort()) {
    if (!name.endsWith('.json')) continue;
    const metadata: DatasetEntry['metadata'] = JSON.parse(await readFile(`dataset/records/${name}`, 'utf8'));
    if (metadata.source !== 'teach' && !isReviewClip(metadata)) continue;
    const actual = reviewedWord(metadata);
    if (!actual) continue;

    const wav = await readFile(`dataset/normalized/${metadata.id}.wav`);
    const bytes = wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.byteLength) as ArrayBuffer;
    const features = speechFeatures(decodeArchiveWav(bytes));
    if (!features.every(Number.isFinite)) throw new Error(`Invalid voice features for ${metadata.id}.`);
    examples.push({
      features, label: actual.laneId, group: recordingGroup(metadata),
      training: metadata.source === 'teach' || isTrainingReview(metadata),
    });
  }
  await writeFile('dataset/.starter-features.json', JSON.stringify(examples));
  console.log(`Extracted features for ${examples.length} labeled clips.`);
}

void main().catch((error) => { console.error(error); process.exitCode = 1; });
