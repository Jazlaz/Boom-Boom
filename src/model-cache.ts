import { modelArchitectures, type ModelArchitecture } from './model-options';
import { featureCounts } from './speech-features';

interface LegacyModels {
  exampleKeys: string[];
  weights: string;
}

interface ModelIndex {
  id: string;
  exampleKeys: string[];
  forestFeatureCount?: number;
}

interface CachedWeights {
  snapshotId: string;
  weights: string;
}

export type SavedWeights = Record<ModelArchitecture, string>;

const storeName = 'models';
// The v5 MFCC prefix remains usable. Older forests can be upgraded on request.
const modelKey = 'boom-pap-normalized-reviewed-v5';
const indexKey = `${modelKey}:index`;

function openCache(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('boom-boom-models', 1);
    request.onupgradeneeded = () => request.result.createObjectStore(storeName);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function readEntry<T>(key: string): Promise<T | undefined> {
  const db = await openCache();
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction(storeName).objectStore(storeName).get(key);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  } finally {
    db.close();
  }
}

export async function readModelSnapshot(): Promise<ModelIndex | LegacyModels | undefined> {
  return await readEntry<ModelIndex>(indexKey) ?? await readEntry<LegacyModels>(modelKey);
}

export async function readModelWeights(architecture: ModelArchitecture, snapshotId: string): Promise<string> {
  const cached = await readEntry<CachedWeights>(`${modelKey}:${architecture}`);
  if (!cached || cached.snapshotId !== snapshotId) throw new Error('Saved models changed. Reload the page to use the current models.');
  return cached.weights;
}

export async function writeModels(exampleKeys: string[], weights: SavedWeights, migrateLegacy = false): Promise<void> {
  const db = await openCache();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction(storeName, 'readwrite');
      const store = transaction.objectStore(storeName);
      const id = crypto.randomUUID();
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(transaction.error);
      function putModels(): void {
        const forestFeatureCount = migrateLegacy ? featureCounts.mfcc : featureCounts.bandsFlux;
        store.put({ id, exampleKeys, forestFeatureCount } satisfies ModelIndex, indexKey);
        for (const architecture of modelArchitectures) {
          store.put({ snapshotId: id, weights: weights[architecture] } satisfies CachedWeights, `${modelKey}:${architecture}`);
        }
      }
      if (migrateLegacy) {
        const index = store.get(indexKey);
        index.onsuccess = () => { if (!index.result) putModels(); };
      } else putModels();
    });
  } finally {
    db.close();
  }
}
