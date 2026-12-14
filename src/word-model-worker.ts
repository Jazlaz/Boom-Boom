import { readModelSnapshot, readModelWeights, writeModels, type SavedWeights } from './model-cache';
import { modelArchitectures, type ModelArchitecture } from './model-options';
import { trainingExampleKey } from './review-split';
import { featureCounts, speechFeatures, type VoiceTake } from './speech-features';
import pythonSource from './voice-model.py?raw';
import type { ModelMatch, ModelReply, ModelRequest, RestoredModels } from './word-model';

declare const self: {
  addEventListener(type: 'message', handler: (event: MessageEvent<ModelRequest>) => void): void;
  postMessage(reply: ModelReply): void;
};

interface PythonModel {
  train: (examples: string) => string;
  restoreLegacy: (weights: string) => void;
  restore: (architecture: ModelArchitecture, weights: string) => void;
  packModels: () => string;
  match: (features: string, architecture: ModelArchitecture) => string;
}

const runtimeUrl = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';
let python: Promise<PythonModel> | undefined;
let snapshotId: string | undefined;
let legacyExampleKeys: string[] | undefined;
const loaded = new Set<ModelArchitecture>();

async function loadModel(): Promise<PythonModel> {
  const { loadPyodide } = await import(/* @vite-ignore */ runtimeUrl);
  const runtime = await loadPyodide({ packages: ['scikit-learn'] });
  runtime.runPython(pythonSource);
  return {
    train: runtime.globals.get('train'),
    restoreLegacy: runtime.globals.get('restore_legacy'),
    restore: runtime.globals.get('restore_model'),
    packModels: runtime.globals.get('pack_models'),
    match: runtime.globals.get('match'),
  };
}

async function ensureModel(architecture: ModelArchitecture): Promise<PythonModel> {
  const runtime = python ??= loadModel();
  if (loaded.has(architecture)) return runtime;
  if (!snapshotId) throw new Error('Train the model before matching a take.');
  const [model, weights] = await Promise.all([runtime, readModelWeights(architecture, snapshotId)]);
  // Only restore snapshots this worker wrote to the same-origin browser cache.
  model.restore(architecture, weights);
  loaded.add(architecture);
  return model;
}

async function restoreModels(exampleKeys: string[], architecture: ModelArchitecture): Promise<RestoredModels> {
  const saved = await readModelSnapshot().catch(() => null);
  if (saved === null) return { state: 'unavailable' };
  if (!saved) return { state: 'missing' };
  const available = new Set(exampleKeys);
  if (saved.exampleKeys.some((key) => !available.has(key))) return { state: 'stale' };

  const runtime = python ??= loadModel();
  const [model, weights] = await Promise.all([
    runtime,
    'weights' in saved ? saved.weights : readModelWeights(architecture, saved.id).catch(() => undefined),
  ]);
  if (!weights) return { state: 'missing' };
  try {
    if ('weights' in saved) {
      // Older versions saved a single pickle. Open it once, then split it in the background.
      model.restoreLegacy(weights);
      for (const key of modelArchitectures) loaded.add(key);
      legacyExampleKeys = saved.exampleKeys;
    } else {
      snapshotId = saved.id;
      model.restore(architecture, weights);
      loaded.add(architecture);
    }
  } catch {
    return { state: 'missing' };
  }
  const needsFeatureUpdate = 'weights' in saved || saved.forestFeatureCount !== featureCounts.bandsFlux;
  return { state: 'ready', exampleKeys: saved.exampleKeys, needsFeatureUpdate };
}

async function prepareModel(architecture: ModelArchitecture): Promise<void> {
  const model = await ensureModel(architecture);
  if (!legacyExampleKeys) return;
  const exampleKeys = legacyExampleKeys;
  legacyExampleKeys = undefined;
  const weights: SavedWeights = JSON.parse(model.packModels());
  await writeModels(exampleKeys, weights, true);
}

function validate(model: PythonModel, takes: VoiceTake[]): void {
  const indices: number[] = [];
  const features: number[][] = [];
  takes.forEach((take, index) => {
    try {
      const values = speechFeatures(take, 'bandsFlux');
      if (!values.every(Number.isFinite)) return;
      features.push(values);
      indices.push(index);
    } catch {
      // Exclude unusable audio from the common cohort before running any model.
    }
  });
  const payload = JSON.stringify(features);
  const matches = Object.fromEntries(modelArchitectures.map((architecture) => [
    architecture, JSON.parse(model.match(payload, architecture)) as ModelMatch[],
  ])) as Record<ModelArchitecture, ModelMatch[]>;
  self.postMessage({ type: 'validated', indices, matches });
}

self.addEventListener('message', async ({ data }) => {
  try {
    if (data.type === 'restore') {
      self.postMessage({ type: 'restored', models: await restoreModels(data.exampleKeys, data.architecture) });
      return;
    }
    if (data.type === 'train') {
      const model = await (python ??= loadModel());
      const examples = data.takes.map((take) => ({ label: take.label, features: speechFeatures(take, 'bandsFlux') }));
      const weights: SavedWeights = JSON.parse(model.train(JSON.stringify(examples)));
      for (const architecture of modelArchitectures) loaded.add(architecture);
      legacyExampleKeys = undefined;
      const saved = await writeModels(data.takes.map(trainingExampleKey), weights)
        .then(() => true, () => false);
      self.postMessage({ type: 'trained', saved });
    } else if (data.type === 'prepare') {
      await prepareModel(data.architecture);
      self.postMessage({ type: 'prepared' });
    } else if (data.type === 'validate') {
      for (const architecture of modelArchitectures) await ensureModel(architecture);
      validate(await (python ??= loadModel()), data.takes);
    } else {
      const model = await ensureModel(data.architecture);
      const profile = data.architecture === 'rf' ? 'bandsFlux' : 'mfcc';
      const features = data.takes.map((take) => speechFeatures(take, profile));
      const matches: ModelMatch[] = JSON.parse(model.match(JSON.stringify(features), data.architecture));
      self.postMessage({ type: 'match', matches });
    }
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
});
