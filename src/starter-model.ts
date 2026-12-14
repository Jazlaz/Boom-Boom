import type { ModelArchitecture } from './model-options';
import { featureCounts, speechFeatures, type VoiceTake } from './speech-features';
import type { ModelMatch } from './word-model';

type TreeNode = number | [feature: number, threshold: number, left: number, right: number];

export interface StarterForest {
  version: 1;
  featureCount: number;
  trees: TreeNode[][];
}

export interface StarterModel {
  match(takes: VoiceTake[]): ModelMatch[];
}

type Predictor = (features: number[]) => ModelMatch;

const modelUrls = {
  rf: new URL('./starter-forest.json', import.meta.url),
  knn: new URL('./starter-knn.json', import.meta.url),
  svm: new URL('./starter-svm.json', import.meta.url),
  rbf: new URL('./starter-rbf.json', import.meta.url),
};
const loading = new Map<ModelArchitecture, Promise<StarterModel>>();
const starterFeatures = { rf: 'flux', knn: 'mfcc', svm: 'fluxDelta', rbf: 'flux' } as const;

function isStarterForest(data: Partial<StarterForest> | null): data is StarterForest {
  const speechFeatureCount = featureCounts[starterFeatures.rf];
  return data?.version === 1 && data.featureCount === speechFeatureCount &&
    Array.isArray(data.trees) && data.trees.length > 0 &&
    data.trees.every((tree) => Array.isArray(tree) && tree.length > 0 && tree.every((node, index) => {
      if (typeof node === 'number') return node >= 0 && node <= 1;
      if (!Array.isArray(node) || node.length !== 4) return false;
      const [feature, threshold, left, right] = node;
      return Number.isInteger(feature) && feature >= 0 && feature < speechFeatureCount &&
        Number.isFinite(threshold) && [left, right].every((child) =>
          Number.isInteger(child) && child > index && child < tree.length);
    }));
}

function scoreStarterForest(forest: StarterForest, features: number[]): number {
  // Match scikit-learn's float32 input conversion before comparing tree thresholds.
  const input = Float32Array.from(features);
  let score = 0;
  for (const tree of forest.trees) {
    let node = tree[0];
    while (typeof node !== 'number') {
      const [feature, threshold, left, right] = node;
      node = tree[input[feature] <= threshold ? left : right];
    }
    score += node;
  }
  return score / forest.trees.length;
}

function isFeatureVector(value: unknown, length: number): value is number[] {
  return Array.isArray(value) && value.length === length && value.every(Number.isFinite);
}

function squaredDistance(first: number[], second: number[]): number {
  return first.reduce((sum, value, index) => sum + (value - second[index]) ** 2, 0);
}

function svmMatch(margin: number): ModelMatch {
  return { label: margin > 0 ? 'snare' : 'kick', score: Math.abs(margin) };
}

function makePredictor(architecture: ModelArchitecture, asset: Record<string, unknown> | null): Predictor | undefined {
  const count = featureCounts[starterFeatures[architecture]];
  if (asset?.version !== 1 || asset.featureCount !== count) return;
  if (architecture === 'rf') {
    if (!isStarterForest(asset)) return;
    return (features) => {
      const score = scoreStarterForest(asset, features);
      return { label: score > 0.5 ? 'snare' : 'kick', score };
    };
  }
  if (architecture === 'svm') {
    const { weights, intercept } = asset;
    if (!isFeatureVector(weights, count) || typeof intercept !== 'number' || !Number.isFinite(intercept)) return;
    return (features) => svmMatch(features.reduce((sum, value, index) => sum + value * weights[index], intercept));
  }

  const { mean, scale } = asset;
  if (!isFeatureVector(mean, count) || !isFeatureVector(scale, count) || scale.some((value) => value <= 0)) return;
  const standardize = (features: number[]) => features.map((value, index) => (value - mean[index]) / scale[index]);
  if (architecture === 'knn') {
    const { prototypes, neighbors } = asset;
    if (!Array.isArray(prototypes) || typeof neighbors !== 'number' ||
        !Number.isInteger(neighbors) || neighbors < 1 || neighbors > prototypes.length || !prototypes.every((entry) =>
          Array.isArray(entry) && entry.length === 2 && (entry[0] === 0 || entry[0] === 1) && isFeatureVector(entry[1], count))) return;
    return (features) => {
      const input = standardize(features);
      const closest = (prototypes as [number, number[]][]).map(([label, point]) => ({
        label, distance: Math.sqrt(squaredDistance(input, point)),
      })).sort((a, b) => a.distance - b.distance).slice(0, neighbors);
      const exact = closest[0].distance === 0;
      let total = 0;
      let pap = 0;
      for (const { label, distance } of closest) {
        const weight = exact ? Number(distance === 0) : 1 / distance;
        total += weight;
        pap += label * weight;
      }
      const probability = pap / total;
      return { label: probability > 0.5 ? 'snare' : 'kick', score: Math.max(probability, 1 - probability) };
    };
  }

  const { gamma, intercept, terms } = asset;
  if (typeof gamma !== 'number' || !(gamma > 0) || !Number.isFinite(gamma) ||
      typeof intercept !== 'number' || !Number.isFinite(intercept) || !Array.isArray(terms) ||
      !terms.length || !terms.every((entry) =>
        Array.isArray(entry) && entry.length === 2 && Number.isFinite(entry[0]) && isFeatureVector(entry[1], count))) return;
  return (features) => {
    const input = standardize(features);
    const margin = (terms as [number, number[]][]).reduce((sum, [weight, center]) =>
      sum + weight * Math.exp(-gamma * squaredDistance(input, center)), intercept);
    return svmMatch(margin);
  };
}

export function createStarterPredictor(architecture: ModelArchitecture, asset: Record<string, unknown> | null): Predictor {
  const predict = makePredictor(architecture, asset);
  if (!predict) throw new Error('Invalid starter model.');
  return (features) => {
    if (!isFeatureVector(features, featureCounts[starterFeatures[architecture]])) throw new Error('Invalid voice features.');
    return predict(features);
  };
}

export function loadStarterModel(architecture: ModelArchitecture): Promise<StarterModel> {
  const existing = loading.get(architecture);
  if (existing) return existing;
  const pending = fetch(modelUrls[architecture]).then(async (response) => {
    if (!response.ok) throw new Error('Could not download the starter model.');
    const predict = createStarterPredictor(architecture, await response.json());
    return { match: (takes: VoiceTake[]) => takes.map((take) => predict(speechFeatures(take, starterFeatures[architecture]))) };
  }).catch((error) => {
    loading.delete(architecture);
    throw error;
  });
  loading.set(architecture, pending);
  return pending;
}
