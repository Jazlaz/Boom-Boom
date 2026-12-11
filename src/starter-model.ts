import { speechFeatureCount, speechFeatures, type VoiceTake } from './speech-features';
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

function isStarterForest(data: Partial<StarterForest> | null): data is StarterForest {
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

export function scoreStarterForest(forest: StarterForest, features: number[]): number {
  if (features.length !== forest.featureCount || !features.every(Number.isFinite)) {
    throw new Error('Invalid voice features.');
  }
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

export async function loadStarterModel(): Promise<StarterModel> {
  const url = new URL('./starter-forest.json', import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error('Could not download the starter forest.');
  const forest = await response.json();
  if (!isStarterForest(forest)) throw new Error('Invalid starter forest.');
  return {
    match: (takes) => takes.map((take) => {
      const score = scoreStarterForest(forest, speechFeatures(take));
      return { label: score > 0.5 ? 'snare' : 'kick', score };
    }),
  };
}
