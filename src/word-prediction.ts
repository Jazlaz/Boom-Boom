import type { WordLabel } from './dataset';
import { drumLanes } from './drums';
import type { ModelArchitecture } from './model-options';
import type { ModelMatch } from './word-model';

type ModelScore = { kind: 'pap'; value: number; threshold: number } |
  { kind: 'vote' | 'margin'; value: number };

export interface WordPrediction extends WordLabel {
  score?: ModelScore;
}

function labelFor(laneId: string): WordLabel {
  const lane = drumLanes.find(({ id }) => id === laneId);
  if (!lane) throw new Error('The model returned an unknown drum.');
  return { laneId, word: lane.word };
}

export function wordPrediction(match: ModelMatch, architecture: ModelArchitecture, papThreshold: number): WordPrediction {
  const prediction = labelFor(match.label);
  if (architecture === 'rf') {
    return withPapThreshold({ ...prediction, score: { kind: 'pap', value: match.score, threshold: papThreshold } }, papThreshold);
  }
  return { ...prediction, score: { kind: architecture === 'knn' ? 'vote' : 'margin', value: match.score } };
}

export function withPapThreshold(prediction: WordPrediction, threshold: number): WordPrediction {
  const score = prediction.score;
  if (score?.kind !== 'pap') return prediction;
  return { ...labelFor(score.value >= threshold ? 'snare' : 'kick'), score: { ...score, threshold } };
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

export function describeModelScore(prediction?: WordPrediction): { text: string; detail: string } | undefined {
  const score = prediction?.score;
  if (!score) return;
  switch (score.kind) {
    case 'pap':
      return {
        text: `Pap score ${percent(score.value)}`,
        detail: `Random Forest picks Pap at or above the ${percent(score.threshold)} threshold.`,
      };
    case 'vote':
      return { text: `Vote score ${percent(score.value)}`, detail: 'Weighted support among the nearest examples.' };
    case 'margin':
      return { text: `Margin ${score.value.toFixed(2)}`, detail: 'Larger margins indicate a stronger decision. The units vary by model.' };
  }
}
