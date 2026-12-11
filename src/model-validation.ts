import type { Dataset, DatasetEntry, WordLabel } from './dataset';
import { drumLanes } from './drums';
import { modelArchitectures, type ModelArchitecture } from './model-options';
import { isReviewClip, isTrainingReview, recordingGroup, trainingExampleKey } from './review-split';
import { decodeArchiveWav } from './wav';
import type { ModelMatch, WordModel } from './word-model';
import { wordPrediction, type WordPrediction } from './word-prediction';

type LabeledClip = { entry: DatasetEntry; actual: WordLabel };
type ScoredCohort = {
  clips: LabeledClip[];
  matches: Record<ModelArchitecture, ModelMatch[]> | undefined;
  skipped: number;
};

export interface ValidationReport {
  architecture: ModelArchitecture;
  mistakes: (LabeledClip & { prediction: WordPrediction })[];
  boomAsPap: number;
  papAsBoom: number;
}

export type ValidationState =
  | { kind: 'waiting' | 'empty' }
  | { kind: 'checking'; count: number }
  | { kind: 'error'; retry: () => void }
  | { kind: 'ready'; reports: ValidationReport[]; boom: number; pap: number; groups: number; skipped: number; threshold: number };

export function reviewedWord({ label, partial, discarded }: DatasetEntry['metadata']): WordLabel | undefined {
  if (!label || partial || discarded) return;
  const lane = drumLanes.find(({ id, word }) => label.laneId === id && label.word.trim().toLowerCase() === word);
  if (lane) return { laneId: lane.id, word: lane.word };
}

export function setupModelValidation(dataset: Dataset, model: WordModel, show: (state: ValidationState) => void) {
  let trainingGroups: ReadonlySet<string> | undefined;
  let cohortKey: string | undefined;
  let revision = 0;
  let running = false;
  let pending: { clips: LabeledClip[]; revision: number } | undefined;
  let scored: ScoredCohort | undefined;
  let threshold = 0;

  function showReport(): void {
    if (!scored) return;
    const { clips, matches, skipped } = scored;
    const boom = clips.filter(({ actual }) => actual.laneId === 'kick').length;
    const pap = clips.length - boom;
    const groups = new Set(clips.map(({ entry }) => recordingGroup(entry.metadata))).size;
    const reports = modelArchitectures.map((architecture): ValidationReport => {
      const mistakes = matches ? clips.flatMap(({ entry, actual }, index) => {
        const prediction = wordPrediction(matches[architecture][index], architecture, threshold);
        return prediction.laneId === actual.laneId ? [] : [{ entry, actual, prediction }];
      }) : [];
      const boomAsPap = mistakes.filter(({ actual }) => actual.laneId === 'kick').length;
      return { architecture, mistakes, boomAsPap, papAsBoom: mistakes.length - boomAsPap };
    });
    show({ kind: 'ready', reports, boom, pap, groups, skipped, threshold });
  }

  function refresh(): void {
    if (!trainingGroups) return;
    const groups = trainingGroups;
    const clips = dataset.entries.flatMap((entry): LabeledClip[] => {
      const { metadata } = entry;
      if (!isReviewClip(metadata) || isTrainingReview(metadata) || groups.has(recordingGroup(metadata))) return [];
      const actual = reviewedWord(metadata);
      return actual ? [{ entry, actual }] : [];
    });
    const key = clips.map(({ entry, actual }) => trainingExampleKey({ id: entry.metadata.id, label: actual.laneId })).sort().join(',');
    if (key === cohortKey) return;
    cohortKey = key;
    revision += 1;
    scored = undefined;
    pending = clips.length ? { clips, revision } : undefined;
    if (pending) {
      show({ kind: 'checking', count: clips.length });
      void run();
    } else {
      show({ kind: 'empty' });
    }
  }

  async function run(): Promise<void> {
    if (running) return;
    running = true;
    try {
      while (pending) {
        const job = pending;
        pending = undefined;
        try {
          const decoded = await Promise.allSettled(job.clips.map(async (clip) => ({
            clip,
            take: decodeArchiveWav(await clip.entry.wav.arrayBuffer()),
          })));
          if (job.revision !== revision) continue;
          const usable = decoded.flatMap((result) => result.status === 'fulfilled' ? [result.value] : []);
          const result = usable.length ? await model.validate(usable.map(({ take }) => take)) : undefined;
          if (job.revision !== revision) continue;
          const clips = result?.indices.map((index) => usable[index].clip) ?? [];
          scored = { clips, matches: result?.matches, skipped: job.clips.length - clips.length };
          showReport();
        } catch (error) {
          if (job.revision !== revision) continue;
          console.error('Could not validate the word models', error);
          show({ kind: 'error', retry: () => { cohortKey = undefined; refresh(); } });
        }
      }
    } finally {
      running = false;
    }
  }

  function setModels(groups?: ReadonlySet<string>): void {
    trainingGroups = groups;
    cohortKey = undefined;
    revision += 1;
    pending = undefined;
    scored = undefined;
    if (groups) refresh();
    else show({ kind: 'waiting' });
  }

  function setThreshold(value: number): void {
    threshold = value;
    showReport();
  }

  dataset.subscribe(refresh);
  return { setModels, setThreshold };
}
