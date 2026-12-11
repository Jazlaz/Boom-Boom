import type { DatasetEntry } from './dataset';

type Metadata = DatasetEntry['metadata'];

export function isReviewClip({ source }: Pick<Metadata, 'source'>): boolean {
  return source === 'test' || source === 'rhythm-clip';
}

export function recordingGroup({ groupId, id }: Pick<Metadata, 'groupId' | 'id'>): string {
  return groupId || id;
}

export function isTrainingReview(metadata: Pick<Metadata, 'source' | 'groupId' | 'id'>): boolean {
  if (!isReviewClip(metadata)) return false;
  // Use the take ID so adding or correcting labels cannot move sibling clips into the other split.
  let hash = 2166136261;
  for (const char of recordingGroup(metadata)) {
    hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
  }
  return (hash & 3) !== 3;
}

export function trainingExampleKey({ id, label }: { id: string; label: string }): string {
  return `${id}:${label}`;
}
