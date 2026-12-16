import { otherSound, type Dataset, type DatasetEntry } from './dataset';
import { drumLanes } from './drums';
import { modelOptions, starterModelOptions } from './model-options';
import type { ValidationState } from './model-validation';
import { isReviewClip } from './review-split';
import type { RhythmClassification, RhythmClip } from './rhythm-audio';
import { stepsPerBar, stepsPerBeat } from './rhythm-timing';
import { describeModelScore } from './word-prediction';

export function setupDatasetReview(dataset: Dataset, beforePlayback: () => void) {
  const status = document.querySelector<HTMLParagraphElement>('#dataset-status')!;
  const validationStatus = document.querySelector<HTMLParagraphElement>('#validation-status')!;
  const validation = document.querySelector<HTMLDivElement>('#validation-results')!;
  const test = document.querySelector<HTMLDivElement>('#test-clip-review')!;
  const rhythm = document.querySelector<HTMLDetailsElement>('#rhythm-clip-review')!;
  const library = document.querySelector<HTMLDetailsElement>('#dataset-review')!;
  let playing: { audio: HTMLAudioElement; url: string; button: HTMLButtonElement } | undefined;
  let locked = false;
  let visibleLibrary = '';
  const reviewLists = [test, rhythm, library, validation];
  const models = [...Object.values(modelOptions), ...Object.values(starterModelOptions)];

  function update(): void {
    status.textContent = dataset.status;
    const entries = dataset.entries;
    showLibrary();
    const labels = new Map(entries.map(({ metadata }) => [metadata.id, metadata.label?.laneId ?? '']));
    for (const list of reviewLists) {
      for (const select of list.querySelectorAll<HTMLSelectElement>('select[data-entry]')) {
        const label = labels.get(select.dataset.entry!);
        if (label !== undefined && label !== select.value) select.value = label;
      }
    }
  }

  function stop(): void {
    if (!playing) return;
    playing.audio.pause();
    playing.button.textContent = 'Play clip';
    URL.revokeObjectURL(playing.url);
    playing = undefined;
  }

  function setLocked(value: boolean): void {
    locked = value;
    if (locked) stop();
    for (const list of reviewLists) {
      for (const button of list.querySelectorAll('button')) button.disabled = locked;
    }
  }

  function playClip(entry: { wav: Blob }, button: HTMLButtonElement): void {
    if (locked) return;
    if (playing?.button === button) {
      stop();
      return;
    }
    stop();
    beforePlayback();
    const url = URL.createObjectURL(entry.wav);
    const audio = new Audio(url);
    playing = { audio, url, button };
    button.textContent = 'Stop clip';
    const done = () => { if (playing?.audio === audio) stop(); };
    audio.addEventListener('ended', done, { once: true });
    void audio.play().catch(done);
  }

  function clipButton(entry: { wav: Blob }): HTMLButtonElement {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Play clip';
    button.disabled = locked;
    button.addEventListener('click', () => playClip(entry, button));
    return button;
  }

  // Archived clips from the sixteenth-note grid have no stored resolution.
  function clipPosition({ step, stepsPerBeat: recordedSteps = 4 }: RhythmClip['metadata']): string {
    if (step === undefined) return '';
    const gridStep = Math.round(step * stepsPerBeat / recordedSteps);
    return ` · Bar ${Math.floor(gridStep / stepsPerBar) + 1}, step ${gridStep % stepsPerBar + 1}`;
  }

  function makeRow(
    entry: RhythmClip, index: number, tag: string,
    result: Pick<DatasetEntry['metadata'], 'model' | 'prediction'> = entry.metadata,
  ): HTMLLIElement {
    const { metadata } = entry;
    const row = document.createElement('li');
    row.className = 'clip-review-row';
    const headline = document.createElement('span');
    const lane = drumLanes.find(({ id }) => id === result.prediction?.laneId);
    const predicted = lane && result.prediction?.word === lane.word
      ? `Predicted ${lane.word} · ${lane.name}`
      : 'Prediction unavailable';
    const model = models.find(({ id }) => id === result.model);
    const position = document.createElement('span');
    position.className = 'clip-position';
    position.textContent = clipPosition(metadata);
    headline.append(`${tag} ${index + 1}`, position, ` · ${predicted}${model ? ` · ${model.name}` : ''}`);
    const modelScore = describeModelScore(result.prediction);
    if (modelScore) {
      const scoreLabel = document.createElement('span');
      scoreLabel.className = 'clip-model-score';
      scoreLabel.title = modelScore.detail;
      scoreLabel.textContent = modelScore.text;
      headline.append(' · ', scoreLabel);
    }
    row.append(headline, clipButton(entry));

    const archived = entry.archived;
    if (!archived) return row;
    const label = document.createElement('label');
    label.textContent = 'Actual word';
    const choices = [...drumLanes.map(({ id, word }) => ({ laneId: id, word })), otherSound];
    const select = document.createElement('select');
    select.dataset.entry = archived.metadata.id;
    select.add(new Option('Unconfirmed', ''));
    for (const choice of choices) select.add(new Option(choice.word, choice.laneId));
    select.value = archived.metadata.label?.laneId ?? '';
    select.addEventListener('change', () => dataset.update(archived, { label: choices.find(({ laneId }) => laneId === select.value) }));
    label.append(select);
    row.append(label);
    return row;
  }

  function accuracy(correct: number, total: number): string {
    return total ? `${(100 * correct / total).toFixed(1)}% (${correct}/${total})` : '—';
  }

  function showValidation(state: ValidationState): void {
    const open = new Set([...validation.querySelectorAll<HTMLDetailsElement>('details[open]')].map(({ id }) => id));
    if (playing && validation.contains(playing.button)) stop();
    validation.replaceChildren();
    switch (state.kind) {
      case 'waiting':
        validationStatus.textContent = 'Results appear when the models are ready.';
        return;
      case 'empty':
        validationStatus.textContent = 'Confirm Boom or Pap on more saved clips to add labeled examples from held-out takes.';
        return;
      case 'checking':
        validationStatus.textContent = `Scoring ${state.count} held-out clips with all models…`;
        return;
      case 'error': {
        validationStatus.textContent = 'Could not score the held-out clips.';
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'record-button';
        retry.textContent = 'Retry validation';
        retry.disabled = locked;
        retry.addEventListener('click', state.retry);
        validation.append(retry);
        return;
      }
    }

    const { boom, pap, groups, reports, skipped, threshold } = state;
    const total = boom + pap;
    if (!total) {
      validationStatus.textContent = `No usable held-out audio · ${skipped} skipped.`;
      return;
    }
    validationStatus.textContent = `${total} labeled clips from ${groups} held-out ${groups === 1 ? 'take' : 'takes'} · ${boom} Boom, ${pap} Pap${skipped ? ` · ${skipped} unreadable or unusable` : ''}.`;
    const wrapper = document.createElement('div');
    wrapper.className = 'validation-table-scroll';
    wrapper.setAttribute('role', 'region');
    wrapper.setAttribute('aria-label', 'Held-out accuracy and confusion counts');
    wrapper.tabIndex = 0;
    const table = document.createElement('table');
    table.className = 'validation-table';
    table.setAttribute('aria-labelledby', 'validation-title');
    const header = table.createTHead().insertRow();
    for (const text of ['Model', 'Overall', 'Boom accuracy', 'Pap accuracy', 'Boom → Pap', 'Pap → Boom']) {
      const cell = document.createElement('th');
      cell.scope = 'col';
      cell.textContent = text;
      header.append(cell);
    }
    const body = table.createTBody();
    wrapper.append(table);
    validation.append(wrapper);

    for (const { architecture, mistakes, boomAsPap, papAsBoom } of reports) {
      const { name } = modelOptions[architecture];
      const row = body.insertRow();
      const model = document.createElement('th');
      model.scope = 'row';
      model.textContent = name;
      if (architecture === 'rf') {
        const setting = document.createElement('small');
        setting.textContent = `${Math.round(threshold * 100)}% Pap threshold`;
        model.append(setting);
      }
      row.append(model);
      for (const text of [
        accuracy(total - mistakes.length, total), accuracy(boom - boomAsPap, boom), accuracy(pap - papAsBoom, pap),
        String(boomAsPap), String(papAsBoom),
      ]) row.insertCell().textContent = text;
      if (!mistakes.length) continue;

      const detail = document.createElement('details');
      detail.id = `validation-mistakes-${architecture}`;
      detail.className = 'clip-review';
      detail.open = open.has(detail.id);
      const summary = document.createElement('summary');
      summary.textContent = `${name} · ${mistakes.length} ${mistakes.length === 1 ? 'mistake' : 'mistakes'}`;
      const list = document.createElement('ol');
      mistakes.forEach(({ entry, actual, prediction }) => {
        const item = document.createElement('li');
        item.className = 'clip-review-row';
        const title = document.createElement('span');
        const score = describeModelScore(prediction);
        title.textContent = `Actual ${actual.word} · Predicted ${prediction.word}${clipPosition(entry.metadata)}${score ? ` · ${score.text}` : ''}`;
        const play = clipButton(entry);
        item.append(title, play);
        list.append(item);
      });
      detail.append(summary, list);
      validation.append(detail);
    }
  }

  function showTest(entry: DatasetEntry, prediction = entry.metadata.prediction): void {
    if (playing && test.contains(playing.button)) stop();
    const list = document.createElement('ol');
    list.className = 'test-clip-list';
    list.append(makeRow({ ...entry, archived: entry }, 0, 'Test clip', { prediction, model: entry.metadata.model }));
    test.replaceChildren(list);
    test.hidden = false;
  }

  function showRhythm(entries: RhythmClip[], classification?: RhythmClassification): void {
    if (playing && rhythm.contains(playing.button)) stop();
    rhythm.hidden = entries.length === 0;
    const list = rhythm.querySelector('ol')!;
    list.replaceChildren(...entries.map((entry, index) => makeRow(entry, index, 'Clip', classification && {
      model: classification.model, prediction: classification.predictions[index],
    })));
    if (entries.length) rhythm.open = true;
  }

  function updateRhythmPositions(entries: RhythmClip[]): void {
    rhythm.querySelectorAll('.clip-position').forEach((position, index) => {
      position.textContent = clipPosition(entries[index].metadata);
    });
  }

  function showLibrary(): void {
    if (!library.open) return;
    const entries = dataset.entries.filter(({ metadata }) => isReviewClip(metadata));
    entries.sort((a, b) => b.metadata.capturedAt.localeCompare(a.metadata.capturedAt));
    const signature = JSON.stringify(entries.map(({ metadata }) => [metadata.id, metadata.prediction, metadata.model]));
    if (signature === visibleLibrary) return;
    visibleLibrary = signature;
    const list = library.querySelector('ol')!;
    list.replaceChildren(...entries.map((entry, index) => makeRow(
      { ...entry, archived: entry }, index, entry.metadata.source === 'test' ? 'Test clip' : 'Rhythm clip',
    )));
    if (!entries.length) {
      const empty = document.createElement('li');
      empty.textContent = 'Record a test or rhythm to add clips for review.';
      list.append(empty);
    }
  }

  library.addEventListener('toggle', showLibrary);
  dataset.subscribe(update);
  update();
  return { setLocked, showTest, showRhythm, showValidation, stop, updateRhythmPositions };
}
