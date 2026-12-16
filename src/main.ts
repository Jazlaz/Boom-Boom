import './style.css';
import { Dataset } from './dataset';
import { setupDatasetReview } from './dataset-review';
import { drumLanes, type DrumLane, type DrumSound } from './drums';
import { encodeDrumMidi } from './midi-export';
import { setupNoiseFloor } from './noise-floor';
import { Playback } from './playback';
import { setupRangeDial } from './range-dial';
import { setupRhythm, type RhythmHit, type RhythmUpdate } from './rhythm';
import type { RhythmAudio } from './rhythm-audio';
import { beatsPerBar, isPreferredStep, snapWindow, stepsPerBar, stepsPerBeat } from './rhythm-timing';
import { setupTeach } from './teach';
import { VoiceReplay } from './voice-replay';

const startingHits = [[0, 12, 16, 20], [8, 24]];
const tapTimeout = 2_000;
const minimumTapInterval = 180;
const tapWindow = 5;

interface Track {
  lane: DrumLane;
  sound: DrumSound;
  hits: boolean[];
  buttons: HTMLButtonElement[];
}

const tracks: Track[] = drumLanes.map((lane, index) => ({
  lane,
  sound: lane.sounds[0],
  hits: Array.from({ length: 2 * stepsPerBar }, (_, step) => startingHits[index].includes(step)),
  buttons: [],
}));

const pattern = document.querySelector<HTMLDivElement>('#pattern')!;
pattern.style.setProperty('--steps-per-beat', String(stepsPerBeat));
const tempoInput = document.querySelector<HTMLInputElement>('#tempo')!;
const tapButton = document.querySelector<HTMLButtonElement>('#tap-tempo')!;
const tapStatus = document.querySelector<HTMLOutputElement>('#tap-tempo-status')!;
const swingInput = document.querySelector<HTMLInputElement>('#swing')!;
const swingValue = document.querySelector<HTMLOutputElement>('#swing-value')!;
const midiButton = document.querySelector<HTMLButtonElement>('#export-midi')!;
const transportToggle = document.querySelector<HTMLButtonElement>('#transport-toggle')!;
const transportLabel = document.querySelector<HTMLSpanElement>('#transport-label')!;
const clearButton = document.querySelector<HTMLButtonElement>('#clear-pattern')!;
const playbackError = document.querySelector<HTMLParagraphElement>('#playback-error')!;
const lengthButtons = document.querySelectorAll<HTMLButtonElement>('#bar-options button');

let bars = 1;
let tempo = tempoInput.valueAsNumber;
let lastTap: number | undefined;
const tapIntervals: number[] = [];
let isPlaying = false;
let transportRevision = 0;
let playhead = -1;
let animationFrame = 0;
let isRecording = false;
let isRhythmBusy = false;
let voiceTake: RhythmAudio | undefined;
let beforeRhythm: { hits: boolean[][]; previousVoice?: RhythmAudio; appliedVoice: RhythmAudio } | undefined;
const rhythmEdits = new WeakMap<RhythmAudio, Map<string, boolean>>();
const playbackSettings = () => ({ tempo, steps: bars * stepsPerBar, swing: swingInput.valueAsNumber });

const playback = new Playback(
  playbackSettings,
  (step) => tracks.filter((track) => track.hits[step]).map((track) => track.sound),
);

let notifyRhythm: (() => void) | undefined;
let reclassifyTake: (() => Promise<void>) | undefined;
let previewNoiseFloor: (() => void) | undefined;
let previewSnapStrength: (() => void) | undefined;
let previewPapThreshold: ((threshold: number) => void) | undefined;
const enableAudio = () => playback.enableAudio();
const voice = new VoiceReplay(pattern, enableAudio, () => {
  stopDrums();
  teach.stopPreview();
  review.stop();
  playbackError.hidden = true;
}, drawPlayhead, showAudioError);
const dataset = new Dataset();
const noiseFloor = setupNoiseFloor(() => previewNoiseFloor?.());
const snapStrength = setupRangeDial(
  'snap-strength', 'boom-boom-snap-strength', (value) => `${value}%`, updateSnapStrength, { horizontalDrag: true },
);
const review = setupDatasetReview(dataset, () => {
  stopDrums();
  voice.stop();
  teach.stopPreview();
});
const teach = setupTeach(enableAudio, setAudioLock, () => notifyRhythm?.(), () => {
  voice.stop();
  review.stop();
}, dataset, review, () => reclassifyTake?.(), (threshold) => previewPapThreshold?.(threshold), noiseFloor.scale);
const rhythm = setupRhythm({
  enableAudio,
  settings: () => ({ tempo, bars }),
  noiseFloorScale: noiseFloor.scale,
  snapStrength: () => snapStrength.value() / 100,
  canRecord: teach.canCaptureRhythm,
  classify: teach.matchRhythm,
  currentAudio: () => voiceTake,
  onBusyChange: (busy, keepNoiseFloor) => {
    isRhythmBusy = busy;
    setAudioLock(busy, keepNoiseFloor);
    teach.setRhythmBusy(busy);
    tempoInput.disabled = busy;
    tapButton.disabled = busy;
    if (busy) resetTapTempo();
    swingInput.disabled = busy;
    midiButton.disabled = busy;
    clearButton.disabled = busy;
    for (const button of lengthButtons) button.disabled = busy;
    for (const { buttons } of tracks) for (const button of buttons) button.disabled = busy;
  },
  apply: applyRhythm,
  keepAudio: setVoiceTake,
  undo: undoRhythm,
  dataset,
  labels: teach.configuredLabels,
});
notifyRhythm = rhythm.refresh;
reclassifyTake = rhythm.reclassify;
previewNoiseFloor = rhythm.previewNoiseFloor;
previewSnapStrength = rhythm.previewSnapStrength;
previewPapThreshold = rhythm.previewPapThreshold;
updateSnapStrength();

function updateSnapStrength(): void {
  paintSnapWindow();
  previewSnapStrength?.();
}

function paintSnapWindow(): void {
  const strength = snapStrength.value() / 100;
  const stepDuration = voiceTake
    ? (voiceTake.samples.length - voiceTake.leadSamples - voiceTake.tailSamples) /
      (voiceTake.sampleRate * voiceTake.bars * stepsPerBar)
    : 60 / tempo / stepsPerBeat;
  pattern.style.setProperty('--snap-highlight', String(strength / 2));
  pattern.style.setProperty('--snap-window', `${100 * snapWindow(stepDuration, strength) / stepDuration}%`);
}

function setAudioLock(recording: boolean, keepNoiseFloor = false): void {
  isRecording = recording;
  noiseFloor.setLocked(recording && !keepNoiseFloor);
  snapStrength.setLocked(recording);
  voice.setLocked(recording);
  review.setLocked(recording);
  transportToggle.disabled = recording;
  for (const button of pattern.querySelectorAll<HTMLButtonElement>('.preview-button')) button.disabled = recording;
  if (recording) stopDrums();
}

function stopDrums(): void {
  transportRevision += 1;
  playback.stop();
  setTransport(false);
}

function setVoiceTake(audio: RhythmAudio | undefined): void {
  voiceTake = audio;
  paintSnapWindow();
  voice.show(audio, bars);
  review.showRhythm(audio?.clips ?? [], audio?.classification);
}

function applyRhythm(hits: RhythmHit[], steps: number, audio: RhythmAudio, update: RhythmUpdate): number {
  if (update === 'new-take') {
    beforeRhythm = { hits: tracks.map(({ hits }) => hits.slice(0, steps)), previousVoice: voiceTake, appliedVoice: audio };
    rhythmEdits.set(audio, new Map());
  }
  const edits = rhythmEdits.get(audio);
  const taken = new Set(hits.map(({ laneId, step }) => `${laneId}/${step}`));
  for (const track of tracks) {
    for (let step = 0; step < steps; step += 1) {
      const cell = `${track.lane.id}/${step}`;
      track.hits[step] = edits?.get(cell) ?? taken.has(cell);
    }
  }
  paintHits();
  if (update === 'snap') review.updateRhythmPositions(audio.clips ?? []);
  else setVoiceTake(audio);
  return taken.size;
}

function undoRhythm(): void {
  if (!beforeRhythm) return;
  const { hits, previousVoice, appliedVoice } = beforeRhythm;
  hits.forEach((previous, track) => tracks[track].hits.splice(0, previous.length, ...previous));
  beforeRhythm = undefined;
  if (voiceTake === appliedVoice) setVoiceTake(previousVoice);
  paintHits();
}

function forgetRhythmUndo(): void {
  beforeRhythm = undefined;
  rhythm.clearUndo();
}

function paintHits(): void {
  for (const track of tracks) {
    track.buttons.forEach((button, step) => button.setAttribute('aria-pressed', String(track.hits[step])));
  }
}

function renderGrid(): void {
  pattern.dataset.bars = String(bars);

  const header = document.createElement('div');
  header.className = 'pattern-row pattern-header';
  const laneHeading = document.createElement('p');
  laneHeading.className = 'lane-heading';
  laneHeading.textContent = 'Sound';
  const barLabels = document.createElement('div');
  barLabels.className = 'bars';

  for (let bar = 1; bar <= bars; bar += 1) {
    const label = document.createElement('div');
    label.className = 'bar-label';
    const title = document.createElement('p');
    title.textContent = `Bar ${bar}`;
    const beats = document.createElement('div');
    beats.className = 'beat-labels';
    for (let beat = 1; beat <= beatsPerBar; beat += 1) {
      const number = document.createElement('span');
      number.textContent = String(beat);
      beats.append(number);
    }
    label.append(title, beats);
    barLabels.append(label);
  }
  header.append(laneHeading, barLabels);
  pattern.replaceChildren(header, ...tracks.map(renderTrack));
  playhead = -1;
  voice.show(voiceTake, bars);
}

function renderTrack(track: Track): HTMLDivElement {
  const { lane } = track;
  const row = document.createElement('div');
  row.className = `pattern-row track track-${lane.id}`;

  const controls = document.createElement('div');
  controls.className = 'lane-controls';
  const label = document.createElement('div');
  label.className = 'lane-label';
  const name = document.createElement('span');
  name.className = 'lane-name';
  name.textContent = lane.name;

  const preview = document.createElement('button');
  preview.type = 'button';
  preview.className = 'preview-button';
  preview.disabled = isRecording;
  preview.title = `Preview ${lane.name.toLowerCase()}`;
  preview.setAttribute('aria-label', preview.title);
  preview.addEventListener('click', async () => {
    playbackError.hidden = true;
    voice.stop();
    review.stop();
    try {
      await playback.preview(track.sound);
    } catch {
      showAudioError();
    }
  });
  label.append(name, preview);

  const select = document.createElement('select');
  select.className = 'sound-select';
  select.setAttribute('aria-label', `${lane.name} sound`);
  for (const sound of lane.sounds) select.add(new Option(sound.name, sound.id));
  select.value = track.sound.id;
  select.addEventListener('change', () => {
    const sound = lane.sounds.find(({ id }) => id === select.value);
    if (sound) track.sound = sound;
  });
  controls.append(label, select);

  const trackBars = document.createElement('div');
  trackBars.className = 'bars';
  track.buttons = [];

  for (let bar = 0; bar < bars; bar += 1) {
    const barSteps = document.createElement('div');
    barSteps.className = 'bar-steps';
    for (let beatStart = 0; beatStart < stepsPerBar; beatStart += stepsPerBeat) {
      const beat = document.createElement('div');
      beat.className = 'beat-steps';
      for (let offset = 0; offset < stepsPerBeat; offset += 1) {
        const stepInBar = beatStart + offset;
        const step = bar * stepsPerBar + stepInBar;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'step';
        button.disabled = isRhythmBusy;
        button.setAttribute('aria-label', `${lane.name}, bar ${bar + 1}, step ${stepInBar + 1}`);
        button.setAttribute('aria-pressed', String(track.hits[step]));
        if (isPreferredStep(step)) {
          button.classList.add('snap-target');
          button.title = 'Preferred snap step';
          button.setAttribute('aria-description', button.title);
        } else if (isPreferredStep(step - 1)) {
          button.classList.add('snap-window-start');
        } else if (step + 1 < bars * stepsPerBar && isPreferredStep(step + 1)) {
          button.classList.add('snap-window-end');
        }
        button.addEventListener('click', () => {
          track.hits[step] = !track.hits[step];
          if (voiceTake) rhythmEdits.get(voiceTake)?.set(`${lane.id}/${step}`, track.hits[step]);
          button.setAttribute('aria-pressed', String(track.hits[step]));
          forgetRhythmUndo();
        });
        beat.append(button);
        track.buttons.push(button);
      }
      barSteps.append(beat);
    }
    trackBars.append(barSteps);
  }

  row.append(controls, trackBars);
  return row;
}

function drawPlayhead(step: number): void {
  if (step === playhead) return;
  for (const track of tracks) {
    track.buttons[playhead]?.classList.remove('playhead');
    track.buttons[step]?.classList.add('playhead');
  }
  playhead = step;
}

function animatePlayhead(): void {
  drawPlayhead(playback.currentStep());
  animationFrame = requestAnimationFrame(animatePlayhead);
}

function setTransport(playing: boolean): void {
  isPlaying = playing;
  transportToggle.classList.toggle('is-playing', playing);
  transportLabel.textContent = playing ? 'Stop' : 'Play';
  if (!playing) {
    cancelAnimationFrame(animationFrame);
    drawPlayhead(-1);
  }
}

function showAudioError(): void {
  playbackError.textContent = 'Audio could not start. Check your sound output and try again.';
  playbackError.hidden = false;
}

async function togglePlayback(): Promise<void> {
  if (isRecording) return;
  const revision = ++transportRevision;
  if (isPlaying) {
    playback.stop();
    setTransport(false);
    return;
  }

  playbackError.hidden = true;
  voice.stop();
  review.stop();
  teach.stopPreview();
  setTransport(true);
  try {
    await playback.start();
    if (revision === transportRevision) animatePlayhead();
  } catch {
    if (revision !== transportRevision) return;
    playback.stop();
    setTransport(false);
    showAudioError();
  }
}

transportToggle.addEventListener('click', togglePlayback);

function updateSwingValue(): void {
  swingValue.value = `${swingInput.value}%`;
  swingInput.setAttribute('aria-valuetext', swingInput.valueAsNumber === 50 ? '50%, straight' : swingValue.value);
}

swingInput.addEventListener('input', updateSwingValue);
updateSwingValue();

midiButton.addEventListener('click', () => {
  const bytes = encodeDrumMidi({
    ...playbackSettings(),
    tracks: tracks.map(({ lane, hits }) => ({ midiNote: lane.midiNote, hits })),
  });
  const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/midi' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `boom-boom-${tempo}bpm-${bars}bar.mid`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function setTempo(bpm: number): void {
  tempo = Math.min(Number(tempoInput.max), Math.max(Number(tempoInput.min), Math.round(bpm)));
  tempoInput.value = String(tempo);
  if (!voiceTake) paintSnapWindow();
}

function resetTapTempo(): void {
  lastTap = undefined;
  tapIntervals.length = 0;
  tapStatus.value = '';
}

tapButton.addEventListener('click', (event) => {
  if (tapButton.disabled) return;
  const interval = lastTap === undefined ? Infinity : event.timeStamp - lastTap;
  if (interval < minimumTapInterval) return;
  lastTap = event.timeStamp;
  if (interval > tapTimeout) {
    tapIntervals.length = 0;
    tapStatus.value = 'Tap again to set the tempo.';
    return;
  }

  tapIntervals.push(interval);
  if (tapIntervals.length > tapWindow) tapIntervals.shift();
  // Use the median so one uneven interval has less effect on the estimate.
  const sorted = [...tapIntervals].sort((a, b) => a - b);
  const median = (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
  setTempo(60_000 / median);
  tapStatus.value = `Tempo ${tempo} BPM`;
});

tapButton.addEventListener('keydown', (event) => {
  if (event.repeat && (event.key === 'Enter' || event.key === ' ')) event.preventDefault();
});

tempoInput.addEventListener('input', () => {
  resetTapTempo();
  if (tempoInput.validity.valid && Number.isFinite(tempoInput.valueAsNumber)) {
    tempo = tempoInput.valueAsNumber;
    if (!voiceTake) paintSnapWindow();
  }
});

tempoInput.addEventListener('change', () => {
  resetTapTempo();
  setTempo(Number.isFinite(tempoInput.valueAsNumber) ? tempoInput.valueAsNumber : tempo);
});

for (const button of lengthButtons) {
  button.addEventListener('click', () => {
    const selected = Number(button.dataset.bars);
    if (selected === bars) return;
    bars = selected;
    for (const option of lengthButtons) option.setAttribute('aria-pressed', String(option === button));
    renderGrid();
  });
}

clearButton.addEventListener('click', () => {
  const edits = voiceTake && rhythmEdits.get(voiceTake);
  for (const { hits, lane } of tracks) {
    hits.fill(false);
    if (edits) hits.forEach((_, step) => edits.set(`${lane.id}/${step}`, false));
  }
  paintHits();
  forgetRhythmUndo();
});

window.addEventListener('keydown', (event) => {
  if (isRecording || event.code !== 'Space' || event.repeat || event.defaultPrevented) return;
  if (event.target instanceof Element && event.target.closest('button, input, select, summary, textarea, [contenteditable]')) return;
  event.preventDefault();
  void togglePlayback();
});
window.addEventListener('pagehide', () => {
  voice.stop();
  review.stop();
});

renderGrid();
