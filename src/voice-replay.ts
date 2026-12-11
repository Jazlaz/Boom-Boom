import type { RhythmAudio } from './rhythm-audio';
import { audibleTime, beatsPerBar, stepsPerBar, stepsPerBeat } from './rhythm-timing';
import { describeModelScore } from './word-prediction';

function renderWaveStep(samples: Float32Array, first: number, last: number, scale: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 72;
  const drawing = canvas.getContext('2d');
  if (!drawing) return canvas;

  const center = canvas.height / 2;
  drawing.fillStyle = '#9bdbc3';
  for (let x = 0; x < canvas.width; x += 1) {
    const from = first + Math.floor(x * (last - first) / canvas.width);
    const to = first + Math.floor((x + 1) * (last - first) / canvas.width);
    let low = 0;
    let high = 0;
    for (let index = from; index < to; index += 1) {
      low = Math.min(low, samples[index]);
      high = Math.max(high, samples[index]);
    }
    drawing.fillRect(x, center - high * scale, 1, (high - low) * scale);
  }
  return canvas;
}

export class VoiceReplay {
  private row?: HTMLDivElement;
  private button?: HTMLButtonElement;
  private take?: RhythmAudio;
  private visibleSteps = 0;
  private readonly cells: HTMLDivElement[] = [];
  private readonly cursor = document.createElement('span');
  private source?: AudioBufferSourceNode;
  private playing = false;
  private locked = false;
  private revision = 0;
  private frame = 0;

  constructor(
    private readonly grid: HTMLDivElement,
    private readonly enableAudio: () => Promise<AudioContext>,
    private readonly onStart: () => void,
    private readonly onStep: (step: number) => void,
    private readonly onError: () => void,
  ) {
    this.cursor.className = 'voice-cursor';
  }

  show(take: RhythmAudio | undefined, bars: number): void {
    this.stop();
    this.row?.remove();
    this.row = undefined;
    this.button = undefined;
    this.cells.length = 0;
    this.take = take;
    if (!take) return;

    this.visibleSteps = Math.min(bars, take.bars) * stepsPerBar;
    const recordedSteps = take.bars * stepsPerBar;
    const rhythmSamples = take.samples.length - take.leadSamples - take.tailSamples;
    let peak = 0.035;
    for (const sample of take.samples) peak = Math.max(peak, Math.abs(sample));

    const row = document.createElement('div');
    row.className = 'pattern-row voice-row';
    const controls = document.createElement('div');
    controls.className = 'lane-controls voice-controls';
    const name = document.createElement('span');
    name.textContent = 'Voice take';
    const button = document.createElement('button');
    button.className = 'voice-play-button';
    button.type = 'button';
    button.addEventListener('click', () => void this.toggle());
    controls.append(name, button);

    const waveform = document.createElement('div');
    waveform.className = 'bars';
    waveform.setAttribute('role', 'img');
    waveform.setAttribute('aria-label', 'Recorded voice waveform aligned with the beat grid');
    for (let bar = 0; bar < bars; bar += 1) {
      const barWave = document.createElement('div');
      barWave.className = 'bar-steps';
      for (let beat = 0; beat < beatsPerBar; beat += 1) {
        const beatWave = document.createElement('div');
        beatWave.className = 'beat-steps voice-beat';
        for (let subdivision = 0; subdivision < stepsPerBeat; subdivision += 1) {
          const step = bar * stepsPerBar + beat * stepsPerBeat + subdivision;
          const cell = document.createElement('div');
          cell.className = 'voice-step';
          if (step < recordedSteps) {
            const first = take.leadSamples + Math.floor(step * rhythmSamples / recordedSteps);
            const last = take.leadSamples + Math.floor((step + 1) * rhythmSamples / recordedSteps);
            cell.append(renderWaveStep(take.samples, first, last, 32 / peak));
            if (step === 0 && take.leadSamples > 0) {
              const lead = renderWaveStep(take.samples, 0, take.leadSamples, 32 / peak);
              lead.className = 'voice-lead';
              cell.prepend(lead);
            }
          }
          this.cells.push(cell);
          beatWave.append(cell);
        }
        barWave.append(beatWave);
      }
      waveform.append(barWave);
    }
    this.showClips(take, rhythmSamples / take.sampleRate / recordedSteps);
    row.append(controls, waveform);
    this.row = row;
    this.button = button;
    this.updateButton();
    this.grid.prepend(row);
  }

  private showClips(take: RhythmAudio, stepSeconds: number): void {
    for (const [index, { metadata }] of (take.clips ?? []).entries()) {
      const { startSeconds, endSeconds, onsetSeconds, timingSeconds } = metadata;
      const prediction = take.classification?.predictions[index] ?? metadata.prediction;
      const hitSeconds = timingSeconds ?? onsetSeconds;
      if (startSeconds === undefined || endSeconds === undefined || hitSeconds === undefined) continue;
      const start = startSeconds / stepSeconds;
      const end = endSeconds / stepSeconds;
      const lane = prediction?.laneId ?? 'unmatched';
      for (let step = Math.max(0, Math.floor(start)); step < Math.min(this.visibleSteps, Math.ceil(end)); step += 1) {
        const from = Math.max(0, start - step);
        const to = Math.min(1, end - step);
        const region = document.createElement('span');
        region.className = 'voice-clip-region';
        region.dataset.lane = lane;
        region.style.left = `${from * 100}%`;
        region.style.width = `${(to - from) * 100}%`;
        region.classList.toggle('clip-start', step === Math.max(0, Math.floor(start)));
        region.classList.toggle('clip-end', step === Math.ceil(end) - 1);
        this.cells[step].append(region);
      }

      const hitPosition = Math.max(0, hitSeconds / stepSeconds);
      const cell = this.cells[Math.floor(hitPosition)];
      if (!cell || hitPosition >= this.visibleSteps) continue;
      const tag = document.createElement('span');
      tag.className = 'voice-clip-tag';
      tag.dataset.lane = lane;
      tag.style.left = `${(hitPosition % 1) * 100}%`;
      tag.textContent = `${index + 1} ${prediction?.word ?? 'Unmatched'}`;
      tag.title = `Clip ${tag.textContent} · ${startSeconds.toFixed(2)}–${endSeconds.toFixed(2)} s · hit at ${Math.max(0, hitSeconds).toFixed(2)} s`;
      const score = describeModelScore(prediction);
      if (score) tag.title += ` · ${score.text}`;
      cell.append(tag);
    }
  }

  setLocked(locked: boolean): void {
    this.locked = locked;
    if (locked) this.stop();
    this.updateButton();
  }

  stop(): void {
    this.revision += 1;
    if (!this.playing) return;
    this.playing = false;
    const source = this.source;
    this.source = undefined;
    source?.stop();
    cancelAnimationFrame(this.frame);
    this.cursor.remove();
    this.onStep(-1);
    this.updateButton();
  }

  private updateButton(): void {
    if (!this.button) return;
    this.button.disabled = this.locked;
    this.button.textContent = this.playing ? 'Stop voice' : 'Play voice';
  }

  private async toggle(): Promise<void> {
    if (this.playing) {
      this.stop();
      return;
    }
    const take = this.take;
    if (!take || this.locked) return;

    this.onStart();
    const revision = ++this.revision;
    this.playing = true;
    this.updateButton();

    try {
      const context = await this.enableAudio();
      if (revision !== this.revision) return;
      const recordedSteps = take.bars * stepsPerBar;
      const rhythmSamples = take.samples.length - take.leadSamples - take.tailSamples;
      const visibleRhythmSamples = Math.round(rhythmSamples * this.visibleSteps / recordedSteps);
      const tailSamples = this.visibleSteps === recordedSteps ? take.tailSamples : 0;
      const visibleSamples = take.leadSamples + visibleRhythmSamples + tailSamples;
      const buffer = context.createBuffer(1, visibleSamples, take.sampleRate);
      buffer.copyToChannel(take.samples.subarray(0, visibleSamples), 0);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.addEventListener('ended', () => {
        source.disconnect();
        if (this.source !== source) return;
        this.source = undefined;
        this.stop();
      }, { once: true });
      const start = context.currentTime + 0.025;
      source.start(start);
      this.source = source;
      const animate = () => {
        const time = audibleTime(context, performance.now());
        const playedRhythmSamples = (time - start) * take.sampleRate - take.leadSamples;
        const stepPosition = playedRhythmSamples / visibleRhythmSamples * this.visibleSteps;
        const position = Math.min(this.visibleSteps - 0.001, Math.max(0, stepPosition));
        const step = Math.floor(position);
        const cell = this.cells[step];
        if (this.cursor.parentElement !== cell) cell.append(this.cursor);
        this.cursor.style.left = `${(position - step) * 100}%`;
        this.onStep(step);
        this.frame = requestAnimationFrame(animate);
      };
      this.frame = requestAnimationFrame(animate);
    } catch {
      if (revision !== this.revision) return;
      this.stop();
      this.onError();
    }
  }
}
