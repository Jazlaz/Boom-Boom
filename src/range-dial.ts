const pixelsPerStep = 4;

export function setupRangeDial(
  id: string, storageKey: string, format: (value: number) => string, onChange: () => void,
  { horizontalDrag = false } = {},
) {
  const input = document.querySelector<HTMLInputElement>(`#${id}`)!;
  const output = document.querySelector<HTMLOutputElement>(`#${id}-value`)!;
  const dial = input.nextElementSibling as HTMLElement;
  let drag: { pointerId: number; x: number; y: number; value: number } | undefined;

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved !== null && Number.isFinite(Number(saved))) input.valueAsNumber = Number(saved);
  } catch {
    // Keep the default when browser storage is unavailable.
  }

  function render(): void {
    const value = input.valueAsNumber;
    const formatted = format(value);
    const progress = (value - Number(input.min)) / (Number(input.max) - Number(input.min));
    output.value = formatted;
    input.setAttribute('aria-valuetext', formatted);
    dial.style.setProperty('--angle', `${progress * 270 - 135}deg`);
  }

  function save(): void {
    try {
      localStorage.setItem(storageKey, input.value);
    } catch {
      // The control still works for the current page.
    }
  }

  input.addEventListener('input', () => {
    render();
    onChange();
  });
  input.addEventListener('change', save);
  input.addEventListener('pointerdown', (event) => {
    if (input.disabled || drag || event.button !== 0) return;
    event.preventDefault();
    input.focus();
    input.setPointerCapture(event.pointerId);
    drag = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, value: input.valueAsNumber };
  });
  input.addEventListener('pointermove', (event) => {
    if (input.disabled || drag?.pointerId !== event.pointerId) return;
    const previous = input.value;
    const horizontal = horizontalDrag ? event.clientX - drag.x : 0;
    const steps = Math.round((drag.y - event.clientY + horizontal) / pixelsPerStep);
    input.valueAsNumber = drag.value + steps * Number(input.step);
    if (input.value !== previous) input.dispatchEvent(new Event('input'));
  });
  input.addEventListener('lostpointercapture', (event) => {
    if (drag?.pointerId !== event.pointerId) return;
    drag = undefined;
    save();
  });
  render();

  return {
    value: () => input.valueAsNumber,
    setLocked: (locked: boolean) => { input.disabled = locked; },
  };
}
