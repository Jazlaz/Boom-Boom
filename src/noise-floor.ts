import { setupRangeDial } from './range-dial';

export function setupNoiseFloor(onChange: () => void) {
  const dial = setupRangeDial('noise-floor', 'boom-boom-noise-floor-db', (db) => `${db > 0 ? '+' : ''}${db} dB`, onChange);
  return {
    scale: () => 10 ** (dial.value() / 20),
    setLocked: dial.setLocked,
  };
}
