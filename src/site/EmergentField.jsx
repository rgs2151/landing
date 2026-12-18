import { useLayoutEffect, useRef } from 'react';
import { contours } from 'd3-contour';

const width = 100, height = 76;
const levels = Array.from({ length: 18 }, (_, i) => .12 + i * .039);
const trace = contours().size([width, height]).thresholds(levels);

function createField() {
  const layer = () => new Float32Array(width * height);
  const activity = layer(), fatigue = layer(), gain = layer();
  const near = layer(), far = layer(), scratch = layer(), ink = layer();
  let seed = 23;
  for (let i = 0; i < activity.length; i++) {
    const x = 2 * (i % width) / width - 1;
    const y = 2 * Math.floor(i / width) / height - 1;
    // Taper the edge of the field, and seed it with repeatable noise for replay.
    gain[i] = Math.min(1, Math.max(0, (.9 - x*x - y*y - .74*x*y) * 2.65));
    seed = (1664525 * seed + 1013904223) >>> 0;
    activity[i] = gain[i] * (seed / 2**32) * .6;
  }

  // Sliding sums keep the wider inhibitory neighborhood as cheap as the local one.
  function average(source, target, radius) {
    const scale = 1 / (2 * radius + 1);
    for (let row = 0; row < source.length; row += width) {
      let sum = 0;
      for (let x = -radius; x < width; x++) {
        if (x + radius < width) sum += source[row + x + radius];
        if (x > radius) sum -= source[row + x - radius - 1];
        if (x >= 0) scratch[row + x] = sum * scale;
      }
    }
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let y = -radius; y < height; y++) {
        if (y + radius < height) sum += scratch[x + (y + radius) * width];
        if (y > radius) sum -= scratch[x + (y - radius - 1) * width];
        if (y >= 0) target[x + y * width] = sum * scale;
      }
    }
  }

  function step() {
    average(activity, near, 3);
    average(near, near, 3);
    average(activity, far, 10);
    average(far, far, 10);
    for (let i = 0; i < activity.length; i++) {
      const drive = 2.5 * near[i] - 1.8 * far[i] - .9 * fatigue[i] - .1;
      fatigue[i] += .035 * (activity[i] - fatigue[i]);
      activity[i] += .25 * (gain[i] / (1 + Math.exp(-12 * drive)) - activity[i]);
      ink[i] = .17 * near[i] + .83 * fatigue[i];
    }
  }

  // Open on a developed pattern, without replaying the initial noise.
  for (let i = 0; i < 218; i++) step();
  const previous = ink.slice();
  const interpolated = layer();
  let fraction = 0;
  return function advance(ms) {
    fraction += ms / 100;
    while (fraction >= 1) {
      previous.set(ink);
      step();
      fraction--;
    }
    for (let i = 0; i < ink.length; i++) {
      interpolated[i] = previous[i] + (ink[i] - previous[i]) * fraction;
    }
    return trace(interpolated);
  };
}

function pathData({ coordinates }) {
  let path = '';
  for (const polygon of coordinates) {
    for (const ring of polygon) {
      path += 'M';
      for (const [x, y] of ring) path += Math.round(x * 100) + ' ' + Math.round(y * 100) + ' ';
      path += 'Z';
    }
  }
  return path;
}

export default function EmergentField({ active }) {
  const svg = useRef(null);
  const advance = useRef(null);
  useLayoutEffect(() => {
    if (!advance.current) advance.current = createField();
    function draw(ms) {
      advance.current(ms).forEach((shape, i) => {
        svg.current.children[i].setAttribute('d', pathData(shape));
      });
    }
    draw(0);
    if (!active) return;
    let last = performance.now();
    let frame;
    function animate(now) {
      if (now - last >= 1000 / 30 - 1) {
        draw(Math.min(now - last, 100));
        last = now;
      }
      frame = requestAnimationFrame(animate);
    }
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [active]);

  return <svg ref={svg} viewBox="-490 -400 10980 8400" width="100%" height="100%"
    aria-hidden="true" stroke="var(--pb-accent)" strokeLinejoin="round" fillRule="evenodd">
    {levels.map((level, i) => <path key={i}
      strokeWidth={i % 5 === 2 ? 24 : 12 + 7 * level}
      strokeOpacity={Math.min(1, .28 + level * 1.35)}
      fill="var(--pb-accent)" fillOpacity={i === levels.length - 1 ? 1 : level * .075} />)}
  </svg>;
}
