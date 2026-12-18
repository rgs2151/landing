import { memo, useEffect, useRef, useState } from 'react';
import { Bot, Brain } from 'lucide-react';
import brainSource from '../assets/brain-lateral.svg?raw';
import samples from '../shared/neuraljaxlib/vendor/transformer/samples';

const HOLD = 5000, FOLD = 2000;
const count = 6;
const layers = Array.from({ length: count }, (_, i) => i);

// Ryan Kissinger, NIAID, "Brain Lateral" (NIH BioArt 60), public domain.
// Keep the original plate intact; map its six engraving tones to ink densities.
const plate = new DOMParser().parseFromString(brainSource, 'image/svg+xml');
const tones = [null, 'url(#cortex-mid)', 'var(--paper)', 'url(#cortex-light)',
  'url(#cortex-mid)', 'currentColor', 'url(#cortex-shade)'];
const anatomy = [...plate.querySelectorAll('path,polygon')].map((node, i) => {
  const fill = tones[Number(node.getAttribute('class').slice(-1))];
  return node.localName === 'path'
    ? <path key={i} d={node.getAttribute('d')} fill={fill} />
    : <polygon key={i} points={node.getAttribute('points')} fill={fill} />;
});

// Adjacent sections share a cut, so the closed silhouette is one continuous print.
const seams = [
  'M-5 -4 H417',
  'M-5 72 Q90 82 151 52 T286 43 Q352 63 417 48',
  'M-5 122 C66 104 116 133 174 98 S276 115 337 90 Q370 78 417 100',
  'M-5 163 Q63 179 112 153 C194 118 212 169 282 145 S369 131 417 150',
  'M-5 203 C95 198 116 212 173 188 S295 204 337 185 Q367 171 417 195',
  'M-5 254 Q88 254 152 240 C210 229 224 248 282 228 S363 237 417 241',
  'M-5 336 H417',
];

function Etching() {
  return <defs>
    {[['light', .39], ['mid', .81], ['shade', 1.18]].map(([id, radius]) =>
      <pattern key={id} id={'cortex-' + id} width="2.75" height="2.75" patternTransform="rotate(35)" patternUnits="userSpaceOnUse">
        <rect width="2.75" height="2.75" fill="var(--paper)" />
        <circle cx="1.375" cy="1.375" r={radius} fill="currentColor" />
      </pattern>)}
    <g id="cortex-plate">{anatomy}</g>
    {layers.map(i => <clipPath id={'section-' + i} key={i}>
      <path clipRule="evenodd" d={seams[i] + ' V342 H-5 Z ' + seams[i+1] + ' V342 H-5 Z'} />
    </clipPath>)}
  </defs>;
}

// Four triangular attention prints per leaf, using windows of the JAXsaw sample.
function Attention({ index }) {
  const rows = [];
  for (let head = 0; head < 4; head++) {
    for (let row = 0; row < 10; row++) {
      const scores = samples.steps[10 * index + head * 3 + row].heads[head % 2];
      for (let col = 0; col <= row; col++) {
        const strength = Math.min(1, Math.sqrt(scores[row - col] * 4));
        rows.push(<rect key={head + '-' + row + '-' + col} x={head * 84 + col * 7.6} y={row * 7.6}
          width="6.7" height="6.7" opacity={.14 + .86 * strength} />);
      }
    }
  }
  return <g fill="currentColor">
    <path d="M-5 -6H334V82H-5Z" stroke="currentColor" strokeWidth="1.35" fill="var(--paper)" />
    {rows}
    <path d="M-5 81H334V89H-5Z" />
    <path d="M-5 97H334" stroke="currentColor" strokeWidth="7" strokeDasharray="2 1.5" />
  </g>;
}

function Connections() {
  return <g fill="none" stroke="currentColor" strokeWidth="1.1">
    {layers.slice(1).map(i => <g key={i} transform={'translate(0 ' + ((i-1) * 56) + ')'}>
      <path d="M48 52 C-42 57 -42 113 48 108 M365 18 C455 13 455 69 365 74" strokeWidth="1.25" />
      {Array.from({length: 24}, (_, j) => {
        const x = j * 13;
        const offset = 58 - (j % 6) * 12;
        return <path key={j} opacity={j % 6 ? .54 : .95}
          d={`M${24+x} ${68-x/9.4} c0 15 ${offset} 8 ${offset} ${23+(58-offset)/9.4}`} />;
      })}
    </g>)}
  </g>;
}

const clamp = n => Math.min(1, Math.max(0, n));
const smooth = n => n * n * (3 - 2 * n);

function fold(svg, progress) {
  // Each section turns edge-on before showing its reverse. The same pose is
  // used in either direction, including when the visitor reverses mid-fold.
  svg.querySelector('[data-links]').style.opacity = smooth(clamp((progress - .74) / .26));
  svg.querySelectorAll('[data-leaf]').forEach((leaf, i) => {
    const t = smooth(clamp((progress - i * .072) / .64));
    const face = Math.cos(Math.PI * t);
    const lift = Math.sin(Math.PI * t);
    const y = [33, 81, 128, 171, 214, 272][i];
    const dx = (i % 2 ? 1 : -1) * lift * 29;
    const dy = (i - 2.5) * lift * 9;
    const front = face >= 0;
    const [brain, transformer] = leaf.children;
    brain.style.display = front ? '' : 'none';
    transformer.style.display = front ? 'none' : '';
    const x = 206 + dx;
    const center = y + (35 + i * 56 - y) * t + dy;
    const slope = -.1 * t;
    // Collapse both faces onto the same axis at the hinge.
    const scale = 1 - .06 * t;
    const skew = -.56 * t;
    const depth = Math.abs(face) * (front ? 1 : .33 - .56 * .1 / .94);
    const matrix = `translate(${x} ${center}) matrix(${scale} ${slope} ${skew} ${depth + skew * slope / scale} 0 0)`;
    leaf.setAttribute('transform', matrix + (front ? ` translate(-206 ${-y})` : ' translate(-164 -46)'));
  });
}

const Artwork = memo(function Artwork({ drawing }) {
  return <svg ref={drawing} viewBox="-58 -48 528 426" aria-hidden="true">
    <Etching />
    <g data-links="" opacity="0"><Connections /></g>
    {layers.map(i => <g key={i} data-leaf="">
      <g clipPath={`url(#section-${i})`}><use href="#cortex-plate" /></g>
      <g style={{ display: 'none' }}><Attention index={i} /></g>
    </g>)}
  </svg>;
});

export default function FoldingPrint() {
  const drawing = useRef(null);
  const choose = useRef(null);
  const [robot, setRobot] = useState(false);
  useEffect(() => {
    const svg = drawing.current;
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false, position = 0, target = 0, remaining = HOLD;
    let frame, timer, last = 0;
    const active = () => visible && !document.hidden && !motion.matches;
    function stop() {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
    }
    function advance() {
      const now = performance.now();
      const elapsed = now - last;
      last = now;
      if (position === target) {
        remaining = Math.max(0, remaining - elapsed);
      } else {
        position = clamp(position + (target ? elapsed : -elapsed) / FOLD);
        fold(svg, position);
      }
    }
    function schedule() {
      stop();
      if (!active()) return;
      last = performance.now();
      if (position === target) timer = setTimeout(() => select(1 - target), remaining);
      else frame = requestAnimationFrame(() => { advance(); schedule(); });
    }
    function select(next) {
      target = next;
      remaining = HOLD;
      setRobot(Boolean(next));
      if (motion.matches) {
        position = target;
        fold(svg, position);
      }
      schedule();
    }
    choose.current = select;
    function sync() {
      if (motion.matches) return select(target);
      if (!active() && last) advance();
      schedule();
      if (!active()) last = 0;
    }
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(svg);
    document.addEventListener('visibilitychange', sync);
    motion.addEventListener('change', sync);
    return () => {
      stop();
      observer.disconnect();
      document.removeEventListener('visibilitychange', sync);
      motion.removeEventListener('change', sync);
    };
  }, []);

  return <figure className="neural-print folding-print" aria-label="Brain unfolding into transformer layers">
    <Artwork drawing={drawing} />
    <div role="group" aria-label="Illustration" className="fold-switch">
      {[Brain, Bot].map((Icon, i) => {
        const label = i ? 'Robot' : 'Brain';
        return <button key={label} aria-label={label} title={label} aria-pressed={robot === Boolean(i)}
          onClick={() => choose.current(i)}><Icon size={19} /></button>;
      })}
    </div>
  </figure>;
}
