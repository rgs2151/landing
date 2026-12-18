import { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { loadNeuralFieldModel } from '../shared/neuralFieldModel';

// Fixed ink drawing. Each stroke retains its distance from the soma so that
// the highlights fork along the engraved paths without redrawing the tree.
function engrave() {
  let seed = 89;
  const rand = () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296);
  const jitter = () => rand() - .5;
  const strokes = [], flecks = [];
  function branch(x, y, angle, length, width, depth, distance, bend) {
    const count = Math.ceil(length / 3);
    const path = [{x,y}];
    let direction = angle;
    for (let i = 0; i < count; i++) {
      direction += .38 * jitter() + (angle - direction) * .18 + bend / count;
      x += Math.cos(direction) * 3;
      y += Math.sin(direction) * 3;
      const t = i / count;
      const w = width * (1 - t * .45) + (distance === 0 ? 15 * Math.exp(-i / 3) : 0);
      path.push({x,y,w});
      if (i > 2 && rand() < .42) {
        const a = direction + (rand() > .5 ? 1 : -1) * (1 + rand());
        const r = w * .5 + 1 + rand() ** 3 * 7;
        flecks.push([x, y, x + Math.cos(a)*r, y + Math.sin(a)*r, .32 + rand() ** 3 * 1.1]);
      }
      if (depth > 1 && i > count * .3 && i < count * .85 && rand() < .048) {
        branch(x,y,direction + Math.sign(jitter()) * (rand() + .55),length * .34,
          width * .23,depth - 2,distance + i * 3,jitter());
      }
    }
    strokes.push({path, distance, tint: rand(), delay: rand()});
    if (depth === 0 || length < 10) return;
    const side = rand() < .5 ? -1 : 1;
    branch(x,y,direction + side * (.08 + rand()*.33),length * (.73 + .2*rand()),
      width * .66,depth-1,distance + count*3,bend*.8);
    branch(x,y,direction - side * (.44 + rand()*.68),length * (.52 + rand()*.32),
      width * .44,depth-1,distance + count*3,jitter()*.65);
  }
  for (const [a,l,w,d] of [[-1.02,103,9,7],[-.52,84,6,7],[-1.82,61,4,6],
    [-2.41,68,5,6],[-2.91,58,3,5],[2.97,77,6,6],[2.45,58,4,6],
    [1.63,54,3,5],[1.04,61,4,6],[.48,74,6,6],[.02,71,4.5,6]]) {
    branch(0,0,a,l,w,d,0,jitter()*.58);
  }
  const xs = strokes.flatMap(s => s.path.map(p => p.x));
  const ys = strokes.flatMap(s => s.path.map(p => p.y));
  const left = Math.min(...xs), top = Math.min(...ys);
  const width = Math.max(...xs) - left, height = Math.max(...ys) - top;
  const ink = document.createElement('canvas');
  ink.width = 1800;
  ink.height = 1440;
  const ctx = ink.getContext('2d');
  ctx.setTransform(1700/width,0,0,1340/height,50 - left*1700/width,50 - top*1340/height);
  ctx.lineCap = 'round';
  ctx.fillStyle = '#ae2919';
  ctx.strokeStyle = '#ba301a';
  ctx.lineWidth = .42;
  for (const [x,y,u,v,r] of flecks) {
    ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(u,v); ctx.stroke();
    ctx.beginPath(); ctx.arc(u,v,r,0,Math.PI*2); ctx.fill();
  }
  for (const {path,tint} of strokes) {
    ctx.strokeStyle = tint > .8 ? '#912118' : tint > .3 ? '#cf331a' : '#ed4923';
    for (let i=1; i<path.length; i++) {
      const {x,y,w} = path[i];
      ctx.lineWidth = Math.max(.55,w*(.94 + .28*rand()));
      ctx.beginPath(); ctx.moveTo(path[i-1].x,path[i-1].y); ctx.lineTo(x,y); ctx.stroke();
    }
  }
  // Small dry-ink specks at the cell body and varicosities.
  for (let i=0; i<2400; i++) {
    const r = rand()**2 * 29, a = rand() * Math.PI*2;
    ctx.fillStyle = rand() > .3 ? '#89170e' : '#fa6e39';
    ctx.fillRect(Math.cos(a)*r,Math.sin(a)*r,.4+rand(),.5+rand());
  }
  return {ink, strokes, transform:ctx.getTransform()};
}

let print;
function drawHighlights(ctx, elapsed, signal) {
  ctx.clearRect(0,0,ctx.canvas.width,ctx.canvas.height);
  ctx.save();
  ctx.scale(ctx.canvas.width/1800,ctx.canvas.height/1440);
  const {a,d,e,f} = print.transform;
  ctx.transform(a,0,0,d,e,f);
  // The waveform controls ink intensity, not the illustrative geometry.
  const sample = signal?.[Math.floor(elapsed / 20) % signal.length] ?? 0;
  const phase = (elapsed * .105) % 255;
  ctx.lineCap = 'round';
  for (const {path,distance,delay} of print.strokes) {
    const head = (phase + 510 - distance % 255 - delay * 12) % 255;
    if (head > path.length * 3 + 38) continue;
    ctx.strokeStyle = '#ff9c4c';
    for (let i = Math.max(1,Math.ceil((head-38)/3)); i < path.length && i*3 <= head; i++) {
      const {x,y,w} = path[i];
      ctx.globalAlpha = (.74 + sample*.24) * (1 - (head - i*3)/38);
      ctx.lineWidth = Math.max(1.1,w*.64);
      ctx.beginPath(); ctx.moveTo(path[i-1].x,path[i-1].y); ctx.lineTo(x,y); ctx.stroke();
    }
    const tip = path[Math.floor(head/3)];
    if (tip && distance > 0 && delay > .48) {
      ctx.globalAlpha = .94;
      ctx.fillStyle = '#511d18';
      ctx.beginPath(); ctx.arc(tip.x,tip.y,1.4+delay,0,Math.PI*2); ctx.fill();
    }
  }
  ctx.restore();
}

export default function NeuralPrint() {
  const base = useRef(null), lights = useRef(null), time = useRef(0);
  const [paused,setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [replay,setReplay] = useState(0);
  useEffect(() => {
    print ??= engrave();
    base.current.getContext('2d').drawImage(print.ink,0,0);
  }, []);
  useEffect(() => {
    const ctx = lights.current.getContext('2d');
    let frame, last, signal, visible = false;
    loadNeuralFieldModel().then(model => { signal = model.signal; }).catch(() => {});
    function tick(now) {
      if (!last || now - last >= 32) {
        if (last) time.current += Math.min(now - last,80);
        drawHighlights(ctx,time.current,signal);
        last = now;
      }
      frame = requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(frame);
      last = null;
      if (!paused && visible && !document.hidden) frame = requestAnimationFrame(tick);
    }
    const observer = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); });
    observer.observe(lights.current);
    drawHighlights(ctx,time.current,signal);
    document.addEventListener('visibilitychange',sync);
    return () => {
      observer.disconnect();
      document.removeEventListener('visibilitychange',sync);
      cancelAnimationFrame(frame);
    };
  }, [paused,replay]);
  const action = paused ? 'Play' : 'Pause';
  return <figure className="neural-print" aria-label="Neuron illustration with pulses modulated by a recorded local field potential">
    <canvas width="1800" height="1440" ref={base} />
    <canvas width="1100" height="880" ref={lights} />
    <div className="pb-media-controls">
      <button aria-label={action} title={action} onClick={() => setPaused(!paused)}>
        {paused ? <Play size={17}/> : <Pause size={17}/>}
      </button>
      <button aria-label="Replay" title="Replay" onClick={() => {time.current = 0; setReplay(replay+1); setPaused(false);}}>
        <RotateCcw size={17}/>
      </button>
    </div>
  </figure>;
}
