import { useEffect, useRef } from 'react';
import { SimplexNoise } from 'three/addons/math/SimplexNoise.js';

// Flocking behavior and palette: https://sakana.ai/sketch.js
// Reynolds' boids, as in Daniel Shiffman's The Nature of Code.
const speed = 3;
const step = 1000 / 60;
const fish = new Path2D(`
  M-9.5 -3.4 Q-6 -3.3 -3.7 -1.1 L-2.4 -4.4 H-6.4
  A.56 .56 0 0 1 -6.4 -5.52 H-1.2 Q5 -5.5 9.25 -.32 Q9.52 0 9.25 .32
  Q5 5.5 -1.2 5.52 H-6.4 A.56 .56 0 0 1 -6.4 4.4 H-2.4 L-3.7 1.1
  Q-6 3.3 -9.5 3.4 A.55 .55 0 0 1 -9.5 2.3 Q-6.4 2.1 -4.35 0
  Q-6.4 -2.1 -9.5 -2.3 A.55 .55 0 0 1 -9.5 -3.4 Z
  M-1.2 -4.4 Q-1.46 -1.8 -2.99 0 Q-1.46 1.8 -1.2 4.4
  Q4.23 4.25 8 0 Q4.23 -4.25 -1.2 -4.4 Z
`);

function spawn(x, y) {
  return {
    x, y, vx: Math.random()*2-1, vy: Math.random()*2-1,
    phase: Math.random()*1000, turn: Math.random()*1000,
  };
}

function steer(f, x, y, weight = 1) {
  const length = Math.hypot(x, y);
  if (!length) return;
  const dx = x * speed / length - f.vx;
  const dy = y * speed / length - f.vy;
  const force = weight * Math.min(1, .05 / Math.hypot(dx, dy));
  f.ax += dx * force;
  f.ay += dy * force;
}

function flock(f, group) {
  let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0;
  for (const other of group) {
    const dx = other.x - f.x, dy = other.y - f.y;
    const d2 = dx*dx + dy*dy;
    if (!d2 || d2 >= 50*50) continue;
    cx += dx;
    cy += dy;
    if (d2 < 40*40) {
      ax += other.vx;
      ay += other.vy;
    }
    if (d2 < 20*20) {
      sx -= dx/d2;
      sy -= dy/d2;
    }
  }
  f.ax = f.ay = 0;
  steer(f, sx, sy, 1.5);
  steer(f, ax, ay);
  steer(f, cx, cy);
}

export default function School() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas.getContext('2d');
    const noise = new SimplexNoise();
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const group = [];
    let width, height, visible = false, frame, last, elapsed = 0;

    function advance() {
      for (const f of group) {
        if (f === group.at(-1)) {
          f.phase += .002;
          f.turn += .003;
          f.ax = noise.noise(f.phase, 0) * 5.5;
          f.ay = noise.noise(0, f.turn) * 5.5;
        } else flock(f, group);
        f.vx += f.ax;
        f.vy += f.ay;
        const limit = Math.min(1, speed / Math.hypot(f.vx, f.vy));
        f.x += f.vx *= limit;
        f.y += f.vy *= limit;
        if (f.x > width+3) f.x = -3;
        else if (f.x < -3) f.x = width+3;
        if (f.y > height+3) f.y = -3;
        else if (f.y < -3) f.y = height+3;
      }
    }

    function draw() {
      ctx.clearRect(0, 0, width, height);
      for (const f of group) {
        ctx.save();
        ctx.translate(f.x, f.y);
        ctx.rotate(Math.atan2(f.vy, f.vx));
        ctx.fillStyle = f === group.at(-1) ? '#e10600' : '#a8a8a8c8';
        ctx.fill(fish, 'evenodd');
        ctx.restore();
      }
    }

    function resize() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      for (const f of group) {
        f.x *= w / width;
        f.y *= h / height;
      }
      width = w;
      height = h;
      const ratio = Math.min(window.devicePixelRatio, 2);
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
      ctx.scale(canvas.width / w, canvas.height / h);
      if (!group.length) {
        for (let i = 0; i < 70; i++) {
          group.push(i < 35 ? spawn(w/2, h/2) : spawn(Math.random()*w, Math.random()*h));
        }
        if (motion.matches) for (let i = 0; i < 100; i++) advance();
      }
      draw();
    }

    function animate(now) {
      elapsed += Math.min(80, now - last);
      last = now;
      if (elapsed >= step) {
        while (elapsed >= step) {
          advance();
          elapsed -= step;
        }
        draw();
      }
      frame = requestAnimationFrame(animate);
    }

    function sync() {
      cancelAnimationFrame(frame);
      last = performance.now();
      if (visible && !document.hidden && !motion.matches) frame = requestAnimationFrame(animate);
    }

    function drag(event) {
      if (!(event.buttons & 1) || !event.isPrimary || group.length >= 250) return;
      const x = event.offsetX, y = event.offsetY;
      if (x < 0 || y < 0 || x > width || y > height) return;
      group.push(spawn(x, y));
      if (motion.matches) draw();
    }

    resize();
    const size = new ResizeObserver(resize);
    const view = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); });
    size.observe(canvas);
    view.observe(canvas);
    canvas.addEventListener('pointermove', drag);
    document.addEventListener('visibilitychange', sync);
    motion.addEventListener('change', sync);
    return () => {
      cancelAnimationFrame(frame);
      size.disconnect();
      view.disconnect();
      canvas.removeEventListener('pointermove', drag);
      document.removeEventListener('visibilitychange', sync);
      motion.removeEventListener('change', sync);
    };
  }, []);

  return <div className="neural-print school" aria-hidden="true"><canvas ref={ref} /></div>;
}
