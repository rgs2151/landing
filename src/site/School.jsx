import { useEffect, useRef } from 'react';
import { SimplexNoise } from 'three/addons/math/SimplexNoise.js';

// Flocking reference: https://sakana.ai/sketch.js
// Reynolds' boids, as in Daniel Shiffman's The Nature of Code.
const speed = 3;
const step = 1000 / 60;
const triangle = new Path2D('M9 0 L-6 -5 L-6 5 Z');
const inset = 11;
const inside = (value, size) => Math.max(inset, Math.min(size - inset, value));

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

function flock(f, group, width) {
  let neighbors = 0;
  let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0;
  for (const other of group) {
    // Neighbors across the horizontal seam are still part of the same flock.
    let dx = other.x - f.x;
    if (dx > width / 2) dx -= width;
    else if (dx < -width / 2) dx += width;
    const dy = other.y - f.y;
    const d2 = dx*dx + dy*dy;
    if (!d2 || d2 >= 50*50) continue;
    neighbors++;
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
  // Loosen dense flocks without breaking up small groups.
  const crowding = Math.min(1, Math.max(0, (neighbors - 5) / 9));
  steer(f, cx, cy, .9 - .7 * crowding);
}

function turnInward(f, height) {
  const range = Math.min(78, height * .22);
  const pressure = distance => Math.max(0, 1 - (distance - inset) / range) ** 2;
  const y = f.y + f.vy * 9;
  const ny = pressure(y) - pressure(height - y);
  f.ax += .21 * Math.sign(f.vx) * Math.abs(ny);
  f.ay += .37 * ny;
}

export default function School() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas.getContext('2d');
    const accent = getComputedStyle(canvas).getPropertyValue('--pb-accent').trim();
    const noise = new SimplexNoise();
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const group = [];
    let current = 0;
    let width, height, visible = false, frame, last, elapsed = 0;

    function advance() {
      current += .005;
      for (const f of group) {
        if (f === group.at(-1)) {
          f.phase += .002;
          f.turn += .003;
          f.ax = noise.noise(f.phase, 0) * .15;
          f.ay = noise.noise(0, f.turn) * .15;
        } else {
          flock(f, group, width);
          f.phase += .005;
          f.turn += .004;
          // A shared current banks neighbors together; each also wanders a little.
          const bend = noise.noise(f.x / 175 + current, f.y / 175 - current) * .19;
          f.ax += noise.noise(f.phase, 0) * .04 - bend * f.vy / speed;
          f.ay += noise.noise(0, f.turn) * .04 + bend * f.vx / speed;
        }
        turnInward(f, height);
        f.vx += f.ax;
        f.vy += f.ay;
        const limit = Math.min(1, speed / Math.hypot(f.vx, f.vy));
        f.vx *= limit;
        f.vy *= limit;
        f.x = (f.x + f.vx + width) % width;
        f.y = inside(f.y + f.vy, height);
      }
    }

    function drawTriangle(f, x) {
      ctx.save();
      ctx.translate(x, f.y);
      ctx.rotate(Math.atan2(f.vy, f.vx));
      ctx.fill(triangle);
      ctx.restore();
    }

    function draw() {
      ctx.clearRect(0, 0, width, height);
      for (const f of group) {
        ctx.fillStyle = f === group.at(-1) ? accent : '#a8a8a8c8';
        drawTriangle(f, f.x);
        // Paint the clipped tip at the other edge before the center crosses.
        if (f.x < inset) drawTriangle(f, f.x + width);
        if (f.x > width - inset) drawTriangle(f, f.x - width);
      }
    }

    function resize() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      for (const f of group) {
        f.x = f.x * w / width;
        f.y = inside(f.y * h / height, h);
      }
      width = w;
      height = h;
      const ratio = Math.min(window.devicePixelRatio, 2);
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
      ctx.scale(canvas.width / w, canvas.height / h);
      if (!group.length) {
        for (let i = 0; i < 70; i++) {
          group.push(spawn(
            Math.random() * w, inset + Math.random() * (h - 2*inset),
          ));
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
      group.push(spawn(x % width, inside(y, height)));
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
