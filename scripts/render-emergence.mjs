// Run with Node and ffmpeg from the repository root. The browser only plays
// the loop; positions, ink texture and collective motion are baked here.
import { spawn } from 'node:child_process';
import { once } from 'node:events';

const width = 1200, height = 960, fps = 24, seconds = 16;
const output = 'public/assets/videos/emergence';
const encoder = spawn('ffmpeg', [
  '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
  '-s', width + 'x' + height, '-r', fps, '-i', '-',
  '-frames:v', '1', '-quality', '93', output + '.webp',
  '-vf', 'scale=850:680:flags=lanczos', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '26', '-threads', '4',
  '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output + '.mp4',
], { stdio: ['pipe', 'ignore', 'inherit'] });
const { sin, cos, exp, PI } = Math;
const cycle = 2 * PI;
let seed = 154;
const random = () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296);
const noise = () => random() + random() + random() - 1.5;
const pixels = Buffer.alloc(width * height * 3);

// Keep the flock in strands, with a small number of outliers in the margins.
const marks = Array.from({ length: 4800 }, () => {
  const loose = random() < .12;
  const strand = Math.floor(random() * 90) / 89;
  return {
    u: random(), v: strand * 2 - 1, offset: random() * cycle,
    dx: noise() * (loose ? 106 : 8), dy: noise() * (loose ? 108 : 10),
    alpha: (.55 + random() * .45) * (loose ? .68 : 1),
    radius: 1.15 + random() ** 2 * 2.8, length: 1 + 15 * random() ** 3,
    color: random() < .14 ? [133, 25, 11] : [210, 44, 13],
  };
});

function ink(x, y, r, alpha, color) {
  for (let j = Math.floor(y-r); j <= y+r+1; j++) {
    for (let i = Math.floor(x-r); i <= x+r+1; i++) {
      const coverage = Math.min(1, r + .5 - Math.sqrt((x-i)**2 + (y-j)**2));
      if (coverage <= 0) continue;
      const index = (j * width + i) * 3;
      for (let c = 0; c < 3; c++) {
        pixels[index+c] -= (pixels[index+c] - color[c]) * coverage * alpha;
      }
    }
  }
}

function position(u, v, t) {
  const a = cycle * u;
  const fold = a * 1.28 + .85 * sin(t) + 1.1 * v;
  const fan = sin(PI * u);
  const x = 98 + 1000 * u + fan * (158 * sin(fold - t) + 89 * v * cos(a + t));
  const y = 584 - 220 * u + fan * (207 * sin(fold + .55 * cos(t))
    + 135 * v * cos(1.5 * a - t) + 70 * sin(a * 2 - t + 1.7 * v));
  return [x, y];
}

for (let frame = 0; frame < fps * seconds; frame++) {
  pixels.fill(255);
  const t = cycle * frame / (fps * seconds);
  for (let strand = 0; strand < 30; strand++) {
    const v = sin(strand * 4.1);
    for (let i = 0; i < 2000; i++) {
      const u = i / 2000;
      const [x, y] = position(u, v, t);
      const strength = sin(PI*u) * (.5 + .5 * cos(cycle*u*2 + strand - t));
      ink(x, y, .85, .46 * strength, [185,37,12]);
    }
  }
  for (const mark of marks) {
    const { v, offset, dx, dy, alpha, color } = mark;
    const u = (mark.u + frame / (fps * seconds) + .06 * sin(t + v * 4) + 1) % 1;
    const taper = Math.min(1, 5 * Math.min(u,1-u));
    const [x,y] = position(u,v,t), [nx,ny] = position(u+.002,v,t);
    const angle = Math.atan2(ny-y,nx-x) + .18 * sin(offset+t);
    const px = x + dx + 6 * cos(offset + 2*t), py = y + dy + 8 * sin(offset + 3*t);
    const edge = Math.min(1,(px-28)/90,(width-px-28)/90,(py-38)/85,(height-py-38)/85);
    if (edge <= 0) continue;
    const weight = edge * taper * (.85 + .15 * cos(offset + t));
    const r = mark.radius * (.65 + .35 * weight);
    for (let i=0; i<mark.length; i+=1.5) {
      ink(px-i*cos(angle),py-i*sin(angle),r*(1-.6*i/mark.length),alpha*weight,color);
    }
  }
  if (!encoder.stdin.write(pixels)) await once(encoder.stdin, 'drain');
}
encoder.stdin.end();
if ((await once(encoder, 'exit'))[0]) throw new Error('Encoding failed');
