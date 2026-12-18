import { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { previewManifest, LandingVideo } from '../assets/landingPreviews';
import NaturePreview, { NaturePreviewClock } from './NaturePreviews';
import MobileVideo from './MobileVideo';

const clips = {
  'robust-steering': previewManifest.landscape,
  neuraljaxlib: previewManifest['neuraljax-gan'],
  pylba: previewManifest.pylba,
};

function Monkey({ active }) {
  const ref = useRef(null);
  function sync() {
    const svg = ref.current?.contentDocument?.documentElement;
    if (svg?.pauseAnimations) active ? svg.unpauseAnimations() : svg.pauseAnimations();
  }
  useEffect(sync, [active]);
  return <object ref={ref} data="/assets/projects/neural-field-manifold/monkey.svg"
    type="image/svg+xml" tabIndex={-1} onLoad={sync} aria-label="Recorded monkey LFP manifold" />;
}

function Clip({ clip, active }) {
  const [packed, setPacked] = useState(false);
  function checkAlpha({ target }) {
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.drawImage(target, 0, 0);
    if (ctx.getImageData(0,0,1,1).data[3] === 255) setPacked(true);
  }
  if (packed) return <MobileVideo clip={clip} active={active} />;
  return <div onLoadedDataCapture={checkAlpha} onErrorCapture={event => {
    if (event.target.tagName === 'VIDEO') setPacked(true);
  }}>
    <LandingVideo clip={clip} active={active} />
  </div>;
}

export default function WorkPreview({ work }) {
  const host = useRef(null);
  const [loaded, setLoaded] = useState(false);
  const [visible, setVisible] = useState(false);
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [replay, setReplay] = useState(0);
  useEffect(() => {
    let inView = false;
    const update = () => setVisible(inView && !document.hidden);
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      if (inView) setLoaded(true);
      update();
    });
    observer.observe(host.current);
    document.addEventListener('visibilitychange', update);
    return () => {
      observer.disconnect();
      document.removeEventListener('visibilitychange', update);
    };
  }, []);
  const active = visible && !paused;
  const action = paused ? 'Play' : 'Pause';
  function play(restart) {
    const video = host.current.querySelector('video');
    if (video) {
      if (restart) video.currentTime = 0;
      video.play().catch(() => {});
    }
    if (restart) setReplay(value => value + 1);
    setPaused(false);
  }
  return <div className="work-plate" ref={host}>
    {loaded && <div className="preview-art" aria-hidden="true">
      {work.id === 'cooperation' ? <NaturePreviewClock active={active} replay={replay}>
        <NaturePreview clip={0} poster={work.clips[0].poster} />
      </NaturePreviewClock> : work.id === 'neural-field-manifold'
        ? <Monkey key={replay} active={active} />
        : <Clip clip={clips[work.id]} active={active} />}
    </div>}
    <div className="pb-media-controls">
      <button title={action} aria-label={action + ' ' + work.title}
        onClick={() => paused ? play(false) : setPaused(true)}>
        {paused ? <Play size={17} /> : <Pause size={17} />}
      </button>
      <button title="Replay" aria-label={'Replay ' + work.title} onClick={() => play(true)}>
        <RotateCcw size={17} />
      </button>
    </div>
  </div>;
}
