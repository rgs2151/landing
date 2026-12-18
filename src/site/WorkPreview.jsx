import { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import EmergentField from './EmergentField';
import FoldingPrint from './FoldingPrint';

const version = new URLSearchParams(window.location.search).get('splash');
const original = version === 'original';

export default function Splash() {
  return original || version === 'field' ? <PreviousSplash /> : <FoldingPrint />;
}

function PreviousSplash() {
  const host = useRef(null);
  const [replay, setReplay] = useState(0);
  const [visible, setVisible] = useState(false);
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => {
    let inView = false;
    const update = () => setVisible(inView && !document.hidden);
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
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
  const title = 'Emergent intelligence';
  useEffect(() => {
    const video = host.current.querySelector('video');
    if (!video) return;
    if (active) video.play().catch(error => {
      if (error.name === 'NotAllowedError') setPaused(true);
    });
    else video.pause();
  }, [active]);
  function play(restart) {
    if (restart && !original) setReplay(value => value + 1);
    const video = host.current.querySelector('video');
    if (video) {
      if (restart) video.currentTime = 0;
      video.play().catch(() => {});
    }
    setPaused(false);
  }
  return <figure className="neural-print" ref={host} aria-label={title}>
    {original ? <video src="/assets/videos/emergence.mp4" poster="/assets/videos/emergence.webp"
      muted playsInline loop preload="none" aria-hidden="true" /> : <EmergentField active={active} key={replay} />}
    <div className="pb-media-controls">
      <button title={action} aria-label={action + ' ' + title}
        onClick={() => paused ? play(false) : setPaused(true)}>
        {paused ? <Play size={17} /> : <Pause size={17} />}
      </button>
      <button title="Replay" aria-label={'Replay ' + title} onClick={() => play(true)}>
        <RotateCcw size={17} />
      </button>
    </div>
  </figure>;
}
