import { lazy, Suspense, useLayoutEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowUp, ArrowUpRight, ZoomIn, ZoomOut } from 'lucide-react';
import { pylba } from '../content/pylba';
import { neuraljaxlib, neuraljaxlibRevision } from '../content/neuraljaxlib';
import { biography as person, projects } from '../content/site';
import ProjectTitle from '../shared/ProjectTitle';
import './styles.css';
import './journal.css';

const previous = ['original', 'field', 'fold'].includes(new URLSearchParams(location.search).get('splash'));
const Splash = lazy(() => previous ? import('./WorkPreview') : import('./School'));
const Project = lazy(() => import('./JournalProject'));
const Figure = lazy(() => import('./JournalProject').then(module => ({ default: module.ProjectFigure })));
const showTools = false;
const previewTools = [
  { ...neuraljaxlib, blurb: neuraljaxlibRevision.abstract },
  pylba,
];

const works = [...projects, ...previewTools];

function Masthead() {
  return <header className="masthead">
    <nav aria-label="Main navigation">
      <a href="#about">About</a>
      <a href="#research">Research</a>
      {showTools && <a href="#packages">Tools &amp; Packages</a>}
    </nav>
  </header>;
}

function Introduction() {
  const [first,last] = person.name.split(' ');
  return <section className="introduction" aria-labelledby="name">
    <Suspense fallback={<div className="neural-print" />}><Splash /></Suspense>
    <div className="intro-text">
      <h1 id="name">{first}<br />{last} <img src={person.photo} alt="" /></h1>
      <p>{person.statement.split('**').map((part, i) =>
        i % 2 ? <strong key={i}>{part}</strong> : part
      )}</p>
      <div className="contacts">
        <a href={`mailto:${person.email}`}>{person.email}<ArrowUpRight /></a>
        <a href={person.scholar}>Google Scholar<ArrowUpRight /></a>
        <a href={person.github}>GitHub<ArrowUpRight /></a>
        <a href={person.linkedin}>LinkedIn<ArrowUpRight /></a>
      </div>
    </div>
  </section>;
}

function SectionBreak() {
  return <svg className="section-break" viewBox="0 0 72 26" aria-hidden="true">
    <g fill="#a8a8a8">
      <path d="M3 14 12 16 5 20Z" />
      <path d="M16 5 27 9 17 12Z" />
      <path d="M24 17 34 18 26 23Z" />
      <path d="M38 8 49 9 40 15Z" />
    </g>
    <path fill="var(--pb-accent)" d="M54 5 69 5 57 14Z" />
  </svg>;
}

function Index({ id, title, items }) {
  return <section className="work-index" id={id} aria-labelledby={id + '-title'}>
    <h2 id={id + '-title'}>{title}</h2>
    {items.map(work => <article key={work.id} className="work" aria-labelledby={`entry-${work.id}`}>
      <header>
        {id === 'research' && <div className="venue">
          {work.venueLogo && <img className="venue-logo" src={work.venueLogo} alt={work.venue} />}
          <time>{work.year}</time>
        </div>}
        <h3><a href={`#${work.id}`} id={`entry-${work.id}`}><ProjectTitle project={work} /></a></h3>
        {id === 'research' && <p className="byline">
          {work.authors.map((author, i) => <span key={author}>{i > 0 && ', '}
            <span className={author === person.name ? 'byline-self' : undefined}>{author}</span>
            {work.equalContribution?.includes(author) && <sup>*</sup>}
          </span>)}
        </p>}
        {work.equalContribution && <small>* Equal contribution</small>}
      </header>
      <div className="work-description">
        <figure className="work-plate" data-work={work.id} data-side={works.indexOf(work) % 2 ? 'right' : 'left'} aria-label={work.title}>
          <Suspense fallback={null}><Figure id={work.id} /></Suspense>
        </figure>
        <p>{work.blurb}</p>
      </div>
      {id === 'research' && <SectionBreak />}
    </article>)}
  </section>;
}

function Reading({ work }) {
  const [zoom, setZoom] = useState(false);
  const unlisted = !showTools && previewTools.includes(work);
  const label = zoom ? 'Fit figures to screen' : 'Enlarge figures';
  return <div className="journal-reading" data-zoom={zoom}>
    <div className="reading-actions">
      <a href={unlisted ? '#about' : `#entry-${work.id}`}>
        <ArrowLeft size={18} />{unlisted ? 'Home' : work.venue ? 'Research Publications' : 'Tools & Packages'}
      </a>
      {work.id !== 'pylba' && <button title={label} aria-label={label} aria-pressed={zoom} onClick={() => setZoom(!zoom)}>
        {zoom ? <ZoomOut /> : <ZoomIn />}
      </button>}
    </div>
    <Suspense fallback={<h2>{work.title}</h2>}>
      <Project id={work.id} />
    </Suspense>
  </div>;
}

export default function App() {
  const [hash, setHash] = useState(location.hash);
  const current = works.find(work => '#' + work.id === hash);
  const previousProject = useRef(null);
  useLayoutEffect(() => {
    const change = () => setHash(location.hash);
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);
  useLayoutEffect(() => {
    if (current) {
      window.scrollTo(0, 0);
    } else if (hash) {
      const target = document.getElementById(hash.slice(1));
      target?.scrollIntoView({block:hash.startsWith('#entry-') ? 'center' : 'start'});
      if (previousProject.current && hash === '#entry-' + previousProject.current.id) {
        target?.focus({preventScroll:true});
      }
    }
    previousProject.current = current;
  }, [hash, current]);
  return <div className="site journal" id="about">
    {current ? <Masthead /> : <div className="landing">
      <Masthead />
      <Introduction />
      <a className="scroll-down" href="#research" aria-label="Scroll to Research Publications" title="Research Publications">
        <ArrowDown size={26} strokeWidth={1.6} />
      </a>
    </div>}
    <main>
      {current ? <Reading key={current.id} work={current} /> : <>
        <Index id="research" title="Research Publications" items={projects} />
        {showTools && <Index id="packages" title="Tools & Packages" items={previewTools} />}
      </>}
    </main>
    <footer>&copy; 2026 {person.name}<a href="#about" aria-label="Back to home" title="Back to home"><ArrowUp size={20} /></a></footer>
  </div>;
}
