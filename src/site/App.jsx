import { lazy, Suspense, useLayoutEffect, useState } from 'react';
import { ArrowLeft, ArrowRight, ArrowUp, ArrowUpRight, ZoomIn, ZoomOut } from 'lucide-react';
import NeuralPrint from './NeuralPrint';
import { pylba } from '../content/pylba';
import { neuraljaxlib } from '../content/neuraljaxlib';
import { biography as person, projects } from '../content/site';
import WorkPreview from './WorkPreview';
import './styles.css';
import './journal.css';

const Project = lazy(() => import('./JournalProject'));
const previewTools = [
  { ...neuraljaxlib, navigationTitle: neuraljaxlib.title },
  { ...pylba, navigationTitle: 'pyLBA: Linear Ballistic Accumulators' },
];

const works = [...projects, ...previewTools];

function Masthead() {
  return <header className="masthead">
    <nav aria-label="Main navigation">
      <a href="#about">About</a>
      <a href="#research">Research</a>
      <a href="#packages">Tools &amp; Packages</a>
    </nav>
  </header>;
}

function Introduction() {
  const [first,last] = person.name.split(' ');
  return <section className="introduction" aria-labelledby="name">
    <NeuralPrint />
    <div className="intro-text">
      <h1 id="name">{first}<br />{last} <img src={person.photo} alt="" /></h1>
      <p>{person.role} <a href={person.institutionUrl}>{person.institution}</a>{person.affiliation} {person.statement}</p>
      <div className="contacts">
        <a href={`mailto:${person.email}`}>{person.email}<ArrowUpRight /></a>
        <a href={person.github}>GitHub<ArrowUpRight /></a>
        <a href={person.linkedin}>LinkedIn<ArrowUpRight /></a>
      </div>
    </div>
  </section>;
}

function Index({ id, title, items }) {
  return <section className="work-index" id={id}>
    <h2>{title}<sup>{String(items.length).padStart(2,'0')}</sup></h2>
    {items.map(work => <div key={work.id} className="work-link">
      <span className="venue">
        {work.venueLogo && <img className="venue-logo" src={work.venueLogo} alt={work.venue} />}
        <time>{work.year}</time>
      </span>
      <h3><a href={`#${work.id}`} id={`entry-${work.id}`}>{work.navigationTitle || work.title}</a></h3>
      <WorkPreview work={work} />
      <ArrowRight aria-hidden="true" strokeWidth={1.4} />
    </div>)}
  </section>;
}

function Reading({ work }) {
  const [zoom, setZoom] = useState(false);
  const label = zoom ? 'Fit figures to screen' : 'Enlarge figures';
  return <div className="journal-reading" data-zoom={zoom}>
    <div className="reading-actions">
      <a href={`#entry-${work.id}`}><ArrowLeft size={18} />{work.navigationTitle ? 'Tools & Packages' : 'Research Publications'}</a>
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
      if (hash.startsWith('#entry-')) target?.focus({preventScroll:true});
    }
  }, [hash, current]);
  return <div className="site journal" id="about">
    <Masthead />
    <main>
      {current ? <Reading key={current.id} work={current} /> : <>
        <Introduction />
        <Index id="research" title="Research Publications" items={projects} />
        <Index id="packages" title="Tools & Packages" items={previewTools} />
      </>}
    </main>
    <footer>&copy; 2026 {person.name}<a href="#about" aria-label="Back to home" title="Back to home"><ArrowUp size={20} /></a></footer>
  </div>;
}
