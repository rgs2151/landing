import { useLayoutEffect, useRef } from 'react';
import { ProjectDetail } from './Scene';
import { tools } from '../shared/tools';
import { neuraljaxlibRevision } from '../content/neuraljaxlib';
import { NeuralJAXBrainGallery, neuraljaxAnimations } from '../shared/neuraljaxlib/animations';

const projectTools = tools.map(tool => tool.id !== 'neuraljaxlib' ? tool : {
  ...tool, ...neuraljaxlibRevision, Gallery: NeuralJAXBrainGallery,
  abstractFigures: [
    { ...neuraljaxAnimations.find(asset => asset.key === 'cnn'), align: 'left', afterLines: 2 },
    { ...neuraljaxAnimations.find(asset => asset.key === 'gan'), align: 'right', afterLines: 5 },
  ],
});

export default function JournalProject({ id }) {
  const heading = useRef(null);
  useLayoutEffect(() => {
    heading.current?.focus({ preventScroll: true });
  }, [id]);
  return <ProjectDetail id={id} headingRef={heading} tools={projectTools} omitAccepted />;
}
