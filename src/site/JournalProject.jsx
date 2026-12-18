import { useLayoutEffect, useRef } from 'react';
import { NatureVideo, ProjectDetail } from './Scene';
import NeuralFieldAnimation from '../shared/NeuralFieldAnimation';
import RobustSteeringAnimation from '../shared/RobustSteeringAnimation';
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

const figures = {
  cooperation: NatureVideo,
  'robust-steering': RobustSteeringAnimation,
  'neural-field-manifold': NeuralFieldAnimation,
  ...Object.fromEntries(projectTools.map(tool => [tool.id, tool.Gallery || tool.figures[0].Animation])),
};

export function ProjectFigure({ id }) {
  const Animation = figures[id];
  return <Animation />;
}

export default function JournalProject({ id }) {
  const heading = useRef(null);
  useLayoutEffect(() => {
    heading.current?.focus({ preventScroll: true });
  }, [id]);
  return <ProjectDetail id={id} headingRef={heading} tools={projectTools} omitAccepted />;
}
