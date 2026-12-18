import neuralFieldManifoldBlurb from './neural-field-manifold.md?raw';
import robustSteeringBlurb from './robust-steering.md?raw';
import natureAbstract from './nature-abstract.md?raw';

export const profile = {
  name: 'Rudramani Singha',
  photo: '/images/hero.jpg',
  email: 'rgs2151@columbia.edu',
  scholar: 'https://scholar.google.com/citations?user=nN4ARxkAAAAJ&hl=en',
  github: 'https://github.com/rgs2151',
  githubLabel: 'github.com/rgs2151',
  linkedin: 'https://www.linkedin.com/in/rudramanisingha/',
  statement: 'I build models to understand the brain.',
  role: 'I am a Data Scientist at the',
  institution: 'Program in Memory Longevity',
  institutionUrl: 'https://memorylongevity.org/',
  affiliation: ', UTSW.',
};

export const biography = {
  ...profile,
  statement: 'I’m a computational neuroscientist working to **reverse-engineer intelligence**. I interpret neural dynamics in both the brain and artificial neural networks. I’m particularly interested in the mechanisms that give rise to **flexible cognition** across these systems. My broader ambition is to uncover the fundamental principles of intelligence and use them to build more capable artificial systems.',
};

export const paper = {
  title: 'Asymmetric prefrontal representations for leader\u2013follower dynamics',
  url: 'https://www.nature.com/articles/s41586-026-10900-1',
  code: 'https://github.com/NuttidaLab/MARLAX',
  year: '2026',
  authors: [
    'Yuan Cheng', 'Yusi Chen', 'Myungji Kwak', 'Ross P. Kempner',
    'Rudramani Singha', 'Jared Winslow', 'Runqi Liu', 'Umais Khan',
    'Tessa Spangler', 'Alvi Khan', 'Talmo Pereira', 'Matthew Whiteway',
    'Evan S. Schaffer', 'Nuttida Rungratsameetaweemana', 'Nan Yang',
    'Herbert Zheng Wu',
  ],
  equalContribution: ['Yuan Cheng', 'Yusi Chen'],
  blurb: natureAbstract.trim(),
  abstractLicense: { label: 'CC BY-NC-ND 4.0', url: 'https://creativecommons.org/licenses/by-nc-nd/4.0/' },
  clips: [6, 7, 8, 9].map(number => ({
    src: `/assets/videos/41586_2026_10900_MOESM${number}_ESM.mp4`,
    poster: `/assets/images/paper-${number}.webp`,
  })),
  strip: '/assets/videos/paper-wide.mp4',
  stripPoster: '/assets/videos/paper-wide.jpg',
  natureLogo: '/assets/logos/nature.svg',
  venue: 'Nature',
  venueLogo: '/assets/logos/nature.svg',
  githubLogo: '/assets/logos/github.svg',
};

export const robustSteering = {
  id: 'robust-steering',
  shortTitle: 'Robust steering',
  animation: {
    type: 'javascript',
    width: 776,
    height: 550,
    alt: 'Illustrative robust steering animation: a controller learned from one activation landscape is applied after a distribution shift to steer a response into Spanish.',
  },
  title: 'Mind Control of LLMs via Closed-Loop Stimulation: Out-of-Distribution Robustness',
  url: 'https://zabehlab.github.io/RobustSteering/',
  code: 'https://github.com/ZabehLab/RobustSteering',
  year: '2027',
  status: 'Accepted',
  venue: 'ICLR',
  venueLogo: '/assets/logos/iclr-full.png',
  authors: ['Kasra Fallah', 'Rudramani Singha', 'Hannah Ghanei', 'Paul Sajda', 'James Anderson', 'Erfan Zabeh'],
  equalContribution: ['Kasra Fallah', 'Rudramani Singha'],
  reference: 'design/references/papers/llm-robust-stimulation.pdf',
  blurb: robustSteeringBlurb.trim(),
};

export const neuralFieldManifold = {
  id: 'neural-field-manifold',
  title: 'NeuralFieldManifold: Uncovering the Manifold Geometry of Local Field Potentials',
  url: 'https://zabehlab.github.io/NeuralFieldManifold/',
  code: 'https://github.com/ZabehLab/NeuralFieldManifold',
  year: '2026',
  status: 'Accepted',
  venue: 'NeurIPS',
  venueLogo: '/assets/logos/neurips.svg',
  authors: ['Kasra Fallah', 'Haoyu Novak Chen', 'Rudramani Singha', 'Eunji Kong', 'Gergely Turi', 'Attila Losonczy', 'Erfan Zabeh'],
  equalContribution: ['Kasra Fallah', 'Haoyu Novak Chen', 'Rudramani Singha'],
  reference: 'design/references/papers/neural-field-manifold.pdf',
  blurb: neuralFieldManifoldBlurb.trim(),
};

export const projects = [
  robustSteering,
  neuralFieldManifold,
  { id: 'cooperation', ...paper },
];
