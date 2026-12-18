# Design Decisions

## Main Website

The user approved F as the main website. Runtime code is in `src/site/`, served
at `/` in development and production. The A-F routes and implementation folders
were removed after production parity checks. `src/prototypes/README.md` records
history and recovery commits. References below to prototype stages describe
the origin of accepted decisions, not active routes.

The visible CC line beneath the Nature abstract was removed as requested;
source licensing metadata and provenance remain intact. Content and all other
accepted interactions, layouts and media are unchanged by promotion.

## Phone Layout

Below 901px, `src/site/MobileScene.jsx` supplies a separate vertical, touch-first
collage using the same content, preview files, Nature frame player, navigation,
and full project renderers. Mobile placement and styling live separately from
the frozen desktop artboard. Tapping opens a readable page; return restores the
collage scroll position. Wide composites can be enlarged and panned without
changing their internal geometry. About uses the original color photo.

Offscreen previews pause; video previews load near the viewport; opening a detail
unmounts the splash players. Phones whose decoder discards WebM transparency use
derived H.264 previews with RGB and alpha packed side by side. A mobile-only
canvas player restores transparency at up to 15 frames per second; it does not
rerun the source simulations. Posters remain visible while loading or on error.
An explicit play tap also retries autoplay-blocked previews. Desktop WebM players
and high-quality detail assets are unchanged.
Reduced motion, pause/replay, browser history, and direct project links work on
both layouts. Do not change desktop geometry to solve mobile layout issues.

## Landing Media Policy

From F onward, freeze the shared high-quality fragment and composite renderers
for project content, then export small transparent videos for landing previews.
Do not recreate simulations or mount live SVG/WebGL animation trees on the
landing. Preserve each accepted fragment's framing, labels, timing, alpha,
placement and interactions. Preview compression is not pixel-identical to SVG.

Group by project: source entry points in `src/assets/<project>/`, videos and
posters in `public/assets/projects/<project>/`, with matching basenames and a
manifest recording source hashes and export settings. See `src/assets/README.md`.
Already-prerecorded Nature previews retain their accepted frame-sheet player.
Folded previews become static snapshots. Pause/replay, reduced motion and
offscreen/document-hidden handling apply to video playback as well.

No further performance benchmarks unless requested. Verify exports with focused
playback, transparency and geometry checks; no screenshots.

## Detail Figure Layout

Place project links immediately below the author information. Figures that do
not need the full content width float left with the abstract wrapping around
them. Apply this to PyLBA and future additions; preserve existing full-width
figures and frozen prototypes.

## Robust Steering Views

The full steering asset uses a 776 x 380 frame, trimming 20px of bottom space
without changing figure geometry. Standard inset controls move up with the frame.
`src/shared/RobustSteeringAnimation.jsx` also exports `RobustSteeringLandscape`
and `RobustSteeringConversation`, accepting the same `compact` and `active` props
as the neural-field fragments. Prototype A places these separately; either opens
the full project view. Standalone views retain pause/replay controls.

Steering now uses native React, SVG and HTML text, with no iframe, script injection
or message bridge. Full and fragment views compose the same `Landscape` and
`Conversation` components, timeline, content and cached geometry. A fragment mounts
only its own half. Each placement has its own playback state; `active` suspends it
without losing position. Controls, reduced motion and offscreen handling are shared.

The accepted pre-port implementation is preserved byte-for-byte under
`design/references/robust-steering-animation/frozen-9c6a434/`, for reference/testing
only. Do not modify or import this archive into the site. Native implementations
are `RobustSteeringAnimation.jsx`, `robustSteeringModel.js` and
`robust-steering-animation.css` in `src/shared/`. Fixed internal coordinates and
text heights preserve the accepted geometry, while each outer view scales uniformly.
The optional `elapsedMs` prop supports deterministic seeking for parity checks.
Content, appearance and timing are finalized; do not redesign during maintenance.

## Animation Controls

All animations must use the accepted NeuralFieldManifold control style when
created or revised:

- Pause/play toggle followed by replay, using Lucide Pause, Play and RotateCcw.
- 17px icons in 32px transparent, borderless buttons with a 4px gap.
- Dark-red icons (`#8b1e1e`), pale-red hover (`#f5ebeb`).
- Controls inside the animation at bottom-right, inset 10px horizontally and
  8px vertically; no separate control bar below the animation.
- Keep controls clear of the figure, with accessible names and hover titles.
- Pause/play controls playback; replay restores the animation's intended
  starting state. Preserve reduced-motion and offscreen playback handling.

This standard does not authorize unrelated changes to existing assets. Apply
it as each animation is worked on. The accepted compact collage preview remains
non-interactive; its full project view provides the controls.

## Frozen NeuralFieldManifold Asset

The redesign replaces only the former WebGL torus with an inline SVG trajectory.
Both pages share this figure. Keep the rest of the diagram frozen.

- Preserve the figure, labels, emoji, arrows, fonts, colors and geometry.
- Preserve the recorded mouse LFP data, lag, eighth-speed playback, midpoint
  start and continuous history for the waveform and lag points.
- The torus illustrates a separate monkey recording. Keep its 12-second loop,
  SVG rendering and shared pause/replay. `src/shared/monkey-manifold.json`
  stores the unique coordinates and frame endpoints from
  `public/assets/projects/neural-field-manifold/monkey.svg`.
- Presentation uses SVG viewBox `0 50 1000 480` and aspect ratio `1000 / 480`.
  This trims whitespace without stretching or rearranging the figure.
- Reuse the shared asset across prototypes rather than making independent copies.

Implementation: `src/shared/NeuralFieldAnimation.jsx`,
`src/shared/neural-field-animation.css`, `src/shared/neuralFieldModel.js` and
`public/assets/data/mouse-lfp.json`. Provenance and playback details are in
`design/references/neural-field-manifold/README.md`.

## NeuralFieldManifold Fragments

Historical F export only: the standalone manifold was reopened for a sharpness fix:
its trajectory stroke is 1.5 instead of 2. The full schematic retains stroke 2.
Its video is exported at 960px width, using a 4x WebGL drawing buffer before
rasterization and VP9 CRF 10. Do not upscale a low-resolution WebGL canvas to
produce a supposedly higher-resolution export. Geometry and timing are unchanged.

The frozen full schematic also supplies three reusable, transparent rectangular
assets. They are named exports from the same `NeuralFieldAnimation.jsx` module:

- `NeuralFieldSignal`: waveform and moving lag dots only; no title or emoji.
- `NeuralFieldAutoregressive`: the existing equation, temporal axes, labels and
  moving dot; no title, border or tinted background.
- `NeuralFieldManifold`: the existing trajectory, plane, moving dot and coordinate
  equation; no heading.

These are views of the shared rendering and playback implementation, not copied
animations. All use the same cached recording, lag and playback settings. The
full schematic's appearance and behavior remain frozen. Preserve that output
when maintaining the shared implementation; do not propagate a fragment-only
style change into the full schematic.

Each fragment supports the existing `active` and `compact` props. Standalone
fragments have the standard inset controls. Compact clickable previews omit
controls and open the full project view, avoiding nested buttons. Each instance
has its own playback state; reuse does not require coupling unrelated placements.

Keep each project's assets together in code, not clustered together on the page.
Prototype A distributes the three fragments independently around the composition,
like the Nature panels, with individual positions and hover transforms. Their
white backing belongs to that prototype, not the transparent assets. Do not
change Nature media or the production homepage as part of this extraction.
