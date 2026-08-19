# Dataset Card

## Track A — Casting Product Image Data for Quality Inspection (Kaggle)

- **Source:** `ravirajsinh45/real-life-industrial-dataset-of-casting-product` on Kaggle.
- **Content:** ~7,300 grayscale 300x300 images of submersible pump impeller
  castings, labeled `ok_front` / `def_front`.
- **Role in this project:** bootstrap corpus (plan §4.1/§4.3) -- validates
  the training -> quantization -> conversion -> firmware pipeline before
  any physical hardware or self-collected data exists. Not the dataset the
  final deployed model is evaluated against.
- **License / usage:** check the dataset's Kaggle page for current license
  terms before any redistribution; this repo does not vendor the images,
  only code that loads them from a local download.
- **Known limitations:** single object type (castings), studio-controlled
  imaging conditions, binary labels only (no defect-type breakdown). Real
  domain gap vs. Track B is expected and is the reason Track B exists at
  all (§4.1).

## Track B — self-collected deployment-domain corpus

Fill this in once you've actually shot it (Phase 4, §13):

- **Object(s) photographed:** <e.g. washers, brackets, 3D-printed parts>
- **Classes:** ok, scratch, crack, discoloration, deformation (collapsed
  to ok/defective for the binary MVP, §4.2 -- subclass directories are
  kept for the multi-class stretch goal, §13)
- **Capture setup:** camera model, mount, lighting -- the specific rig
  described in §8, since this dataset's validity is tied to that exact
  setup
- **Image count:** <target: 200-500 total per §4.2>
- **Session structure:** how many distinct capture sessions per class, and
  what "session" means for your capture tool (see
  `ml/data/track_b_custom.py` docstring -- this determines how the
  leakage-safe split in §4.5 actually behaves)
- **Known limitations / biases:** lighting consistency across sessions,
  whether the same handful of physical parts were reused across many
  photos (a real limitation worth stating plainly, not hiding -- §4.5's
  whole point is that this reduces how well test accuracy predicts
  true generalization)
