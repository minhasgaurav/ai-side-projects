# X-ray mirror

A see-through skull and brain that sit on your face through a webcam and move with your head.
Pinch in the air to slide a cut plane through the head and see the cross section.

Live: https://gauravminhas.com/lab/xray-mirror/

This is an illustration, not a medical tool. The anatomy is generic. It is not a scan of the viewer.

## How to use it

1. Open the page in a current browser and press Start camera.
2. Turn, nod and tilt your head. The skull follows.
3. Pick a cut direction: Front, Top or Side.
4. Pinch thumb to index finger and drag to move the cut, or use the Depth slider or Auto scan.
5. Photo saves a still. Record saves a video.

No camera? The page opens with a demo head you can turn with a mouse or a finger.

## How it works

| Part | What does the job |
|---|---|
| Face tracking | Google MediaPipe Face Mesh. It returns 468 points on the face for every camera frame. |
| Head position | A best fit (slide, resize, turn) of a reference face onto 33 steady points, weighted by how steady each one is. Solved with Horn's quaternion method. |
| Skull | Bone surface extracted from a head CT scan with marching cubes, simplified to about 100,000 triangles. |
| Brain | Surface of the ICBM 152 brain atlas, registered into the skull's inner cavity. Overlap reached: 92 percent. |
| Scan block | One 3D texture, 120 x 165 x 144 voxels: CT for bone and soft tissue, atlas MRI inside the skull. |
| See-through look | A small shader: faint where the surface faces the viewer, bright at the edges, added together like light on film. |
| Cut | Every pixel is tested against a plane. The plane itself is painted by looking up the scan block. |
| Hand control | MediaPipe Hands. A pinch grabs the cut plane. |
| Drawing | three.js, WebGL 2. |

The page carries six short lessons that explain each part in plain language.

## How the skull was lined up with a face

Two steps, both in `pipeline/`.

1. Geometry. MediaPipe's reference face model was fitted onto the skin surface of the CT scan, so the
   skull's place behind an average face is known.
2. Calibration. Pictures of that skin surface were rendered at four known head angles and given to the
   same face tracker the page uses. Its answers were off by a small fixed turn of about 5 degrees,
   which was measured and removed.

After calibration, on those four test pictures, the tracker placed the face within 0.5 to 3.5 mm and
the back of the head within 2 to 7 mm, with a rotation error of 1 to 3 degrees. That is a check on
one head under test conditions. It has not been measured on other faces.

## Files

- `index.html`: the whole page. Markup, styles, lessons and code in one file.
- `assets/`: the skull, brain and head shape as compressed meshes, the scan block, and `meta.json`
  with the reference face points.
- `pipeline/`: the Python scripts that produced the assets. They are a record of the method, not a
  polished tool. They need numpy, scipy, scikit-image, nibabel, trimesh and fast-simplification.

## Run it yourself

The page loads its data files with `fetch`, so it must be served over http, not opened as a file.
From this folder:

```
python3 -m http.server 8000
```

Then open http://localhost:8000 in Chrome.

## Credit and data terms

The idea comes from [a reel by riccardorossi00](https://www.instagram.com/reel/DhTFklyuY4L/), who
built his version in TouchDesigner. This is an independent browser build.

The code in this folder is under the repository's MIT license. The data files in `assets/` are derived
from third-party sources and stay under their original terms:

- Head CT: `CT_Philips` sample scan, courtesy of Philips Medical, from the
  [NiiVue demo images](https://github.com/niivue/niivue-demo-images) collection.
- Brain: `mni152`, derived from the ICBM 152 Nonlinear atlases version 2009. Copyright (C) 1993 to 2009
  Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
- Reference face model: MediaPipe `canonical_face_model`, Apache License 2.0.
- Libraries loaded by the page: MediaPipe Face Mesh and Hands (Apache 2.0), three.js (MIT).
