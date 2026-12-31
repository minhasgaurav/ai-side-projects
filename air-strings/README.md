# Air strings

Play strings that hang in mid air. A webcam finds your hands, a pinch and pull with both
hands creates a string, and a fingertip passing through it plucks it.

Live: https://gauravminhas.com/lab/air-strings/

## How to play

1. Open the page in Chrome on a laptop or phone and press Start camera.
2. Touch thumb to index finger on both hands, pull your hands apart, then open your fingers.
   The string stays where you left it.
3. A long string sounds low. A short string sounds high.
4. Pass an open fingertip through a string to pluck it. A faster finger is louder and brighter.
5. Press Record to save a video of your take.

No camera? Use Draw a string and play with a mouse or a finger.

## How it works

| Part | What does the job |
|---|---|
| Hand tracking | Google MediaPipe Hands. It returns 21 points per hand for every camera frame. |
| Pinch detection | Distance between thumb tip and index tip, divided by palm size. |
| Making a string | Both hands pinch, then pull apart. Releasing saves the string. |
| Choosing the note | String length maps to one of 24 notes from a five note scale (C, D, E flat, G, A flat). |
| Plucking | A fingertip's path between two frames is tested against each string for a crossing. |
| Sound | Karplus-Strong plucked string synthesis, played through the Web Audio API. No audio files. |
| Picture | Canvas 2D. |
| Recording | MediaRecorder on the canvas picture and the instrument's audio. |

The page itself carries four short lessons that explain each part in plain language.

## Run it yourself

Everything is in one file, `index.html`. Open it in Chrome. It needs an internet connection
the first time, because it loads the hand tracker from a public library host.

The camera works when the page is opened from a file on a laptop or served over https.

## Credit

The idea comes from [a reel by yurii17k](https://www.instagram.com/reel/DhhuCjoB6ds/), who
described his method in the comments. This is an independent build from that description.
Hand tracking by Google MediaPipe.
