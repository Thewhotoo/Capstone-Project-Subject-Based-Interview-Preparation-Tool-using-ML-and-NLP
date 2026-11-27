# Vendored front-end assets (offline use)

Served from `/static/vendor/` so an interview needs no internet connection. `templates/index.html`
loads these first and falls back to the CDN only if a file is missing.

| Folder | Source | License |
|---|---|---|
| `mediapipe/tasks-vision@0.10.14/` | npm `@mediapipe/tasks-vision@0.10.14` (`vision_bundle.mjs`, `wasm/vision_wasm_internal.{js,wasm}`) | Apache-2.0 |
| `fonts/` | npm `@fontsource/inter@5.2.8`, `@fontsource/roboto-mono@5.2.8` (latin woff2) | SIL OFL 1.1 |

Only the SIMD WASM build is included (every current browser supports WASM SIMD). On a browser
without SIMD, MediaPipe asks for `vision_wasm_nosimd_internal.*`, which is not here; the loader
then retries from the CDN. To upgrade MediaPipe, add the new version folder and change
`_MP_VERSION` in `templates/index.html`.
