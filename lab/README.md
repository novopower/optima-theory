# Optima Lab development

Node 24, Python 3.12 or later, Chromium. From the repository root:

```sh
python -m pip install -e ".[dev]"
cd lab
npm ci
npm run dev
```

Run `npm test` to compare the TypeScript trajectories to NumPy and to the original solver. Run `npm run build` for a self-contained `dist/index.html` that works offline. Run `npm run smoke` with local Chrome or set CI=true after `npx playwright install chromium` for bundled Chromium. Set LAB_URL to test a hosted build.

The hash contains the scene index, shared step size, momentum, selected algorithm mask, iteration, speed, language and view mode. Camera orbit and zoom are local. No analytics or external API calls. Open the theory panel for assumptions and runnable NumPy code.

To report a numerical issue, include the experiment code, observed step, expected result and browser. For an algorithm change, update the independent reference and add a reproducible case.

## Publishing

Merge reviewed changes to main. Select GitHub Actions as the Pages source, then manually run **Optima Lab** on main. Push and PR events only check the build. Verify the deployed URL and a shared experiment before announcing it. For offline releases, attach dist/index.html to the release as Optima-Lab.html.
