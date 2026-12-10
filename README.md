
# Ligatureluurs

Zoveel ligaturen dat je er tureluurs van wordt.

## Web Fonts

```css
@font-face {
  font-family: "Ligatureluurs";
  src:
    url("https://hetcdn.nl/fonts/ligatureluurs.woff2") format("woff2"),
    url("https://hetcdn.nl/fonts/ligatureluurs.woff") format("woff"),
    url("https://hetcdn.nl/fonts/ligatureluurs.ttf") format("truetype");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}

:root {
    --font-ligatureluurs: "Ligatureluurs", system-ui, sans-serif;
}

.font--ligatureluurs {
    font-family: var(--font-ligatureluurs);
}
```

## Letterproef

![Sheet.](sketches/sheet.svg)

## Generators

All Python paths are relative to the repository root, not the current working directory. This also applies to explicitly supplied relative path arguments (e.g. `--in sketches` or `--out dist/fonts`). Absolute paths remain supported.

From the repository root:

```powershell
python tools/generate-svgs.py
python tools/generate-fonts.py --static
python tools/generate-manifest.py
```

From `tools/`:

```powershell
python generate-svgs.py
python generate-fonts.py --static
python generate-manifest.py
```

Both sequences use the same `sketches/`, `dist/fonts/` and `data/manifest.json` paths. Variable-font masters go to `build/vf/`; PNGs go to `dist/images/`.

Run the path regression checks with `python tools/test-paths.py`.
