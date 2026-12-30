<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Read and repeat the examples

Start in the `WaveOrbits` directory. Place `WaterWaveDocs` beside this library or export `TOOL` with its absolute path. The build uses GNU Make, Julia 1.10 or later, Documenter 1.20.0, Pandoc 3.7.0.2, and Typst 0.15.1.

## Build the book and the pages

Prepare the documentation tool environment once per Julia version, instantiate this library, and build both editions locally.

```sh
julia --startup-file=no --project="${TOOL:-../WaterWaveDocs}" -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
make docs
make check
```

Open `docs/build/manual.pdf`, `docs/build/index.html`, `docs/build/index.md`, or `docs/build/llms.txt`. Every HTML page has a plain-text Markdown twin and a matching entry in the plain-text reading list. The build executes every program in `docs/examples/` both independently and sequentially in a single Julia session, runs all Julia docstring doctests, compiles the Typst manual from `docs/manual/manual.typ`, and verifies every cross-reference, anchor, link, citation, model entry, and shared number or table.

## Repeat the tutorials, measurements and figures

Run `make tutorials` to execute all four progressive five-act tutorials standalone with assertions. Run `make measure` before `make docs check` to regenerate all CSV tables in `docs/data/`, refresh `docs/numbers.json` and `docs/notation.json`, and redraw all static SVG figures and synchronized tutorial animations in `docs/figures/` from scratch. Redrawing the figures requires Python 3 with NumPy, Matplotlib, and Pillow (plus `gifsicle` when available for lossless optimization) and uses the bundled `docs/plots/manuscript_style.py` module with zero external style dependencies.

```sh
make tutorials
make measure
make docs
make check
```
