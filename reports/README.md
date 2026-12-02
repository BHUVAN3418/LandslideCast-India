# Reports

| Folder | File | Content |
|---|---|---|
| `india/` | `LandslideCast_India_Report.pdf` | The full technical report (also `.md` and `.html`) |
| `ieee/` | `LandslideCast_IEEE.pdf` | The paper in IEEE conference format, 2 columns |
| `ieee/` | `LandslideCast_IEEE.tex` | The LaTeX source (IEEEtran class), with `figures/` |
| `presentation/` | `LandslideCast_India_Viva_Slides.pdf` | The 13 viva slides, 1920 × 1080 |
| `presentation/` | `Viva_Guide.md` | Likely viva questions, with answers |
| `oregon/` | `LandslideCast_Oregon_Report.md` | The Oregon pilot report |
| `figures/` | 9 PNG files | The report and slide figures |

## Compile the IEEE paper

The PDF in `ieee/` comes from an HTML print of the paper. For the official IEEEtran layout, compile the `.tex` file:

1. Upload `LandslideCast_IEEE.tex` and the `figures/` folder to Overleaf.
2. Set the compiler to pdfLaTeX.
3. Click Recompile.

You can also run `pdflatex LandslideCast_IEEE.tex` 2 times in a local TeX Live or MiKTeX installation.

## Author fields

The author fields show `[Author name]`, `[Department]` and `[Institution]`. Replace them in `ieee/LandslideCast_IEEE.tex` and in `CITATION.cff` before you submit.

## PowerPoint file

To add a `.pptx` file, export the slides to PowerPoint and put the file in `presentation/`.
