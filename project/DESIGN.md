---
name: LandslideCast India
description: A checked engineering drawing of landslide susceptibility in India.
colors:
  cartridge-paper: "#f3f4f0"
  paper-shade: "#e7e9e3"
  blue-black-ink: "#1b222b"
  ink-grey: "#56606b"
  construction-blue: "rgba(110,160,210,.16)"
  zone-blue: "rgba(70,130,190,.55)"
  checker-yellow: "rgba(242,207,58,.8)"
  red-pencil: "#c7352b"
  sienna-bar: "#8a3712"
  ramp-1: "#e4dfd5"
  ramp-2: "#e3c2a2"
  ramp-3: "#cf9061"
  ramp-4: "#aa582b"
  ramp-5: "#74280e"
  vote-0: "#e6e8e2"
  vote-1: "#ecbdb3"
  vote-2: "#e0907f"
  vote-3: "#c7352b"
  vote-4: "#1b222b"
  night-paper: "#14181d"
  night-ink: "#e7e8e2"
typography:
  display:
    fontFamily: "Bahnschrift Condensed, Bahnschrift, DIN Condensed, Arial Narrow, sans-serif"
    fontSize: "34px"
    fontWeight: 600
    lineHeight: 1.06
  headline:
    fontFamily: "Bahnschrift Condensed, Bahnschrift, DIN Condensed, Arial Narrow, sans-serif"
    fontSize: "24px"
    fontWeight: 600
    lineHeight: 1.12
  title:
    fontFamily: "Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "0.09em"
  body:
    fontFamily: "Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "tnum"
  label:
    fontFamily: "Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    letterSpacing: "0.09em"
rounded:
  none: "0px"
spacing:
  grid: "24px"
  sheet-pad: "32px"
  frame-pad: "26px"
components:
  button-ink:
    backgroundColor: "{colors.blue-black-ink}"
    textColor: "{colors.cartridge-paper}"
    rounded: "{rounded.none}"
    padding: "11px 16px"
  button-outline:
    backgroundColor: "{colors.cartridge-paper}"
    textColor: "{colors.blue-black-ink}"
    rounded: "{rounded.none}"
    padding: "11px 16px"
  button-outline-hover:
    backgroundColor: "{colors.paper-shade}"
  select:
    backgroundColor: "{colors.cartridge-paper}"
    textColor: "{colors.blue-black-ink}"
    rounded: "{rounded.none}"
    height: "40px"
  tab-selected:
    backgroundColor: "{colors.checker-yellow}"
    textColor: "{colors.blue-black-ink}"
---

# Design System: LandslideCast India

## Overview

**Creative North Star: "The Checked Drawing"**

The dashboard is an engineering drawing of India that a checker has marked. The map is the drawing. Every claim carries the checker's mark: a yellow highlight where the result holds, and a red pencil circle where it fails. The weak results get the same visual weight as the strong ones.

The page is dense and quiet. It uses drawing paper, blue-black ink and a faint blue construction grid. A title block holds the answer and the drawing data. Zone marks 1 to 6 and A to G run around the map frame. Dimension lines with arrowheads show the size of each gap. The page has no cards, no shadows and no round corners.

The design rejects the KPI card row and the grid of chart cards.

**Key Characteristics:**
- Drawing paper with a 24 px construction grid and a double sheet border.
- One sans family (Bahnschrift), condensed for headings, with tabular numbers.
- Yellow highlight for a result that holds. Red pencil ellipse for a result that fails.
- 1 sequential sienna ramp for susceptibility. No rainbow.
- 1 motion: the zone-by-zone India scan.

## Colors

The palette is ink on paper, with 1 sequential ramp and 2 checker marks.

### Primary
- **Blue-Black Ink** (#1b222b): text, rules, borders, the ink button and the selected tab underline.

### Secondary
- **Checker Yellow** (rgba(242,207,58,.8)): the highlight behind a result that holds, the selected tab and the selected district outline.
- **Red Pencil** (#c7352b): the ellipse around a result that fails, and the 0.85 AUC limit line.

### Tertiary
- **Sienna Ramp** (#e4dfd5, #e3c2a2, #cf9061, #aa582b, #74280e): the 5 susceptibility classes, from very low to very high.
- **Agreement Ramp** (#e6e8e2, #ecbdb3, #e0907f, #c7352b, #1b222b): 0 to 4 base models that put a cell in their top 15%.
- **Sienna Bar** (#8a3712): bar fills in the charts.

### Neutral
- **Cartridge Paper** (#f3f4f0): the sheet background.
- **Paper Shade** (#e7e9e3): the hover state of rows and buttons.
- **Ink Grey** (#56606b): secondary text, axis labels and notes.
- **Construction Blue** (rgba(110,160,210,.16)): the 24 px grid. **Zone Blue** (rgba(70,130,190,.55)): the dashed zone lines on the map.
- **Night Paper** (#14181d) and **Night Ink** (#e7e8e2): the dark theme. The ramps change to their own dark steps.

### Named Rules
**The Checker Rule.** Yellow means "this result holds". Red means "this result fails a stated limit". Do not use them as decoration.

**The One Ramp Rule.** Magnitude uses the sienna ramp only. Raster PNGs store a class code in their alpha channel, and the page paints the ramp of the current theme.

## Typography

**Display Font:** Bahnschrift Condensed (with DIN Condensed, Arial Narrow)
**Body Font:** Bahnschrift (with DIN Alternate, Segoe UI, system-ui)

**Character:** DIN 1451 lettering, as on technical drawings. The page uses system fonts only, so the offline file needs no download.

### Hierarchy
- **Display** (600, 34 px, 29 px below 1440 px, 27 px on a phone, 1.06): the headline in the title block.
- **Headline** (600, 24 px, 1.12): the section titles on each sheet.
- **Title** (600, 15 px, uppercase, 0.09em): the small section titles on the map sheet, with a rule below.
- **Body** (400, 15 px, 1.45, tabular numbers): all text and table cells. Paragraphs stop at 72ch.
- **Label** (400, 12 px, uppercase, 0.09em): the field names in the title block.

### Named Rules
**The One Body Size Rule.** All body text, tables and controls use 15 px. Hierarchy comes from weight, case and the condensed face.

## Layout

The sheet has a 12-column grid with 24 px gutters, inside a 2 px border and a 1 px inner border 6 px in. The page is at most 1760 px wide.

The map sheet has 2 columns. The map frame is on the left. Its height is the viewport height minus 400 px, from 360 px to 900 px, and its width follows the map aspect ratio. The right column holds 2 sub-columns: the key, the scan record and the top 10 states, then the district card and the gaps. The map tools sit at the right end of the tab row.

Breakpoints: 1440 px (smaller headline, narrower selects), 1180 px (the title block fields move below the title), 1000 px (1 column, the map fills the width), 640 px (2 title block fields in each row, charts put the bar under the label).

## Elevation & Depth

The system is flat. It has no shadows. Depth comes from rules and borders only: a 2 px sheet border, a 1.5 px title block border, 1 px rules and hairlines at 15% ink. The focus ring is a 2 px ink outline with a 6 px soft yellow halo.

## Shapes

All corners are square (0 px). The only curves are the red pencil ellipse, the dots of the dot plots and the map pins.

## Components

### Buttons
- **Shape:** square corners (0 px), 1 px ink border, at least 40 px high.
- **Ink:** ink fill and paper text, uppercase, 0.1em tracking. Use it for the 1 main action, Run India scan.
- **Outline:** paper fill and ink text. Hover fills with Paper Shade.

### Inputs / Fields
- **Style:** 1 px ink border, square corners, paper fill, 40 px high. The select arrow is a CSS chevron in ink.
- **Focus:** 2 px ink outline with the yellow halo.

### Navigation
- **Tabs:** uppercase, 0.1em tracking. The selected tab gets a yellow highlight block and a 3 px ink underline. Arrow, Home and End keys move between tabs.

### Title Block
- A drawing title block: the headline and a short note on the left, and a grid of fields (Drawing, Scale, Cells, Records, Model, Checked, Sheet, Theme) on the right.

### Dimension Line
- An SVG axis with 2 points, extension lines and a double-headed arrow. The gap value sits above the arrow. A red ellipse marks the value that fails.

### Validation Ladder
- 1 row for each test: name and note, a dot plot from 0.45 to 1.0, and the value with its checker mark. Filled dot: stacked ensemble. Diamond: cascade network. Open dot: control test.

## Do's and Don'ts

### Do:
- **Do** mark every claim: yellow highlight when it holds, red ellipse when it fails a stated limit.
- **Do** show the weak results (NASA hilly 0.763, Western Ghats hilly 0.819, contested cells 0.832) as clearly as the strong ones.
- **Do** give every chart with 2 or more series a legend, and every mark a tooltip.
- **Do** keep the scan as the only animation, and make it instant with reduced motion.

### Don't:
- **Don't** use cards, drop shadows, round corners or gradient text.
- **Don't** put a small label above a heading.
- **Don't** use a rainbow or a second hue for magnitude.
- **Don't** load web fonts or scripts from the network. The dashboard is one offline file.
