// Builds reports/Oral_Disease_Classification_Slides.pptx (10 slides) from report_data.json + figures.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
// Optional: writes the theme colours into the .pptx (needs the pptx skill's apply_theme.js).
let applyTheme = async () => console.warn("PPTX_SKILL not set: theme colours fall back to the Office palette");
if (process.env.PPTX_SKILL) ({ applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "reports", "figures");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "report_data.json"), "utf8"));
const TEAM = JSON.parse(fs.readFileSync(path.join(__dirname, "team.json"), "utf8"));
const R = D.runs, S = D.summary;
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const f3 = (x) => Number(x).toFixed(3);
const img = (n) => path.join(FIG, n);
const aspect = (n) => D.figs[n][1] / D.figs[n][0];

const THEME = {
  name: "Oral Clinic",
  headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B262C", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "EAF3F2",
    accent1: "0F4C5C", accent2: "E36414", accent3: "5FA8A0", accent4: "F2B880", accent5: "8A979E", accent6: "9B2335",
    hlink: "0F4C5C", folHlink: "5FA8A0" },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Leakage-Aware Deep Learning for Oral Disease Classification";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 8.8, h: 1.6, fontSize: 36, bold: true,
      color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", margin: 0 }, text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 0.9, fontSize: 16,
      color: C.background2, fontFace: THEME.bodyFontFace, valign: "top", margin: 0 }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9.0, h: 0.75, fontSize: 30, bold: true,
      color: C.text2, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "Title" } },
    { text: { text: "Oral Disease Classification", options: { x: 0.5, y: 5.25, w: 5, h: 0.25, fontSize: 9,
      color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: HEX.accent5, align: "right" },
});

const T = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, fontFace: THEME.bodyFontFace,
  color: C.text1, fontSize: 14, valign: "top", ...o });
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill } });
}
function stat(slide, x, y, w, big, label, color = C.accent1) {
  T(slide, big, { x, y, w, h: 0.75, fontSize: 40, bold: true, color, fontFace: THEME.headFontFace, valign: "bottom" });
  T(slide, label, { x, y: y + 0.8, w, h: 0.85, fontSize: 12, color: C.text1 });
}
function circleNum(slide, x, y, n, color = C.accent2) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color }, line: { color } });
  T(slide, String(n), { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
}

const main = ["simple_cnn_group", "efficientnet_b0_group", "resnet50_group", "convnext_tiny_group", "vit_small_group"];
const NICE = { simple_cnn: "SimpleCNN (scratch)", resnet50: "ResNet-50", efficientnet_b0: "EfficientNet-B0",
  convnext_tiny: "ConvNeXt-Tiny", vit_small: "ViT-Small/16" };
const best = main.reduce((a, b) => (R[b].test_macro_f1 > R[a].test_macro_f1 ? b : a));
const eR = R.efficientnet_b0_random, eG = R.efficientnet_b0_group;
const files = S.files_in_archive_folders, uniq = S.after_exact_duplicate_removal;
const pc = S.per_class;
const estPhotos = Math.round((pc.Caries.originals + pc.Mouth_Ulcer.originals + pc.Tooth_Discoloration.originals +
  (pc.Calculus.images + pc.Gingivitis.images + pc.Hypodontia.images) / 9) / 10) * 10;
const nTest = Object.values(D.split_table).reduce((a, r) => a + r.test, 0);
const nTestGroups = Object.values(S.group_split_groups).reduce((a, r) => a + r.test, 0);
const gap = (100 * (eR.test_acc - eG.test_acc)).toFixed(1);

// 1 ---------------------------------------------------------------- title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Leakage-Aware Deep Learning for Oral Disease Classification", { placeholder: "title" });
s.addText(`Six-class classification of intra-oral photographs · ${TEAM.team} · ${TEAM.course} · ${TEAM.date}`, { placeholder: "body" });
s.addImage({ path: img("eda_duplicate_group.png"), x: 0.6, y: 4.2, w: 8.8, h: 8.8 * aspect("eda_duplicate_group.png"), altText: "An oral photo and its augmented copies" });
s.addNotes("Welcome. We present our final project: classifying six oral diseases from photographs, and why the obvious approach on this dataset gives misleading results.");

// 2 ---------------------------------------------------------------- problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Problem and goal", { placeholder: "title" });
T(s, [
  { text: "Why", options: { bold: true, color: C.accent2, breakLine: true, fontSize: 16 } },
  { text: "Oral diseases are among the most common conditions worldwide, but many people rarely see a dentist. Photo-based screening could help with triage.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Task", options: { bold: true, color: C.accent2, breakLine: true, fontSize: 16 } },
  { text: "Classify an intra-oral photo into 6 classes: Calculus, Caries, Gingivitis, Hypodontia, Mouth Ulcer, Tooth Discoloration.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Question", options: { bold: true, color: C.accent2, breakLine: true, fontSize: 16 } },
  { text: `A naive random split gives ${pct(R.efficientnet_b0_random.test_acc)} accuracy on this Kaggle dataset. Does that measure diagnosis, or memorisation?` },
], { x: 0.5, y: 1.15, w: 4.3, h: 3.9, fontSize: 14 });
s.addImage({ path: img("eda_samples.png"), x: 5.3, y: 1.1, w: 3.95 / aspect("eda_samples.png"), h: 3.95,
  altText: "Random samples of the six classes" });
s.addNotes("Motivation, the task, and the key question we asked before trusting any number: is a near-perfect accuracy on this dataset real?");

// 3 ---------------------------------------------------------------- audit
pres.addSection({ title: "Data" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
s.addText("Data audit: far fewer photos than files", { placeholder: "title" });
const stats = [[files.toLocaleString(), "image files in the 6 class folders"],
  [uniq.toLocaleString(), `unique after removing ${(files - uniq).toLocaleString()} byte-identical copies`],
  [`~${estPhotos}`, `source photos in ${S.n_groups} groups; the rest are copies`],
  [String(S.grouping.cross_class_conflict_images), "images labelled both Calculus and Tooth Discoloration"]];
stats.forEach(([b, l], i) => {
  card(s, 0.5 + i * 2.3, 1.15, 2.1, 1.75);
  stat(s, 0.65 + i * 2.3, 1.15, 1.85, b, l, i === 2 ? C.accent2 : C.accent1);
});
const dg = "eda_duplicate_group.png";
s.addImage({ path: img(dg), x: 0.5, y: 3.15, w: 9.0, h: 9.0 * aspect(dg), altText: "An original and its augmented copies" });
T(s, "One group: an original photo + augmented copies (rotation, shear, zoom, flips). All share the same resolution.", { x: 0.5, y: 3.15 + 9.0 * aspect(dg) + 0.08, w: 9, h: 0.3, fontSize: 11, color: C.accent5, italic: true });
s.addNotes(`The archive looks large but: ${files - uniq} files are exact duplicates, and most of the rest are augmented copies made by the author before publishing. We estimate fewer than a thousand real photos.`);

// 4 ---------------------------------------------------------------- pipeline
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
s.addText("Our leakage-free split", { placeholder: "title" });
const steps = [["Clean", "MD5 de-duplication, unreadable files removed"],
  ["Group", "Same (class, width, height) = 1 original + its copies. Augmentation keeps the resolution"],
  ["Refine", "DINOv2 embeddings: attach unmatched copies, merge near-identical photos, drop label conflicts"],
  ["Split", "By group, ≈70/15/15 per class; no photo or copy appears in two splits (asserted in code)"]];
steps.forEach(([h, d], i) => {
  const x = 0.5 + i * 2.3;
  card(s, x, 1.2, 2.1, 2.15);
  circleNum(s, x + 0.15, 1.35, i + 1, C.accent1);
  T(s, h, { x: x + 0.65, y: 1.37, w: 1.4, h: 0.4, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
  T(s, d, { x: x + 0.15, y: 1.9, w: 1.85, h: 1.4, fontSize: 12 });
  if (i < 3) s.addShape(pres.shapes.CHEVRON, { x: x + 2.13, y: 2.12, w: 0.14, h: 0.3, fill: { color: HEX.accent3 }, line: { color: HEX.accent3 } });
});
card(s, 0.5, 3.6, 9.0, 1.4, "FCEBDD");
T(s, "100%", { x: 0.7, y: 3.7, w: 1.9, h: 1.2, fontSize: 44, bold: true, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
T(s, [{ text: "of val/test images have a near-copy in train under a naive random split.", options: { bold: true, breakLine: true } },
  { text: `With our group split this is 0%. The test set has ${nTest.toLocaleString()} images from ${nTestGroups} independent groups.` }],
{ x: 2.7, y: 3.75, w: 6.6, h: 1.1, fontSize: 15, valign: "middle" });
s.addNotes("Embedding similarity and ORB matching alone could not reliably link heavily sheared copies to their originals. The resolution rule is simple, transparent and verifiable.");

// 5 ---------------------------------------------------------------- models
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Models and training recipe", { placeholder: "title" });
const mrows = [["Model", "Pre-training", "Params"],
  ...["simple_cnn", "resnet50", "efficientnet_b0", "convnext_tiny", "vit_small"].map((m) => [NICE[m],
    m === "simple_cnn" ? "none" : m === "convnext_tiny" ? "ImageNet-22k" : m === "vit_small" ? "ImageNet-21k" : "ImageNet-1k",
    `${R[m + "_group"].params_m.toFixed(1)} M`])];
s.addTable(mrows.map((r, i) => r.map((c, j) => ({ text: c, options: {
  bold: i === 0, color: i === 0 ? HEX.lt1 : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? HEX.lt2 : HEX.lt1) },
  align: j === 2 ? "right" : "left", fontSize: 13, fontFace: THEME.bodyFontFace } }))),
{ x: 0.5, y: 1.2, w: 4.6, colW: [1.9, 1.7, 1.0], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DDDC" } });
const recipe = [["Input", "224×224, RandomResizedCrop, flip, ±15° rotation, colour jitter, random erasing"],
  ["Loss", "class-weighted cross-entropy, label smoothing 0.1"],
  ["Optimiser", "AdamW, warm-up + cosine; backbone LR = head LR / 10"],
  ["Training", "AMP, batch 32, ≤15 epochs, early stopping on val macro-F1"],
  ["Metrics", "macro-F1 (imbalance), accuracy, AUC, group-level scores"]];
recipe.forEach(([h, d], i) => {
  const y = 1.2 + i * 0.74;
  circleNum(s, 5.5, y + 0.05, i + 1, C.accent3);
  T(s, h, { x: 6.05, y, w: 3.45, h: 0.28, fontSize: 13, bold: true, color: C.text2 });
  T(s, d, { x: 6.05, y: y + 0.28, w: 3.45, h: 0.45, fontSize: 11.5 });
});
s.addNotes("Same recipe for every model so the comparison is fair. Single RTX 4050 laptop GPU, about 8–10 minutes per pretrained model.");

// 6 ---------------------------------------------------------------- results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Results on unseen photos", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Macro-F1", labels: main.map((n) => NICE[R[n].model]), values: main.map((n) => +R[n].test_macro_f1.toFixed(3)) },
  { name: "Accuracy", labels: main.map((n) => NICE[R[n].model]), values: main.map((n) => +R[n].test_acc.toFixed(3)) },
], {
  x: 0.4, y: 1.1, w: 5.9, h: 4.0, barDir: "bar", barGapWidthPct: 60,
  chartColors: [HEX.accent1, HEX.accent3], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt",
  valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  showTitle: true, title: `Test set (${nTest.toLocaleString()} images, ${nTestGroups} groups)`, titleFontSize: 12, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
});
card(s, 6.6, 1.2, 2.9, 1.75);
stat(s, 6.75, 1.2, 2.6, pct(R[best].test_acc), `accuracy, ${NICE[R[best].model]} (macro-F1 ${f3(R[best].test_macro_f1)})`, C.accent1);
T(s, [{ text: "Pretrained ≫ scratch: ", options: { bold: true } }, { text: `+${(100 * (R[best].test_macro_f1 - R.simple_cnn_group.test_macro_f1)).toFixed(0)} F1 points.`, options: { breakLine: true, paraSpaceAfter: 6 } },
  { text: "Top 3 within noise: ", options: { bold: true } }, { text: `at group level ResNet-50 is best (${pct(R.resnet50_group.test_group_acc)}); 1 group ≈ ${(100 / nTestGroups).toFixed(1)} points.` }],
{ x: 6.6, y: 3.15, w: 2.9, h: 1.9, fontSize: 13 });
s.addNotes("ViT-Small and ConvNeXt-Tiny lead at image level, ResNet-50 at group level. With 114 test groups the gaps between the top three are within noise. The clear message: pretraining matters a lot.");

// 7 ---------------------------------------------------------------- leakage ablation
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Ablation: leakage inflates accuracy", { placeholder: "title" });
card(s, 0.5, 1.2, 2.7, 2.0, "FCEBDD");
stat(s, 0.7, 1.25, 2.4, pct(eR.test_acc), "random split (naive): looks state-of-the-art", C.accent2);
card(s, 3.4, 1.2, 2.7, 2.0);
stat(s, 3.6, 1.25, 2.4, pct(eG.test_acc), "group split (ours): same model, same recipe", C.accent1);
T(s, [{ text: `−${gap} points`, options: { bold: true, fontSize: 22, color: C.accent2, breakLine: true } },
  { text: "is memorisation of near-duplicates, not diagnostic skill. Scores from a random split are not meaningful on this dataset." }],
{ x: 0.5, y: 3.45, w: 5.6, h: 1.5, fontSize: 14 });
const abl = [["Random split", "efficientnet_b0_random"], ["Group split", "efficientnet_b0_group"], ["No online aug.", "efficientnet_b0_noaug"], ["No pre-training", "efficientnet_b0_scratch"]];
s.addChart(pres.charts.BAR, [{ name: "Test macro-F1", labels: abl.map((a) => a[0]), values: abl.map((a) => +R[a[1]].test_macro_f1.toFixed(3)) }], {
  x: 6.3, y: 1.1, w: 3.3, h: 3.9, barDir: "bar", chartColors: [HEX.accent2, HEX.accent1, HEX.accent3, HEX.accent5], barGapWidthPct: 50,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
  valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.15, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  showLegend: false, showTitle: true, title: "EfficientNet-B0 macro-F1", titleFontSize: 12, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
});
s.addNotes("Same EfficientNet-B0, same hyper-parameters; only the split changes. Pretraining is the most valuable ingredient; online augmentation brought no measurable gain (see the seed study in the report).");

// 8 ---------------------------------------------------------------- per class
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Where the model fails", { placeholder: "title" });
const cm = `cm_${best}.png`;
s.addImage({ path: img(cm), x: 0.4, y: 1.15, w: 6.0, h: 6.0 * aspect(cm), altText: "Confusion matrix of the best model" });
const rep = D.reports[best];
T(s, [
  { text: "Easy", options: { bold: true, color: C.accent1, breakLine: true } },
  { text: `Mouth Ulcer F1 ${f3(rep.Mouth_Ulcer["f1-score"])}; Hypodontia ${f3(rep.Hypodontia["f1-score"])}`, options: { breakLine: true, paraSpaceAfter: 8 } },
  { text: "Confused", options: { bold: true, color: C.accent2, breakLine: true } },
  { text: "Caries ↔ Discoloration: both are brown areas on teeth", options: { breakLine: true, paraSpaceAfter: 8 } },
  { text: "Hardest", options: { bold: true, color: C.accent6, breakLine: true } },
  { text: `Calculus (F1 ${f3(rep.Calculus["f1-score"])}) ↔ Gingivitis (${f3(rep.Gingivitis["f1-score"])}): tartar and gum inflammation usually co-occur, but each photo has only one label` },
], { x: 6.6, y: 1.2, w: 2.9, h: 3.8, fontSize: 13 });
const eg = `errors_${best}.png`;
s.addImage({ path: img(eg), x: 0.4, y: 1.55 + 6.0 * aspect(cm), w: 3.4, h: 3.4 * aspect(eg), altText: "Most confident errors" });
T(s, "Most confident errors: copies of one or two Gingivitis collages with visible calculus.", { x: 3.95, y: 1.6 + 6.0 * aspect(cm), w: 2.45, h: 1.0, fontSize: 11, color: C.text1 });
T(s, `Confusion matrix of ${NICE[R[best].model]} on the test set (left: counts, right: recall).`, { x: 0.4, y: 1.2 + 6.0 * aspect(cm) + 0.05, w: 6.0, h: 0.3, fontSize: 10, italic: true, color: C.accent5 });
s.addNotes("Most of the confident errors come from one or two Gingivitis before/after collages with visible calculus, and their augmented copies. This is why we also report group-level metrics.");

// 9 ---------------------------------------------------------------- Grad-CAM + demo
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("What the model looks at", { placeholder: "title" });
const gc = "gradcam_slide.png";
s.addImage({ path: img(gc), x: 0.4, y: 1.1, w: 6.0, h: 6.0 * aspect(gc), altText: "Grad-CAM heat-maps of ConvNeXt-Tiny" });
T(s, "Grad-CAM, ConvNeXt-Tiny, correctly classified test images.", { x: 0.4, y: 1.1 + 6.0 * aspect(gc) + 0.05, w: 6.0, h: 0.3, fontSize: 10, italic: true, color: C.accent5 });
T(s, [
  { text: "Mostly on the lesion: ", options: { bold: true } }, { text: "cavities, ulcer, stains.", options: { breakLine: true, paraSpaceAfter: 8 } },
  { text: "Sometimes on shortcuts: ", options: { bold: true } }, { text: "image borders, collage separators, augmentation artefacts.", options: { breakLine: true, paraSpaceAfter: 8 } },
  { text: "Live demo: ", options: { bold: true } }, { text: "python main.py demo starts a Gradio app (upload a photo, see probabilities and a heat-map)." },
], { x: 6.6, y: 1.2, w: 2.9, h: 3.8, fontSize: 13 });
s.addNotes("Show the Gradio demo here if time allows. Caution: this is an educational prototype, not a medical device.");

// 10 ---------------------------------------------------------------- conclusion + team
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
s.addText("Conclusions and team contributions", { placeholder: "title" });
T(s, [
  { text: "Takeaways", options: { bold: true, color: C.accent2, fontSize: 15, breakLine: true } },
  { text: `Random split overstates accuracy by ${gap} points.`, options: { bullet: true, breakLine: true } },
  { text: "Honest result: ≈82% accuracy, 0.75 macro-F1.", options: { bullet: true, breakLine: true } },
  { text: "Pretraining matters most; Calculus vs. Gingivitis is hardest.", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: "Next steps", options: { bold: true, color: C.accent2, fontSize: 15, breakLine: true } },
  { text: "Group k-fold CV, multi-label annotation, more real photos.", options: { bullet: true } },
], { x: 0.5, y: 1.2, w: 3.6, h: 3.8, fontSize: 13, paraSpaceAfter: 4 });
const trow = [["Member", "Main contributions"], ...TEAM.members.map((m) => [m.name, m.role])];
s.addTable(trow.map((r, i) => r.map((c) => ({ text: c, options: {
  bold: i === 0, color: i === 0 ? HEX.lt1 : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? HEX.lt2 : HEX.lt1) },
  fontSize: 12, fontFace: THEME.bodyFontFace, valign: "middle" } }))),
{ x: 4.4, y: 1.2, w: 5.1, colW: [2.3, 2.8], rowH: 0.5, border: { type: "solid", pt: 0.5, color: "D5DDDC" } });
T(s, "Thank you! Questions?", { x: 4.4, y: 4.4, w: 5.1, h: 0.5, fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace, align: "right", valign: "middle" });
s.addNotes("Summarise the three takeaways, then introduce each member's role. Detailed contributions are in the report, section 8.");

const out = path.join(ROOT, "reports", "Oral_Disease_Classification_Slides.pptx");
pres.writeFile({ fileName: out }).then(async () => { await applyTheme(out, THEME); console.log("written", out); });
