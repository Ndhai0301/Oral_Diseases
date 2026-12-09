// Builds reports/Oral_Disease_Classification_Report.docx from report_data.json + figures.
// Usage: node build_report.js   (run export_data.py first)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber, TableOfContents,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "reports", "figures");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "report_data.json"), "utf8"));
const R = D.runs, S = D.summary;
const TEAM = JSON.parse(fs.readFileSync(path.join(__dirname, "team.json"), "utf8"));

const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const f3 = (x) => Number(x).toFixed(3);
const CLASSES = ["Calculus", "Caries", "Gingivitis", "Hypodontia", "Mouth_Ulcer", "Tooth_Discoloration"];
const NICE = { Calculus: "Calculus", Caries: "Caries", Gingivitis: "Gingivitis", Hypodontia: "Hypodontia",
  Mouth_Ulcer: "Mouth Ulcer", Tooth_Discoloration: "Tooth Discoloration" };
const MODEL_NICE = { simple_cnn: "SimpleCNN (ours, scratch)", resnet50: "ResNet-50", efficientnet_b0: "EfficientNet-B0",
  convnext_tiny: "ConvNeXt-Tiny", vit_small: "ViT-Small/16" };

// ------------------------------------------------------------------ helpers
const FONT = "Arial";
const CONTENT_W = 9026; // A4 width 11906 - 2 * 1440 margins (DXA)

function runs(text, base = {}) {
  // **bold** and *italic* inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 },
  alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text),
  spacing: { after: 60, line: 264 } });
const N = (text) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(text),
  spacing: { after: 60, line: 264 } });

let figNo = 0, tabNo = 0;
function figure(name, widthIn, caption) {
  const [w, h] = D.figs[name];
  const width = widthIn * 96, height = Math.round(width * h / w);
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(FIG, name)),
        transformation: { width, height },
        altText: { title: `Figure ${figNo}`, description: caption, name: name } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: runs(`**Figure ${figNo}.** ${caption}`, { size: 18, color: "444444" }) }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, caption, opts = {}) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (txt, w, isHead, shade, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: isHead ? { fill: "1F4E5F", type: ShadingType.CLEAR, color: "auto" }
      : shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: align || AlignmentType.LEFT,
      children: runs(String(txt), { size: 18, color: isHead ? "FFFFFF" : "000000", bold: isHead || undefined }) })],
  });
  const numeric = (i) => i > 0 && (opts.numericFrom === undefined || i >= opts.numericFrom);
  return [
    new Paragraph({ spacing: { before: 160, after: 80 }, keepNext: true,
      children: runs(`**Table ${tabNo}.** ${caption}`, { size: 18, color: "444444" }) }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, null,
          numeric(i) ? AlignmentType.RIGHT : AlignmentType.LEFT)) }),
        ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false,
          (opts.highlight && opts.highlight(ri)) ? "E2F0D9" : (ri % 2 ? "F5F7F8" : null),
          numeric(i) ? AlignmentType.RIGHT : AlignmentType.LEFT)) })),
      ],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ------------------------------------------------------------------ numbers
const g = (n) => R[n];
const main = ["simple_cnn_group", "resnet50_group", "efficientnet_b0_group", "convnext_tiny_group", "vit_small_group"];
const bestImg = main.reduce((a, b) => (R[b].test_macro_f1 > R[a].test_macro_f1 ? b : a));
const bestGrp = main.reduce((a, b) => (R[b].test_group_macro_f1 > R[a].test_group_macro_f1 ? b : a));
const eRand = g("efficientnet_b0_random"), eGrp = g("efficientnet_b0_group"), eScr = g("efficientnet_b0_scratch"),
  eNo = g("efficientnet_b0_noaug");
const files = S.files_in_archive_folders, uniq = S.after_exact_duplicate_removal, kept = S.after_label_conflict_removal;
const pc = S.per_class;
const repBest = D.reports[bestImg];
const totalTest = Object.values(D.split_table).reduce((a, r) => a + r.test, 0);
const nTestGroups = Object.values(S.group_split_groups).reduce((a, r) => a + r.test, 0);
const estPhotos = Math.round((pc.Caries.originals + pc.Mouth_Ulcer.originals + pc.Tooth_Discoloration.originals + (pc.Calculus.images + pc.Gingivitis.images + pc.Hypodontia.images) / 9) / 10) * 10;
const seedA = D.seed["efficientnet_b0_group"], seedN = D.seed["efficientnet_b0_noaug"];

// ------------------------------------------------------------------ content
const C = [];

// Title page
C.push(new Paragraph({ spacing: { before: 2400, after: 120 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "DEEP LEARNING: FINAL PROJECT REPORT", size: 22, color: "1F4E5F", bold: true })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, heading: HeadingLevel.TITLE,
  children: [new TextRun("Leakage-Aware Deep Learning for Oral Disease Classification from Intra-oral Photographs")] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
  children: [new TextRun({ text: "Six-class image classification on the Kaggle Oral Diseases dataset", italics: true, size: 24 })] }));
C.push(...table(["Member", "Student ID", "Role"],
  TEAM.members.map((m) => [m.name, m.id, m.role]), [4000, 2200, 2826], "Team members."));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 400 },
  children: [new TextRun({ text: `${TEAM.course} | ${TEAM.instructor} | ${TEAM.date}`, size: 20 })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: `Source code: ${TEAM.repo}`, size: 20 })] }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// Abstract + TOC
C.push(H1("Abstract"));
C.push(P(`We study six-class classification of intra-oral photographs (Calculus, Caries, Gingivitis, Hypodontia, Mouth Ulcer, Tooth Discoloration) using the public Kaggle *Oral Diseases* dataset. A careful audit shows that the dataset cannot be used as it is. Of its ${files.toLocaleString()} class-folder images, ${(files - uniq).toLocaleString()} (${pct((files - uniq) / files)}) are byte-identical copies. Most of the rest are offline-augmented variants (rotation, shear, zoom, flips) of fewer than a thousand source photographs (about ${estPhotos} by our estimate). With the usual random split, **100%** of validation and test images have a near-copy in the training set. We propose a simple and verifiable grouping rule: the author's augmentation keeps the image resolution, so an original and its copies share *(class, width, height)*. We refine the groups with DINOv2 embeddings and split the data by group. On this leakage-free split we compare a CNN trained from scratch with four ImageNet-pretrained backbones (ResNet-50, EfficientNet-B0, ConvNeXt-Tiny, ViT-Small). The best model, ${MODEL_NICE[R[bestImg].model]}, reaches **${pct(R[bestImg].test_acc)} accuracy and ${f3(R[bestImg].test_macro_f1)} macro-F1** on unseen photographs. The same EfficientNet-B0 recipe scores ${pct(eRand.test_acc)} on a random split but only ${pct(eGrp.test_acc)} on ours: leakage inflates accuracy by **${(100 * (eRand.test_acc - eGrp.test_acc)).toFixed(1)} points**. ImageNet pretraining is the most useful ingredient. The hardest distinction is Calculus vs. Gingivitis, two conditions that often appear together. Grad-CAM shows that the convolutional models mostly attend to the lesions.`));
C.push(new Paragraph({ spacing: { before: 200 }, children: [new TextRun({ text: "Table of contents", bold: true, size: 28, font: FONT })] }));
C.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
C.push(new Paragraph({ children: [new TextRun({ text: "(Right-click → Update Field in Word to refresh page numbers.)", italics: true, size: 18, color: "777777" })] }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// 1 Introduction
C.push(H1("1. Introduction"));
C.push(P("Oral diseases such as dental caries, periodontal disease and oral mucosal lesions are among the most common health conditions worldwide. Many people, especially in low-resource settings, rarely see a dentist. Automatic screening from ordinary photographs taken with a phone camera could help to triage patients and to raise awareness. Deep convolutional networks and vision transformers are now standard tools for such image-based screening tasks."));
C.push(P("Our goal is to build and evaluate a classifier that assigns an intra-oral photograph to one of six conditions. With a standard random train/test split, accuracies close to 100% are easy to reach on this Kaggle dataset; our own baseline gets " + pct(eRand.test_acc) + ". Our first task was therefore to check whether such numbers measure generalisation to new patients and photographs, or only memorisation. Our contributions are:"));
C.push(N("**A data audit** of the Oral Diseases dataset. We quantify exact duplicates, offline augmentation and cross-class label conflicts."));
C.push(N("**A leakage-free split.** It uses a simple resolution-based grouping rule, refined with self-supervised DINOv2 embeddings, and the code can reproduce it exactly."));
C.push(N("**A benchmark** of five architectures (a CNN from scratch, ResNet-50, EfficientNet-B0, ConvNeXt-Tiny, ViT-Small) with a common training recipe, evaluated with accuracy, macro-F1, ROC-AUC and group-level metrics."));
C.push(N("**Ablations** that measure the effect of data leakage, ImageNet pretraining and online augmentation. We also analyse errors and Grad-CAM explanations, and provide an interactive Gradio demo."));

// 2 Related work
C.push(H1("2. Background and related work"));
C.push(H2("2.1 Architectures"));
C.push(P("**ResNet** [1] introduced residual connections, which made it possible to train very deep CNNs; ResNet-50 remains a strong transfer-learning baseline. **EfficientNet** [2] scales depth, width and resolution jointly with a compound coefficient. Its B0 variant has only 4 M parameters. **ConvNeXt** [3] modernises the ResNet design with ideas borrowed from transformers (large 7×7 depth-wise kernels, LayerNorm, GELU, fewer activations). **Vision Transformers (ViT)** [4] split an image into 16×16 patches and process the patch sequence with self-attention. They need large-scale pre-training, which is why we use the AugReg ImageNet-21k weights [5]. All pretrained weights come from the *timm* library [14]."));
C.push(H2("2.2 Transfer learning and self-supervised features"));
C.push(P("Medical image datasets are small, so fine-tuning networks pre-trained on ImageNet [13] is the default strategy. We also use **DINOv2** [6], a self-supervised ViT whose features capture visual similarity well. We do not use it to classify. We use it to find near-duplicate images."));
C.push(H2("2.3 Data leakage"));
C.push(P("Leakage happens when information about the test data reaches the training process [11]. Kapoor and Narayanan [12] list it as a main cause of the reproducibility crisis in ML-based science. Roberts et al. [15] reviewed COVID-19 imaging models and found that none was ready for clinical use; duplicated data and \"Frankenstein\" datasets (datasets assembled from other datasets) were among the main pitfalls. In medical imaging the standard remedy is to split by patient. When patient IDs are missing, as here, groups of near-duplicate images play the same role."));
C.push(H2("2.4 Explainability"));
C.push(P("**Grad-CAM** [7] weights the feature maps of a convolutional layer by the gradient of the class score. This produces a coarse heat-map of the regions that support a prediction. We use it to check whether the models look at lesions or at artefacts."));

// 3 Dataset
C.push(H1("3. Dataset and exploratory analysis"));
C.push(H2("3.1 Source and structure"));
C.push(P(`The *Oral Diseases* dataset (Kaggle, Salman Sajid, v3 2024) [16] is a 235 MB archive with ${(15373).toLocaleString()} files. They are organised by class, but each class uses a different folder layout. Caries, Mouth Ulcer and Tooth Discoloration have separate *original* and *augmented* folders. Calculus, Gingivitis and Hypodontia have one folder that mixes both. The archive also contains a YOLO detection subset for four classes, but its configuration is inconsistent (*nc: 1* with four class names). We therefore treat the problem as image classification and leave detection aside. Images are RGB JPEGs, mostly 612 px wide, with many different heights.`));
C.push(...figure("eda_samples.png", 5.6, "Random samples from each class. Several images show the stretched borders or black corners produced by offline rotation and shear augmentation."));
C.push(H2("3.2 Audit findings"));
C.push(P(`**Exact duplicates.** MD5 hashing shows that ${(files - uniq).toLocaleString()} of the ${files.toLocaleString()} class-folder images are byte-identical copies, leaving ${uniq.toLocaleString()} unique files. In Calculus, for example, ${pc.Calculus.images} of 1,296 files are unique.`));
C.push(P("**Offline augmentation keeps the resolution.** In the folders where originals are known, almost every augmented image has exactly the same width and height as one or a few originals. In the mixed folders every resolution occurs about 9 times (one photo and eight augmented copies) and *never only once*. A group of identical resolution is therefore a reliable proxy for \"one source photograph\" (Figure 2)."));
C.push(...figure("eda_duplicate_group.png", 6.3, "One group: an original Tooth Discoloration photo and its offline-augmented copies. All have the same resolution (612×459 px)."));
C.push(P(`**Label conflicts.** The same photograph appears in both the Calculus and Tooth Discoloration folders (DINOv2 cosine similarity ≥ 0.98). We removed these ${S.grouping.cross_class_conflict_images} conflicting images.`));
C.push(P(`**Few independent photos.** After grouping, the ${kept.toLocaleString()} images form only **${S.n_groups} groups** (Table 2, Figure 3). A group holds one or more source photographs with their copies. We estimate about ${estPhotos} source photographs in total, and Calculus has only about ${Math.round(pc.Calculus.images / 9)}. The model effectively learns from hundreds of photographs, not from ten thousand.`));
C.push(...table(["Class", "Images (unique)", "Groups", "Known originals", "Train / Val / Test images"],
  CLASSES.map((c) => [NICE[c], pc[c].images.toLocaleString(), pc[c].groups, pc[c].originals || "n/a (mixed)",
    `${D.split_table[c].train} / ${D.split_table[c].val} / ${D.split_table[c].test}`]),
  [2200, 1500, 1100, 1700, 2526], "Per-class statistics after cleaning, and the leakage-free split."));
C.push(...figure("eda_class_distribution.png", 6.3, "Left: images per class by folder type. Right: images vs. near-duplicate groups. Large image counts hide far fewer distinct photographs."));
C.push(...figure("eda_tsne.png", 4.3, "t-SNE of DINOv2 features. Each tight clump is an original with its augmented copies. Mouth Ulcer and Hypodontia separate well, while Calculus and Gingivitis overlap."));

// 4 Method
C.push(H1("4. Methodology"));
C.push(H2("4.1 Cleaning and near-duplicate grouping"));
C.push(P("The pipeline is implemented in *src/prepare_data.py* and runs in about five minutes on a laptop GPU:"));
C.push(N("Index all images of the six classes and remove unreadable files and MD5 duplicates."));
C.push(N("Embed every image with a frozen DINOv2 ViT-S/14 [6]. To make the features flip-invariant, average them over the image and its three flipped versions, then L2-normalise."));
C.push(N(`Form groups with a union-find structure. (a) Images with the same *(class, width, height)* are joined (${S.grouping.size_buckets} buckets). (b) The ${S.grouping.augmented_without_size_match} augmented images whose size matches no original join the bucket of their most similar original. (c) Buckets that contain near-identical images (cosine ≥ 0.98, e.g. the same photo saved at two resolutions) are merged.`));
C.push(N("Remove images whose near-identical copy carries a different label."));
C.push(P("We first tried pure embedding-based clustering, then ORB keypoint matching with RANSAC. Neither separated an augmented copy from other photos of the same class reliably. With embeddings, the median similarity of an augmented copy to the best-matching original was 0.87, against 0.83 for the second-best one. ORB with RANSAC verification recovered only about 40% of the known original–copy pairs. Strong shear and edge filling change the appearance too much. The resolution rule is simpler, transparent and easy to check, so we adopted it."));
C.push(H2("4.2 Splitting protocol"));
C.push(P(`For every class, groups are shuffled (seed 42) and assigned to test and then validation until each holds about 15% of the class's images; the remaining groups form the training set. Eighteen very large resolution buckets (more than 60 images each) hold 39% of the images. They correspond to common web sizes such as 612×408 and 275×183 px, which many different photos share. These buckets always stay in training, so that val/test consist of many small, independent groups. The final split has ${Object.values(D.split_table).reduce((a, r) => a + r.train, 0).toLocaleString()} / ${Object.values(D.split_table).reduce((a, r) => a + r.val, 0).toLocaleString()} / ${totalTest.toLocaleString()} images. The test set contains ${nTestGroups} groups. No group crosses splits, and the code asserts this. For the leakage ablation we also build a conventional stratified *random* image-level split with the same proportions. There, **100%** of val/test images share a group with a training image.`));
C.push(H2("4.3 Models"));
C.push(...table(["Model", "Pre-training", "Params (M)", "Notes"],
  [["SimpleCNN (ours)", "none", f3(R.simple_cnn_group.params_m).slice(0, -1), "5 VGG-style blocks (2× conv3×3-BN-ReLU + max-pool), 32→512 channels, GAP, dropout 0.3"],
   ["ResNet-50 [1]", "ImageNet-1k (timm a1)", f3(R.resnet50_group.params_m).slice(0, -1), "bottleneck residual CNN"],
   ["EfficientNet-B0 [2]", "ImageNet-1k (RandAugment)", f3(R.efficientnet_b0_group.params_m).slice(0, -1), "MBConv + squeeze-excitation, compound scaling"],
   ["ConvNeXt-Tiny [3]", "ImageNet-22k → 1k", f3(R.convnext_tiny_group.params_m).slice(0, -1), "modernised CNN, 7×7 depth-wise conv, LayerNorm"],
   ["ViT-Small/16 [4,5]", "ImageNet-21k → 1k (AugReg)", f3(R.vit_small_group.params_m).slice(0, -1), "12-layer transformer on 196 patches of 16×16 px"]],
  [2100, 2200, 1100, 3626], "Architectures compared. The classifier head is replaced by a 6-way linear layer.", { numericFrom: 2 }));
C.push(H2("4.4 Training setup"));
C.push(P("All models share one recipe (*src/train.py*), so that the comparison is fair:"));
C.push(B("Input 224×224, ImageNet normalisation. **Online augmentation:** RandomResizedCrop (scale 0.6–1), horizontal flip, ±15° rotation, colour jitter and random erasing."));
C.push(B("**Loss:** cross-entropy with label smoothing 0.1 [10] and inverse-frequency class weights (to compensate for the class imbalance)."));
C.push(B("**Optimiser:** AdamW [8] (weight decay 0.05). The learning rate is 1e-3 for the head (5e-4 for ConvNeXt/ViT) and **10× lower for the pretrained backbone**. Schedule: one epoch of linear warm-up, then cosine decay [9]. Gradient clipping at norm 5."));
C.push(B("Batch size 32, mixed-precision training [17] and at most 15 epochs (30 for models trained from scratch). Early stopping with patience 5 (8) keeps the checkpoint with the best **validation macro-F1**."));
C.push(B("Hardware: one NVIDIA RTX 4050 Laptop GPU (6 GB), PyTorch 2 [18]. A pretrained model trains in about 8–10 minutes."));
C.push(H2("4.5 Evaluation metrics"));
C.push(P("The classes are imbalanced (Calculus has 6× fewer images than Mouth Ulcer), so our main metric is **macro-F1**, the unweighted mean of per-class F1. We also report accuracy, macro one-vs-rest ROC-AUC and inference time. The test set includes the augmented copies of each test photograph, which makes errors correlated. We therefore also report **group-level** scores: we average the predicted probabilities over all images of a group and score each of the test groups once."));

// 5 Results
C.push(H1("5. Experiments and results"));
C.push(H2("5.1 Model comparison"));
const order = [...main].sort((a, b) => R[b].test_macro_f1 - R[a].test_macro_f1);
C.push(...table(["Model", "Val F1", "Test acc.", "Test macro-F1", "Test AUC", "Group-level acc.", "Group-level F1", "ms / img"],
  order.map((n) => [MODEL_NICE[R[n].model], f3(R[n].best_val_macro_f1), pct(R[n].test_acc), f3(R[n].test_macro_f1),
    f3(R[n].test_auc), pct(R[n].test_group_acc), f3(R[n].test_group_macro_f1), Number(R[n].ms_per_image).toFixed(2)]),
  [2300, 850, 1000, 1150, 900, 1100, 1000, 726],
  `Results on the leakage-free test set (${totalTest.toLocaleString()} images, ${nTestGroups} groups). Single run, seed 42. Inference time is measured on the GPU with batch size 32, including data loading.`,
  { highlight: (ri) => ri === 0 }));
C.push(...figure("model_comparison.png", 5.0, "Test macro-F1 (bars) and accuracy (dots) on the leakage-free split."));
C.push(P(`Every pretrained network clearly beats the CNN trained from scratch (${f3(R.simple_cnn_group.test_macro_f1)} macro-F1). At image level the two modern architectures do best: ${MODEL_NICE[R[order[0]].model]} with ${f3(R[order[0]].test_macro_f1)} and ${MODEL_NICE[R[order[1]].model]} with ${f3(R[order[1]].test_macro_f1)}. ResNet-50 follows and EfficientNet-B0 comes last. At group level, however, ${MODEL_NICE[R[bestGrp].model]} is best (${pct(R[bestGrp].test_group_acc)} accuracy, ${f3(R[bestGrp].test_group_macro_f1)} macro-F1). The test set holds only ${nTestGroups} independent groups, so one group moves the group-level accuracy by about ${(100 / nTestGroups).toFixed(1)} points. Differences of 2–3 points between the pretrained models are therefore within noise. The robust conclusions are: (i) pretrained beats scratch by a large margin; (ii) the three larger pretrained backbones (ResNet-50, ConvNeXt-T, ViT-S) all reach roughly 0.72–0.76 image-level macro-F1 and 82–85% group-level accuracy.`));
C.push(...figure("training_curves.png", 6.3, "Training curves. Pretrained models fit the training set within 3–5 epochs, while validation F1 plateaus around 0.78–0.85. SimpleCNN learns slowly and its validation score is unstable. Validation loss is below training loss because training uses label smoothing and augmentation."));

C.push(H2("5.2 Per-class analysis"));
const prc = CLASSES.map((c) => [NICE[c], f3(repBest[c].precision), f3(repBest[c].recall), f3(repBest[c]["f1-score"]), repBest[c].support]);
C.push(...table(["Class", "Precision", "Recall", "F1", "Support"], prc, [2800, 1500, 1500, 1500, 1726],
  `Per-class results of the best model (${MODEL_NICE[R[bestImg].model]}) on the test set.`));
C.push(...figure(`cm_${bestImg}.png`, 6.3, `Confusion matrix of ${MODEL_NICE[R[bestImg].model]} (counts and row-normalised recall).`));
C.push(P(`Mouth Ulcer is almost solved (F1 ${f3(D.reports[bestImg].Mouth_Ulcer["f1-score"])}): ulcers look distinctive on soft tissue. Hypodontia, Caries and Tooth Discoloration reach F1 0.81–0.87. Their main confusion is Caries ↔ Tooth Discoloration: both show brown or dark areas on the teeth. **Calculus and Gingivitis are the hardest classes** (F1 ${f3(repBest.Calculus["f1-score"])} and ${f3(repBest.Gingivitis["f1-score"])}), and they are mostly confused with each other. This matches the clinical picture. Calculus (tartar) retains bacterial plaque and usually comes with gingival inflammation, so many photos show both conditions, but only one label is given. Calculus also has the fewest training photos (${S.group_split_groups.Calculus.train} groups).`));
C.push(...figure(`roc_${bestImg}.png`, 3.6, `One-vs-rest ROC curves of ${MODEL_NICE[R[bestImg].model]}.`));

C.push(H2("5.3 Ablation studies"));
const abl = [["efficientnet_b0_random", "Random image-level split (naive)"], ["efficientnet_b0_group", "Group split (ours), full recipe"],
  ["efficientnet_b0_noaug", "– without online augmentation"], ["efficientnet_b0_scratch", "– without ImageNet pre-training (30 ep.)"]];
C.push(...table(["EfficientNet-B0 setting", "Test acc.", "Test macro-F1", "Test AUC", "Group-level acc."],
  abl.map(([n, l]) => [l, pct(R[n].test_acc), f3(R[n].test_macro_f1), f3(R[n].test_auc), pct(R[n].test_group_acc)]),
  [3600, 1300, 1400, 1300, 1426], "Ablations with EfficientNet-B0 (seed 42). The random split is evaluated on its own (leaky) test set."));
C.push(P(`**Data leakage.** With identical hyper-parameters, the random split gives ${pct(eRand.test_acc)} accuracy, ${f3(eRand.test_macro_f1)} macro-F1 and an AUC of ${f3(eRand.test_auc)}. These numbers look state-of-the-art. On unseen photographs, the same model reaches only ${pct(eGrp.test_acc)}. The gap of **${(100 * (eRand.test_acc - eGrp.test_acc)).toFixed(1)} accuracy points** measures memorisation of near-duplicates, not diagnostic skill. This is the most important result of the project: **on this dataset, scores obtained with a random split are not meaningful.**`));
C.push(P(`**Pre-training.** Training EfficientNet-B0 from random initialisation, even for twice as many epochs, lowers macro-F1 from ${f3(eGrp.test_macro_f1)} to ${f3(eScr.test_macro_f1)}. With fewer than a thousand distinct photographs, ImageNet features are essential. Our own SimpleCNN reaches a similar level (${f3(R.simple_cnn_group.test_macro_f1)}).`));
let seedText = `**Online augmentation.** In the seed-42 run, removing online augmentation *raised* test macro-F1 (${f3(eNo.test_macro_f1)} vs. ${f3(eGrp.test_macro_f1)}).`;
if (seedA && seedN && seedA.test_acc_count >= 2 && seedN.test_acc_count >= 2) {
  const diff = seedN.test_macro_f1_mean - seedA.test_macro_f1_mean;
  const noise = Math.max(seedA.test_macro_f1_std, seedN.test_macro_f1_std);
  seedText += ` To test whether this is real we repeated both settings with ${seedA.test_acc_count} seeds. Macro-F1 is ${f3(seedA.test_macro_f1_mean)} ± ${f3(seedA.test_macro_f1_std)} with augmentation and ${f3(seedN.test_macro_f1_mean)} ± ${f3(seedN.test_macro_f1_std)} without it; group-level accuracy is ${pct(seedA.test_group_acc_mean)} vs. ${pct(seedN.test_group_acc_mean)}. ` +
    (Math.abs(diff) <= noise
      ? "The difference is within one standard deviation, so online augmentation brings no measurable benefit here."
      : diff > 0 ? "Training without online augmentation is consistently better here."
        : "Over several seeds, online augmentation does help on average.") +
    " A plausible reason is that the training set already consists mostly of heavily augmented copies; more random distortion mainly slows convergence within our 15-epoch budget.";
} else {
  seedText += " A plausible reason is that the training set already consists mostly of heavily augmented copies.";
}
C.push(P(seedText));
if (seedA && seedN) {
  C.push(...table(["Setting (EfficientNet-B0)", "Runs", "Test acc.", "Test macro-F1", "Group-level acc."],
    [["with online augmentation", seedA.test_acc_count, `${pct(seedA.test_acc_mean)} ± ${(100 * seedA.test_acc_std).toFixed(1)}`, `${f3(seedA.test_macro_f1_mean)} ± ${f3(seedA.test_macro_f1_std)}`, `${pct(seedA.test_group_acc_mean)} ± ${(100 * seedA.test_group_acc_std).toFixed(1)}`],
     ["without online augmentation", seedN.test_acc_count, `${pct(seedN.test_acc_mean)} ± ${(100 * seedN.test_acc_std).toFixed(1)}`, `${f3(seedN.test_macro_f1_mean)} ± ${f3(seedN.test_macro_f1_std)}`, `${pct(seedN.test_group_acc_mean)} ± ${(100 * seedN.test_group_acc_std).toFixed(1)}`]],
    [3000, 800, 1700, 1800, 1726], "Seed study (mean ± standard deviation over seeds 42, 1, 2)."));
}

C.push(H2("5.4 Explainability and error analysis"));
C.push(...figure("gradcam_convnext_tiny_group.png", 4.6, "Grad-CAM of ConvNeXt-Tiny on random test images (two per class; left: input, right: heat-map; green = correct, red = wrong)."));
C.push(P("For ConvNeXt-Tiny, Grad-CAM generally highlights clinically relevant regions: the ulcer itself, the carious cavity, the stained tooth surfaces and the gap of a missing tooth. On some images the heat-map lands on the white separator of a before/after collage or on augmentation borders. These are cues that would not exist in real clinical photographs. ViT heat-maps (from the last transformer block) are noisier and harder to read, which is a known limitation of Grad-CAM for transformers."));
C.push(...figure(`errors_${bestImg}.png`, 6.3, `The most confident errors of ${MODEL_NICE[R[bestImg].model]}. Most of them are augmented copies of one or two closely related Gingivitis before/after collages that also show heavy calculus deposits.`));
C.push(P("The error gallery shows that most of the high-confidence mistakes come from **one or two source images** and their augmented copies. They are Gingivitis before/after collages in which calculus deposits are clearly visible, so their label is arguably ambiguous. This is why group-level metrics are needed: image-level scores count one hard photo many times."));

// 6 Discussion
C.push(H1("6. Discussion and limitations"));
C.push(B("**Small effective sample size.** About " + estPhotos + " source photographs, and only " + S.group_split_groups.Calculus.test + " Calculus groups in the test set, give wide confidence intervals. Repeated group k-fold cross-validation would give more stable estimates."));
C.push(B("**Grouping is a proxy.** The resolution rule relies on a property of the author's augmentation pipeline. Two different photos with the same size end up in one group. This is harmless: it only makes the split more conservative. A missed copy (e.g. a re-encoded and re-sized duplicate) is caught only if DINOv2 similarity is ≥ 0.98."));
C.push(B("**Test distribution.** The large resolution buckets that always stay in training (39% of the images) never appear in val/test. Test photos therefore come from less common image sizes, which may differ slightly in source and quality from the training majority."));
C.push(B("**Label noise and single labels.** Photos often show several conditions (calculus with gingivitis, caries with discolouration), but the dataset gives one label per image. Multi-label annotation would be more faithful."));
C.push(B("**Domain shift and licensing.** Images come from hospitals and dental websites (watermarks, collages, varying quality), and the licence is listed as unknown. The models are not validated for clinical use."));
C.push(B("**Training budget.** We ran a single seed per architecture (plus three seeds for one ablation) and did no hyper-parameter search, because we had one laptop GPU."));

// 7 Conclusion
C.push(H1("7. Conclusion and future work"));
C.push(P(`We built an end-to-end, reproducible pipeline for oral disease classification. Our main finding concerns the data. The Kaggle Oral Diseases dataset contains massive duplication, so a naive random split overstates accuracy by more than ${Math.floor(100 * (eRand.test_acc - eGrp.test_acc))} points. On a leakage-free group split, fine-tuned ImageNet models reach about 82% accuracy (≈0.75 macro-F1) on unseen photographs, against 63% for a CNN trained from scratch. Most remaining errors involve Calculus and Gingivitis, which are clinically linked.`));
C.push(P("Future work: (1) group k-fold cross-validation with several seeds; (2) multi-label or hierarchical labels; (3) detection or segmentation with properly annotated boxes; (4) collecting more independent photographs, especially for Calculus; (5) test-time augmentation and model ensembling; (6) calibrated probabilities for screening use."));

// 8 Team
C.push(H1("8. Team contributions"));
C.push(...table(["Member", "Contributions", "Share"],
  TEAM.members.map((m) => [m.name, m.tasks, m.share]), [2200, 5826, 1000], "Contribution of each member."));
C.push(P(TEAM.note));

// References
C.push(H1("References"));
[
  "K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.",
  "M. Tan, Q. V. Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.",
  "Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie. A ConvNet for the 2020s. CVPR, 2022.",
  "A. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021.",
  "A. Steiner et al. How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers. TMLR, 2022.",
  "M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR, 2024.",
  "R. R. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV, 2017.",
  "I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR, 2019.",
  "I. Loshchilov, F. Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR, 2017.",
  "C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. Rethinking the Inception Architecture for Computer Vision. CVPR, 2016.",
  "S. Kaufman, S. Rosset, C. Perlich, O. Stitelman. Leakage in Data Mining: Formulation, Detection, and Avoidance. ACM TKDD 6(4), 2012.",
  "S. Kapoor, A. Narayanan. Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. Patterns 4(9), 2023.",
  "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. ImageNet: A Large-Scale Hierarchical Image Database. CVPR, 2009.",
  "R. Wightman. PyTorch Image Models (timm). GitHub repository, 2019. https://github.com/huggingface/pytorch-image-models",
  "M. Roberts et al. Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. Nature Machine Intelligence 3, 199–217, 2021.",
  "S. Sajid. Oral Diseases (dataset), version 3. Kaggle, 2024. https://www.kaggle.com/datasets/salmansajid05/oral-diseases",
  "P. Micikevicius et al. Mixed Precision Training. ICLR, 2018.",
  "A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.",
].forEach((r, i) => C.push(new Paragraph({ spacing: { after: 60 }, indent: { left: 480, hanging: 480 },
  children: [new TextRun({ text: `[${i + 1}]\t${r}`, size: 19 })] })));

// Appendix
C.push(H1("Appendix A. Reproducing the results"));
["python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt",
  "unzip oral-diseases.zip -d data/raw      # Kaggle archive",
  "python main.py prepare                   # cleaning, grouping, splits  -> data/splits/",
  "python main.py eda                       # figures                     -> reports/figures/",
  "python main.py all                       # 8 experiments               -> outputs/<run>/",
  "python main.py evaluate --gradcam convnext_tiny_group vit_small_group",
  "python main.py demo                      # Gradio web demo"].forEach((l) =>
  C.push(new Paragraph({ spacing: { after: 0 }, shading: { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" },
    children: [new TextRun({ text: l, font: "Courier New", size: 18 })] })));
C.push(P("The exact split is in *data/splits/splits.csv* (path, label, group, split), so the test set can be reproduced without re-running the embedding step. The end-to-end notebook *notebooks/oral_diseases_end_to_end.ipynb* shows every table and figure of this report together with its outputs.", { spacing: { before: 160, after: 120 } }));

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: TEAM.team, title: "Leakage-Aware Deep Learning for Oral Disease Classification",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 44, bold: true, color: "1F4E5F" }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: "1F4E5F" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2E6F80" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 340 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Oral Disease Classification · page ", size: 16, color: "777777" }),
        new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "777777" })] })] }) },
    children: C,
  }],
});
const out = path.join(ROOT, "reports", "Oral_Disease_Classification_Report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("written", out); });
