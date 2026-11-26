"""Generate FDA_submission.pdf from the outputs of the executed notebooks.

    python scripts/build_fda_pdf.py --author "Your Name"    (run from the project root)

Every dataset count and performance number is read from outputs/*.json, so the report
cannot contain results that were not produced by a run. Smoke-test or missing results
are refused (use --draft to preview the layout with a watermark).

Needs reportlab (pip install reportlab).
"""
import argparse
import json
import os
import sys

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

DEVICE = 'PneumoFlag CXR (educational prototype)'
WIDTH = A4[0] - 4 * cm
# Rajpurkar et al., CheXNet, arXiv:1711.05225v3, Table 1
RAD_F1, RAD_LO, RAD_HI = 0.387, 0.330, 0.442
CHEXNET = '0.435 (95% CI 0.387-0.481)'

styles = getSampleStyleSheet()
BODY = ParagraphStyle('b', parent=styles['BodyText'], fontSize=9.5, leading=13, spaceAfter=5)
SMALL = ParagraphStyle('s', parent=BODY, fontSize=8, leading=10, spaceAfter=0)
BULLET = ParagraphStyle('bl', parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
CAPTION = ParagraphStyle('c', parent=SMALL, textColor=colors.HexColor('#444444'), spaceAfter=8)
H1 = ParagraphStyle('h1', parent=styles['Heading1'], fontSize=15, spaceBefore=6)
H2 = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=12.5, spaceBefore=8)
H3 = ParagraphStyle('h3', parent=styles['Heading3'], fontSize=10.5, spaceBefore=5)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText='•') for t in items]


def table(rows, widths=None, header=True):
    data = [[Paragraph(str(c), SMALL) for c in row] for row in rows]
    widths = widths or [WIDTH / len(rows[0])] * len(rows[0])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#b0b0b0')), ('VALIGN', (0, 0), (-1, -1), 'TOP')]
    if header:
        style.append(('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e4ecf4')))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 8)]) if len(rows) < 25 else t


def f3(x):
    return 'n/a' if x is None else '{:.3f}'.format(x)


def pc(x, digits=1):
    return 'n/a' if x is None else '{:.{}f}%'.format(100 * x, digits)


def ci(m, key):
    lo_hi = m.get('ci95', {}).get(key)
    return '{} ({}-{})'.format(f3(m[key]), f3(lo_hi[0]), f3(lo_hi[1])) if lo_hi else f3(m[key])


class Report(object):
    def __init__(self, root, draft):
        self.root, self.draft, self.n_fig = root, draft, 0
        self.missing = []
        self.m = self._json('outputs/metrics.json')
        self.e = self._json('outputs/eda_summary.json')
        self.inf = self._json('outputs/inference_results.json')
        self.cfg = self._json('inference_config.json')

    def _json(self, rel):
        path = os.path.join(self.root, rel)
        if not os.path.exists(path):
            self.missing.append(rel)
            return None
        with open(path) as handle:
            return json.load(handle)

    def figure(self, name, caption, max_h=10.5 * cm, width=WIDTH):
        path = os.path.join(self.root, 'outputs', 'figures', name + '.png')
        if not os.path.exists(path):
            self.missing.append('outputs/figures/' + name + '.png')
            return [P('[missing figure: {}]'.format(name))]
        w, h = ImageReader(path).getSize()
        scale = min(width / w, max_h / h)
        self.n_fig += 1
        return [KeepTogether([Image(path, w * scale, h * scale),
                              P('Figure {}. {}'.format(self.n_fig, caption), CAPTION)])]


def flowchart(threshold):
    steps = [
        ('DICOM file', 'one study image received'),
        ('Header validation', 'modality DX/CR; body part CHEST; view PA/AP; grayscale; adult'),
        ('Pixel extraction', 'rescale / window if needed; invert MONOCHROME1; 8-bit'),
        ('Preprocessing', 'resize 224x224; /255; training mean/std; repeat to 3 channels'),
        ('CNN inference', 'VGG16 backbone + global average pooling + dense head'),
        ('Probability-like score', 'sigmoid output between 0 and 1 (not calibrated risk)'),
        ('Classification threshold', 'score >= {:.4f}'.format(threshold)),
        ('Output to radiologist', '"pneumonia suspected" or "no pneumonia detected"'),
    ]
    box_h, gap, box_w = 34, 14, 330
    height = len(steps) * (box_h + gap)
    d = Drawing(WIDTH, height)
    x = 10
    for i, (title, detail) in enumerate(steps):
        y = height - (i + 1) * (box_h + gap) + gap
        d.add(Rect(x, y, box_w, box_h, rx=5, ry=5, fillColor=colors.HexColor('#e4ecf4'),
                   strokeColor=colors.HexColor('#35618e')))
        d.add(String(x + box_w / 2, y + 20, title, textAnchor='middle', fontName='Helvetica-Bold', fontSize=9.5))
        d.add(String(x + box_w / 2, y + 7, detail, textAnchor='middle', fontName='Helvetica', fontSize=7.5))
        if i < len(steps) - 1:
            cx = x + box_w / 2
            d.add(Line(cx, y, cx, y - gap + 5))
            d.add(Polygon([cx - 4, y - gap + 6, cx + 4, y - gap + 6, cx, y - gap], fillColor=colors.black))
        if i == 1:
            d.add(Line(x + box_w, y + box_h / 2, x + box_w + 22, y + box_h / 2, strokeColor=colors.red))
            d.add(Rect(x + box_w + 22, y, 108, box_h, rx=5, ry=5, fillColor=colors.HexColor('#fbe9e9'),
                       strokeColor=colors.red))
            d.add(String(x + box_w + 76, y + 20, 'Reject', textAnchor='middle', fontName='Helvetica-Bold', fontSize=9))
            d.add(String(x + box_w + 76, y + 7, 'reason; no prediction', textAnchor='middle', fontSize=7.5))
    return d


def subgroup_findings(m):
    """Groups with enough data where performance is clearly worse than overall (test set)."""
    overall = m['test']
    weak_sens, weak_spec = [], []
    for g in m['subgroups_test']:
        if g['group'] == 'all':
            continue
        if g['positives'] >= 20 and g['sensitivity'] is not None and g['sensitivity'] < overall['sensitivity'] - 0.10:
            weak_sens.append('{} (sensitivity {})'.format(g['group'], f3(g['sensitivity'])))
        negatives = g['images'] - g['positives']
        if negatives >= 100 and g['specificity'] is not None and g['specificity'] < overall['specificity'] - 0.10:
            weak_spec.append('{} (specificity {})'.format(g['group'], f3(g['specificity'])))
    return weak_sens, weak_spec


def build(report, author, out_path):
    m, e, cfg = report.m, report.e, report.cfg
    val, test, tr = m['validation'], m['test'], m['training']
    S = m['splits']
    thr = cfg['threshold']
    story = []
    add = story.extend

    # ---------------------------------------------------------------- title
    add([P('FDA Submission', styles['Title']),
         table([['Your Name', author], ['Name of your Device', DEVICE],
                ['Status', 'Academic exercise (Udacity 2D medical imaging project). NOT submitted to, cleared or '
                           'approved by the FDA. Not for diagnosis or patient care.']],
               [4 * cm, WIDTH - 4 * cm], header=False),
         P('Throughout, "validation performed" means the retrospective experiments in this project on NIH '
           'ChestX-ray14. Section 6 describes validation that has <b>not</b> been performed.'),
         P('Algorithm Description', H1)])

    # ---------------------------------------------------------------- 1
    weak_sens, weak_spec = subgroup_findings(m)
    add([P('1. General Information', H2), P('Intended Use Statement', H3),
         P('The device is intended to <b>assist a radiologist</b> by flagging adult frontal chest radiographs that '
           'show features suggestive of pneumonia, so that they can be prioritised for review or given a second look. '
           'It does not diagnose pneumonia, does not rule it out, and does not replace interpretation by a clinician.'),
         P('Indications for Use', H3)])
    by_view, by_sex = e['by_view'], e['by_gender']
    add([table([
        ['Item', 'Indication', 'Supporting data from the EDA'],
        ['Population', 'Adults aged 18-89, male or female',
         'Mean age {:.1f} y; 1st-99th percentile {:.0f}-{:.0f} y; {} of images from ages 18-89. Gender: {}.'.format(
             e['age_mean'], e['age_p1'], e['age_p99'], pc(e['adult_18_89_frac']),
             ', '.join('{} {:.1f}% of images'.format(k, v['% of all images']) for k, v in by_sex.items()))],
        ['Modality', 'Digital projection radiography (DICOM Modality DX or CR)',
         'Training images are frontal radiographs distributed as PNG; original acquisition type is not published.'],
        ['Body part', 'Chest', 'Dataset contains chest radiographs only.'],
        ['View', 'Frontal: PA or AP', ', '.join('{} {:.1f}% of images (pneumonia prevalence {})'.format(
            k, v['% of all images'], pc(v['prevalence'], 2)) for k, v in by_view.items())],
        ['Workflow', 'After acquisition and before or during the radiologist read, to order the worklist or '
                     'highlight a study', 'Proposed use; the workflow has not been studied.'],
        ['Setting / user', 'Hospital or outpatient radiology service; used by radiologists',
         'Source data come from one US research hospital (NIH Clinical Center).'],
    ], [2.6 * cm, 5.2 * cm, WIDTH - 7.8 * cm])])
    add([P('Device Limitations', H3)])
    limits = [
        '<b>Discrimination is weak</b> (ROC-AUC {} on validation, {} on test; precision {} at the natural '
        'prevalence). These results do <b>not</b> support clinical use; the intended use describes what a better '
        'validated device would be for.'.format(f3(val['roc_auc']), f3(test['roc_auc']), pc(test['precision'])),
        'The reported performance figures include images from patients under 18 and over 89, who were not removed '
        'from the project data although they are outside the indicated population.',
        'Not for patients under 18: they form a small part of the data ({:,} images in the full dataset) and are '
        'rejected by the software when age is recorded.'.format(e['under18_images']),
        'Not for lateral or other non-frontal views, other body parts, or CT, MR, ultrasound or other modalities.',
        'Trained on only {:,} pneumonia images ({:,} training images in total) from one institution; performance '
        'elsewhere (other scanners, processing, populations) is unknown.'.format(
            S['train']['positive'], S['train']['images']),
        'Labels were extracted from reports by natural-language processing and contain errors.',
        'Pneumonia overlaps radiographically with infiltration, consolidation, oedema, atelectasis and effusion; '
        '{} of pneumonia images in the dataset carry infiltration or consolidation.'.format(
            pc(e['pneumonia_infil_or_consol_frac'])),
        'Images are reduced to {0}x{0} pixels, which can remove subtle findings.'.format(cfg['img_size']),
        'No clinical history, laboratory results or prior images are used.',
        'No prospective, external or reader study has been performed.',
        'The score is not a calibrated probability of disease (training prevalence was 50%).',
    ]
    if weak_spec:
        limits.append('<b>Observed weak groups (more false positives) on the test set:</b> {}. The output should not '
                      'be relied upon in these groups.'.format('; '.join(weak_spec)))
    if weak_sens:
        limits.append('<b>Observed weak groups (more missed pneumonia) on the test set:</b> {}.'.format('; '.join(weak_sens)))
    if not (weak_sens or weak_spec):
        limits.append('No subgroup with adequate sample size fell more than 0.10 below overall sensitivity or '
                      'specificity; small groups could not be assessed.')
    add(bullets(limits))
    add([P('Compute: {} Runtime has not been benchmarked, so no time-critical use is claimed.'.format(
               'the model was trained on a GPU.' if m['environment'].get('gpu_available') else
               'these results were produced without a GPU.')),
         P('Clinical Impact of Performance', H3)])
    n = 1000.0
    prev = test['prevalence']
    tp, fn = n * prev * test['sensitivity'], n * prev * (1 - test['sensitivity'])
    fp, tn = n * (1 - prev) * (1 - test['specificity']), n * (1 - prev) * test['specificity']
    add([P('On the test set at the natural prevalence of {}, sensitivity was {} and specificity {}. Per 1,000 '
           'images this corresponds to about <b>{:.0f} detected</b> and <b>{:.0f} missed</b> pneumonia images, '
           '<b>{:.0f} false alarms</b> and {:.0f} correct negatives (PPV {}, NPV {}).'.format(
               pc(prev, 2), f3(test['sensitivity']), f3(test['specificity']), tp, fn, fp, tn,
               pc(test['precision']), pc(test['npv'], 2))),
         P('In total {} of test images were flagged, so prioritising flagged studies would move a large share of '
           'the worklist forward for little gain.'.format(pc(test['flagged_fraction'])))])
    add(bullets([
        '<b>False negative:</b> a patient with pneumonia could be placed lower in the queue or a reader could be '
        'falsely reassured, delaying antibiotics and follow-up; risk is highest for the elderly or immunocompromised. '
        'A negative output must never be used to rule out disease.',
        '<b>False positive:</b> extra review time, possible unnecessary antibiotics, imaging or admission, patient '
        'anxiety, and alert fatigue that lowers trust in true alerts. With a low PPV, most flags may be wrong.',
        '<b>Safeguard:</b> every image is still read by a qualified clinician; the output only informs priority. '
        'This project does not show that the algorithm is safe or effective for diagnosis.']))

    # ---------------------------------------------------------------- 2
    add([PageBreak(), P('2. Algorithm Design and Function', H2), flowchart(thr),
         P('Figure: algorithm flowchart (training augmentation is not part of inference).', CAPTION),
         P('DICOM Checking Steps', H3),
         table([
             ['Check', 'Attribute', 'Accepted', 'Otherwise'],
             ['Readable file with pixel data', '-', '2-D, at least 224x224, aspect ratio up to 1.5, not constant', 'reject'],
             ['Image type of acquisition', 'Modality (0008,0060)', 'DX, CR', 'reject (also if missing)'],
             ['Body part', 'Body Part Examined (0018,0015)', 'CHEST', 'reject (also if missing)'],
             ['Image / patient position', 'View Position (0018,5101) and Patient Position (0018,5100)',
              'PA or AP; both agree if both present', 'reject (also if both missing)'],
             ['Derived image', 'ImageType (0008,0008)', 'anything but LOCALIZER; absence noted', 'reject localizer'],
             ['Grayscale', 'Photometric Interpretation', 'MONOCHROME1 or MONOCHROME2', 'reject'],
             ['Population', 'Patient Age (0010,1010)', '18 or older; missing age raises a warning', 'reject under 18'],
         ], [3.5 * cm, 4.6 * cm, 5.4 * cm, WIDTH - 13.5 * cm])])
    if report.inf:
        rows = [['File', 'Validation', 'Reason', 'Score', 'Output']]
        for r in report.inf['results']:
            rows.append([r['file'], r['validation'], r.get('rejection reason') or '-',
                         f3(r.get('score')), r.get('prediction')])
        accepted = [r for r in report.inf['results'] if r['validation'] == 'ACCEPTED']
        flagged = sum(r.get('prediction') == 'Pneumonia suspected' for r in accepted)
        add([P('Workflow check on the six supplied files (these have no verified reference labels and do not measure '
               'accuracy). {}/{} additional robustness tests of the checks passed.'.format(
                   report.inf['robustness_tests_passed'], report.inf['robustness_tests_total'])),
             table(rows, [1.8 * cm, 2.2 * cm, 6.5 * cm, 1.6 * cm, WIDTH - 12.1 * cm]),
             P('{} of the {} accepted files were flagged. With no verified labels this cannot be scored, but frequent '
               'flags are consistent with the low specificity measured in section 3.'.format(flagged, len(accepted)))])
    add([P('Preprocessing Steps', H3)])
    add(bullets([
        'Read pixel data; apply rescale slope/intercept if present; map higher bit depths to 8 bits using the window '
        'settings, or the image minimum and maximum; invert MONOCHROME1.',
        'Resize to {0}x{0} grayscale with bilinear interpolation (same function as in training).'.format(cfg['img_size']),
        'Scale to 0-1, subtract the training-set mean {:.5f}, divide by the training-set standard deviation {:.5f}.'.format(
            cfg['mean'], cfg['std']),
        'Repeat the channel three times: model input is 1x{0}x{0}x3.'.format(cfg['img_size']),
        'Non-8-bit and MONOCHROME1 handling has only been tested with synthetic variants, not real scanner output.']))
    add([P('CNN Architecture', H3),
         P('VGG16 convolutional backbone (ImageNet weights, original fully connected layers removed), followed by '
           'global average pooling, dropout 0.5, a 256-unit ReLU layer, dropout 0.3, a 64-unit ReLU layer and one '
           'sigmoid output unit. Convolution layers detect image patterns; pooling summarises where they occurred; the '
           'dense layers combine them into one score.')])
    rows = [['Layer', 'Type', 'Output shape', 'Parameters', 'Trained here?']]
    for l in m['layers']:
        rows.append([l['layer'], l['type'], l['output'], '{:,}'.format(l['params']),
                     ('yes' if l['trainable'] else 'frozen') if l['params'] else '-'])
    add([table(rows, [3.4 * cm, 4.2 * cm, 4.2 * cm, 2.4 * cm, WIDTH - 14.2 * cm])])

    # ---------------------------------------------------------------- 3
    sel = [x for x in m['experiments'] if x['name'] == m['selected']][0]
    frozen = [l['layer'] for l in m['layers'] if l['params'] and not l['trainable']]
    tuned = [l['layer'] for l in m['layers'] if l['params'] and l['trainable'] and l['layer'].startswith('block')]
    a = tr['augmentation']
    augment_text = ('rotation up to {} degrees; width/height shift {}/{}; zoom {}; custom random gamma {}-{}; '
                    'no horizontal or vertical flips; exposed borders filled black'.format(
                        a['rotation_range'], a['width_shift_range'], a['height_shift_range'], a['zoom_range'],
                        tr['gamma_range'][0], tr['gamma_range'][1]))
    add([PageBreak(), P('3. Algorithm Training', H2), P('Parameters (final model)', H3),
         table([
             ['Parameter', 'Value', 'How chosen'],
             ['Augmentation (training only)', augment_text if sel['augment'] else 'none in the selected experiment ('
              'augmentation was tested: ' + augment_text + ')', 'Limited to plausible positioning and exposure changes'],
             ['Batch size', tr['batch_size'], 'Fixed in advance to fit GPU memory; not tuned'],
             ['Optimizer / initial learning rate', 'Adam, {:g}'.format(sel['lr']), 'Compared in experiments below'],
             ['Learning-rate schedule', 'Reduce on balanced validation-loss plateau: ' + tr['reduce_lr'], 'Pre-specified'],
             ['Loss', tr['loss'], 'Standard for a binary target'],
             ['Epochs', '{} run of at most {}; checkpoint from epoch {}'.format(
                 sel['epochs_run'], tr['max_epochs'], sel['best_epoch']), 'Early stopping, patience {}'.format(
                 tr['early_stop_patience'])],
             ['Checkpoint selection', 'Lowest class-balanced validation log loss',
              'Set before this run, after a first run showed the unweighted loss was misleading'],
             ['Frozen layers', ', '.join(frozen) or 'none', 'ImageNet features retained'],
             ['Fine-tuned pretrained layers', ', '.join(tuned) or 'none', 'Compared in experiments below'],
             ['Added layers', 'GAP, Dropout 0.5, Dense 256, Dropout 0.3, Dense 64, Dense 1 (sigmoid)',
              'Small head to limit overfitting; not tuned'],
             ['Random seed', m['seed'], 'GPU operations may still be non-deterministic'],
         ], [4 * cm, 7.4 * cm, WIDTH - 11.4 * cm]),
         P('Training configurations compared', H3)])
    rows = [['Experiment', 'Change', 'Epochs (best)', 'Train loss', 'Balanced val loss', 'Val PR-AUC', 'Val ROC-AUC']]
    for x in m['experiments']:
        name = x['name'] + (' (selected)' if x['name'] == m['selected'] else '')
        rows.append([name, x['change'], '{} ({})'.format(x['epochs_run'], x['best_epoch']), f3(x['train_loss_at_best']),
                     f3(x['best_val_loss']), f3(x['val_pr_auc']), f3(x['val_roc_auc'])])
    add([table(rows, [3.6 * cm, 4.2 * cm, 2 * cm, 1.7 * cm, 1.7 * cm, 1.9 * cm, WIDTH - 15.1 * cm]),
         P('Each row changes one setting from the previous row. Single seed; differences smaller than the sampling '
           'uncertainty should not be interpreted.')])
    add(report.figure('training_selected', 'Log loss (left; dashed line is the unweighted validation loss) and accuracy for the selected model.'))
    add(report.figure('training_all_experiments', 'Loss and accuracy curves for all training configurations.'))
    tail = sel['history']['val_balanced_loss'][-tr['early_stop_patience']:]
    gap = sel['best_val_loss'] - sel['train_loss_at_best']
    add([P('<b>Behaviour of the loss:</b> best class-balanced validation loss {:.3f} at epoch {} versus training loss {:.3f} '
           '(difference {:+.3f}; training loss includes dropout{}, so the gap is only a rough overfitting indicator). '
           'Validation classes are weighted equally to match the 50/50 training mix; the unweighted loss at that epoch '
           'was {:.3f}. Over the final {} epochs the balanced validation loss ranged {:.3f}-{:.3f}. {}'.format(
               sel['best_val_loss'], sel['best_epoch'], sel['train_loss_at_best'], gap,
               ' and augmentation' if sel['augment'] else '', sel['unweighted_val_loss_at_best'], len(tail), min(tail), max(tail),
               'Training stopped early because validation loss had stopped improving.'
               if sel['epochs_run'] < tr['max_epochs'] else
               'The epoch limit was reached, so further improvement cannot be excluded.')),
         P('After the checkpoint epoch, training loss moved from {:.3f} to {:.3f} (last epoch) and balanced '
           'validation loss from {:.3f} to {:.3f}. A falling training loss with a rising validation loss indicates '
           'overfitting.'.format(sel['train_loss_at_best'], sel['history']['loss'][-1], sel['best_val_loss'],
                                 sel['history']['val_balanced_loss'][-1]))])
    add(report.figure('val_pr_curve', 'Precision-recall curve on the validation set (red point: chosen threshold).', 8 * cm))
    add(report.figure('val_f1_threshold', 'F1 score versus threshold on the validation set.', 8 * cm))
    hs = m['validation_high_sensitivity']
    add([P('Final Threshold and Explanation', H3),
         P('<b>Threshold {:.4f}</b>, giving on validation <b>precision {}, recall {}, F1 {}</b> (specificity {}). '
           'It was chosen as the threshold with the highest validation F1, which balances missed cases against false '
           'alarms without using the test set. For comparison, a high-sensitivity threshold of {:.4f} gives recall {}, '
           'precision {} and specificity {}; a triage deployment that weights missed pneumonia more heavily might '
           'prefer it, and would need to pre-specify and validate it.'.format(
               thr, f3(val['precision']), f3(val['recall']), f3(val['f1']), f3(val['specificity']),
               hs['threshold'], f3(hs['recall']), f3(hs['precision']), f3(hs['specificity']))),
         P('Final performance', H3),
         table([['Metric (95% CI, patient bootstrap)', 'Validation (20% prevalence; threshold chosen here)',
                 'Test (natural prevalence; held out)']] +
               [[label, ci(val, k), ci(test, k)] for label, k in
                [('Precision (PPV)', 'precision'), ('Recall (sensitivity)', 'recall'), ('Specificity', 'specificity'),
                 ('F1', 'f1'), ('PR-AUC', 'pr_auc'), ('ROC-AUC', 'roc_auc')]] +
               [['F1 if every image is called positive', f3(val['all_positive_f1']), f3(test['all_positive_f1'])],
                ['TP / FP / FN / TN', '{tp} / {fp} / {fn} / {tn}'.format(**val), '{tp} / {fp} / {fn} / {tn}'.format(**test)]]),
         P('Validation figures are optimistic because model and threshold were selected on that set. The test set is '
           'the better estimate, but it is still internal (same institution and labelling method). Precision, F1 and '
           'PR-AUC fall at natural prevalence even when sensitivity and specificity are unchanged.'),
         P('<b>Test-set history:</b> ' + m['test_set_history'])])
    add(report.figure('test_curves', 'Test-set precision-recall curve, ROC curve and confusion matrix.', 7 * cm))
    rows = [['Group', 'Images', 'Positives', 'Sensitivity', 'Specificity', 'ROC-AUC']]
    for g in m['subgroups_test']:
        rows.append([g['group'], '{:,}'.format(g['images']), g['positives'], f3(g['sensitivity']),
                     f3(g['specificity']), f3(g['roc_auc'])])
    add([P('Test-set subgroup results (groups with few positives are inconclusive)', H3), table(rows)])
    add(report.figure('val_error_examples', 'Validation examples: true positives, false negatives, false positives and '
                      'true negatives. Causes of errors cannot be established from these images alone.', 12 * cm))
    if os.path.exists(os.path.join(report.root, 'outputs', 'figures', 'gradcam_examples.png')):
        add(report.figure('gradcam_examples', 'Grad-CAM maps: an interpretability aid, not proof of correct '
                          'localisation.', 8 * cm))

    # ---------------------------------------------------------------- 4
    add([PageBreak(), P('4. Databases', H2),
         P('Source: NIH ChestX-ray14, {:,} images from {:,} patients in the accessible copy; {:,} images ({}) labelled '
           'pneumonia. Excluded from development: {:,} images without a file and {:,} with missing or implausible age. '
           'Patients were split 70/15/15 into training, validation and test pools with no patient in more than one.'.format(
               e['n_images'], e['n_patients'], e['n_pos'], pc(e['prevalence'], 2),
               m['exclusions']['excluded_no_image'], m['exclusions']['excluded_bad_age']))])
    explain = {
        'train': 'All pneumonia images of training patients, plus an equal number of negatives sampled to match the '
                 'view-position mix of the positives. The 50% prevalence is artificial.',
        'val': 'All pneumonia images of validation patients plus four random negatives per positive (20% prevalence).',
        'test': 'Every eligible image of the test patients at natural prevalence (additional to the required sets).'}
    for key, title in [('train', 'Description of Training Dataset'), ('val', 'Description of Validation Dataset'),
                       ('test', 'Description of the Internal Test Dataset')]:
        s = S[key]
        top = sorted(s['comorbidity_pos_pct'].items(), key=lambda kv: -kv[1])
        add([P(title, H3), P(explain[key]),
             table([['Property', 'Value'],
                    ['Images / patients', '{:,} / {:,}'.format(s['images'], s['patients'])],
                    ['Positive / negative', '{:,} / {:,} (ratio 1 : {:.1f}); prevalence {}'.format(
                        s['positive'], s['negative'], s['negative'] / max(s['positive'], 1), pc(s['prevalence'], 2))],
                    ['Age (years)', 'mean {:.1f}, SD {:.1f}, range {:.0f}-{:.0f}'.format(
                        s['age_mean'], s['age_std'], s['age_min'], s['age_max'])],
                    ['Sex', '{} male, {} female'.format(pc(s['male_frac']), pc(1 - s['male_frac']))],
                    ['Technique and views', 'Frontal radiographs; PA {} / AP {} (positives PA {}, negatives PA {})'.format(
                        pc(s['pa_frac']), pc(1 - s['pa_frac']), pc(s['pa_frac_pos']), pc(s['pa_frac_neg']))],
                    ['"No Finding" images', pc(s['no_finding_frac'])],
                    ['Co-occurrence with pneumonia', ', '.join('{} {:.1f}%'.format(k, v) for k, v in top)]],
                   [4.5 * cm, WIDTH - 4.5 * cm])])
    add(report.figure('split_distributions', 'Class, age, view and gender distributions of the three sets.', 11 * cm))
    add(report.figure('split_comorbidities', 'Frequency of other findings in each set.', 6 * cm))
    add([CondPageBreak(10 * cm), P('Figures from the exploratory analysis of the whole dataset', H3)])
    for name, cap in [('eda_label_frequency', 'Finding labels across the dataset.'),
                      ('eda_comorbidities', 'Findings in pneumonia versus non-pneumonia images.'),
                      ('eda_demographics', 'Distribution and pneumonia prevalence by age group, gender and view.'),
                      ('eda_counts_per_image_patient', 'Findings per image, distinct diseases per patient, images per patient.'),
                      ('eda_intensity_across', 'Mean pixel-intensity distributions across diagnoses.')]:
        add(report.figure(name, cap, 8 * cm))

    # ---------------------------------------------------------------- 5
    add([P('5. Ground Truth', H2),
         P('The NIH team (Wang et al., ChestX-ray8, arXiv:1705.02315) derived image labels from the associated '
           'radiology reports with natural-language processing: disease mentions were detected with DNorm and MetaMap, '
           'and negated or uncertain mentions were removed with rules based on sentence parsing. The reports themselves '
           'are not public and the images were not re-read to create these labels. The dataset was later extended to '
           '14 findings (ChestX-ray14).'),
         P('For pneumonia the authors report precision/recall/F1 of the labelling method on the annotated OpenI report '
           'collection of 0.66/0.93/0.77 (main-text table) and 0.444/0.800/0.571 in a later appendix table, and '
           '0.889/0.873/0.881 on a ChestX-ray14 evaluation subset (appendix table). The often-quoted "&gt;90% accuracy" '
           'describes labels overall and should not be assumed for pneumonia.'),
         P('<b>Benefits:</b>')])
    add(bullets(['Scale: more than 100,000 labelled images, far beyond what manual annotation would normally provide.',
                 'Based on reports written by radiologists who saw the images in clinical context.',
                 'Consistent, repeatable and inexpensive; supports training and experimentation.']))
    add([P('<b>Limitations:</b>')])
    add(bullets([
        'Extraction errors, including missed negation or hedged wording ("cannot exclude pneumonia").',
        'Pneumonia is partly a clinical diagnosis; a report phrase is not microbiological or clinical confirmation. '
        'Reports may use consolidation or infiltrate for the same appearance.',
        'No independent radiologist re-annotation, no adjudication, no measure of reader agreement; no localisation '
        'for most images.',
        'Effect on this model: noisy labels limit achievable performance and can teach wrong associations. Errors in '
        'validation and test labels mean measured precision and recall are agreement with NLP labels, not with the '
        'truth, and may be biased in either direction.']))

    # ---------------------------------------------------------------- 6
    meets_val = val['f1'] >= RAD_F1
    add([P('6. FDA Validation Plan', H2),
         P('<b>This study is proposed and has not been performed.</b> Before it, the model, preprocessing and threshold '
           'would be locked.'),
         P('Patient Population Description for FDA Validation Dataset', H3),
         table([
             ['Element', 'Request to clinical partners'],
             ['Sites', 'At least three independent institutions not used in development, mixing academic, community, '
                       'emergency and outpatient settings and several scanner vendors; consecutive or randomly sampled cases'],
             ['Age', 'Adults 18-89, enrolled to reflect clinical referrals, with pre-set minimum numbers in 18-44, 45-64 and 65-89'],
             ['Sex', 'Approximately balanced (at least 40% of each), reported separately'],
             ['Modality / body part', 'DX and CR chest radiographs in original DICOM'],
             ['Views', 'PA and AP, including portable AP, reported separately; lateral excluded'],
             ['Prevalence', 'Primary analysis set fixed at 20% pneumonia (enriched, with the sampling documented); '
                            'a consecutive cohort in addition to estimate PPV/NPV at local prevalence'],
             ['Sample size', 'Indicatively at least 1,000 images with 200 or more positives, one image per patient; to be '
                             'fixed by a formal power analysis'],
             ['Include as comorbidities', 'Infiltration, consolidation, oedema, effusion, atelectasis, mass, nodule, '
                                          'cardiomegaly, COPD/emphysema, fibrosis, devices and lines, and normal studies'],
             ['Exclude', 'Age under 18; non-chest or lateral-only studies; corrupt or non-diagnostic images; repeat '
                         'images of an enrolled patient; patients used in development'],
         ], [4 * cm, WIDTH - 4 * cm]),
         P('Ground Truth Acquisition Methodology', H3)])
    add(bullets([
        'At least three board-certified radiologists read every image independently, blinded to the model output, to '
        'each other and to the original report, with a written definition of radiographic pneumonia.',
        'Majority decision; disagreements and "indeterminate" cases adjudicated by a senior thoracic radiologist panel, '
        'with the number of such cases reported.',
        'Where available, a clinical reference (symptoms, laboratory and microbiology results, follow-up imaging, CT, '
        'discharge diagnosis) reviewed by a separate committee, analysed as a secondary reference standard.',
        'Report inter-reader agreement. This is preferable to NLP labels because it measures the image finding '
        'directly, limits extraction error and single-reader bias, and quantifies uncertainty.']))
    add([P('Algorithm Performance Standard', H3),
         P('<b>Primary endpoint: F1 score of at least {:.3f}</b> at the locked threshold on the 20%-prevalence '
           'validation set, with the lower bound of its 95% confidence interval at least <b>{:.3f}</b> and also above '
           'the F1 obtained by calling every image positive (0.333 at 20% prevalence).'.format(RAD_F1, RAD_LO)),
         P('Literature basis: Rajpurkar et al., CheXNet (arXiv:1711.05225v3, Table 1) report on 420 ChestX-ray14 '
           'frontal radiographs an average radiologist F1 of {:.3f} (95% CI {:.3f}-{:.3f}) across four radiologists, and '
           '{} for their model. The point target asks the device to match the average radiologist; the lower-bound '
           'condition uses the lower limit of the radiologist interval so that an imprecise result cannot pass.'.format(
               RAD_F1, RAD_LO, RAD_HI, CHEXNET)),
         P('<b>Limits of the comparison:</b> the paper scored each reader against the other readers on a small set '
           'from the same source, readers had no clinical information, and its class prevalence differs from the plan '
           'above; F1 depends strongly on prevalence and reference standard. A better design would also have readers '
           'score the same new validation set and test non-inferiority directly. Sensitivity, specificity, PPV, NPV, '
           'ROC-AUC, PR-AUC, calibration and all subgroups would be reported with confidence intervals.'),
         P('<b>Current status:</b> internal validation F1 was {} and internal test F1 (prevalence {}) was {}. The '
           'validation value {} the {:.3f} figure, but these results are <b>not</b> comparable with the benchmark or '
           'with the proposed study and do not demonstrate that the standard is met.'.format(
               ci(val, 'f1'), pc(prev, 2), ci(test, 'f1'), 'is at or above' if meets_val else 'is below', RAD_F1)),
         P('The F1 criterion is lenient at this prevalence: calling every image positive already gives F1 {}. The '
           'internal validation value was also obtained on the set used to choose the threshold, and the ROC-AUC '
           'of {} shows weak discrimination. F1 must therefore be judged together with the secondary measures '
           'above.'.format(f3(val['all_positive_f1']), f3(val['roc_auc']))),
         P('Meeting this target would not by itself obtain FDA clearance. A real 510(k) submission would also need a '
           'suitable predicate device and regulatory classification (for example radiological computer-aided triage '
           'software, to be confirmed with the FDA), software lifecycle and cybersecurity documentation, risk '
           'management, human-factors and clinical performance evidence, labelling and post-market monitoring.'),
         P('References', H3)])
    add(bullets([
        'Rajpurkar P. et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225.',
        'Wang X. et al. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. arXiv:1705.02315.',
        'Simonyan K., Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv:1409.1556.',
        'Selvaraju R. et al. Grad-CAM: Visual Explanations from Deep Networks. arXiv:1610.02391.']))
    env = m['environment']
    add([P('Software used for these results: ' + ', '.join('{} {}'.format(k, v) for k, v in env.items()), SMALL)])

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 7.5)
        canvas.drawString(2 * cm, 1.1 * cm, DEVICE + ' - academic document, not an FDA submission')
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, 'Page {}'.format(doc.page))
        if report.draft:
            canvas.setFont('Helvetica-Bold', 38)
            canvas.setFillColor(colors.Color(1, 0, 0, alpha=0.25))
            canvas.translate(A4[0] / 2, A4[1] / 2)
            canvas.rotate(50)
            canvas.drawCentredString(0, 0, 'DRAFT - TEST DATA - NOT RESULTS')
        canvas.restoreState()

    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm, title='FDA submission (academic) - ' + DEVICE,
                            author=author)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author', required=True)
    parser.add_argument('--root', default='.')
    parser.add_argument('--out', default=None)
    parser.add_argument('--draft', action='store_true', help='allow smoke-test results, add watermark')
    args = parser.parse_args()
    report = Report(args.root, args.draft)
    if report.missing:
        sys.exit('Cannot build the report; missing: ' + ', '.join(report.missing) +
                 '\nRun the three notebooks first.')
    smoke = report.m['smoke_test'] or report.cfg.get('smoke_test') or report.inf['smoke_test']
    if smoke and not args.draft:
        sys.exit('These results come from a smoke test and are not valid. Refusing to build the report.')
    out = args.out or os.path.join(args.root, 'reports', 'FDA_submission.pdf')
    build(report, args.author, out)
    if report.missing:
        os.remove(out)
        sys.exit('Report removed because figures are missing: ' + ', '.join(report.missing))
    print('Wrote', out)


if __name__ == '__main__':
    main()
