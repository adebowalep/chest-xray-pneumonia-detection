"""Check the submission against the rubric and write RUBRIC_COMPLIANCE.md.

    python scripts/verify_submission.py    (run from the project root)

A criterion is marked "Evidence present" only if the notebook that produces it ran
completely without errors on real (non-smoke) data and the evidence files exist.
That is necessary but not sufficient: figures and written conclusions still need a
human read.
"""
import json
import os

EDA, TRAIN, INFER, PDF = 'EDA.ipynb', 'Build and train model.ipynb', 'Inference.ipynb', 'reports/FDA_submission.pdf'


def notebook_status(path):
    if not os.path.exists(path):
        return False, 'file missing'
    with open(path, encoding='utf-8') as handle:
        cells = [c for c in json.load(handle)['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).strip()]
    run = sum(c.get('execution_count') is not None for c in cells)
    errors = sum(o.get('output_type') == 'error' for c in cells for o in c.get('outputs', []))
    ok = run == len(cells) and errors == 0
    return ok, '{}/{} code cells executed, {} errors'.format(run, len(cells), errors)


def load(path):
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    return None


def fig(*names):
    return ['outputs/figures/{}.png'.format(n) for n in names]


M, I, E, P_ = 'outputs/metrics.json', 'outputs/inference_results.json', 'outputs/eda_summary.json', PDF
CRITERIA = [
    ('Exploratory Data Analysis', [
        ('Disease and comorbidity distributions', EDA, 'section 2', fig('eda_label_frequency', 'eda_comorbidities', 'eda_pneumonia_combinations', 'eda_counts_per_image_patient')),
        ('Demographic distributions (age, gender, position)', EDA, 'section 3', fig('eda_age', 'eda_demographics')),
        ('Conclusions for model training', EDA, 'section 5', [E]),
        ('Images displayed with imshow', EDA, 'section 4', fig('eda_example_images', 'eda_fullres_examples')),
        ('Intensity distributions within diagnoses', EDA, 'section 4', fig('eda_intensity_within', 'eda_intensity_individual')),
        ('Intensity distributions across diagnoses', EDA, 'section 4', fig('eda_intensity_across', 'eda_intensity_boxplots')),
        ('Conclusions from image inspection', EDA, 'section 5.6', fig('eda_view_and_difference')),
    ]),
    ('Model Building and Training', [
        ('Training/validation splits with appropriate class mix', TRAIN, 'create_splits and leakage checks', fig('split_distributions') + [M]),
        ('Augmentation of training data only', TRAIN, 'my_image_augmentation, make_val_gen assertion', fig('augmentation_examples')),
        ('Image normalisation', TRAIN, 'training mean/std; pneumo_utils.to_model_input', ['inference_config.json']),
        ('Log-loss monitoring', TRAIN, 'training curves', fig('training_selected')),
        ('Comparison of training configurations', TRAIN, 'experiments E1-E4', fig('training_all_experiments') + ['outputs/experiment_comparison.csv']),
        ('Loss trained to stability', TRAIN, 'early stopping and curves (confirm visually)', fig('training_selected')),
        ('Precision, recall, F1', TRAIN, 'validation and test metrics', [M]),
        ('Precision-recall curve', TRAIN, 'validation section', fig('val_pr_curve')),
        ('F1 versus threshold curve', TRAIN, 'threshold selection', fig('val_f1_threshold')),
        ('Final threshold', TRAIN, 'threshold selection', ['inference_config.json']),
        ('Architecture and weight files', TRAIN, 'save and reload check', ['model_architecture.json', 'model_weights.h5', M]),
    ]),
    ('Clinical Workflow Integration', [
        ('Header checks on all six DICOM files', INFER, 'sections 1 and 4', [I]),
        ('Modality / image type check', INFER, 'validate_header', [I]),
        ('Image position (view) check', INFER, 'validate_header', [I]),
        ('Body part check', INFER, 'validate_header', [I]),
        ('Pixel extraction, preprocessing and inference', INFER, 'extract_pixels, preprocess_image, predict_image', fig('inference_results') + [I]),
    ]),
    ('FDA Description and Validation Plan', [
        (name, PDF, 'section ' + sec, [P_]) for name, sec in [
            ('Intended use statement', '1'), ('Intended population and setting, supported by EDA', '1'),
            ('Limitations and clinical impact of false positives/negatives', '1'), ('Algorithm flowchart', '2'),
            ('DICOM checks', '2'), ('Preprocessing steps', '2'), ('Classifier architecture', '2'),
            ('Augmentation and parameters', '3'), ('Training parameters', '3'), ('Training and validation loss behaviour', '3'),
            ('Performance statistics and threshold', '3'), ('Training set description', '4'),
            ('Validation set description', '4'), ('Ground truth: creation, benefits, limitations', '5'),
            ('Ideal FDA validation dataset', '6'), ('Ideal ground-truth method', '6'),
            ('Performance metric and value with literature support', '6')]]),
]


def main():
    metrics, inference = load(M), load(I)
    smoke = bool((metrics or {}).get('smoke_test') or (inference or {}).get('smoke_test'))
    nb = {p: notebook_status(p) for p in (EDA, TRAIN, INFER)}
    extra = []
    if metrics:
        extra.append(('Reloaded model matches trained model', metrics['reload_check']['passed']))
    if inference:
        got = [r['validation'] for r in inference['results']]
        extra.append(('test1-3 accepted, test4-6 rejected', got == ['ACCEPTED'] * 3 + ['REJECTED'] * 3))
        extra.append(('DICOM robustness tests all passed',
                      inference['robustness_tests_passed'] == inference['robustness_tests_total']))

    lines = ['# Rubric compliance', '', 'Generated by `scripts/verify_submission.py`.', '', '## Execution status', '']
    for path, (ok, detail) in nb.items():
        lines.append('- `{}`: {} ({})'.format(path, 'complete' if ok else 'NOT complete', detail))
    lines.append('- `{}`: {}'.format(PDF, 'present' if os.path.exists(PDF) else 'NOT generated'))
    if smoke:
        lines.append('- **Results are from a smoke test and do not count.**')
    for name, ok in extra:
        lines.append('- {}: {}'.format(name, 'yes' if ok else '**NO**'))

    passed = total = 0
    for category, items in CRITERIA:
        lines += ['', '## ' + category, '', '| Requirement | Implemented in | Evidence | Executed | Assessment | Outstanding |',
                  '|---|---|---|---|---|---|']
        for name, source, where, evidence in items:
            total += 1
            missing = [p for p in evidence if not os.path.exists(p)]
            if source == PDF:
                executed = os.path.exists(PDF)
                implemented = '`scripts/build_fda_pdf.py`, ' + where
            else:
                executed = nb[source][0]
                implemented = '`{}`, {}'.format(source, where)
            ok = executed and not missing and not smoke
            passed += ok
            todo = []
            if smoke:
                todo.append('rerun on real data')
            if not executed:
                todo.append('generate PDF' if source == PDF else 'execute notebook')
            if missing:
                todo.append('missing: ' + ', '.join(os.path.basename(p) for p in missing))
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(
                name, implemented, ', '.join('`{}`'.format(os.path.basename(p)) for p in evidence),
                'yes' if executed else 'no', 'Evidence present - review' if ok else 'NOT MET YET',
                '; '.join(todo) or 'human read-through'))
    lines.insert(3, '**{} of {} criteria have executed evidence.**'.format(passed, total))
    lines.insert(4, '')
    with open('docs/RUBRIC_COMPLIANCE.md', 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('{} of {} criteria have executed evidence. See docs/RUBRIC_COMPLIANCE.md'.format(passed, total))


if __name__ == '__main__':
    main()
