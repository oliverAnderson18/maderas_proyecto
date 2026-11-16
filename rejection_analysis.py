"""Build a test-only open-set manifest and plot saved confidence curves."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from maderas.common import load_config, read_json, file_hash, write_json


def prepare_test(cfg, count):
    from maderas.xlsx import load_species_ids
    run = Path(cfg['run_dir'])
    internal = pd.read_csv(run / 'dataset/manifest.csv', dtype={'species_id': str})
    known = set(internal.loc[internal.split.eq('train'), 'genus'])
    names = {str(k).zfill(4): str(v) for k, v in read_json(cfg['data']['species_map']).items()}
    excel = cfg['data'].get('eutr_species_xlsx')
    allowed = load_species_ids(excel, cfg['data'].get('eutr_species_sheet')) if excel else None
    rng = np.random.default_rng(cfg['seed'])
    seen = set(internal.sha256)
    rows = []
    raw = Path(cfg['data']['raw_dir']) / cfg['data']['images_dir']
    for path in sorted(raw.iterdir()):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}:
            continue
        match = re.match(cfg['data']['species_pattern'], path.name)
        if not match:
            continue
        species = match.group(1).zfill(4)
        if species not in names or (allowed is not None and species not in allowed):
            continue
        genus = names[species].split()[0]
        if genus in known:
            continue
        digest = file_hash(path)
        if digest in seen:
            continue
        seen.add(digest)
        rows.append(dict(true_species_id=species, true_species_name=names[species],
                         genus=genus, image_path=str(path.resolve()), output_sha256=digest,
                         population='unknown', specimen_id=species))
    if not rows:
        raise ValueError('No eligible unknown genera in raw data.')
    candidates = pd.DataFrame(rows)
    selected = []
    for _, group in candidates.groupby('genus', sort=True):
        indices = rng.choice(len(group), min(count, len(group)), replace=False)
        selected.extend(group.iloc[indices].to_dict('records'))
    for row in internal.loc[internal.split.eq('test')].itertuples():
        path = Path(row.image_path)
        selected.append(dict(true_species_id=row.species_id, true_species_name=row.species_name,
                             genus=row.genus, image_path=str(path.resolve()), output_sha256=file_hash(path),
                             population='known', specimen_id=row.specimen_id))
    table = pd.DataFrame(selected)
    table.insert(0, 'number', np.arange(1, len(table) + 1))
    out = run / 'internal_open_test_input'
    out.mkdir(exist_ok=False)
    table.to_csv(out / 'manifest.csv', index=False)
    table.groupby(['population', 'genus']).size().rename('images').to_csv(out / 'counts.csv')
    write_json(out / 'summary.json', dict(seed=cfg['seed'], images=len(table),
        unknown_images=int(table.population.eq('unknown').sum()),
        unknown_genera=int(table.loc[table.population.eq('unknown'), 'genus'].nunique()),
        known_images=int(table.population.eq('known').sum()),
        manifest_sha256=file_hash(out / 'manifest.csv'),
        note='Test only. Unknown genera excluded from the prepared training dataset. Do not tune thresholds using this test. Counts are photographs, not independent specimens.'))
    print(f'Test manifest: {out / "manifest.csv"}')
    print(table.groupby('population').size().to_string())


def curves(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run = Path(cfg['run_dir'])
    output = run / 'confidence_curves'
    output.mkdir(exist_ok=True)
    sources = []
    calibration = []
    for path in sorted((run / 'genus_rejection').glob('*_calibration.csv')):
        data = pd.read_csv(path)
        if 'confidence' in data and 'kind' in data:
            data['candidate'] = path.name.removesuffix('_calibration.csv')
            data['genus_supported'] = data.kind.eq('known_loso')
            data['true_genus'] = data.genus
            calibration.append(data)
    if calibration:
        sources.append(('development_loso_logo', pd.concat(calibration, ignore_index=True)))
    loso = run / 'classifiers/loso_predictions.csv'
    if loso.exists():
        sources.append(('validation_loso_known_only', pd.read_csv(loso)))
    for folder in sorted(run.glob('external_evaluation*')):
        frames = []
        for path in sorted(folder.glob('*/external_predictions.csv')):
            frame = pd.read_csv(path)
            frame['candidate'] = path.parent.name
            frames.append(frame)
        if frames:
            sources.append((folder.name, pd.concat(frames, ignore_index=True)))
    if not sources:
        raise FileNotFoundError('No saved predictions found.')
    all_records = []
    for source, frame in sources:
        models = sorted(frame.candidate.unique())
        fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
        for ax, model in zip(axes.flat, models):
            data = frame.loc[frame.candidate.eq(model)]
            known = data.genus_supported.astype(str).str.lower().eq('true').to_numpy()
            correct = data.true_genus.eq(data.predicted_genus).to_numpy()
            confidence = data.confidence.to_numpy(float)
            records = []
            for threshold in np.linspace(0, 1, 201):
                accepted = confidence >= threshold
                def rate(mask, population):
                    return float(mask[population].mean()) if population.any() else np.nan
                records.append(dict(source=source, candidate=model, threshold=threshold,
                    known_correct_accepted=rate(accepted & correct, known),
                    known_coverage=rate(accepted, known),
                    unknown_rejection=rate(~accepted, ~known),
                    accepted_known_accuracy=rate(correct, known & accepted),
                    known_images=int(known.sum()), unknown_images=int((~known).sum())))
            table = pd.DataFrame(records)
            all_records.extend(records)
            ax.plot(table.threshold, table.known_correct_accepted, label='Known: correct and accepted')
            ax.plot(table.threshold, table.known_coverage, '--', label='Known: coverage')
            if (~known).any():
                ax.plot(table.threshold, table.unknown_rejection, label='Unknown: rejected')
            ax.axvline(.5, color='grey', linestyle=':', linewidth=1)
            ax.set_title(model)
            ax.grid(alpha=.25)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel('Confidence threshold (accept >= threshold)')
        for ax in list(axes.flat)[len(models):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(source + '\nPhoto-level descriptive curves; test/external curves must not select the threshold')
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(output / f'{source}.png', dpi=160)
        plt.close(fig)
    pd.DataFrame(all_records).to_csv(output / 'curves.csv', index=False)
    print(f'Curves and CSV: {output}')
    print('LOSO contains known genera only: it measures false rejections but cannot choose a known/unknown trade-off alone.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare-test', 'curves'])
    parser.add_argument('--config', default='config.local.yaml')
    parser.add_argument('--per-genus', type=int, default=3)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.per_genus < 1:
        parser.error('--per-genus must be positive')
    if args.command == 'prepare-test':
        prepare_test(cfg, args.per_genus)
    else:
        curves(cfg)


if __name__ == '__main__':
    main()
