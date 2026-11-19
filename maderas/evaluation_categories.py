"""Descriptive S/G/N evaluation, using actual training catalog pieces only."""
import pandas as pd


def catalog_id(value):
    if pd.isna(value):
        raise ValueError('Missing catalog piece identifier for S/G/N evaluation.')
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return text.zfill(4) if text.isdigit() else text


def add_categories(detail, training):
    train = training.loc[training['split'].eq('train')].copy()
    if train.empty:
        raise ValueError('S/G/N requires a nonempty training manifest.')
    ids = set(train.species_id.map(catalog_id))
    genera = set(train.genus.astype(str))
    result = detail.copy()
    result['training_specimen_seen'] = result.species_id.map(catalog_id).isin(ids)
    result['training_genus_seen'] = result.true_genus.isin(genera)
    if (result.training_specimen_seen & ~result.training_genus_seen).any():
        raise ValueError('Catalog identifier/genus mismatch between training and evaluation.')
    result['evaluation_category'] = 'N'
    result.loc[result.training_genus_seen, 'evaluation_category'] = 'G'
    result.loc[result.training_specimen_seen, 'evaluation_category'] = 'S'
    return result


def category_metrics(detail):
    rows = []
    for category in ('S', 'G', 'N'):
        group = detail.loc[detail.evaluation_category.eq(category)]
        row = dict(category=category, images=len(group), pieces=int(group.species_id.nunique()),
                   genera=int(group.true_genus.nunique()), accuracy=None,
                   known_coverage=None, correct_accepted_fraction=None,
                   accepted_accuracy=None, unknown_rejection_rate=None)
        if len(group):
            if category != 'N':
                correct = group.genus_correct.astype(bool)
                row['accuracy'] = float(correct.mean())
                row['piece_mean_accuracy'] = float(group.assign(hit=correct).groupby('species_id').hit.mean().mean())
                if 'genus_accepted' in group:
                    accepted = group.genus_accepted.astype(bool)
                    row.update(known_coverage=float(accepted.mean()),
                               correct_accepted_fraction=float((correct & accepted).mean()),
                               accepted_accuracy=float(correct[accepted].mean()) if accepted.any() else None)
            elif 'genus_accepted' in group:
                row['unknown_rejection_rate'] = float((~group.genus_accepted.astype(bool)).mean())
        rows.append(row)
    return rows
