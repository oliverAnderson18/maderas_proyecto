import unittest
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from maderas.classify import LocalSupportRejector
from maderas.common import genus_rejection_settings
from unittest.mock import patch
from maderas.classify import fit_genus_rejectors, load_genus_rejector


def originals():
    rows=[]
    for g, genus in enumerate(['Acer','Quercus','Fraxinus']):
        for s in range(2):
            for i in range(4):
                rows.append(dict(image_id=f'{g}-{s}-{i}', genus=genus, specimen_id=f'{g}-{s}',
                    split='train', dino_0=4*g+i*.03, dino_1=2*s+i*.04, dino_2=g+s*.1))
    return pd.DataFrame(rows)


class LocalSupportTests(unittest.TestCase):
    def test_calibration_excludes_query_specimens_and_genera(self):
        frame=originals()
        class Audited(LocalSupportRejector):
            def _distances(self, query, bank):
                reference=bank[2]
                assert not set(query.specimen_id) & set(reference.specimen_id)
                return super()._distances(query,bank)
        model=Audited().fit(frame)
        self.assertEqual(len(model.calibration_records_), 2*len(frame))
        self.assertGreaterEqual(model.calibration_['leave_one_specimen_out_known_acceptance'], .7-1e-12)

    def test_local_support_acceptance_and_persistence(self):
        frame=originals()
        model=LocalSupportRejector().fit(frame)
        model.threshold_=2.0
        model.margin_threshold_=-2.0
        result=model.predict_details(frame, frame.genus)
        self.assertTrue(result.genus_accepted.all())
        model.threshold_=-1
        self.assertFalse(model.predict_details(frame,frame.genus).genus_accepted.any())
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path=Path(tmp)/'model.joblib'; joblib.dump(model,path)
            restored=joblib.load(path)
            self.assertEqual(restored.predict_details(frame,frame.genus).final_genus.tolist(), ['No conocido']*len(frame))

    def test_margin_rejects_unsupported_predicted_genus(self):
        model=LocalSupportRejector().fit(originals())
        model.threshold_=2; model.margin_threshold_=0
        query=originals().iloc[:1]
        labels, d=model._distances(query,model.bank_)
        bad=labels[d[0].argmax()]
        detail=model.predict_details(query,[bad])
        self.assertFalse(detail.genus_accepted.iloc[0])
        self.assertEqual(detail.genus_rejection_reason.iloc[0],'ambiguous_local_support')

    def test_legacy_signature_and_invalid_configuration(self):
        self.assertEqual(set(genus_rejection_settings({})),{'enabled','min_train_known_coverage'})
        with self.assertRaises(ValueError):
            genus_rejection_settings({'genus_rejection':{'method':'local_support','neighbors':0}})

    def test_pipeline_save_load_and_reference_inventory(self):
        frame=originals()
        frame['species_id']=frame.specimen_id
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            directory=Path(tmp)/'classifiers'; directory.mkdir()
            joblib.dump({},directory/'dino_svm.joblib')
            cfg={'run_dir':tmp,'classifier':{'target':'genus'},'genus_rejection':{
                'enabled':True,'method':'local_support','neighbors':3,'min_train_known_coverage':.7}}
            with patch('maderas.classify.manifest',return_value=frame):
                fit_genus_rejectors(cfg,frame,{'vectors_sha256':'test'})
            model=load_genus_rejector(cfg,{'vectors_sha256':'test'},'dino')
            self.assertEqual(model.bank_[2].groupby('genus').species_id.nunique().tolist(),[2,2,2])
            self.assertTrue((Path(tmp)/'genus_rejection/dino_references.csv').is_file())
